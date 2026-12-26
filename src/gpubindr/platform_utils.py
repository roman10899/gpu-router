"""Cross-platform OS helpers for Linux, macOS, and Windows."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit, urlunsplit

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")


def configure_stdio_utf8() -> None:
    """Reconfigure stdout/stderr to UTF-8 on Windows to avoid cp1251/cp866 crashes."""
    if not IS_WINDOWS:
        return
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass

_DOH_CACHE: dict[str, tuple[str, float]] = {}
_DOH_LOCK = threading.Lock()


def resolve_doh_ipv4(hostname: str) -> str | None:
    """Resolve an A record via Cloudflare DoH (cached) for *.trycloudflare.com hosts."""
    if not hostname or not hostname.endswith(".trycloudflare.com"):
        return None
    now = time.monotonic()
    with _DOH_LOCK:
        cached = _DOH_CACHE.get(hostname)
        if cached and cached[1] > now:
            return cached[0]
    try:
        import httpx

        r = httpx.get(
            "https://cloudflare-dns.com/dns-query",
            params={"name": hostname, "type": "A"},
            headers={"accept": "application/dns-json"},
            timeout=4.0,
        )
        if r.status_code != 200:
            return None
        for ans in r.json().get("Answer") or []:
            if ans.get("type") == 1 and ans.get("data"):
                ip = str(ans["data"])
                ttl = min(max(int(ans.get("TTL", 120)), 30), 300)
                with _DOH_LOCK:
                    _DOH_CACHE[hostname] = (ip, now + ttl)
                return ip
    except Exception as exc:
        from gpubindr.logging_utils import get_logger

        get_logger("gpubindr.platform").debug("DoH lookup failed for %s: %s", hostname, exc)
    return None


def rewrite_url_with_doh(url: str) -> tuple[str, dict[str, str], dict[str, object]] | None:
    """Fallback URL using Cloudflare DoH IP + Host header + TLS SNI for trycloudflare hosts."""
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.scheme != "https" or not host.endswith(".trycloudflare.com"):
        return None
    ip = resolve_doh_ipv4(host)
    if not ip:
        return None
    port_part = f":{parsed.port}" if parsed.port else ""
    ip_url = urlunsplit((parsed.scheme, f"{ip}{port_part}", parsed.path, parsed.query, parsed.fragment))
    return ip_url, {"Host": host}, {"sni_hostname": host}


def default_config_dir() -> Path:
    """Return platform-appropriate config dir, preserving legacy gpu-router locations."""
    env_override = os.environ.get("GPUBINDR_HOME") or os.environ.get("GPU_ROUTER_HOME")
    if env_override:
        return Path(env_override).expanduser()
    if IS_WINDOWS:
        appdata = os.environ.get("APPDATA")
        if appdata:
            cur = Path(appdata) / "gpubindr"
            legacy_win = Path(appdata) / "gpu-router"
            if cur.exists():
                return cur
            if legacy_win.exists():
                return legacy_win
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        cur_xdg = Path(xdg) / "gpubindr"
        legacy_xdg = Path(xdg) / "gpu-router"
        if cur_xdg.exists():
            return cur_xdg
        if legacy_xdg.exists():
            return legacy_xdg
    cur_home = Path.home() / ".config" / "gpubindr"
    legacy_home = Path.home() / ".config" / "gpu-router"
    if cur_home.exists():
        return cur_home
    if legacy_home.exists():
        return legacy_home
    if IS_WINDOWS:
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "gpubindr"
    if xdg:
        return Path(xdg) / "gpubindr"
    return cur_home


def default_opencode_config_dir() -> Path:
    """Locate OpenCode configuration directory across Linux, macOS, and Windows."""
    if IS_WINDOWS:
        appdata = os.environ.get("APPDATA")
        if appdata:
            cand = Path(appdata) / "opencode"
            if cand.exists():
                return cand
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "opencode"
    return Path.home() / ".config" / "opencode"


def default_colab_sessions_path() -> Path:
    # google-colab-cli hardcodes ~/.config/colab-cli/sessions.json (ignores XDG_CONFIG_HOME)
    return Path.home() / ".config" / "colab-cli" / "sessions.json"


def safe_chmod(path: Path, mode: int) -> None:
    """Best-effort chmod (no-op on Windows)."""
    if IS_WINDOWS:
        return
    try:
        os.chmod(path, mode)
    except OSError:
        pass


@contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-platform exclusive advisory file lock (fcntl on POSIX, msvcrt on Windows)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not lock_path.exists() or lock_path.stat().st_size == 0:
        with open(lock_path, "ab") as init_fh:
            init_fh.write(b"\x00")
    with open(lock_path, "r+b") as fh:
        if IS_WINDOWS:
            import msvcrt
            import time

            fh.seek(0)
            locked = False
            deadline = time.monotonic() + 30.0
            while not locked:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Could not acquire lock on {lock_path}") from exc
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if IS_WINDOWS:
        try:
            import ctypes
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            ERROR_ACCESS_DENIED = 5
            kernel32 = ctypes.windll.kernel32
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL

            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return ctypes.GetLastError() == ERROR_ACCESS_DENIED
            try:
                code = wintypes.DWORD()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            pass
        import csv
        import io

        try:
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                **no_window_kwargs(),
            )
            if res.returncode != 0:
                return False
            for row in csv.reader(io.StringIO(res.stdout)):
                if len(row) >= 2 and row[1].strip() == str(pid):
                    return True
            return False
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def terminate_pid(pid: int) -> None:
    if pid <= 0:
        return
    if IS_WINDOWS:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=5,
            **no_window_kwargs(),
        )
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def no_window_kwargs() -> dict:
    """Return Popen/run kwargs that suppress flashing console windows on Windows."""
    if IS_WINDOWS:
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def spawn_detached_kwargs() -> dict:
    """Return Popen keyword arguments to detach a background child process on any OS.

    On Windows we use CREATE_NO_WINDOW instead of DETACHED_PROCESS so the daemon
    gets a hidden console rather than spawning visible console windows for every
    child CLI (`ssh.exe`, `colab.exe`, `kaggle.exe`, `taskkill.exe`).
    """
    if IS_WINDOWS:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        return {"creationflags": flags, "close_fds": True}
    return {"start_new_session": True}


def popen_detached(cmd: list[str], **kwargs) -> subprocess.Popen:
    """Launch a detached background process, breaking away from Windows Job Objects when allowed."""
    d_kwargs = spawn_detached_kwargs()
    if IS_WINDOWS:
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
        try:
            return subprocess.Popen(
                cmd,
                **kwargs,
                creationflags=d_kwargs.get("creationflags", 0) | breakaway,
                close_fds=True,
            )
        except OSError:
            pass
    return subprocess.Popen(cmd, **kwargs, **d_kwargs)


def find_cli(name: str) -> str:
    """Locate a CLI executable across PATH and common uv/pip user install dirs."""
    found = shutil.which(name)
    if found:
        return found
    candidates = [
        Path.home() / ".local" / "bin" / name,
        Path.home() / ".local" / "bin" / f"{name}.exe",
    ]
    if IS_WINDOWS:
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "Python" / "Scripts" / f"{name}.exe")
        localapp = os.environ.get("LOCALAPPDATA")
        if localapp:
            candidates.append(Path(localapp) / "Programs" / "uv" / f"{name}.exe")
    for c in candidates:
        if c.exists():
            return str(c)
    return name


PROVIDER_PACKAGES: dict[str, tuple[str, str, str]] = {
    # provider -> (cli_binary, pip_package_name, display_label)
    "kaggle": ("kaggle", "kaggle", "Kaggle CLI"),
    "colab": ("colab", "google-colab-cli", "Google Colab CLI"),
}


def cli_available(name: str) -> tuple[bool, str]:
    """Check whether a CLI binary exists in PATH or common uv/pip user bin dirs."""
    resolved = find_cli(name)
    exists = bool(shutil.which(resolved) or Path(resolved).exists())
    return exists, resolved


def provider_install_command(provider: str) -> list[str] | None:
    """Return a user-space install command for a provider CLI (prefers uv, then pipx)."""
    info = PROVIDER_PACKAGES.get(provider)
    if not info:
        return None
    _bin_name, pkg_name, _label = info
    uv_ok, uv_bin = cli_available("uv")
    if uv_ok:
        return [uv_bin, "tool", "install", pkg_name]
    pipx_ok, pipx_bin = cli_available("pipx")
    if pipx_ok:
        return [pipx_bin, "install", pkg_name]
    return None


def provider_install_hint(provider: str) -> str:
    """Human-readable install command hint for a missing provider CLI."""
    info = PROVIDER_PACKAGES.get(provider)
    if not info:
        return ""
    _bin_name, pkg_name, _label = info
    cmd = provider_install_command(provider)
    if cmd:
        return " ".join([Path(cmd[0]).stem, *cmd[1:]])
    return f"uv tool install {pkg_name}"


def install_provider_cli(provider: str, timeout: int = 300) -> tuple[bool, str]:
    """Install a provider CLI via uv tool / pipx cleanly and report status."""
    info = PROVIDER_PACKAGES.get(provider)
    if not info:
        return False, f"Unknown provider: {provider}"
    bin_name, pkg_name, label = info
    cmd = provider_install_command(provider)
    if cmd is None:
        return False, f"Neither 'uv' nor 'pipx' was found. Install manually: uv tool install {pkg_name}"
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            **no_window_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return False, f"Timed out installing {label} ({pkg_name})"
    except OSError as exc:
        return False, f"Failed to run installer: {exc}"
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip().splitlines()
        tail = err[-1][:140] if err else f"exit code {res.returncode}"
        return False, f"Install failed ({tail})"
    ok, resolved = cli_available(bin_name)
    if ok:
        return True, f"Installed {label} ({resolved})"
    return True, f"Installed {label}; restart terminal if not in PATH"


def keyring_get(service: str, account: str) -> str | None:
    """Read a secret from the OS keyring (SecretService/KWallet, macOS Keychain, Windows Locker)."""
    try:
        import keyring

        val = keyring.get_password(service, account)
        if val:
            return val.strip()
    except Exception as exc:
        from gpubindr.logging_utils import get_logger

        get_logger("gpubindr.platform").debug("keyring_get failed for %s/%s: %s", service, account, exc)
    if IS_LINUX and shutil.which("secret-tool"):
        try:
            res = subprocess.run(
                ["secret-tool", "lookup", "service", service, "username", account],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass
    return None


def keyring_set(service: str, account: str, value: str, label: str = "") -> bool:
    """Write a secret to the OS keyring on any supported platform."""
    try:
        import keyring

        keyring.set_password(service, account, value)
        return True
    except Exception as exc:
        from gpubindr.logging_utils import get_logger

        get_logger("gpubindr.platform").warning("keyring_set failed for %s/%s: %s", service, account, exc)
    if IS_LINUX and shutil.which("secret-tool"):
        try:
            res = subprocess.run(
                [
                    "secret-tool", "store",
                    f"--label={label or f'{service}:{account}'}",
                    "service", service,
                    "username", account,
                ],
                input=value,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            return res.returncode == 0
        except Exception:
            pass
    return False


def keyring_delete(service: str, account: str) -> None:
    """Delete a secret from the OS keyring if present."""
    try:
        import keyring

        keyring.delete_password(service, account)
        return
    except Exception:
        pass
    if IS_LINUX and shutil.which("secret-tool"):
        try:
            subprocess.run(
                ["secret-tool", "clear", "service", service, "username", account],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
        except Exception:
            pass
