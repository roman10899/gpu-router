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
    except Exception:
        pass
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
    """Return platform-appropriate config directory, preserving legacy ~/.config/gpu-router."""
    env_override = os.environ.get("GPU_ROUTER_HOME")
    if env_override:
        return Path(env_override).expanduser()
    legacy = Path.home() / ".config" / "gpu-router"
    if legacy.exists():
        return legacy
    if IS_WINDOWS:
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "gpu-router"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "gpu-router"
    return legacy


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
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Could not acquire lock on {lock_path}")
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
        import csv
        import io

        try:
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=5,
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
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=5)
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def spawn_detached_kwargs() -> dict:
    """Return Popen keyword arguments to detach a background child process on any OS."""
    if IS_WINDOWS:
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        return {"creationflags": flags, "close_fds": True}
    return {"start_new_session": True}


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


def keyring_get(service: str, account: str) -> str | None:
    """Read a secret from the OS keyring (SecretService/KWallet, macOS Keychain, Windows Locker)."""
    try:
        import keyring

        val = keyring.get_password(service, account)
        if val:
            return val.strip()
    except Exception:
        pass
    # Fallback to Linux secret-tool if Python keyring backend isn't active in this env
    if IS_LINUX and shutil.which("secret-tool"):
        try:
            res = subprocess.run(
                ["secret-tool", "lookup", "service", service, "username", account],
                capture_output=True,
                text=True,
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
    except Exception:
        pass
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
                timeout=10,
            )
        except Exception:
            pass
