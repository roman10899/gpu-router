"""Cross-platform multi-account Google Colab Free (1x Tesla T4) backend adapter.

Isolates multiple Google Colab accounts safely using:
  1. Per-account session state files via `colab --config <dir>/sessions.json`
  2. Encrypted per-account OAuth token slots inside the OS keyring
     (SecretService/KWallet on Linux, Keychain on macOS, Credential Locker on Windows)
     under service `gpu-router-colab`, swapped atomically under an exclusive file lock.
  3. A pure-Python auto-reconnecting SSH port-forward loop (works on Linux, macOS, Windows).
"""

from __future__ import annotations

import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import httpx

from gpubindr.backends import QuotaInfo
from gpubindr.catalog import ModelProfile
from gpubindr.config import (
    COLAB_ACCOUNTS_DIR,
    CONFIG_DIR,
    LOGS_DIR,
    ActiveUpstream,
    ColabAccount,
    PendingStart,
    RouterConfig,
    load_state,
    update_state,
    validate_account_name,
)
from gpubindr.logging_utils import get_logger
from gpubindr.platform_utils import (
    file_lock,
    find_cli,
    is_pid_alive,
    keyring_delete,
    keyring_get,
    keyring_set,
    no_window_kwargs,
    popen_detached,
    safe_chmod,
    terminate_pid,
)

log = get_logger("gpubindr.colab")

COLAB_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "remote" / "colab_server.sh"
COLAB_SSH_KEY = Path.home() / ".ssh" / "id_ed25519_colab"
COLAB_LOCAL_PORT = 18190
COLAB_REMOTE_PORT = 8090
COLAB_LOCK_PATH = CONFIG_DIR / "colab-keyring.lock"
COLAB_TUNNEL_PID_PATH = LOGS_DIR / f"colab-tunnel-{COLAB_LOCAL_PORT}.pid"

KEYRING_COLAB_SERVICE = "google-colab-cli"
KEYRING_COLAB_USER = "oauth_token"
KEYRING_POOL_SERVICE = "gpu-router-colab"
KEYRING_ACTIVE_USER = "__active_account__"


def _colab_bin() -> str:
    return find_cli("colab")


def colab_available() -> bool:
    cb = _colab_bin()
    return shutil.which(cb) is not None or Path(cb).exists()


def _build_proxy_cmd(cfg_path: str, session: str, key_path: str, force: bool = False) -> str:
    args = [_colab_bin(), "--config", cfg_path, "ssh", "--proxy-mode", "-s", session, "-i", key_path]
    if force:
        args.append("--force")
    if sys.platform == "win32":
        return subprocess.list2cmdline(args)
    return " ".join(shlex.quote(a) for a in args)


@contextmanager
def _colab_account_slot(
    account: ColabAccount,
    is_new_login: bool = False,
    restore_previous: bool = False,
) -> Iterator[None]:
    """Swap OS-keyring OAuth token into google-colab-cli's active slot safely under lock.

    Guarantees:
    - Never leaks account A's token into an unauthenticated account B slot.
    - Restores previous active token on failed login or when `restore_previous=True`
      (e.g., quota polling while another Colab session's SSH tunnel is active).
    """
    with file_lock(COLAB_LOCK_PATH):
        active_slot = keyring_get(KEYRING_POOL_SERVICE, KEYRING_ACTIVE_USER)
        cur_tok = keyring_get(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER)
        prev_slot = active_slot
        prev_tok = cur_tok
        if cur_tok:
            save_slot = active_slot or "default"
            keyring_set(KEYRING_POOL_SERVICE, save_slot, cur_tok, f"gpu-router colab ({save_slot})")
            if not active_slot:
                keyring_set(KEYRING_POOL_SERVICE, KEYRING_ACTIVE_USER, "default")
                prev_slot = "default"

        had_target = False
        if is_new_login:
            keyring_delete(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER)
        else:
            target_tok = keyring_get(KEYRING_POOL_SERVICE, account.keyring_account)
            if target_tok:
                had_target = True
                keyring_set(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER, target_tok, "google-colab-cli")
                keyring_set(KEYRING_POOL_SERVICE, KEYRING_ACTIVE_USER, account.keyring_account)
            else:
                # Explicitly clear active slot so we NEVER accidentally use another account's token
                keyring_delete(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER)

        succeeded = False
        try:
            yield
            succeeded = True
        finally:
            updated_tok = keyring_get(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER)
            if updated_tok and (had_target or (is_new_login and succeeded)):
                keyring_set(
                    KEYRING_POOL_SERVICE,
                    account.keyring_account,
                    updated_tok,
                    f"gpu-router colab ({account.name})",
                )
                if not restore_previous:
                    keyring_set(KEYRING_POOL_SERVICE, KEYRING_ACTIVE_USER, account.keyring_account)

            should_restore = (restore_previous or (is_new_login and not succeeded) or (not had_target and not is_new_login))
            if should_restore and prev_tok:
                keyring_set(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER, prev_tok, "google-colab-cli")
                if prev_slot:
                    keyring_set(KEYRING_POOL_SERVICE, KEYRING_ACTIVE_USER, prev_slot)


def _colab_cmd(account: ColabAccount, *args: str) -> list[str]:
    cfg_path = Path(account.session_config).expanduser()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    return [_colab_bin(), "--config", str(cfg_path), *args]


def _read_colab_script_lf() -> bytes:
    """Read colab_server.sh normalized to Unix LF endings (safe after Windows CRLF clones)."""
    return COLAB_SCRIPT_PATH.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _ensure_ssh_key() -> Path:
    if not COLAB_SSH_KEY.exists():
        COLAB_SSH_KEY.parent.mkdir(parents=True, exist_ok=True)
        ssh_keygen = find_cli("ssh-keygen")
        subprocess.run(
            [ssh_keygen, "-t", "ed25519", "-N", "", "-C", "gpu-router-colab", "-f", str(COLAB_SSH_KEY)],
            check=True,
            capture_output=True,
            timeout=30,
            **no_window_kwargs(),
        )
        safe_chmod(COLAB_SSH_KEY, 0o600)
    return COLAB_SSH_KEY


def _stop_tunnel_process() -> None:
    if COLAB_TUNNEL_PID_PATH.exists():
        try:
            terminate_pid(int(COLAB_TUNNEL_PID_PATH.read_text(encoding="utf-8").strip()))
        except Exception as exc:
            log.debug("Failed to terminate previous Colab tunnel PID: %s", exc)
        COLAB_TUNNEL_PID_PATH.unlink(missing_ok=True)


def run_colab_tunnel_loop(cfg_path: str, session: str, key_path: str) -> None:
    """Cross-platform auto-reconnecting SSH port-forward daemon with clean child cleanup."""
    ssh_bin = find_cli("ssh")
    stop_evt = threading.Event()
    current_proc: dict[str, subprocess.Popen | None] = {"proc": None}

    def _on_term(*_args) -> None:
        stop_evt.set()
        proc = current_proc["proc"]
        if proc is not None and proc.poll() is None:
            try:
                terminate_pid(proc.pid)
            except Exception:
                try:
                    proc.terminate()
                except OSError:
                    pass

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    attempt = 0
    while not stop_evt.is_set():
        # Pass --force on reconnects to clear dead SSH sessions causing HTTP 429
        proxy_cmd = _build_proxy_cmd(cfg_path, session, key_path, force=(attempt > 0))
        cmd = [
            ssh_bin, "-N",
            "-L", f"127.0.0.1:{COLAB_LOCAL_PORT}:127.0.0.1:{COLAB_REMOTE_PORT}",
            "-i", key_path,
            "-o", f"ProxyCommand={proxy_cmd}",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=3",
            "root@colab",
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, **no_window_kwargs())
            current_proc["proc"] = proc
            proc.wait()
        except Exception as exc:
            log.warning("Colab SSH tunnel loop error: %s", exc)
        finally:
            current_proc["proc"] = None
        attempt += 1
        if stop_evt.wait(3):
            break


def fetch_colab_account_quota(account: ColabAccount, interactive: bool = False) -> QuotaInfo:
    if not colab_available():
        return QuotaInfo(provider="colab", account=account.name, ok=False, error="colab CLI not installed")
    if not interactive:
        has_slot = bool(
            keyring_get(KEYRING_POOL_SERVICE, account.keyring_account)
            or (account.name == "default" and keyring_get(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER))
        )
        if not has_slot:
            return QuotaInfo(provider="colab", account=account.name, ok=False, error="auth needed")
    try:
        with _colab_account_slot(account, restore_previous=not interactive):
            res = subprocess.run(
                _colab_cmd(account, "usage"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                stdin=subprocess.DEVNULL if not interactive else None,
                **no_window_kwargs(),
            )
        if res.returncode != 0:
            return QuotaInfo(
                provider="colab",
                account=account.name,
                ok=False,
                error=(res.stderr or res.stdout).strip()[:120],
            )
        return QuotaInfo(provider="colab", account=account.name, ok=True, refresh_at="Free T4")
    except subprocess.TimeoutExpired:
        return QuotaInfo(provider="colab", account=account.name, ok=False, error="timeout / login needed")
    except Exception as exc:
        return QuotaInfo(provider="colab", account=account.name, ok=False, error=str(exc)[:100])


def fetch_colab_quota() -> QuotaInfo:
    from gpubindr.config import load_config
    cfg = load_config()
    if not cfg.colab_accounts:
        return QuotaInfo(provider="colab", account="default", ok=False, error="no accounts")
    return fetch_colab_account_quota(cfg.colab_accounts[0])


def fetch_all_colab_quotas(cfg: RouterConfig) -> list[QuotaInfo]:
    return [fetch_colab_account_quota(acc) for acc in cfg.colab_accounts]


def login_colab_account(name: str, priority: int = 100) -> tuple[ColabAccount, QuotaInfo]:
    """Run interactive OAuth login for a new/existing Colab account, stored in OS keyring."""
    if not colab_available():
        raise RuntimeError("google-colab-cli is not installed. Run: uv tool install google-colab-cli")
    clean_name = validate_account_name(name)
    cdir = COLAB_ACCOUNTS_DIR / clean_name
    existed = cdir.exists()
    cdir.mkdir(parents=True, exist_ok=True)
    acc = ColabAccount(
        name=clean_name,
        session_config=str(cdir / "sessions.json"),
        keyring_account=clean_name,
        priority=priority,
    )
    ok = False
    try:
        with _colab_account_slot(acc, is_new_login=True):
            try:
                res = subprocess.run(_colab_cmd(acc, "usage"))
            except OSError as exc:
                raise RuntimeError(f"Failed to launch colab CLI: {exc}") from exc
            if res.returncode != 0:
                raise RuntimeError("Colab authorization aborted")
            ok = True
    finally:
        if not ok and not existed:
            try:
                if cdir.exists() and not any(cdir.iterdir()):
                    cdir.rmdir()
            except OSError:
                pass
    q = fetch_colab_account_quota(acc, interactive=False)
    return acc, q


def select_best_colab_account(
    cfg: RouterConfig,
    preferred_name: str | None = None,
    exclude_names: set[str] | None = None,
) -> ColabAccount | None:
    exclude = exclude_names or set()
    now = time.time()
    cands = [
        a for a in cfg.colab_accounts
        if a.enabled and a.name not in exclude and a.cooldown_until <= now
    ]
    if preferred_name:
        cands = [a for a in cands if a.name == preferred_name]
    cands.sort(key=lambda a: a.priority)
    return cands[0] if cands else None


def ensure_colab_tunnel_running(cfg: RouterConfig, active: ActiveUpstream) -> bool:
    """Ensure the detached Colab SSH port-forward daemon is running for the active session."""
    if active.provider != "colab" or not active.account_name:
        return False
    cur = load_state().active
    if (
        cur is None
        or cur.provider != "colab"
        or cur.account_name != active.account_name
        or cur.started_at != active.started_at
    ):
        return False
    if COLAB_TUNNEL_PID_PATH.exists():
        try:
            pid = int(COLAB_TUNNEL_PID_PATH.read_text(encoding="utf-8").strip())
            if is_pid_alive(pid):
                return True
        except Exception:
            pass
        COLAB_TUNNEL_PID_PATH.unlink(missing_ok=True)
    acc = next((a for a in cfg.colab_accounts if a.name == active.account_name), None)
    if acc is None:
        return False
    session = f"{cfg.colab_session_name}-{acc.name}"
    key = _ensure_ssh_key()
    cfg_path = str(Path(acc.session_config).expanduser())
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tunnel_log = LOGS_DIR / f"colab-tunnel-{session}.log"
    log_fh = open(tunnel_log, "a", encoding="utf-8")
    try:
        proc = popen_detached(
            [sys.executable, "-m", "gpubindr", "colab-tunnel-serve", cfg_path, session, str(key)],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    finally:
        log_fh.close()
    COLAB_TUNNEL_PID_PATH.write_text(str(proc.pid), encoding="utf-8")
    return True


def _update_colab_pending(account_name: str, phase: str | None = None, message: str | None = None) -> None:
    def _apply(st) -> None:
        if st.pending is None or st.pending.provider != "colab":
            return
        if account_name and st.pending.account_name != account_name:
            return
        if phase is not None:
            st.pending.phase = phase
        if message is not None:
            st.pending.message = message[:140]

    update_state(_apply)


def start_colab(
    cfg: RouterConfig,
    model: ModelProfile,
    ctx: int | None = None,
    account: ColabAccount | None = None,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> ActiveUpstream:
    if not colab_available():
        raise RuntimeError("google-colab-cli is not installed")

    acc = account or select_best_colab_account(cfg)
    if acc is None:
        raise RuntimeError("No Colab accounts available")

    if cancel_event and cancel_event.is_set():
        raise RuntimeError("Cancelled before allocating Colab T4")

    ctx_val = ctx or model.default_ctx
    session = f"{cfg.colab_session_name}-{acc.name}"
    key = _ensure_ssh_key()
    api_key = f"sk-clb-{secrets.token_urlsafe(18)}"
    cfg_path = str(Path(acc.session_config).expanduser())
    ssh_bin = find_cli("ssh")

    update_state(
        lambda s: setattr(
            s,
            "pending",
            PendingStart(
                provider="colab",
                account_name=acc.name,
                model_key=model.key,
                ctx=ctx_val,
                started_at=time.time(),
                phase="provisioning",
                message=f"Allocating Colab Free T4 ({acc.name})...",
            ),
        )
    )

    try:
        with _colab_account_slot(acc):
            if on_progress:
                on_progress(f"Allocating Colab Free T4 ({acc.name})...")
            new_res = subprocess.run(
                _colab_cmd(acc, "new", "-s", session, "--gpu", "T4"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                **no_window_kwargs(),
            )
            if new_res.returncode != 0 and "already" not in (new_res.stdout + new_res.stderr).lower():
                raise RuntimeError(f"Colab T4 allocation failed:\n{new_res.stderr or new_res.stdout}")

            if cancel_event and cancel_event.is_set():
                stop_colab(cfg, account=acc)
                raise RuntimeError("Cancelled after allocating Colab T4")

            msg = f"Provisioning llama-server + {model.key} ({acc.name})..."
            _update_colab_pending(acc.name, phase="provisioning", message=msg)
            if on_progress:
                on_progress(msg)
            remote_cmd = " ".join(
                [
                    "bash", "-s", "--",
                    shlex.quote(model.repo),
                    shlex.quote(model.filename),
                    shlex.quote(model.alias),
                    shlex.quote(str(ctx_val)),
                    shlex.quote(api_key),
                    shlex.quote(str(cfg.idle_minutes)),
                ]
            )
            proxy_cmd = _build_proxy_cmd(cfg_path, session, str(key), force=False)
            ssh_base = [
                ssh_bin, "-i", str(key),
                "-o", f"ProxyCommand={proxy_cmd}",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ServerAliveInterval=20",
                "-o", "ConnectTimeout=25",
                "root@colab",
            ]
            script_bytes = _read_colab_script_lf()
            prov = subprocess.Popen(
                [*ssh_base, remote_cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                **no_window_kwargs(),
            )
            out_lines: list[str] = []
            out_lock = threading.Lock()
            last_pct_at = [0.0]
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            prov_log = LOGS_DIR / f"colab-provision-{acc.name}.log"
            prov_log.write_text("", encoding="utf-8")

            def _append_prov_log(text_line: str) -> None:
                try:
                    with open(prov_log, "a", encoding="utf-8") as lfh:
                        lfh.write(text_line + "\n")
                except OSError as exc:
                    log.debug("Failed writing Colab provision log: %s", exc)

            def _feed_stdin() -> None:
                try:
                    if prov.stdin is not None:
                        prov.stdin.write(script_bytes)
                        prov.stdin.close()
                except OSError as exc:
                    log.debug("Colab stdin pipe closed early: %s", exc)

            def _read_stdout() -> None:
                assert prov.stdout is not None
                buf = b""
                while True:
                    chunk = prov.stdout.read(256)
                    if not chunk:
                        break
                    buf += chunk.replace(b"\r", b"\n")
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        with out_lock:
                            out_lines.append(line)
                            if len(out_lines) > 200:
                                del out_lines[:50]
                        if line.startswith("[colab]"):
                            _append_prov_log(line)
                            _update_colab_pending(acc.name, phase="provisioning", message=line[:110])
                            if on_progress:
                                on_progress(line[:110])
                        elif "%" in line and "% Total" not in line and "Dload" not in line:
                            now_m = time.monotonic()
                            if "100%" in line or (now_m - last_pct_at[0]) >= 3.0:
                                last_pct_at[0] = now_m
                                _append_prov_log(line)
                                _update_colab_pending(acc.name, phase="provisioning", message=line[:110])
                                if on_progress:
                                    on_progress(line[:110])
                        elif "llama" in line.lower():
                            _append_prov_log(line)
                            _update_colab_pending(acc.name, phase="provisioning", message=line[:110])
                tail = buf.decode("utf-8", errors="replace").strip()
                if tail:
                    _append_prov_log(tail)
                    with out_lock:
                        out_lines.append(tail)

            threading.Thread(target=_feed_stdin, daemon=True).start()
            reader = threading.Thread(target=_read_stdout, daemon=True)
            reader.start()

            deadline = time.monotonic() + 600.0
            while prov.poll() is None:
                if cancel_event and cancel_event.is_set():
                    terminate_pid(prov.pid)
                    stop_colab(cfg, account=acc)
                    raise RuntimeError("Cancelled Colab provisioning")
                if time.monotonic() >= deadline:
                    terminate_pid(prov.pid)
                    stop_colab(cfg, account=acc)
                    raise RuntimeError("Colab provisioning timed out after 600s")
                time.sleep(0.25)

            reader.join(timeout=2.0)
            if prov.returncode != 0:
                with out_lock:
                    err = "\n".join(out_lines[-35:])[-1500:]
                stop_colab(cfg, account=acc)
                raise RuntimeError(f"Colab provisioning failed:\n{err}")

        _stop_tunnel_process()
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        tunnel_log = LOGS_DIR / f"colab-tunnel-{session}.log"
        log_fh = open(tunnel_log, "w", encoding="utf-8")
        try:
            proc = popen_detached(
                [sys.executable, "-m", "gpubindr", "colab-tunnel-serve", cfg_path, session, str(key)],
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        finally:
            log_fh.close()
        COLAB_TUNNEL_PID_PATH.write_text(str(proc.pid), encoding="utf-8")

        local_url = f"http://127.0.0.1:{COLAB_LOCAL_PORT}"
        _update_colab_pending(acc.name, phase="provisioning", message="Waiting for Colab SSH tunnel...")
        for _ in range(30):
            if cancel_event and cancel_event.is_set():
                stop_colab(cfg, account=acc)
                raise RuntimeError("Cancelled while waiting for Colab SSH tunnel")
            try:
                r = httpx.get(f"{local_url}/health", timeout=2.0)
                if r.status_code == 200:
                    return ActiveUpstream(
                        provider="colab",
                        account_name=acc.name,
                        model_key=model.key,
                        model_alias=model.alias,
                        url=local_url,
                        api_key=api_key,
                        ctx=ctx_val,
                        started_at=time.time(),
                        is_fallback=False,
                    )
            except Exception:
                pass
            if not is_pid_alive(proc.pid):
                break
            time.sleep(1)

        raise RuntimeError(f"Colab SSH tunnel did not come up on {local_url}; check {tunnel_log}")
    except Exception:
        update_state(lambda s: setattr(s, "pending", None) if (s.pending and s.pending.provider == "colab" and s.pending.account_name == acc.name) else None)
        raise


def get_colab_remote_status(active: ActiveUpstream) -> dict | None:
    if not active.url or not active.api_key:
        return None
    try:
        r = httpx.get(
            f"{active.url.rstrip('/')}/__control/status",
            headers={"Authorization": f"Bearer {active.api_key}"},
            timeout=4.0,
        )
        if r.status_code == 200:
            return r.json()
    except httpx.HTTPError as exc:
        log.debug("get_colab_remote_status failed: %s", exc)
    return None


def stop_colab(cfg: RouterConfig, account: ColabAccount | None = None, active: ActiveUpstream | None = None) -> bool:
    if active and active.url and active.api_key:
        try:
            httpx.post(
                f"{active.url.rstrip('/')}/__control/shutdown",
                headers={"Authorization": f"Bearer {active.api_key}"},
                timeout=4.0,
            )
        except httpx.HTTPError as exc:
            log.debug("Colab remote shutdown POST failed (continuing with CLI stop): %s", exc)
    # Clear active state BEFORE killing the tunnel so the proxy health watcher cannot
    # respawn `colab ssh --proxy-mode` during `colab stop` (which would auto-create a CPU runtime).
    if active is not None:
        def _clear_active(st) -> None:
            if (
                st.active is not None
                and st.active.provider == "colab"
                and st.active.account_name == active.account_name
                and st.active.started_at == active.started_at
            ):
                st.active = None

        update_state(_clear_active)
    _stop_tunnel_process()
    if not colab_available():
        return False
    acc = account
    if acc is None and active and active.account_name:
        acc = next((a for a in cfg.colab_accounts if a.name == active.account_name), None)
    if acc is None and cfg.colab_accounts:
        acc = cfg.colab_accounts[0]
    if acc is None:
        return False
    session = f"{cfg.colab_session_name}-{acc.name}"
    try:
        with _colab_account_slot(acc):
            res = subprocess.run(
                _colab_cmd(acc, "stop", "-s", session),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                **no_window_kwargs(),
            )
        return res.returncode == 0
    finally:
        _stop_tunnel_process()
