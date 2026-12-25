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
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import httpx

from gpu_router.backends import QuotaInfo
from gpu_router.catalog import ModelProfile
from gpu_router.config import (
    COLAB_ACCOUNTS_DIR,
    CONFIG_DIR,
    LOGS_DIR,
    ActiveUpstream,
    ColabAccount,
    RouterConfig,
)
from gpu_router.platform_utils import (
    file_lock,
    find_cli,
    is_pid_alive,
    keyring_delete,
    keyring_get,
    keyring_set,
    spawn_detached_kwargs,
    terminate_pid,
)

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


@contextmanager
def _colab_account_slot(account: ColabAccount, is_new_login: bool = False) -> Iterator[None]:
    """Swap OS-keyring OAuth token into google-colab-cli's active slot under lock."""
    with file_lock(COLAB_LOCK_PATH):
        active_slot = keyring_get(KEYRING_POOL_SERVICE, KEYRING_ACTIVE_USER)
        cur_tok = keyring_get(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER)
        if cur_tok and active_slot:
            keyring_set(KEYRING_POOL_SERVICE, active_slot, cur_tok, f"gpu-router colab ({active_slot})")
        elif cur_tok and not active_slot:
            keyring_set(KEYRING_POOL_SERVICE, "default", cur_tok, "gpu-router colab (default)")

        if is_new_login:
            keyring_delete(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER)
        else:
            target_tok = keyring_get(KEYRING_POOL_SERVICE, account.keyring_account)
            if target_tok:
                keyring_set(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER, target_tok, "google-colab-cli")
                keyring_set(KEYRING_POOL_SERVICE, KEYRING_ACTIVE_USER, account.keyring_account)
        yield
        updated_tok = keyring_get(KEYRING_COLAB_SERVICE, KEYRING_COLAB_USER)
        if updated_tok:
            keyring_set(KEYRING_POOL_SERVICE, account.keyring_account, updated_tok, f"gpu-router colab ({account.name})")
            keyring_set(KEYRING_POOL_SERVICE, KEYRING_ACTIVE_USER, account.keyring_account)


def _colab_cmd(account: ColabAccount, *args: str) -> list[str]:
    cfg_path = Path(account.session_config).expanduser()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    return [_colab_bin(), "--config", str(cfg_path), *args]


def _ensure_ssh_key() -> Path:
    if not COLAB_SSH_KEY.exists():
        COLAB_SSH_KEY.parent.mkdir(parents=True, exist_ok=True)
        ssh_keygen = find_cli("ssh-keygen")
        subprocess.run(
            [ssh_keygen, "-t", "ed25519", "-N", "", "-C", "gpu-router-colab", "-f", str(COLAB_SSH_KEY)],
            check=True,
            capture_output=True,
        )
    return COLAB_SSH_KEY


def _stop_tunnel_process() -> None:
    if COLAB_TUNNEL_PID_PATH.exists():
        try:
            terminate_pid(int(COLAB_TUNNEL_PID_PATH.read_text().strip()))
        except Exception:
            pass
        COLAB_TUNNEL_PID_PATH.unlink(missing_ok=True)


def run_colab_tunnel_loop(cfg_path: str, session: str, key_path: str) -> None:
    """Cross-platform auto-reconnecting SSH port-forward daemon."""
    ssh_bin = find_cli("ssh")
    proxy_cmd = f"{_colab_bin()} --config {cfg_path} ssh --proxy-mode -s {session} -i {key_path}"
    if sys.platform != "win32":
        proxy_cmd = (
            f"{shlex.quote(_colab_bin())} --config {shlex.quote(cfg_path)} "
            f"ssh --proxy-mode -s {shlex.quote(session)} -i {shlex.quote(key_path)}"
        )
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
    while True:
        try:
            subprocess.run(cmd, stdin=subprocess.DEVNULL)
        except Exception:
            pass
        time.sleep(3)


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
        with _colab_account_slot(account):
            res = subprocess.run(
                _colab_cmd(account, "usage"),
                capture_output=True,
                text=True,
                timeout=15,
                stdin=subprocess.DEVNULL if not interactive else None,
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
    from gpu_router.config import load_config
    cfg = load_config()
    if not cfg.colab_accounts:
        return QuotaInfo(provider="colab", account="default", ok=False, error="no accounts")
    return fetch_colab_account_quota(cfg.colab_accounts[0])


def fetch_all_colab_quotas(cfg: RouterConfig) -> list[QuotaInfo]:
    return [fetch_colab_account_quota(acc) for acc in cfg.colab_accounts]


def login_colab_account(name: str, priority: int = 100) -> tuple[ColabAccount, QuotaInfo]:
    """Run interactive OAuth login for a new/existing Colab account, stored in OS keyring."""
    cdir = COLAB_ACCOUNTS_DIR / name
    cdir.mkdir(parents=True, exist_ok=True)
    acc = ColabAccount(
        name=name,
        session_config=str(cdir / "sessions.json"),
        keyring_account=name,
        priority=priority,
    )
    with _colab_account_slot(acc, is_new_login=True):
        res = subprocess.run(_colab_cmd(acc, "usage"))
    if res.returncode != 0:
        raise RuntimeError("Colab authorization aborted")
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


def start_colab(
    cfg: RouterConfig,
    model: ModelProfile,
    ctx: int | None = None,
    account: ColabAccount | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ActiveUpstream:
    if not colab_available():
        raise RuntimeError("google-colab-cli is not installed")

    acc = account or select_best_colab_account(cfg)
    if acc is None:
        raise RuntimeError("No Colab accounts available")

    ctx_val = ctx or model.default_ctx
    session = f"{cfg.colab_session_name}-{acc.name}"
    key = _ensure_ssh_key()
    api_key = f"sk-clb-{secrets.token_urlsafe(18)}"
    cfg_path = str(Path(acc.session_config).expanduser())
    ssh_bin = find_cli("ssh")

    with _colab_account_slot(acc):
        if on_progress:
            on_progress(f"Allocating Colab Free T4 ({acc.name})...")
        new_res = subprocess.run(
            _colab_cmd(acc, "new", "-s", session, "--gpu", "T4"),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if new_res.returncode != 0 and "already" not in (new_res.stdout + new_res.stderr).lower():
            raise RuntimeError(f"Colab T4 allocation failed:\n{new_res.stderr or new_res.stdout}")

        if on_progress:
            on_progress(f"Provisioning llama-server + {model.key} ({acc.name})...")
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
        proxy_cmd = f"{_colab_bin()} --config {cfg_path} ssh --proxy-mode -s {session} -i {key}"
        if sys.platform != "win32":
            proxy_cmd = (
                f"{shlex.quote(_colab_bin())} --config {shlex.quote(cfg_path)} "
                f"ssh --proxy-mode -s {shlex.quote(session)} -i {shlex.quote(str(key))}"
            )
        ssh_base = [
            ssh_bin, "-i", str(key),
            "-o", f"ProxyCommand={proxy_cmd}",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=20",
            "-o", "ConnectTimeout=25",
            "root@colab",
        ]
        with open(COLAB_SCRIPT_PATH, "rb") as f:
            prov = subprocess.run([*ssh_base, remote_cmd], stdin=f, capture_output=True, timeout=600)
        if prov.returncode != 0:
            err = (prov.stderr or prov.stdout).decode(errors="replace")[-1500:]
            stop_colab(cfg, account=acc)
            raise RuntimeError(f"Colab provisioning failed:\n{err}")

    _stop_tunnel_process()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tunnel_log = LOGS_DIR / f"colab-tunnel-{session}.log"
    log_fh = open(tunnel_log, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "gpu_router", "colab-tunnel-serve", cfg_path, session, str(key)],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        **spawn_detached_kwargs(),
    )
    log_fh.close()
    COLAB_TUNNEL_PID_PATH.write_text(str(proc.pid))

    local_url = f"http://127.0.0.1:{COLAB_LOCAL_PORT}"
    for _ in range(30):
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
    except Exception:
        pass
    return None


def stop_colab(cfg: RouterConfig, account: ColabAccount | None = None, active: ActiveUpstream | None = None) -> bool:
    if active and active.url and active.api_key:
        try:
            httpx.post(
                f"{active.url.rstrip('/')}/__control/shutdown",
                headers={"Authorization": f"Bearer {active.api_key}"},
                timeout=4.0,
            )
        except Exception:
            pass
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
    with _colab_account_slot(acc):
        res = subprocess.run(_colab_cmd(acc, "stop", "-s", session), capture_output=True, text=True, timeout=60)
    return res.returncode == 0
