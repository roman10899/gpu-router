"""HTTP client helpers for communicating with the persistent local gpu-router proxy."""

from __future__ import annotations

import subprocess
import sys
import time

import httpx

from gpu_router.backends.kaggle_backend import cancel_kaggle_pending_kernel
from gpu_router.config import LOGS_DIR, RouterConfig, find_kaggle_account, load_state, update_state
from gpu_router.logging_utils import get_logger
from gpu_router.platform_utils import is_pid_alive, popen_detached, terminate_pid

log = get_logger("gpu_router.proxy_client")
PROXY_LOG = LOGS_DIR / "proxy.log"


def _control_auth_headers(cfg: RouterConfig) -> dict[str, str]:
    if cfg.require_proxy_auth and cfg.proxy_api_key:
        return {"Authorization": f"Bearer {cfg.proxy_api_key}"}
    return {}


def is_proxy_running(cfg: RouterConfig) -> bool:
    try:
        r = httpx.get(f"http://{cfg.proxy_host}:{cfg.proxy_port}/health", timeout=0.6)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def ensure_proxy_running(cfg: RouterConfig) -> bool:
    if is_proxy_running(cfg):
        return True
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_fh = open(PROXY_LOG, "a", encoding="utf-8")
    try:
        popen_detached(
            [sys.executable, "-m", "gpu_router", "proxy-serve"],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    except OSError as exc:
        log.warning("Failed to launch local proxy daemon: %s", exc)
        return False
    finally:
        log_fh.close()
    for _ in range(25):
        if is_proxy_running(cfg):
            return True
        time.sleep(0.15)
    log.warning("Local proxy did not become healthy on %s:%s", cfg.proxy_host, cfg.proxy_port)
    return False


def cancel_rotation(cfg: RouterConfig) -> bool:
    """Signal the local proxy to cancel any in-progress quota auto-rotation."""
    try:
        r = httpx.post(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/cancel-rotate",
            headers=_control_auth_headers(cfg),
            timeout=2.0,
        )
        if r.status_code == 200:
            return bool(r.json().get("was_rotating", False))
    except httpx.HTTPError as exc:
        log.debug("cancel_rotation request failed: %s", exc)
    return False


def reset_rotation_cancel(cfg: RouterConfig) -> None:
    """Clear the rotation cancel flag on the local proxy after starting a fresh session."""
    try:
        httpx.post(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/reset-rotate",
            headers=_control_auth_headers(cfg),
            timeout=1.5,
        )
    except httpx.HTTPError as exc:
        log.debug("reset_rotation_cancel request failed: %s", exc)


def get_proxy_status(cfg: RouterConfig) -> dict | None:
    """Query local proxy status (active, pending startup, errors, request count)."""
    try:
        r = httpx.get(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/status",
            headers=_control_auth_headers(cfg),
            timeout=1.0,
        )
        if r.status_code == 200:
            return r.json()
    except httpx.HTTPError as exc:
        log.debug("get_proxy_status failed: %s", exc)
    return None


def request_proxy_start(
    cfg: RouterConfig,
    model: str | None = None,
    provider: str = "auto",
    account: str | None = None,
    ctx: int | None = None,
    cache_auto: bool = False,
    resume: bool = True,
) -> dict | None:
    """Ask the persistent local proxy to start (or resume) a GPU session in the background."""
    try:
        r = httpx.post(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/start",
            headers=_control_auth_headers(cfg),
            json={
                "model": model,
                "provider": provider,
                "account": account,
                "ctx": ctx,
                "cache_auto": cache_auto,
                "resume": resume,
            },
            timeout=2.5,
        )
        if r.status_code == 200:
            return r.json()
        log.warning("request_proxy_start returned HTTP %s: %s", r.status_code, r.text[:160])
    except httpx.HTTPError as exc:
        log.warning("request_proxy_start failed: %s", exc)
    return None


def cancel_proxy_start_with_message(cfg: RouterConfig) -> tuple[bool, str]:
    """Cancel any in-progress startup and return (was_starting, status_message)."""
    try:
        r = httpx.post(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/cancel-start",
            headers=_control_auth_headers(cfg),
            timeout=35.0,
        )
        if r.status_code == 200:
            d = r.json()
            return bool(d.get("was_starting", False)), str(d.get("message") or "")
    except httpx.HTTPError as exc:
        log.debug("cancel_proxy_start HTTP call failed (falling back to local cleanup): %s", exc)
    msg = ""
    st_p = load_state().pending
    if st_p and st_p.provider == "kaggle" and st_p.kernel_id:
        p_acc = find_kaggle_account(cfg, st_p.account_name)
        if p_acc:
            _ok, msg = cancel_kaggle_pending_kernel(p_acc, st_p.kernel_id, managed_slug=cfg.kaggle_kernel_slug)
    update_state(lambda s: setattr(s, "pending", None))
    return False, msg


def cancel_proxy_start(cfg: RouterConfig) -> bool:
    """Signal the local proxy to cancel any in-progress startup and tear down queued Kaggle kernels."""
    was_starting, _msg = cancel_proxy_start_with_message(cfg)
    return was_starting


def reload_proxy_config(cfg: RouterConfig) -> bool:
    """Notify the running local proxy to reload config.json immediately."""
    try:
        r = httpx.post(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/reload",
            headers=_control_auth_headers(cfg),
            timeout=1.5,
        )
        return r.status_code == 200
    except httpx.HTTPError as exc:
        log.debug("reload_proxy_config failed: %s", exc)
        return False


def stop_proxy(cfg: RouterConfig) -> bool:
    st = load_state()
    target_pid = st.proxy_pid
    stopped = False
    if target_pid:
        terminate_pid(target_pid)
        for _ in range(15):
            if not is_pid_alive(target_pid):
                stopped = True
                break
            time.sleep(0.1)
    if not stopped:
        stopped = not is_proxy_running(cfg)
    if stopped and target_pid:
        def _clear(s) -> None:
            if s.proxy_pid == target_pid:
                s.proxy_pid = None

        update_state(_clear)
    return stopped
