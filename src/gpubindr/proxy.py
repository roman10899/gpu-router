"""
High-performance persistent local OpenAI-compatible HTTP/SSE proxy for OpenCode.

Optimizations:
- Shared keep-alive httpx.Client (reuses TCP/TLS pools across rapid tool calls)
- Exclusive flock via update_state() (eliminates state.json race conditions)
- In-memory fast request counters synced periodically / atomically
- Optional Bearer proxy_api_key enforcement (cfg.require_proxy_auth)
- Background watcher syncing rotated Kaggle cloudflared URLs automatically
- Automatic OpenRouter :free fallback when GPU upstream is offline or returns 502/503/504
"""

from __future__ import annotations

import hmac
import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import httpx

from gpubindr.backends.colab_backend import (
    colab_available,
    ensure_colab_tunnel_running,
    select_best_colab_account,
    start_colab,
    stop_colab,
)
from gpubindr.backends.kaggle_backend import (
    KaggleQueuedBridge,
    StartCancelled,
    cancel_kaggle_pending_kernel,
    cancel_pending_upgrade,
    ensure_kaggle_log_stream,
    fetch_account_quota,
    poll_pending_kaggle_upgrade,
    process_pending_cache_jobs,
    select_best_account,
    start_kaggle,
    stop_kaggle_remote,
    sync_active_kaggle_url,
    wait_for_kaggle_ready,
)
from gpubindr.backends.openrouter_backend import build_openrouter_upstream
from gpubindr.catalog import get_model
from gpubindr.config import (
    STATE_PATH,
    ActiveUpstream,
    PendingStart,
    RouterConfig,
    RouterState,
    find_colab_account,
    find_kaggle_account,
    load_config,
    load_pending_upgrade,
    load_state,
    save_pending_upgrade,
    update_config,
    update_state,
)
from gpubindr.logging_utils import get_logger
from gpubindr.opencode import sync_opencode_context_if_registered
from gpubindr.platform_utils import configure_stdio_utf8, rewrite_url_with_doh
from gpubindr.proxy_client import (  # noqa: F401
    PROXY_LOG,
    _control_auth_headers,
    cancel_proxy_start,
    cancel_proxy_start_with_message,
    cancel_rotation,
    ensure_proxy_running,
    get_proxy_status,
    is_proxy_running,
    reload_proxy_config,
    request_proxy_start,
    reset_rotation_cancel,
    stop_proxy,
)

log = get_logger("gpubindr.proxy")
COLAB_MAX_HEALTH_FAILS = 6
_METRICS_LOCK = threading.Lock()
_ROTATE_LOCK = threading.Lock()
_ROTATE_CANCEL = threading.Event()
_ROTATING = threading.Event()
_START_LOCK = threading.Lock()
_START_CANCEL = threading.Event()
_STARTING = threading.Event()
_BRIDGE_LOCK = threading.Lock()
_START_ERROR: dict[str, str] = {"msg": ""}
_STATE_CACHE_LOCK = threading.Lock()
_STATE_CACHE: dict[str, object] = {"sig": None, "state": None}
_MEM_METRICS = {"total_requests": 0, "last_request_at": 0.0, "dirty": False}


def _get_cached_state() -> RouterState:
    """Load state.json with (mtime_ns, size, ino) caching to avoid stale reads on coarse NTFS ticks."""
    try:
        sr = STATE_PATH.stat()
        sig: tuple[int, int, int] | None = (sr.st_mtime_ns, sr.st_size, sr.st_ino)
    except OSError:
        sig = None
    with _STATE_CACHE_LOCK:
        if sig is not None and sig == _STATE_CACHE["sig"] and _STATE_CACHE["state"] is not None:
            return _STATE_CACHE["state"]  # type: ignore[return-value]
    st = load_state()
    with _STATE_CACHE_LOCK:
        _STATE_CACHE["sig"] = sig
        _STATE_CACHE["state"] = st
    return st


def _rewrite_model(body: bytes, target_model: str) -> bytes:
    if not body or not target_model:
        return body
    try:
        obj = json.loads(body)
        if isinstance(obj, dict) and "model" in obj:
            obj["model"] = target_model
            return json.dumps(obj, ensure_ascii=False).encode("utf-8")
    except Exception:
        pass
    return body


def _read_request_body(headers, rfile) -> bytes:
    te = (headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        while True:
            size_line = rfile.readline().strip()
            if not size_line:
                break
            try:
                chunk_size = int(size_line.split(b";", 1)[0], 16)
            except ValueError as exc:
                raise ValueError(f"Malformed chunk size: {size_line!r}") from exc
            if chunk_size < 0:
                raise ValueError(f"Negative chunk size: {chunk_size}")
            if chunk_size == 0:
                # Consume trailing CRLF after terminating chunk
                rfile.readline()
                break
            chunks.append(rfile.read(chunk_size))
            rfile.read(2)  # CRLF
        return b"".join(chunks)
    raw_len = headers.get("Content-Length")
    if raw_len is None or raw_len == "":
        return b""
    try:
        content_len = int(raw_len)
    except ValueError as exc:
        raise ValueError(f"Invalid Content-Length header: {raw_len!r}") from exc
    if content_len < 0:
        raise ValueError(f"Negative Content-Length header: {content_len}")
    return rfile.read(content_len) if content_len > 0 else b""


def _rotate_kaggle_if_low(
    cfg: RouterConfig,
    active: ActiveUpstream,
    cancel_evt: threading.Event | None = None,
    rotating_evt: threading.Event | None = None,
) -> bool:
    """Rotate to next Kaggle account if active account quota fell below min_kaggle_hours."""
    c_evt = cancel_evt if cancel_evt is not None else _ROTATE_CANCEL
    r_evt = rotating_evt if rotating_evt is not None else _ROTATING
    if c_evt.is_set():
        return False

    cur_acc = find_kaggle_account(cfg, active.account_name)
    if not cur_acc:
        return False
    q = fetch_account_quota(cur_acc)
    if not q.ok or q.remaining_hours >= cfg.min_kaggle_hours:
        return False

    next_acc, next_q = select_best_account(cfg, exclude_names={cur_acc.name})
    if next_acc is None:
        print(f"[proxy] Kaggle '{cur_acc.name}' low ({q.remaining_hours:.2f}h), no backup account with quota.", flush=True)
        return False

    if c_evt.is_set():
        print("[proxy] Rotation cancelled before stopping active kernel.", flush=True)
        return False

    print(
        f"[proxy] Auto-rotating Kaggle: '{cur_acc.name}' ({q.remaining_hours:.2f}h) -> "
        f"'{next_acc.name}' ({next_q.remaining_hours:.2f}h)...",
        flush=True,
    )
    r_evt.set()
    try:
        cooldown_ts = time.time() + 1800

        def _set_cd(latest: RouterConfig) -> None:
            acc = find_kaggle_account(latest, cur_acc.name)
            if acc:
                acc.cooldown_until = cooldown_ts

        update_config(_set_cd)
        stopped_ok = stop_kaggle_remote(active)
        if not stopped_ok:
            print(
                f"[proxy] Warning: old Kaggle kernel {active.kernel_id} did not ack shutdown; "
                f"it will auto-stop after idle_minutes.",
                flush=True,
            )
        # Drop active temporarily so OpenCode flows via OpenRouter :free during warmup
        update_state(lambda s: setattr(s, "active", None))
        if c_evt.is_set():
            print("[proxy] Rotation cancelled before launching backup kernel.", flush=True)
            return False

        model_prof = get_model(active.model_key or cfg.default_kaggle_model)
        new_up = start_kaggle(
            cfg,
            next_acc,
            model_prof,
            ctx=active.ctx,
            on_progress=lambda m: print(f"[rotate] {m}", flush=True),
            cancel_event=c_evt,
        )
        if c_evt.is_set():
            print("[proxy] Rotation cancelled after backup kernel started; shutting it down.", flush=True)
            stop_kaggle_remote(new_up)
            return False
        update_state(lambda s: setattr(s, "active", new_up))
        print(f"[proxy] Rotation complete -> kaggle/{next_acc.name} ({new_up.url})", flush=True)
        return True
    except StartCancelled as exc:
        print(f"[proxy] Rotation cancelled: {exc}", flush=True)
        return False
    except Exception as exc:
        print(f"[proxy] Rotation failed: {exc}", flush=True)
        return False
    finally:
        r_evt.clear()


def _activate_started_upstream(cfg: RouterConfig, upstream: ActiveUpstream) -> None:
    def _apply(st: RouterState) -> None:
        st.active = upstream
        st.pending = None
        st.history.append(
            {
                "ts": time.time(),
                "provider": upstream.provider,
                "account": upstream.account_name,
                "model": upstream.model_alias,
            }
        )
        st.history = st.history[-50:]

    update_state(_apply)
    _ROTATE_CANCEL.clear()
    try:
        sync_opencode_context_if_registered(cfg, upstream.ctx)
    except Exception:
        pass


def _run_background_start(
    model_key: str | None = None,
    provider: str = "auto",
    account_name: str | None = None,
    ctx: int | None = None,
    cache_auto: bool = False,
    resume_pending: PendingStart | None = None,
) -> None:
    """Run GPU startup inside the persistent proxy daemon so closing the TUI never loses state."""
    cfg = load_config()
    _START_ERROR["msg"] = ""
    try:
        _ROTATE_CANCEL.set()

        # 1. Resume an existing pushed Kaggle kernel without re-pushing
        if resume_pending and resume_pending.provider == "kaggle" and resume_pending.kernel_id:
            acc = find_kaggle_account(cfg, resume_pending.account_name)
            if acc is not None:
                m_prof = get_model(resume_pending.model_key or cfg.default_kaggle_model)
                print(
                    f"[proxy] Resuming pending Kaggle kernel {resume_pending.kernel_id} "
                    f"(account={acc.name}, model={m_prof.key})...",
                    flush=True,
                )
                try:
                    upstream = wait_for_kaggle_ready(
                        account=acc,
                        username=resume_pending.username or acc.username,
                        kernel_id=resume_pending.kernel_id,
                        model=m_prof,
                        ctx_val=resume_pending.ctx or m_prof.default_ctx,
                        started_at=resume_pending.started_at,
                        run_started_at=resume_pending.run_started_at,
                        on_progress=lambda m: print(f"[start] {m}", flush=True),
                        cancel_event=_START_CANCEL,
                        reset_log=False,
                        managed_slug=cfg.kaggle_kernel_slug,
                    )
                    _activate_started_upstream(cfg, upstream)
                    print(f"[proxy] Resumed kernel READY -> {upstream.url}", flush=True)
                    return
                except StartCancelled as exc:
                    update_state(lambda s: setattr(s, "pending", None))
                    _START_ERROR["msg"] = str(exc)[:200]
                    print(f"[proxy] Resumed start cancelled: {exc}", flush=True)
                    return
                except Exception as exc:
                    update_state(lambda s: setattr(s, "pending", None))
                    _START_ERROR["msg"] = str(exc)[:200]
                    print(f"[proxy] Resumed kernel failed: {exc}", flush=True)
                    return
            else:
                update_state(lambda s: setattr(s, "pending", None))
                _START_ERROR["msg"] = f"Account '{resume_pending.account_name}' not found"
                return

        order = cfg.backend_order if provider == "auto" else [provider]
        can_bridge = (
            cfg.bridge_colab_on_queue
            and provider == "auto"
            and colab_available()
            and select_best_colab_account(cfg, preferred_name=account_name) is not None
        )
        last_err = ""
        for prov in order:
            if _START_CANCEL.is_set():
                break
            if prov == "kaggle":
                tried_k: set[str] = set()
                while not _START_CANCEL.is_set():
                    acc, _q = select_best_account(cfg, preferred_name=account_name, exclude_names=tried_k)
                    if acc is None:
                        break
                    tried_k.add(acc.name)
                    m_prof = get_model(model_key or cfg.default_kaggle_model)
                    if m_prof.tier != "kaggle" and model_key is None:
                        m_prof = get_model(cfg.default_kaggle_model)
                    update_state(
                        lambda s, _acc=acc.name, _user=acc.username, _mk=m_prof.key, _ctx=ctx or m_prof.default_ctx: setattr(
                            s,
                            "pending",
                            PendingStart(
                                provider="kaggle",
                                account_name=_acc,
                                username=_user,
                                model_key=_mk,
                                ctx=_ctx,
                                started_at=time.time(),
                                phase="pushing",
                                message=f"Pushing kernel for kaggle/{_acc}...",
                            ),
                        )
                    )
                    try:
                        upstream = start_kaggle(
                            cfg,
                            acc,
                            m_prof,
                            ctx=ctx,
                            on_progress=lambda m: print(f"[start] {m}", flush=True),
                            cancel_event=_START_CANCEL,
                            cache_auto=cache_auto or cfg.auto_cache_kaggle,
                            bridge_after_s=cfg.queue_bridge_delay_s if can_bridge else None,
                        )
                        _activate_started_upstream(cfg, upstream)
                        print(f"[proxy] Startup READY -> kaggle/{acc.name} ({upstream.url})", flush=True)
                        return
                    except KaggleQueuedBridge as qb:
                        save_pending_upgrade(qb.pending)
                        print(
                            f"[bridge] kaggle/{acc.name} ({m_prof.key}) stayed QUEUED > {cfg.queue_bridge_delay_s}s "
                            f"— bridging with Colab Free 1×T4 while keeping queue spot.",
                            flush=True,
                        )
                        break
                    except StartCancelled as exc:
                        last_err = str(exc)
                        update_state(lambda s: setattr(s, "pending", None))
                        print(f"[proxy] Startup cancelled: {exc}", flush=True)
                        _START_ERROR["msg"] = last_err[:200]
                        return
                    except Exception as exc:
                        last_err = str(exc)
                        update_state(lambda s: setattr(s, "pending", None))
                        print(f"[proxy] kaggle/{acc.name} failed: {exc}", flush=True)
                        is_queue_or_cancel = "stayed in QUEUED" in last_err or "Cancelled" in last_err
                        if not is_queue_or_cancel:
                            err_s = last_err[:200]
                            cd_ts = time.time() + 300

                            def _mark_k(latest: RouterConfig, _name: str = acc.name, _err: str = err_s, _cd: float = cd_ts) -> None:
                                a = find_kaggle_account(latest, _name)
                                if a:
                                    a.cooldown_until = _cd
                                    a.last_error = _err

                            update_config(_mark_k)
                        if account_name or provider != "auto":
                            break

            elif prov == "colab":
                m_prof = get_model(model_key or cfg.default_colab_model)
                if m_prof.tier != "colab" and provider == "auto":
                    m_prof = get_model(cfg.default_colab_model)
                tried_c: set[str] = set()
                while not _START_CANCEL.is_set():
                    cacc = select_best_colab_account(cfg, preferred_name=account_name, exclude_names=tried_c)
                    if cacc is None:
                        break
                    tried_c.add(cacc.name)
                    update_state(
                        lambda s, _acc=cacc.name, _mk=m_prof.key, _ctx=ctx or m_prof.default_ctx: setattr(
                            s,
                            "pending",
                            PendingStart(
                                provider="colab",
                                account_name=_acc,
                                model_key=_mk,
                                ctx=_ctx,
                                started_at=time.time(),
                                phase="provisioning",
                                message=f"Allocating Colab T4 ({_acc})...",
                            ),
                        )
                    )
                    try:
                        upstream = start_colab(
                            cfg,
                            m_prof,
                            ctx=ctx,
                            account=cacc,
                            on_progress=lambda m: print(f"[start] {m}", flush=True),
                            cancel_event=_START_CANCEL,
                        )
                        if _START_CANCEL.is_set():
                            update_state(lambda s: setattr(s, "pending", None))
                            return
                        _activate_started_upstream(cfg, upstream)
                        print(f"[proxy] Startup READY -> colab/{cacc.name}", flush=True)
                        return
                    except Exception as exc:
                        last_err = str(exc)
                        update_state(lambda s: setattr(s, "pending", None))
                        err_s = last_err[:200]
                        cd_ts = time.time() + 300

                        def _mark_c(latest: RouterConfig, _name: str = cacc.name, _err: str = err_s, _cd: float = cd_ts) -> None:
                            a = find_colab_account(latest, _name)
                            if a:
                                a.cooldown_until = _cd
                                a.last_error = _err

                        update_config(_mark_c)
                        print(f"[proxy] colab/{cacc.name} failed: {exc}", flush=True)
                        if account_name:
                            break

            elif prov == "openrouter":
                upstream = build_openrouter_upstream(cfg)
                if upstream is not None:
                    _activate_started_upstream(cfg, upstream)
                    return

        update_state(lambda s: setattr(s, "pending", None))
        if _START_CANCEL.is_set():
            _START_ERROR["msg"] = "Startup cancelled"
        elif last_err:
            _START_ERROR["msg"] = last_err[:200]
        else:
            _START_ERROR["msg"] = "No GPUs available (check accounts & quotas)"
    finally:
        _STARTING.clear()


def _launch_background_start(
    model_key: str | None = None,
    provider: str = "auto",
    account_name: str | None = None,
    ctx: int | None = None,
    cache_auto: bool = False,
    resume_pending: PendingStart | None = None,
) -> bool:
    """Start the proxy-owned startup thread if not already running. Returns True if launched."""
    with _START_LOCK:
        if _STARTING.is_set():
            return False
        _START_CANCEL.clear()
        _STARTING.set()
        threading.Thread(
            target=_run_background_start,
            kwargs={
                "model_key": model_key,
                "provider": provider,
                "account_name": account_name,
                "ctx": ctx,
                "cache_auto": cache_auto,
                "resume_pending": resume_pending,
            },
            daemon=True,
        ).start()
        return True


def _make_shared_client() -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(300.0, connect=10.0),
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=60.0),
    )


def _check_colab_health_tick(
    cfg: RouterConfig,
    active: ActiveUpstream,
    fail_state: dict[str, object],
    max_fails: int = COLAB_MAX_HEALTH_FAILS,
) -> bool:
    """Monitor active Colab session; clear & cool down after repeated tunnel failures.

    Returns True if the session was declared dead and cleared.
    """
    acc_key = f"{active.account_name}:{active.started_at}"
    if fail_state.get("key") != acc_key:
        fail_state["key"] = acc_key
        fail_state["fails"] = 0

    try:
        ensure_colab_tunnel_running(cfg, active)
    except Exception as exc:
        log.warning("Failed to ensure Colab tunnel for %s: %s", active.account_name, exc)

    healthy = False
    try:
        r = httpx.get(f"{active.url.rstrip('/')}/health", timeout=1.5)
        healthy = r.status_code == 200
    except httpx.HTTPError:
        healthy = False

    if healthy:
        fail_state["fails"] = 0
        return False

    fails = int(fail_state.get("fails", 0)) + 1
    fail_state["fails"] = fails
    log.debug("Colab health check failed for %s (%s/%s)", active.account_name, fails, max_fails)
    if fails < max_fails:
        return False

    print(
        f"[proxy] Colab session '{active.account_name}' unreachable {fails}x in a row; "
        f"marking inactive and falling back.",
        flush=True,
    )
    log.warning("Colab session '%s' declared dead after %s failed checks", active.account_name, fails)
    cd_ts = time.time() + 600

    def _clear_active(s: RouterState) -> None:
        if s.active and s.active.provider == "colab" and s.active.account_name == active.account_name:
            s.active = None

    def _cool_acc(latest: RouterConfig) -> None:
        a = find_colab_account(latest, active.account_name)
        if a:
            a.cooldown_until = cd_ts
            a.last_error = "Colab session dropped / tunnel unreachable"

    update_state(_clear_active)
    update_config(_cool_acc)
    fail_state["fails"] = 0
    return True


def _promote_pending_kaggle_if_ready(cfg: RouterConfig) -> bool:
    """Promote a verified queued Kaggle kernel to active and shut down any Colab bridge."""
    if not _BRIDGE_LOCK.acquire(blocking=False):
        return False
    try:
        new_up = poll_pending_kaggle_upgrade(cfg)
        if new_up is None:
            return False
        prev = load_state().active
        _activate_started_upstream(cfg, new_up)
        print(f"[bridge] Promoted active backend -> kaggle/{new_up.account_name} ({new_up.url})", flush=True)
        if prev and prev.provider == "colab":
            print(f"[bridge] Stopping temporary Colab bridge ({prev.account_name})...", flush=True)
            try:
                stop_colab(cfg, active=prev)
            except Exception as exc:
                print(f"[bridge] Warning stopping Colab bridge: {exc}", flush=True)
        return True
    finally:
        _BRIDGE_LOCK.release()


def _start_background_watchers(cfg_ref: dict[str, RouterConfig], stop_evt: threading.Event) -> None:
    def _metrics_flusher() -> None:
        while not stop_evt.wait(2.0):
            with _METRICS_LOCK:
                if not _MEM_METRICS["dirty"]:
                    continue
                add_reqs = _MEM_METRICS["total_requests"]
                last_at = _MEM_METRICS["last_request_at"]
                _MEM_METRICS["total_requests"] = 0
                _MEM_METRICS["dirty"] = False

            def _apply(st, _add: int = add_reqs, _last: float = last_at):
                st.total_requests += _add
                if _last > st.last_request_at:
                    st.last_request_at = _last

            update_state(_apply)

    def _url_rotation_watcher() -> None:
        colab_fail_state: dict[str, object] = {"key": "", "fails": 0}
        while not stop_evt.wait(8.0):
            cfg = load_config()
            # Always advance/promote any queued Kaggle kernel even while on Colab or offline
            try:
                _promote_pending_kaggle_if_ready(cfg)
            except Exception as exc:
                print(f"[bridge] Poll error: {exc}", flush=True)
            st = load_state()
            active = st.active
            if not active:
                colab_fail_state["fails"] = 0
                continue
            if active.provider == "colab":
                try:
                    _check_colab_health_tick(cfg, active, colab_fail_state)
                except Exception as exc:
                    log.warning("Colab health watcher error: %s", exc)
                continue
            if active.provider != "kaggle":
                continue
            acc = find_kaggle_account(cfg, active.account_name)
            if acc and active.kernel_id:
                try:
                    ensure_kaggle_log_stream(acc, active.kernel_id)
                except Exception as exc:
                    log.debug("ensure_kaggle_log_stream failed: %s", exc)
            updated = sync_active_kaggle_url(active)
            if updated is not None:
                def _swap(s, _kid: str = active.kernel_id, _upd: ActiveUpstream = updated):
                    if s.active and s.active.kernel_id == _kid:
                        s.active = _upd

                update_state(_swap)
                print(f"[proxy] Synced rotated Kaggle URL -> {updated.url}", flush=True)
            # Finalize any completed background auto-cache dataset uploads
            try:
                process_pending_cache_jobs(cfg)
            except Exception as exc:
                log.debug("process_pending_cache_jobs failed: %s", exc)

    def _quota_rotation_watcher() -> None:
        while True:
            cfg = load_config()
            interval = max(30, int(cfg.quota_check_interval_s))
            if stop_evt.wait(interval):
                _ROTATE_CANCEL.set()
                return
            if not cfg.auto_rotate_quota or _ROTATE_CANCEL.is_set():
                continue
            st = load_state()
            active = st.active
            if not active or active.provider != "kaggle":
                continue
            if not _ROTATE_LOCK.acquire(blocking=False):
                continue
            try:
                _rotate_kaggle_if_low(cfg, active, cancel_evt=_ROTATE_CANCEL, rotating_evt=_ROTATING)
            finally:
                _ROTATE_LOCK.release()

    threading.Thread(target=_metrics_flusher, daemon=True).start()
    threading.Thread(target=_url_rotation_watcher, daemon=True).start()
    threading.Thread(target=_quota_rotation_watcher, daemon=True).start()


def _make_handler(cfg_ref: dict[str, RouterConfig], shared_client: httpx.Client):
    class RouterProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _check_auth(self, cfg: RouterConfig) -> bool:
            if not cfg.require_proxy_auth:
                return True
            auth = self.headers.get("Authorization", "")
            return hmac.compare_digest(auth, f"Bearer {cfg.proxy_api_key}")

        def _is_control_origin_allowed(self) -> bool:
            """Block cross-origin browser CSRF calls against mutating /__router/* endpoints."""
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return True
            host = (urlsplit(origin).hostname or "").lower()
            return host in ("127.0.0.1", "localhost", "::1")

        def _authorize_router_control(self, cfg: RouterConfig) -> bool:
            if not self._is_control_origin_allowed():
                self._send_json(403, {"error": {"message": "Cross-origin control request denied", "type": "forbidden"}})
                return False
            if not self._check_auth(cfg):
                self._send_json(401, {"error": {"message": "Invalid proxy API key", "type": "unauthorized"}})
                return False
            return True

        def _get_target_url(self, upstream: ActiveUpstream, path: str) -> str:
            base = upstream.url.rstrip("/")
            if upstream.provider == "openrouter":
                if base.endswith("/api/v1"):
                    base = base[:-7]
                elif base.endswith("/api"):
                    base = base[:-4]
                if path.startswith("/v1/"):
                    return f"{base}/api{path}"
                return f"{base}/api/v1{path}"
            return f"{base}{path}"

        def _handle_meta(self) -> bool:
            cfg = cfg_ref["cfg"]
            route = urlsplit(self.path).path
            if route == "/health" and self.command == "GET":
                st = _get_cached_state()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "active": st.active.model_dump(exclude={"api_key"}) if st.active else None,
                    },
                )
                return True

            if route == "/__router/status" and self.command == "GET":
                st = _get_cached_state()
                pending_up = load_pending_upgrade()
                with _METRICS_LOCK:
                    pending_reqs = _MEM_METRICS["total_requests"]
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "pid": os.getpid(),
                        "rotating": _ROTATING.is_set(),
                        "rotation_cancelled": _ROTATE_CANCEL.is_set(),
                        "starting": _STARTING.is_set(),
                        "start_cancelled": _START_CANCEL.is_set(),
                        "start_error": _START_ERROR["msg"],
                        "pending": st.pending.model_dump() if st.pending else None,
                        "pending_upgrade": pending_up.model_dump() if pending_up else None,
                        "total_requests": st.total_requests + pending_reqs,
                        "last_request_at": max(st.last_request_at, _MEM_METRICS["last_request_at"]),
                        "active": st.active.model_dump(exclude={"api_key"}) if st.active else None,
                    },
                )
                return True

            if route == "/__router/start" and self.command == "POST":
                if not self._authorize_router_control(cfg):
                    return True
                try:
                    raw = _read_request_body(self.headers, self.rfile)
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request"}})
                    return True
                payload: dict = {}
                if raw:
                    try:
                        payload = json.loads(raw)
                    except Exception:
                        payload = {}
                st = load_state()
                resume_p = None
                req_provider = str(payload.get("provider") or "auto")
                if (
                    st.pending
                    and st.pending.provider == "kaggle"
                    and st.pending.kernel_id
                    and req_provider in ("auto", "kaggle")
                    and payload.get("resume", True)
                ):
                    resume_p = st.pending
                launched = _launch_background_start(
                    model_key=payload.get("model"),
                    provider=req_provider,
                    account_name=payload.get("account"),
                    ctx=payload.get("ctx"),
                    cache_auto=bool(payload.get("cache_auto", False)),
                    resume_pending=resume_p,
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "launched": launched,
                        "already_starting": not launched,
                        "resumed": bool(resume_p),
                    },
                )
                return True

            if route == "/__router/cancel-start" and self.command == "POST":
                if not self._authorize_router_control(cfg):
                    return True
                was_starting = _STARTING.is_set()
                _START_CANCEL.set()
                cancel_msg = ""
                if not was_starting:
                    st_p = load_state().pending
                    if st_p and st_p.provider == "kaggle" and st_p.kernel_id:
                        p_acc = find_kaggle_account(cfg, st_p.account_name)
                        if p_acc:
                            _ok, cancel_msg = cancel_kaggle_pending_kernel(
                                p_acc, st_p.kernel_id, managed_slug=cfg.kaggle_kernel_slug
                            )
                    update_state(lambda s: setattr(s, "pending", None))
                print(f"[proxy] Startup cancel requested (was_starting={was_starting}). {cancel_msg}", flush=True)
                self._send_json(200, {"ok": True, "was_starting": was_starting, "message": cancel_msg})
                return True

            if route == "/__router/reload" and self.command == "POST":
                if not self._authorize_router_control(cfg):
                    return True
                cfg_ref["cfg"] = load_config()
                self._send_json(200, {"ok": True})
                return True

            if route == "/__router/cancel-rotate" and self.command == "POST":
                if not self._authorize_router_control(cfg):
                    return True
                was_rotating = _ROTATING.is_set()
                _ROTATE_CANCEL.set()
                cleared, cancel_msg = cancel_pending_upgrade(cfg)
                if cleared is not None:
                    print(f"[bridge] Cleared pending Kaggle upgrade ({cleared.kernel_id}): {cancel_msg}", flush=True)
                print(f"[proxy] Rotation cancel requested (was_rotating={was_rotating}).", flush=True)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "was_rotating": was_rotating,
                        "cleared_pending": cleared is not None,
                        "message": cancel_msg,
                    },
                )
                return True

            if route == "/__router/reset-rotate" and self.command == "POST":
                if not self._authorize_router_control(cfg):
                    return True
                _ROTATE_CANCEL.clear()
                self._send_json(200, {"ok": True})
                return True

            if route == "/v1/models" and self.command == "GET":
                st = _get_cached_state()
                active = st.active
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": cfg.virtual_model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": f"gpu-router/{active.provider}" if active else "gpu-router/offline",
                            }
                        ],
                    },
                )
                return True
            return False

        def _fallback_headers(self, fb: ActiveUpstream) -> dict[str, str]:
            return {
                "Authorization": f"Bearer {fb.api_key}",
                "Content-Type": self.headers.get("Content-Type", "application/json"),
                "HTTP-Referer": "https://github.com/roman10899/gpubindr",
                "X-Title": "gpubindr",
            }

        def _proxy_request(self) -> None:
            if self._handle_meta():
                return

            cfg = cfg_ref["cfg"]
            if not self._check_auth(cfg):
                self._send_json(401, {"error": {"message": "Invalid proxy API key", "type": "unauthorized"}})
                return

            st = _get_cached_state()
            upstream = st.active or build_openrouter_upstream(cfg)
            if upstream is None:
                self._send_json(
                    503,
                    {
                        "error": {
                            "message": "No active GPU backend. Run: gpubindr",
                            "type": "router_offline",
                        }
                    },
                )
                return

            try:
                body = _read_request_body(self.headers, self.rfile)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request"}})
                return
            if body and self.command == "POST":
                body = _rewrite_model(body, upstream.model_alias)

            fwd_headers = {"Authorization": f"Bearer {upstream.api_key}"}
            if self.headers.get("Content-Type"):
                fwd_headers["Content-Type"] = self.headers["Content-Type"]
            elif self.command == "POST":
                fwd_headers["Content-Type"] = "application/json"
            for hdr_name in ("Accept", "Anthropic-Version", "Anthropic-Beta", "X-Request-Id"):
                hdr_val = self.headers.get(hdr_name)
                if hdr_val:
                    fwd_headers[hdr_name] = hdr_val
            if upstream.provider == "openrouter":
                fwd_headers = self._fallback_headers(upstream)

            url = self._get_target_url(upstream, self.path)
            with _METRICS_LOCK:
                _MEM_METRICS["total_requests"] += 1
                _MEM_METRICS["last_request_at"] = time.time()
                _MEM_METRICS["dirty"] = True

            try:
                with shared_client.stream(self.command, url, content=body or None, headers=fwd_headers) as resp:
                    if resp.status_code in (502, 503, 504) and upstream.provider != "openrouter" and cfg.auto_failover:
                        fb = build_openrouter_upstream(cfg)
                        if fb is not None:
                            print(
                                f"[proxy] Failover {upstream.provider} ({resp.status_code}) -> openrouter/{fb.model_alias}",
                                flush=True,
                            )
                            fb_body = _rewrite_model(body, fb.model_alias)
                            with shared_client.stream(
                                self.command,
                                self._get_target_url(fb, self.path),
                                content=fb_body or None,
                                headers=self._fallback_headers(fb),
                            ) as fb_resp:
                                self._stream_back(fb_resp)
                                return
                    self._stream_back(resp)
            except httpx.HTTPError as exc:
                # If system DNS failed on a fresh *.trycloudflare.com tunnel, retry via Cloudflare DoH
                if isinstance(exc, httpx.ConnectError) and upstream.provider == "kaggle":
                    alt = rewrite_url_with_doh(url)
                    if alt is not None:
                        ip_url, host_hdr, ext = alt
                        try:
                            doh_req = shared_client.build_request(
                                self.command,
                                ip_url,
                                content=body or None,
                                headers={**fwd_headers, **host_hdr},
                                extensions=ext,
                            )
                            doh_resp = shared_client.send(doh_req, stream=True)
                            try:
                                self._stream_back(doh_resp)
                                return
                            finally:
                                doh_resp.close()
                        except httpx.HTTPError as doh_exc:
                            exc = doh_exc
                if upstream.provider != "openrouter" and cfg.auto_failover:
                    fb = build_openrouter_upstream(cfg)
                    if fb is not None:
                        print(
                            f"[proxy] Failover {upstream.provider} ({type(exc).__name__}) -> openrouter/{fb.model_alias}",
                            flush=True,
                        )
                        try:
                            fb_body = _rewrite_model(body, fb.model_alias)
                            with shared_client.stream(
                                self.command,
                                self._get_target_url(fb, self.path),
                                content=fb_body or None,
                                headers=self._fallback_headers(fb),
                            ) as fb_resp:
                                self._stream_back(fb_resp)
                                return
                        except Exception:
                            pass
                self._send_json(
                    502,
                    {"error": {"message": f"Upstream error ({upstream.provider}): {exc}", "type": "upstream_error"}},
                )

        def _stream_back(self, resp: httpx.Response) -> None:
            self.send_response(resp.status_code)
            ctype = resp.headers.get("content-type", "application/json")
            self.send_header("Content-Type", ctype)
            is_sse = "text/event-stream" in ctype.lower()
            if is_sse:
                self.send_header("Cache-Control", "no-cache")
            else:
                clen = resp.headers.get("content-length")
                if clen and "content-encoding" not in resp.headers:
                    self.send_header("Content-Length", clen)
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            try:
                for chunk in resp.iter_bytes():
                    if chunk:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:
            self._proxy_request()

        def do_POST(self) -> None:
            self._proxy_request()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()

    return RouterProxyHandler


def run_proxy_forever() -> None:
    configure_stdio_utf8()
    cfg = load_config()
    cfg_ref = {"cfg": cfg}
    shared_client = _make_shared_client()
    stop_evt = threading.Event()
    _start_background_watchers(cfg_ref, stop_evt)

    httpd = ThreadingHTTPServer((cfg.proxy_host, cfg.proxy_port), _make_handler(cfg_ref, shared_client))
    update_state(lambda s: setattr(s, "proxy_pid", os.getpid()))

    # Auto-resume any pending Kaggle kernel startup that survived a TUI/proxy restart
    boot_st = load_state()
    if boot_st.active is None and boot_st.pending and boot_st.pending.provider == "kaggle" and boot_st.pending.kernel_id:
        print(f"[proxy] Found pending kernel {boot_st.pending.kernel_id} on boot; resuming poll...", flush=True)
        _launch_background_start(resume_pending=boot_st.pending)

    def _stop(*_args):
        _ROTATE_CANCEL.set()
        _START_CANCEL.set()
        stop_evt.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"[proxy] Listening on http://{cfg.proxy_host}:{cfg.proxy_port}/v1 (pid={os.getpid()})", flush=True)
    try:
        httpd.serve_forever()
    finally:
        stop_evt.set()
        shared_client.close()

        def _clear(s):
            if s.proxy_pid == os.getpid():
                s.proxy_pid = None

        update_state(_clear)
