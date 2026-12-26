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
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from gpu_router.backends.colab_backend import stop_colab
from gpu_router.backends.kaggle_backend import (
    StartCancelled,
    ensure_kaggle_log_stream,
    fetch_account_quota,
    poll_pending_kaggle_upgrade,
    process_pending_cache_jobs,
    select_best_account,
    start_kaggle,
    stop_kaggle_log_stream,
    stop_kaggle_remote,
    sync_active_kaggle_url,
)
from gpu_router.backends.openrouter_backend import build_openrouter_upstream
from gpu_router.catalog import get_model
from gpu_router.config import (
    LOGS_DIR,
    STATE_PATH,
    ActiveUpstream,
    RouterConfig,
    RouterState,
    clear_pending_upgrade,
    find_kaggle_account,
    load_config,
    load_pending_upgrade,
    load_state,
    update_config,
    update_state,
)
from gpu_router.opencode import sync_opencode_context_if_registered
from gpu_router.platform_utils import is_pid_alive, rewrite_url_with_doh, spawn_detached_kwargs, terminate_pid

PROXY_LOG = LOGS_DIR / "proxy.log"
_METRICS_LOCK = threading.Lock()
_ROTATE_LOCK = threading.Lock()
_ROTATE_CANCEL = threading.Event()
_ROTATING = threading.Event()
_STATE_CACHE_LOCK = threading.Lock()
_STATE_CACHE: dict[str, object] = {"mtime_ns": -1, "state": None}
_MEM_METRICS = {"total_requests": 0, "last_request_at": 0.0, "dirty": False}


def _get_cached_state() -> RouterState:
    """Load state.json with mtime_ns caching to avoid locking on every HTTP request."""
    try:
        mtime_ns = STATE_PATH.stat().st_mtime_ns
    except OSError:
        mtime_ns = -1
    with _STATE_CACHE_LOCK:
        if mtime_ns != -1 and mtime_ns == _STATE_CACHE["mtime_ns"] and _STATE_CACHE["state"] is not None:
            return _STATE_CACHE["state"]  # type: ignore[return-value]
    st = load_state()
    with _STATE_CACHE_LOCK:
        _STATE_CACHE["mtime_ns"] = mtime_ns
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
            chunk_size = int(size_line.split(b";", 1)[0], 16)
            if chunk_size == 0:
                # Consume trailing CRLF after terminating chunk
                rfile.readline()
                break
            chunks.append(rfile.read(chunk_size))
            rfile.read(2)  # CRLF
        return b"".join(chunks)
    content_len = int(headers.get("Content-Length") or 0)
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


def _make_shared_client() -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(300.0, connect=10.0),
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=60.0),
    )


def _promote_pending_kaggle_if_ready(cfg: RouterConfig) -> bool:
    """Promote a queued Kaggle kernel to active once ready, shutting down any Colab bridge."""
    new_up = poll_pending_kaggle_upgrade(cfg)
    if new_up is None:
        return False
    prev = load_state().active
    update_state(lambda s: setattr(s, "active", new_up))
    _ROTATE_CANCEL.clear()
    try:
        sync_opencode_context_if_registered(cfg, new_up.ctx)
    except Exception:
        pass
    print(f"[bridge] Promoted active backend -> kaggle/{new_up.account_name} ({new_up.url})", flush=True)
    if prev and prev.provider == "colab":
        print(f"[bridge] Stopping temporary Colab bridge ({prev.account_name})...", flush=True)
        try:
            stop_colab(cfg, active=prev)
        except Exception as exc:
            print(f"[bridge] Warning stopping Colab bridge: {exc}", flush=True)
    return True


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

            def _apply(st):
                st.total_requests += add_reqs
                if last_at > st.last_request_at:
                    st.last_request_at = last_at

            update_state(_apply)

    def _url_rotation_watcher() -> None:
        while not stop_evt.wait(8.0):
            cfg = load_config()
            # Promote any queued Kaggle kernel that bridged onto Colab
            try:
                _promote_pending_kaggle_if_ready(cfg)
            except Exception as exc:
                print(f"[bridge] Poll error: {exc}", flush=True)
            st = load_state()
            active = st.active
            if not active or active.provider != "kaggle":
                continue
            acc = find_kaggle_account(cfg, active.account_name)
            if acc and active.kernel_id:
                try:
                    ensure_kaggle_log_stream(acc, active.kernel_id)
                except Exception:
                    pass
            updated = sync_active_kaggle_url(active)
            if updated is not None:
                def _swap(s):
                    if s.active and s.active.kernel_id == active.kernel_id:
                        s.active = updated

                update_state(_swap)
                print(f"[proxy] Synced rotated Kaggle URL -> {updated.url}", flush=True)
            # Finalize any completed background auto-cache dataset uploads
            try:
                process_pending_cache_jobs(cfg)
            except Exception:
                pass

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
            if self.path == "/health" and self.command == "GET":
                st = _get_cached_state()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "active": st.active.model_dump(exclude={"api_key"}) if st.active else None,
                    },
                )
                return True

            if self.path == "/__router/status" and self.command == "GET":
                st = _get_cached_state()
                pending_up = load_pending_upgrade()
                with _METRICS_LOCK:
                    pending = _MEM_METRICS["total_requests"]
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "pid": os.getpid(),
                        "rotating": _ROTATING.is_set(),
                        "rotation_cancelled": _ROTATE_CANCEL.is_set(),
                        "pending_upgrade": pending_up.model_dump() if pending_up else None,
                        "total_requests": st.total_requests + pending,
                        "last_request_at": max(st.last_request_at, _MEM_METRICS["last_request_at"]),
                        "active": st.active.model_dump(exclude={"api_key"}) if st.active else None,
                    },
                )
                return True

            if self.path == "/__router/reload" and self.command == "POST":
                cfg_ref["cfg"] = load_config()
                self._send_json(200, {"ok": True})
                return True

            if self.path == "/__router/cancel-rotate" and self.command == "POST":
                was_rotating = _ROTATING.is_set()
                _ROTATE_CANCEL.set()
                cleared = clear_pending_upgrade()
                if cleared is not None:
                    stop_kaggle_log_stream(cleared.account_name)
                    print(f"[bridge] Cleared pending Kaggle upgrade ({cleared.kernel_id}).", flush=True)
                print(f"[proxy] Rotation cancel requested (was_rotating={was_rotating}).", flush=True)
                self._send_json(200, {"ok": True, "was_rotating": was_rotating, "cleared_pending": cleared is not None})
                return True

            if self.path == "/__router/reset-rotate" and self.command == "POST":
                _ROTATE_CANCEL.clear()
                self._send_json(200, {"ok": True})
                return True

            if self.path == "/v1/models" and self.command == "GET":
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
                "HTTP-Referer": "https://github.com/roman10899/gpu-router",
                "X-Title": "gpu-router",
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
                            "message": "No active GPU backend. Run: gpu-router",
                            "type": "router_offline",
                        }
                    },
                )
                return

            body = _read_request_body(self.headers, self.rfile)
            if body and self.command == "POST":
                body = _rewrite_model(body, upstream.model_alias)

            fwd_headers = {"Authorization": f"Bearer {upstream.api_key}"}
            if self.headers.get("Content-Type"):
                fwd_headers["Content-Type"] = self.headers["Content-Type"]
            elif self.command == "POST":
                fwd_headers["Content-Type"] = "application/json"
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
            self.end_headers()

    return RouterProxyHandler


def run_proxy_forever() -> None:
    cfg = load_config()
    cfg_ref = {"cfg": cfg}
    shared_client = _make_shared_client()
    stop_evt = threading.Event()
    _start_background_watchers(cfg_ref, stop_evt)

    httpd = ThreadingHTTPServer((cfg.proxy_host, cfg.proxy_port), _make_handler(cfg_ref, shared_client))
    update_state(lambda s: setattr(s, "proxy_pid", os.getpid()))

    def _stop(*_args):
        _ROTATE_CANCEL.set()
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


def is_proxy_running(cfg: RouterConfig) -> bool:
    try:
        r = httpx.get(f"http://{cfg.proxy_host}:{cfg.proxy_port}/health", timeout=0.6)
        return r.status_code == 200
    except Exception:
        return False


def ensure_proxy_running(cfg: RouterConfig) -> bool:
    if is_proxy_running(cfg):
        return True
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_fh = open(PROXY_LOG, "a", encoding="utf-8")
    subprocess.Popen(
        [sys.executable, "-m", "gpu_router", "proxy-serve"],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        **spawn_detached_kwargs(),
    )
    log_fh.close()
    for _ in range(25):
        if is_proxy_running(cfg):
            return True
        time.sleep(0.15)
    return False


def cancel_rotation(cfg: RouterConfig) -> bool:
    """Signal the local proxy to cancel any in-progress quota auto-rotation.

    Returns True if a rotation was actively in progress when cancelled.
    """
    try:
        r = httpx.post(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/cancel-rotate",
            timeout=2.0,
        )
        if r.status_code == 200:
            return bool(r.json().get("was_rotating", False))
    except Exception:
        pass
    return False


def reset_rotation_cancel(cfg: RouterConfig) -> None:
    """Clear the rotation cancel flag on the local proxy after starting a fresh session."""
    try:
        httpx.post(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/reset-rotate",
            timeout=1.5,
        )
    except Exception:
        pass


def reload_proxy_config(cfg: RouterConfig) -> bool:
    """Notify the running local proxy to reload config.json immediately."""
    try:
        r = httpx.post(
            f"http://{cfg.proxy_host}:{cfg.proxy_port}/__router/reload",
            timeout=1.5,
        )
        return r.status_code == 200
    except Exception:
        return False


def stop_proxy(cfg: RouterConfig) -> bool:
    st = load_state()
    if st.proxy_pid:
        terminate_pid(st.proxy_pid)
        for _ in range(15):
            if not is_pid_alive(st.proxy_pid):
                return True
            time.sleep(0.1)
    return not is_proxy_running(cfg)
