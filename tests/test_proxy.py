"""Local HTTP/SSE proxy, auth, CSRF, startup persistence, and dead-Colab detection tests."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import httpx

from gpubindr.backends import QuotaInfo
from gpubindr.backends.kaggle_backend import StartCancelled
from gpubindr.backends.openrouter_backend import build_openrouter_upstream
from gpubindr.config import (
    ActiveUpstream,
    ColabAccount,
    KaggleAccount,
    PendingStart,
    RouterConfig,
    load_config,
    load_state,
    save_state,
    update_config,
    update_state,
)
from gpubindr.proxy import (
    _check_colab_health_tick,
    _make_handler,
    _make_shared_client,
    _rewrite_model,
    _rotate_kaggle_if_low,
    _run_background_start,
)


def test_proxy_auth_keepalive_and_hardening() -> None:
    class MockUp(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(ln))
            out = json.dumps({"model": body["model"], "ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    up = ThreadingHTTPServer(("127.0.0.1", 0), MockUp)
    up_port = up.server_address[1]
    threading.Thread(target=up.serve_forever, daemon=True).start()

    orig = load_state()
    test_cfg = RouterConfig(require_proxy_auth=True, proxy_api_key="secret-xyz")
    client = _make_shared_client()
    px = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler({"cfg": test_cfg}, client))
    px_port = px.server_address[1]
    threading.Thread(target=px.serve_forever, daemon=True).start()
    try:
        update_state(
            lambda s: setattr(
                s,
                "active",
                ActiveUpstream(
                    provider="kaggle",
                    account_name="default",
                    model_key="qwen4-35b",
                    model_alias="qwen4-target",
                    url=f"http://127.0.0.1:{up_port}",
                    api_key="up-k",
                    ctx=32768,
                    started_at=time.time(),
                ),
            )
        )
        # /v1/* auth
        assert httpx.post(f"http://127.0.0.1:{px_port}/v1/chat/completions", json={"model": "uncensored"}).status_code == 401
        r200 = httpx.post(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            headers={"Authorization": "Bearer secret-xyz"},
            json={"model": "uncensored"},
        )
        assert r200.status_code == 200 and r200.json()["model"] == "qwen4-target"

        # /__router/* CSRF and Bearer auth
        assert httpx.post(f"http://127.0.0.1:{px_port}/__router/start", headers={"Origin": "https://evil.example"}).status_code == 403
        assert httpx.post(f"http://127.0.0.1:{px_port}/__router/reload").status_code == 401
        assert httpx.post(f"http://127.0.0.1:{px_port}/__router/reload", headers={"Authorization": "Bearer secret-xyz"}).status_code == 200

        # Query strings & OPTIONS CORS
        assert httpx.get(f"http://127.0.0.1:{px_port}/health?ping=1").status_code == 200
        assert httpx.get(f"http://127.0.0.1:{px_port}/v1/models?x=1").status_code == 200
        ro = httpx.options(f"http://127.0.0.1:{px_port}/v1/chat/completions")
        assert ro.status_code == 204 and ro.headers.get("access-control-allow-origin") == "*"

        # Malformed Content-Length and chunked size return clean 400 JSON
        for bad_req in (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{px_port}\r\nAuthorization: Bearer secret-xyz\r\nContent-Length: abc\r\nConnection: close\r\n\r\n",
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{px_port}\r\nAuthorization: Bearer secret-xyz\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nZZZZ\r\n",
        ):
            with socket.create_connection(("127.0.0.1", px_port), timeout=5) as sock:
                sock.sendall(bad_req.encode())
                resp = sock.recv(4096)
            assert b"400 Bad Request" in resp
    finally:
        px.shutdown()
        client.close()
        up.shutdown()
        save_state(orig)


def test_openrouter_url_and_unicode_rewrite() -> None:
    cfg = RouterConfig(openrouter_base_url="https://openrouter.ai/api/v1")
    with patch("gpubindr.backends.openrouter_backend.resolve_openrouter_api_key", return_value="sk-or-test"):
        up = build_openrouter_upstream(cfg)
    assert up is not None and up.url == "https://openrouter.ai"
    client = _make_shared_client()
    handler_cls = _make_handler({"cfg": cfg}, client)
    h = object.__new__(handler_cls)
    assert h._get_target_url(up, "/v1/chat/completions") == "https://openrouter.ai/api/v1/chat/completions"
    assert h._get_target_url(up, "/chat/completions") == "https://openrouter.ai/api/v1/chat/completions"
    client.close()

    raw = json.dumps({"model": "uncensored", "text": "hello-üñîçødé"}, ensure_ascii=False).encode("utf-8")
    out = _rewrite_model(raw, "target-model")
    assert "hello-üñîçødé".encode("utf-8") in out
    assert json.loads(out)["model"] == "target-model"


def test_rotation_cancellation() -> None:
    cfg = RouterConfig(
        kaggle_accounts=[
            KaggleAccount(name="a1", username="u1", config_dir="/tmp/a1"),
            KaggleAccount(name="a2", username="u2", config_dir="/tmp/a2"),
        ],
        min_kaggle_hours=0.5,
    )
    active = ActiveUpstream(
        provider="kaggle",
        account_name="a1",
        username="u1",
        kernel_id="u1/gpu-router-2t4",
        model_key="qwen3-coder-30b",
        model_alias="qwen3-coder",
        url="http://127.0.0.1:9",
        api_key="k",
        ctx=32768,
        started_at=time.time(),
    )
    cancel_evt = threading.Event()
    rotating_evt = threading.Event()

    cancel_evt.set()
    with (
        patch("gpubindr.proxy.stop_kaggle_remote") as m_stop,
        patch("gpubindr.proxy.start_kaggle") as m_start,
    ):
        assert _rotate_kaggle_if_low(cfg, active, cancel_evt=cancel_evt, rotating_evt=rotating_evt) is False
        m_stop.assert_not_called()
        m_start.assert_not_called()
        assert not rotating_evt.is_set()

    cancel_evt.clear()
    orig = load_state()
    try:
        low_q = QuotaInfo("kaggle", "a1", "u1", 29.9, 0.1, 30.0, "2026-12-26T00:00:00Z", ok=True)
        high_q = QuotaInfo("kaggle", "a2", "u2", 2.0, 28.0, 30.0, "2026-12-30T00:00:00Z", ok=True)
        with (
            patch("gpubindr.proxy.fetch_account_quota", return_value=low_q),
            patch("gpubindr.proxy.select_best_account", return_value=(cfg.kaggle_accounts[1], high_q)),
            patch("gpubindr.proxy.update_config"),
            patch("gpubindr.proxy.stop_kaggle_remote") as m_stop,
            patch("gpubindr.proxy.start_kaggle", side_effect=StartCancelled("aborted")) as m_start,
        ):
            res = _rotate_kaggle_if_low(cfg, active, cancel_evt=cancel_evt, rotating_evt=rotating_evt)
            assert res is False
            m_stop.assert_called_once()
            m_start.assert_called_once()
            assert m_start.call_args.kwargs.get("cancel_event") is cancel_evt
            assert not rotating_evt.is_set()
    finally:
        save_state(orig)

    client = _make_shared_client()
    px = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler({"cfg": cfg}, client))
    px_port = px.server_address[1]
    threading.Thread(target=px.serve_forever, daemon=True).start()
    try:
        assert httpx.post(f"http://127.0.0.1:{px_port}/__router/cancel-rotate").status_code == 200
        assert httpx.get(f"http://127.0.0.1:{px_port}/__router/status").json()["rotation_cancelled"] is True
        assert httpx.post(f"http://127.0.0.1:{px_port}/__router/reset-rotate").status_code == 200
        assert httpx.get(f"http://127.0.0.1:{px_port}/__router/status").json()["rotation_cancelled"] is False
    finally:
        px.shutdown()
        client.close()


def test_persistent_start_resume_and_cancel() -> None:
    cfg = RouterConfig(kaggle_accounts=[KaggleAccount(name="k1", username="u1", config_dir="/tmp/k1")])
    orig = load_state()
    pending = PendingStart(
        provider="kaggle",
        account_name="k1",
        username="u1",
        kernel_id="u1/gpu-router-2t4",
        model_key="qwen3-coder-30b",
        ctx=98304,
        started_at=time.time() - 45,
        phase="queued",
        message="Waiting in Kaggle GPU queue (QUEUED)...",
    )
    try:
        fake_up = ActiveUpstream(
            provider="kaggle",
            account_name="k1",
            username="u1",
            kernel_id="u1/gpu-router-2t4",
            model_key="qwen3-coder-30b",
            model_alias="qwen3-target",
            url="https://resumed.trycloudflare.com",
            api_key="rk",
            ctx=98304,
            started_at=time.time(),
        )
        with (
            patch("gpubindr.proxy.load_config", return_value=cfg),
            patch("gpubindr.proxy.wait_for_kaggle_ready", return_value=fake_up) as m_wait,
            patch("gpubindr.proxy.start_kaggle") as m_push,
            patch("gpubindr.proxy.sync_opencode_context_if_registered"),
        ):
            _run_background_start(resume_pending=pending)
            m_wait.assert_called_once()
            m_push.assert_not_called()
        assert load_state().pending is None and load_state().active is not None

        update_state(lambda s: (setattr(s, "active", None), setattr(s, "pending", pending)))
        client = _make_shared_client()
        px = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler({"cfg": cfg}, client))
        px_port = px.server_address[1]
        threading.Thread(target=px.serve_forever, daemon=True).start()
        try:
            rs = httpx.get(f"http://127.0.0.1:{px_port}/__router/status")
            assert rs.status_code == 200 and rs.json()["pending"]["kernel_id"] == "u1/gpu-router-2t4"
            with patch("gpubindr.proxy.cancel_kaggle_pending_kernel", return_value=(True, "Deleted u1/gpu-router-2t4")) as m_cancel:
                rc = httpx.post(f"http://127.0.0.1:{px_port}/__router/cancel-start")
                assert rc.status_code == 200 and "Deleted" in rc.json()["message"]
                m_cancel.assert_called_once()
            assert load_state().pending is None
        finally:
            px.shutdown()
            client.close()
    finally:
        save_state(orig)


def test_dead_colab_session_detection() -> None:
    orig_state = load_state()
    orig_cfg = load_config()
    acc = ColabAccount(name="gdead", session_config="/tmp/gdead.json", keyring_account="gdead")
    update_config(lambda c: c.colab_accounts.append(acc))
    active = ActiveUpstream(
        provider="colab",
        account_name="gdead",
        model_key="qwen3-coder-30b-iq3",
        model_alias="qwen3-coder-30b-a3b-iq3",
        url="http://127.0.0.1:1",
        api_key="k",
        ctx=24576,
        started_at=time.time(),
    )
    update_state(lambda s: setattr(s, "active", active))
    fail_state: dict[str, object] = {"key": "", "fails": 0}
    try:
        cfg = load_config()
        with (
            patch("gpubindr.proxy.ensure_colab_tunnel_running", return_value=True),
            patch("gpubindr.proxy.httpx.get", side_effect=httpx.ConnectError("down")),
        ):
            assert _check_colab_health_tick(cfg, active, fail_state, max_fails=3) is False
            assert _check_colab_health_tick(cfg, active, fail_state, max_fails=3) is False
            assert load_state().active is not None
            assert _check_colab_health_tick(cfg, active, fail_state, max_fails=3) is True
            assert load_state().active is None
            cooled = next(a for a in load_config().colab_accounts if a.name == "gdead")
            assert cooled.cooldown_until > time.time()
            assert "dropped" in cooled.last_error.lower()
    finally:
        save_state(orig_state)
        update_config(lambda c: setattr(c, "colab_accounts", orig_cfg.colab_accounts))


def test_stop_colab_clears_active_before_tunnel_kill_and_prevents_respawn() -> None:
    from contextlib import nullcontext

    from gpubindr.backends.colab_backend import ensure_colab_tunnel_running, stop_colab

    orig_state = load_state()
    acc = ColabAccount(name="gstop", session_config="/tmp/gstop.json", keyring_account="gstop")
    active = ActiveUpstream(
        provider="colab",
        account_name="gstop",
        model_key="deepseek-9b",
        model_alias="deepseek-v4-pro-qwen3.5-9b-heretic",
        url="http://127.0.0.1:18190",
        api_key="k",
        ctx=32768,
        started_at=time.time(),
    )
    events: list[str] = []
    update_state(lambda s: setattr(s, "active", active))
    try:
        cfg = load_config()

        def _fake_stop_tunnel() -> None:
            events.append("stop_tunnel_active_none" if load_state().active is None else "stop_tunnel_active_set")

        def _fake_run(*_a, **_kw):
            events.append("colab_stop")
            return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with (
            patch("gpubindr.backends.colab_backend.httpx.post"),
            patch("gpubindr.backends.colab_backend._stop_tunnel_process", side_effect=_fake_stop_tunnel),
            patch("gpubindr.backends.colab_backend.colab_available", return_value=True),
            patch("gpubindr.backends.colab_backend._colab_account_slot", return_value=nullcontext()),
            patch("gpubindr.backends.colab_backend._colab_cmd", return_value=["colab", "stop"]),
            patch("gpubindr.backends.colab_backend.subprocess.run", side_effect=_fake_run),
        ):
            assert stop_colab(cfg, account=acc, active=active) is True

        assert events == ["stop_tunnel_active_none", "colab_stop", "stop_tunnel_active_none"]
        assert load_state().active is None

        with patch("gpubindr.backends.colab_backend.popen_detached") as m_spawn:
            assert ensure_colab_tunnel_running(cfg, active) is False
            m_spawn.assert_not_called()
    finally:
        save_state(orig_state)


def test_colab_bridge_queue_promotion_health_guard_and_cancel() -> None:
    import subprocess

    from gpubindr.backends.kaggle_backend import (
        KaggleQueuedBridge,
        poll_pending_kaggle_upgrade,
        wait_for_kaggle_ready,
    )
    from gpubindr.catalog import get_model
    from gpubindr.config import (
        LOGS_DIR,
        PendingKaggleUpgrade,
        clear_pending_upgrade,
        load_pending_upgrade,
        save_pending_upgrade,
    )
    from gpubindr.proxy import _promote_pending_kaggle_if_ready

    orig_state = load_state()
    orig_pending = load_pending_upgrade()
    cfg = RouterConfig(
        kaggle_accounts=[KaggleAccount(name="ktest", username="u1", config_dir="/tmp/ktest")],
        colab_accounts=[ColabAccount(name="ctest", session_config="/tmp/c.json", keyring_account="ctest")],
    )
    k_acc = cfg.kaggle_accounts[0]
    pending = PendingKaggleUpgrade(
        account_name="ktest",
        username="u1",
        kernel_id="u1/gpu-router-2t4",
        model_key="qwen4-35b",
        ctx=32768,
        queued_at=time.time() - 60,
    )
    log_file = LOGS_DIR / "kaggle-ktest.log"
    try:
        # 0. wait_for_kaggle_ready raises KaggleQueuedBridge after bridge_after_s
        q_proc = subprocess.CompletedProcess([], 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.QUEUED"', "")
        with (
            patch("gpubindr.backends.kaggle_backend.ensure_fresh_kaggle_token"),
            patch("gpubindr.backends.kaggle_backend.subprocess.run", return_value=q_proc),
            patch("gpubindr.backends.kaggle_backend.stop_kaggle_log_stream"),
        ):
            raised = False
            try:
                wait_for_kaggle_ready(
                    account=k_acc,
                    username="u1",
                    kernel_id="u1/gpu-router-2t4",
                    model=get_model("qwen4-35b"),
                    ctx_val=32768,
                    started_at=time.time() - 30,
                    bridge_after_s=25,
                )
            except KaggleQueuedBridge as qb:
                raised = True
                assert qb.pending.kernel_id == "u1/gpu-router-2t4"
                assert qb.pending.phase == "queued"
            assert raised

        # 1. QUEUED stays pending
        save_pending_upgrade(pending)
        with (
            patch("gpubindr.backends.kaggle_backend.ensure_fresh_kaggle_token"),
            patch("gpubindr.backends.kaggle_backend.subprocess.run", return_value=q_proc),
        ):
            assert poll_pending_kaggle_upgrade(cfg) is None
            assert load_pending_upgrade() is not None

        # 2. RUNNING + GPU_ROUTER_READY but /health FAIL -> keep Colab active & pending alive
        colab_active = ActiveUpstream(
            provider="colab",
            account_name="ctest",
            model_key="qwen3-14b",
            model_alias="q14",
            url="http://127.0.0.1:18190",
            api_key="ck",
            ctx=16384,
            started_at=time.time() - 10,
        )
        update_state(lambda s: setattr(s, "active", colab_active))
        r_proc = subprocess.CompletedProcess([], 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.RUNNING"', "")

        def _fake_stream(_acc, _kid):
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text(
                "=== GPU_ROUTER_READY ===\n"
                '{"model_key":"qwen4-35b","model":"qwen4-35b-a3b-heretic","ctx":32768,"url":"https://demo.trycloudflare.com","api_key":"kk"}\n'
                "=== END_GPU_ROUTER_READY ===\n",
                encoding="utf-8",
            )
            return log_file

        with (
            patch("gpubindr.backends.kaggle_backend.ensure_fresh_kaggle_token"),
            patch("gpubindr.backends.kaggle_backend.subprocess.run", return_value=r_proc),
            patch("gpubindr.backends.kaggle_backend.ensure_kaggle_log_stream", side_effect=_fake_stream),
            patch("gpubindr.backends.kaggle_backend.stop_kaggle_log_stream"),
            patch("gpubindr.backends.kaggle_backend.check_kaggle_upstream_health", return_value=False),
            patch("gpubindr.proxy.stop_colab") as m_stop_colab,
        ):
            assert _promote_pending_kaggle_if_ready(cfg) is False
            m_stop_colab.assert_not_called()
            assert load_pending_upgrade() is not None
            assert load_state().active is not None and load_state().active.provider == "colab"

        # 3. Once /health PASS -> switch state.active to Kaggle FIRST, then stop Colab
        events: list[str] = []

        def _fake_stop_colab(_cfg, active=None):
            cur = load_state().active
            events.append(f"stop_colab:active={cur.provider if cur else None}:prev={active.provider if active else None}")
            return True

        with (
            patch("gpubindr.backends.kaggle_backend.ensure_fresh_kaggle_token"),
            patch("gpubindr.backends.kaggle_backend.subprocess.run", return_value=r_proc),
            patch("gpubindr.backends.kaggle_backend.ensure_kaggle_log_stream", side_effect=_fake_stream),
            patch("gpubindr.backends.kaggle_backend.check_kaggle_upstream_health", return_value=True),
            patch("gpubindr.proxy.stop_colab", side_effect=_fake_stop_colab),
            patch("gpubindr.proxy.sync_opencode_context_if_registered"),
        ):
            assert _promote_pending_kaggle_if_ready(cfg) is True
            assert events == ["stop_colab:active=kaggle:prev=colab"]
            assert load_pending_upgrade() is None
            assert load_state().active is not None and load_state().active.provider == "kaggle"
            assert load_state().active.url == "https://demo.trycloudflare.com"

        # 4. POST /__router/cancel-rotate clears pending_upgrade & cancels queued Kaggle kernel
        save_pending_upgrade(pending)
        client = _make_shared_client()
        px = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler({"cfg": cfg}, client))
        px_port = px.server_address[1]
        threading.Thread(target=px.serve_forever, daemon=True).start()
        try:
            rs = httpx.get(f"http://127.0.0.1:{px_port}/__router/status")
            assert rs.status_code == 200 and rs.json()["pending_upgrade"]["kernel_id"] == "u1/gpu-router-2t4"
            with (
                patch("gpubindr.backends.kaggle_backend.stop_kaggle_log_stream") as m_stop_stream,
                patch("gpubindr.backends.kaggle_backend.cancel_kaggle_pending_kernel", return_value=(True, "Deleted u1/gpu-router-2t4")) as m_cancel,
            ):
                rc = httpx.post(f"http://127.0.0.1:{px_port}/__router/cancel-rotate")
                assert rc.status_code == 200 and rc.json()["cleared_pending"] is True
                assert "Deleted" in rc.json()["message"]
                m_stop_stream.assert_called_once_with("ktest")
                m_cancel.assert_called_once()
                assert load_pending_upgrade() is None
                httpx.post(f"http://127.0.0.1:{px_port}/__router/reset-rotate")
        finally:
            px.shutdown()
            client.close()

        # 5. ERROR status clears pending upgrade cleanly
        save_pending_upgrade(pending)
        e_proc = subprocess.CompletedProcess([], 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.ERROR"', "")
        with (
            patch("gpubindr.backends.kaggle_backend.ensure_fresh_kaggle_token"),
            patch("gpubindr.backends.kaggle_backend.subprocess.run", return_value=e_proc),
            patch("gpubindr.backends.kaggle_backend.stop_kaggle_log_stream") as m_stop_err,
        ):
            assert poll_pending_kaggle_upgrade(cfg) is None
            assert load_pending_upgrade() is None
            m_stop_err.assert_called_once_with("ktest")
    finally:
        log_file.unlink(missing_ok=True)
        save_state(orig_state)
        if orig_pending is not None:
            save_pending_upgrade(orig_pending)
        else:
            clear_pending_upgrade()
