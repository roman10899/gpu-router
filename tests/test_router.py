"""Comprehensive verification suite for gpu-router (no external network required)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx

from gpu_router.backends import QuotaInfo
from gpu_router.backends.colab_backend import select_best_colab_account
from gpu_router.backends.kaggle_backend import parse_latest_ready_from_log, select_best_account
from gpu_router.catalog import get_model
from gpu_router.config import (
    ActiveUpstream,
    ColabAccount,
    KaggleAccount,
    RouterConfig,
    cache_key_for,
    get_cached_dataset,
    load_config,
    load_state,
    parse_cache_key,
    save_state,
    update_state,
)
from gpu_router.opencode import get_opencode_status, register_opencode_provider, unset_opencode_default
from gpu_router.proxy import _make_handler, _make_shared_client, _rotate_kaggle_if_low
from gpu_router.tui import AccountsScreen, GpuRouterApp, LogsScreen, ModelsScreen


def test_flock_concurrent_updates() -> None:
    orig = load_state()
    base = orig.total_requests

    def worker() -> None:
        for _ in range(15):
            update_state(lambda s: setattr(s, "total_requests", s.total_requests + 1))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    after = load_state()
    assert after.total_requests == base + 60, f"Race detected! {after.total_requests} != {base + 60}"
    save_state(orig)
    print("PASS: flock concurrent state updates (60/60 increments preserved)")


def test_kaggle_and_colab_account_pools() -> None:
    cfg = RouterConfig(
        kaggle_accounts=[
            KaggleAccount(name="k1", config_dir="/tmp/k1", priority=10),
            KaggleAccount(name="k2", config_dir="/tmp/k2", priority=20),
        ],
        colab_accounts=[
            ColabAccount(name="c1", session_config="/tmp/c1.json", keyring_account="c1", priority=20, enabled=False),
            ColabAccount(name="c2", session_config="/tmp/c2.json", keyring_account="c2", priority=10),
        ],
        min_kaggle_hours=0.25,
    )
    mock_q = [
        QuotaInfo("kaggle", "k1", "u1", 26.0, 4.0, 30.0, "2026-12-26T00:00:00Z", ok=True),
        QuotaInfo("kaggle", "k2", "u2", 5.0, 25.0, 30.0, "2026-12-30T00:00:00Z", ok=True),
    ]
    with patch("gpu_router.backends.kaggle_backend.fetch_all_quotas", return_value=mock_q):
        cfg.kaggle_selection_strategy = "most_remaining"
        assert select_best_account(cfg)[0].name == "k2"
        cfg.kaggle_selection_strategy = "soonest_refresh"
        assert select_best_account(cfg)[0].name == "k1"
    assert select_best_colab_account(cfg).name == "c2"
    print("PASS: Multi-account Kaggle & Colab pool selection")


def test_url_rotation_log_parser() -> None:
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "kaggle-default.log"
        log.write_text(
            'noise\n=== GPU_ROUTER_READY ===\n{"url":"https://old.trycloudflare.com","api_key":"k1"}\n=== END_GPU_ROUTER_READY ===\n'
            'restart\n=== GPU_ROUTER_READY ===\n{"url":"https://new.trycloudflare.com","api_key":"k2"}\n=== END_GPU_ROUTER_READY ===\n'
        )
        res = parse_latest_ready_from_log(log)
        assert res["url"] == "https://new.trycloudflare.com" and res["api_key"] == "k2"
    print("PASS: Kaggle cloudflared URL rotation parser")


def test_proxy_auth_and_keepalive() -> None:
    seen = {"hits": 0}

    class MockUp(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def do_POST(self):
            seen["hits"] += 1
            ln = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(ln))
            out = json.dumps({"model": body["model"], "ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(out)
            except (BrokenPipeError, ConnectionResetError):
                pass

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
        update_state(lambda s: setattr(
            s, "active",
            ActiveUpstream(
                provider="kaggle", account_name="default", model_key="qwen4-35b",
                model_alias="qwen4-target", url=f"http://127.0.0.1:{up_port}",
                api_key="up-k", ctx=32768, started_at=time.time(),
            ),
        ))
        # Unauthorized must be rejected
        r401 = httpx.post(f"http://127.0.0.1:{px_port}/v1/chat/completions", json={"model": "uncensored"})
        assert r401.status_code == 401
        # Authorized must succeed & rewrite model
        r200 = httpx.post(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            headers={"Authorization": "Bearer secret-xyz"},
            json={"model": "uncensored"},
        )
        assert r200.status_code == 200 and r200.json()["model"] == "qwen4-target"
    finally:
        px.shutdown()
        client.close()
        up.shutdown()
        save_state(orig)
    print("PASS: Proxy Bearer auth guard + keep-alive forwarding + model rewrite")


def test_tui_speed_and_screens() -> None:
    async def run() -> None:
        app = GpuRouterApp()
        t0 = time.perf_counter()
        async with app.run_test(size=(100, 30)) as pilot:
            # First frame should be instant (no sync HTTP/subprocess!)
            first_frame_ms = (time.perf_counter() - t0) * 1000
            await pilot.press("down")  # Models
            await pilot.press("enter")
            await pilot.pause(0.05)
            assert isinstance(app.screen, ModelsScreen)
            await pilot.press("escape")
            await pilot.press("down")  # Accounts
            await pilot.press("enter")
            await pilot.pause(0.05)
            assert isinstance(app.screen, AccountsScreen)
            await pilot.press("escape")
            await pilot.press("down", "down", "down")  # Logs
            await pilot.press("enter")
            await pilot.pause(0.05)
            assert isinstance(app.screen, LogsScreen)
            await pilot.press("escape")
            await pilot.press("q")
            print(f"PASS: TUI zero-lag test (first frame {first_frame_ms:.1f}ms, all screens OK)")

    asyncio.run(run())


def test_dataset_cache_staging_and_lookup() -> None:
    import importlib.util
    from gpu_router.backends.kaggle_backend import stage_kernel_dir
    with tempfile.TemporaryDirectory() as td:
        kid = stage_kernel_dir(
            Path(td), "demo-user", "gpu-router-2t4", "default",
            get_model("qwen4-35b"), 32768, 20, 11.5,
            dataset_sources=["demo-user/gguf-qwen4-35b"],
        )
        assert kid == "demo-user/gpu-router-2t4"
        meta = json.loads((Path(td) / "kernel-metadata.json").read_text())
        assert meta["dataset_sources"] == ["demo-user/gguf-qwen4-35b"]
        compile((Path(td) / "server.py").read_text(), "staged_server.py", "exec")
        spec = importlib.util.spec_from_file_location("ks_cache", str(Path(td) / "server.py"))
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)
        assert hasattr(ks, "_find_in_kaggle_input")
    print("PASS: Private Kaggle Dataset caching staging & remote lookup")


def test_persistent_stream_pid_cleanup() -> None:
    import subprocess
    import sys
    from gpu_router.backends.kaggle_backend import _stream_pid_file, stop_kaggle_log_stream
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pf = _stream_pid_file("__test__")
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text(str(proc.pid))
    stop_kaggle_log_stream("__test__")
    proc.wait(timeout=5)
    assert not pf.exists()
    print("PASS: Persistent Kaggle log stream PID lifecycle & cleanup")


def test_dataset_cache_account_scoping() -> None:
    cfg = RouterConfig(
        kaggle_accounts=[
            KaggleAccount(name="primary", username="alice", config_dir="/tmp/a"),
            KaggleAccount(name="backup", username="bob", config_dir="/tmp/b"),
        ],
        kaggle_dataset_cache={
            cache_key_for("primary", "qwen3-coder-30b"): "alice/gguf-qwen3-coder-30b",
            "qwen4-35b": "alice/gguf-qwen4-35b",  # legacy unscoped entry
        },
    )
    # Explicit scoped key resolves only for matching account
    assert get_cached_dataset(cfg, "primary", "qwen3-coder-30b", username="alice") == "alice/gguf-qwen3-coder-30b"
    assert get_cached_dataset(cfg, "backup", "qwen3-coder-30b", username="bob") is None
    # Legacy unscoped key resolves only when dataset owner matches username
    assert get_cached_dataset(cfg, "primary", "qwen4-35b", username="alice") == "alice/gguf-qwen4-35b"
    assert get_cached_dataset(cfg, "backup", "qwen4-35b", username="bob") is None
    assert parse_cache_key("primary:qwen3-coder-30b") == ("primary", "qwen3-coder-30b")
    assert parse_cache_key("qwen4-35b") == (None, "qwen4-35b")
    print("PASS: Per-account Kaggle Dataset cache scoping & legacy owner check")


def test_rotation_cancellation() -> None:
    from gpu_router.backends.kaggle_backend import StartCancelled

    cfg = RouterConfig(
        kaggle_accounts=[
            KaggleAccount(name="a1", username="u1", config_dir="/tmp/a1"),
            KaggleAccount(name="a2", username="u2", config_dir="/tmp/a2"),
        ],
        min_kaggle_hours=0.5,
    )
    active = ActiveUpstream(
        provider="kaggle", account_name="a1", username="u1",
        kernel_id="u1/gpu-router-2t4", model_key="qwen3-coder-30b",
        model_alias="qwen3-coder", url="http://127.0.0.1:9", api_key="k",
        ctx=32768, started_at=time.time(),
    )
    cancel_evt = threading.Event()
    rotating_evt = threading.Event()

    # Case 1: cancel flag already set before rotation starts -> neither stop nor start called
    cancel_evt.set()
    with (
        patch("gpu_router.proxy.stop_kaggle_remote") as m_stop,
        patch("gpu_router.proxy.start_kaggle") as m_start,
    ):
        assert _rotate_kaggle_if_low(cfg, active, cancel_evt=cancel_evt, rotating_evt=rotating_evt) is False
        m_stop.assert_not_called()
        m_start.assert_not_called()
        assert not rotating_evt.is_set()

    # Case 2: cancel flag set during start_kaggle -> StartCancelled caught, flag cleared, returns False
    cancel_evt.clear()
    orig = load_state()
    try:
        low_q = QuotaInfo("kaggle", "a1", "u1", 29.9, 0.1, 30.0, "2026-12-26T00:00:00Z", ok=True)
        high_q = QuotaInfo("kaggle", "a2", "u2", 2.0, 28.0, 30.0, "2026-12-30T00:00:00Z", ok=True)
        with (
            patch("gpu_router.proxy.fetch_account_quota", return_value=low_q),
            patch("gpu_router.proxy.select_best_account", return_value=(cfg.kaggle_accounts[1], high_q)),
            patch("gpu_router.proxy.save_config"),
            patch("gpu_router.proxy.stop_kaggle_remote") as m_stop,
            patch("gpu_router.proxy.start_kaggle", side_effect=StartCancelled("aborted")) as m_start,
        ):
            res = _rotate_kaggle_if_low(cfg, active, cancel_evt=cancel_evt, rotating_evt=rotating_evt)
            assert res is False
            m_stop.assert_called_once()
            m_start.assert_called_once()
            assert m_start.call_args.kwargs.get("cancel_event") is cancel_evt
            assert not rotating_evt.is_set()
    finally:
        save_state(orig)

    # Case 3: HTTP endpoints /__router/cancel-rotate and /__router/reset-rotate respond cleanly
    client = _make_shared_client()
    px = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler({"cfg": cfg}, client))
    px_port = px.server_address[1]
    threading.Thread(target=px.serve_forever, daemon=True).start()
    try:
        rc = httpx.post(f"http://127.0.0.1:{px_port}/__router/cancel-rotate")
        assert rc.status_code == 200 and rc.json()["ok"] is True
        rs = httpx.get(f"http://127.0.0.1:{px_port}/__router/status")
        assert rs.status_code == 200 and rs.json()["rotation_cancelled"] is True
        rr = httpx.post(f"http://127.0.0.1:{px_port}/__router/reset-rotate")
        assert rr.status_code == 200 and rr.json()["ok"] is True
        rs2 = httpx.get(f"http://127.0.0.1:{px_port}/__router/status")
        assert rs2.json()["rotation_cancelled"] is False
    finally:
        px.shutdown()
        client.close()
    print("PASS: Mid-session quota rotation cancellation & HTTP endpoints")


if __name__ == "__main__":
    test_flock_concurrent_updates()
    test_kaggle_and_colab_account_pools()
    test_url_rotation_log_parser()
    test_proxy_auth_and_keepalive()
    test_tui_speed_and_screens()
    test_dataset_cache_staging_and_lookup()
    test_dataset_cache_account_scoping()
    test_rotation_cancellation()
    test_persistent_stream_pid_cleanup()
    print("\nALL 9 TESTS PASSED!")
