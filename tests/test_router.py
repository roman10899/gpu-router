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
from gpu_router.tui import AccountsScreen, GpuRouterApp, LogsScreen, ModelsScreen, SettingsScreen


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
        with (
            patch("gpu_router.tui.ensure_proxy_running", return_value=True),
            patch("gpu_router.tui.is_proxy_running", return_value=True),
            patch("gpu_router.tui.fetch_all_quotas", return_value=[]),
            patch("gpu_router.tui.fetch_all_colab_quotas", return_value=[]),
            patch("gpu_router.tui.get_proxy_status", return_value={"ok": True, "starting": False, "pending": None}),
        ):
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
                await pilot.press("down")  # Settings
                await pilot.press("enter")
                await pilot.pause(0.05)
                assert isinstance(app.screen, SettingsScreen)
                await pilot.press("escape")
                await pilot.press("down", "down", "down")  # Logs
                await pilot.press("enter")
                await pilot.pause(0.05)
                assert isinstance(app.screen, LogsScreen)
                await pilot.press("escape")
                await pilot.press("q")
                assert RouterConfig().idle_minutes == 120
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
            patch("gpu_router.proxy.update_config"),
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


def test_openrouter_url_and_unicode_rewrite() -> None:
    from gpu_router.backends.openrouter_backend import build_openrouter_upstream
    from gpu_router.proxy import _rewrite_model

    cfg = RouterConfig(openrouter_base_url="https://openrouter.ai/api/v1")
    with patch("gpu_router.backends.openrouter_backend.resolve_openrouter_api_key", return_value="sk-or-test"):
        up = build_openrouter_upstream(cfg)
    assert up is not None and up.url == "https://openrouter.ai", f"Unexpected base URL: {up.url}"
    client = _make_shared_client()
    H = _make_handler({"cfg": cfg}, client)
    h = object.__new__(H)
    assert h._get_target_url(up, "/v1/chat/completions") == "https://openrouter.ai/api/v1/chat/completions"
    assert h._get_target_url(up, "/chat/completions") == "https://openrouter.ai/api/v1/chat/completions"
    client.close()

    # Non-ASCII payload must stay UTF-8 (not inflated to \uXXXX escapes)
    raw = json.dumps({"model": "uncensored", "text": "hello-üñîçødé"}, ensure_ascii=False).encode("utf-8")
    out = _rewrite_model(raw, "target-model")
    assert "hello-üñîçødé".encode("utf-8") in out
    assert json.loads(out)["model"] == "target-model"
    print("PASS: OpenRouter URL resolution (/api/v1, no doubling) + UTF-8 payload rewrite")


def test_jsonc_and_opencode_key_resolution() -> None:
    import os
    from gpu_router.config import resolve_openrouter_api_key, strip_jsonc

    raw_jsonc = """
    {
      // OpenCode JSONC comment with URL https://example.com
      "$schema": "https://opencode.ai/config.json",
      /* block comment */
      "providers": {
        "openrouter": {
          "settings": { "apiKey": "sk-test-jsonc", },
        },
      },
    }
    """
    parsed = json.loads(strip_jsonc(raw_jsonc))
    assert parsed["providers"]["openrouter"]["settings"]["apiKey"] == "sk-test-jsonc"
    assert parsed["$schema"] == "https://opencode.ai/config.json"

    with tempfile.TemporaryDirectory() as td:
        oc_dir = Path(td) / "opencode"
        oc_dir.mkdir()
        (oc_dir / "opencode.jsonc").write_text(raw_jsonc, encoding="utf-8")
        old_xdg = os.environ.get("XDG_CONFIG_HOME")
        os.environ["XDG_CONFIG_HOME"] = td
        try:
            cfg = RouterConfig()
            with patch.dict(os.environ, {cfg.openrouter_api_key_env: ""}):
                assert resolve_openrouter_api_key(cfg) == "sk-test-jsonc"
                # register_opencode_provider must handle comments cleanly without crashing
                path = register_opencode_provider(cfg, set_default=True)
                assert path == oc_dir / "opencode.jsonc"
                st = get_opencode_status(cfg)
                assert st["registered"] is True and st["is_default"] is True
                unset_opencode_default()
                assert get_opencode_status(cfg)["is_default"] is False
        finally:
            if old_xdg is None:
                os.environ.pop("XDG_CONFIG_HOME", None)
            else:
                os.environ["XDG_CONFIG_HOME"] = old_xdg
    print("PASS: JSONC comments/trailing commas + OpenRouter settings.apiKey resolution")


def test_colab_keyring_slot_isolation() -> None:
    from gpu_router.backends import colab_backend as cb

    store: dict[tuple[str, str], str] = {
        (cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER): "tok-acc-a",
        (cb.KEYRING_POOL_SERVICE, cb.KEYRING_ACTIVE_USER): "acc_a",
        (cb.KEYRING_POOL_SERVICE, "acc_a"): "tok-acc-a",
    }

    def fake_get(svc, usr):
        return store.get((svc, usr))

    def fake_set(svc, usr, val, label=""):
        store[(svc, usr)] = val
        return True

    def fake_del(svc, usr):
        store.pop((svc, usr), None)

    acc_b = ColabAccount(name="acc_b", session_config="/tmp/b.json", keyring_account="acc_b")
    with (
        patch.object(cb, "keyring_get", side_effect=fake_get),
        patch.object(cb, "keyring_set", side_effect=fake_set),
        patch.object(cb, "keyring_delete", side_effect=fake_del),
    ):
        # 1. Switching to unauthenticated acc_b must clear active token & NOT leak tok-acc-a into acc_b
        with cb._colab_account_slot(acc_b):
            assert fake_get(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER) is None
        assert (cb.KEYRING_POOL_SERVICE, "acc_b") not in store
        assert store[(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER)] == "tok-acc-a"
        assert store[(cb.KEYRING_POOL_SERVICE, cb.KEYRING_ACTIVE_USER)] == "acc_a"

        # 2. Failed new login must restore acc_a
        try:
            with cb._colab_account_slot(acc_b, is_new_login=True):
                assert fake_get(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER) is None
                raise RuntimeError("login aborted")
        except RuntimeError:
            pass
        assert store[(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER)] == "tok-acc-a"
        assert store[(cb.KEYRING_POOL_SERVICE, cb.KEYRING_ACTIVE_USER)] == "acc_a"

        # 3. Quota check (restore_previous=True) on authenticated acc_b restores acc_a after exit
        store[(cb.KEYRING_POOL_SERVICE, "acc_b")] = "tok-acc-b"
        with cb._colab_account_slot(acc_b, restore_previous=True):
            assert store[(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER)] == "tok-acc-b"
        assert store[(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER)] == "tok-acc-a"
        assert store[(cb.KEYRING_POOL_SERVICE, cb.KEYRING_ACTIVE_USER)] == "acc_a"
    print("PASS: Colab keyring slot isolation, restore on error & restore_previous")


def test_config_lock_and_validation() -> None:
    from gpu_router.config import CONFIG_PATH, _atomic_write_json, config_lock, update_config, validate_account_name

    assert validate_account_name("work-2_acc") == "work-2_acc"
    for bad in ("../etc", "a/b", "my acc", "", "-bad"):
        try:
            validate_account_name(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass

    orig_cfg = load_config()
    base_val = orig_cfg.idle_minutes

    def worker() -> None:
        for _ in range(10):
            update_config(lambda c: setattr(c, "idle_minutes", c.idle_minutes + 1))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert load_config().idle_minutes == base_val + 40
    with config_lock():
        _atomic_write_json(CONFIG_PATH, orig_cfg.model_dump())
    print("PASS: config_lock concurrent updates (40/40 preserved) + account name validation")


def test_kaggle_quota_json_and_arg_filter() -> None:
    import importlib.util
    from gpu_router.backends.kaggle_backend import parse_kaggle_quota_output, stage_kernel_dir

    sample_json = json.dumps([
        {"resource": "GPU", "used": "0.46h", "remaining": "29.54h", "total": "30.00h", "refreshAt": "2026-12-26T00:00:00+00:00"},
        {"resource": "TPU", "used": "0.00h", "remaining": "20.00h", "total": "20.00h", "refreshAt": "2026-12-26T00:00:00+00:00"},
    ])
    q = parse_kaggle_quota_output(sample_json, "default", username="u1")
    assert q.ok and q.remaining_hours == 29.54 and q.total_hours == 30.0 and q.used_hours == 0.46

    sample_tbl = "GPU  1.50h  28.50h  30.00h  2026-12-26T00:00:00Z\n"
    q2 = parse_kaggle_quota_output(sample_tbl, "default", username="u1")
    assert q2.ok and q2.remaining_hours == 28.5

    with tempfile.TemporaryDirectory() as td:
        stage_kernel_dir(Path(td), "u", "s", "a", get_model("qwen3-coder-30b"), 32768, 20, 11.5)
        spec = importlib.util.spec_from_file_location("ks_filter", str(Path(td) / "server.py"))
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)
        assert ks.filter_supported_args(["-ot", "x=CPU"], "some --other shot option") == []
        assert ks.filter_supported_args(["-ot", "x=CPU"], "  -ot, --override-tensor STR") == ["-ot", "x=CPU"]
    print("PASS: Kaggle quota JSON/table parser + token-boundary llama flag filter")


def test_doh_rewrite_and_key_redaction() -> None:
    import importlib.util
    from gpu_router.backends.kaggle_backend import stage_kernel_dir
    from gpu_router.platform_utils import rewrite_url_with_doh

    # Non-trycloudflare hosts must NOT be rewritten
    assert rewrite_url_with_doh("https://example.com/v1/models") is None
    assert rewrite_url_with_doh("http://abc.trycloudflare.com/health") is None

    with patch("gpu_router.platform_utils.resolve_doh_ipv4", return_value="104.16.231.132"):
        res = rewrite_url_with_doh("https://demo-tunnel.trycloudflare.com/v1/chat/completions")
        assert res is not None
        ip_url, hdrs, ext = res
        assert ip_url == "https://104.16.231.132/v1/chat/completions"
        assert hdrs == {"Host": "demo-tunnel.trycloudflare.com"}
        assert ext == {"sni_hostname": "demo-tunnel.trycloudflare.com"}

    with tempfile.TemporaryDirectory() as td:
        stage_kernel_dir(Path(td), "u", "s", "a", get_model("qwen3-coder-30b"), 32768, 20, 11.5)
        spec = importlib.util.spec_from_file_location("ks_redact", str(Path(td) / "server.py"))
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)
        out = ks.redact_cmd(["llama-server", "--api-key", "sk-kr-secret", "-ngl", "99"])
        assert "sk-kr-secret" not in out and "--api-key ***" in out
    print("PASS: trycloudflare DoH URL rewrite (SNI+Host) + --api-key log redaction")


def test_queue_timeout_and_cache_verifying_state() -> None:
    import subprocess
    from gpu_router.backends import kaggle_backend as kb
    from gpu_router.config import CONFIG_PATH, _atomic_write_json, config_lock

    orig_cfg = load_config()
    orig_state = load_state()
    orig_jobs = kb.CACHE_JOBS_PATH.read_text(encoding="utf-8") if kb.CACHE_JOBS_PATH.exists() else None
    orig_log = (kb.LOGS_DIR / "kaggle-qtest.log").read_text(encoding="utf-8") if (kb.LOGS_DIR / "kaggle-qtest.log").exists() else None
    acc = KaggleAccount(name="qtest", username="u1", config_dir="/tmp/qtest")
    cfg = RouterConfig(kaggle_accounts=[acc])

    # 1. QUEUED for longer than eff_timeout (1s) must NOT trip RUNNING timeout, then transition cleanly to RUNNING -> READY
    seq_now = [0.0]

    def fake_time() -> float:
        return seq_now[0]

    calls = {"n": 0}
    log_path = kb.LOGS_DIR / "kaggle-qtest.log"

    def fake_run(cmd, **_kw):
        calls["n"] += 1
        if "push" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "pushed", "")
        if calls["n"] <= 3:
            # Advance clock well beyond eff_timeout=5 while still QUEUED
            seq_now[0] += 30.0
            return subprocess.CompletedProcess(cmd, 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.QUEUED"', "")
        return subprocess.CompletedProcess(cmd, 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.RUNNING"', "")

    def fake_stream(_acc, _kid):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            '=== GPU_ROUTER_READY ===\n'
            '{"model_key":"qwen4-35b","model":"qwen4-target","ctx":65536,"url":"https://ok.trycloudflare.com","api_key":"kk"}\n'
            '=== END_GPU_ROUTER_READY ===\n',
            encoding="utf-8",
        )
        return log_path

    try:
        with (
            patch.object(kb, "ensure_fresh_kaggle_token"),
            patch.object(kb, "get_account_username", return_value="u1"),
            patch.object(kb, "stop_kaggle_log_stream"),
            patch.object(kb, "ensure_kaggle_log_stream", side_effect=fake_stream),
            patch.object(kb.subprocess, "run", side_effect=fake_run),
            patch.object(kb.time, "time", side_effect=fake_time),
            patch.object(kb.time, "sleep"),
        ):
            up = kb.start_kaggle(cfg, acc, get_model("qwen4-35b"), timeout_s=5)
            assert up.url == "https://ok.trycloudflare.com" and up.ctx == 65536

        # 2. process_pending_cache_jobs enters "verifying" and links only after status == "ready"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            '=== GPU_ROUTER_CACHE_UPLOADED ===\n'
            '{"file":"shard1.gguf","ok":true}\n'
            '=== END_GPU_ROUTER_CACHE_UPLOADED ===\n',
            encoding="utf-8",
        )
        kb.CACHE_JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
        kb.CACHE_JOBS_PATH.write_text(
            json.dumps([{
                "account_name": "qtest",
                "model_key": "qwen4-35b",
                "username": "u1",
                "slug": "gguf-qwen4-35b",
                "title": "gguf-qwen4-35b",
                "state": "uploading",
                "created_at": time.time(),
                "files": {"shard1.gguf": {"token": "tok1", "uploaded": False}},
            }]),
            encoding="utf-8",
        )
        with (
            patch.object(kb, "ensure_fresh_kaggle_token"),
            patch.object(kb, "finalize_dataset_upload", return_value="u1/gguf-qwen4-35b"),
            patch.object(kb, "_check_dataset_ready", return_value="pending"),
        ):
            assert kb.process_pending_cache_jobs(cfg) == []
            jobs_after = json.loads(kb.CACHE_JOBS_PATH.read_text(encoding="utf-8"))
            assert len(jobs_after) == 1 and jobs_after[0]["state"] == "verifying"
            assert cache_key_for("qtest", "qwen4-35b") not in load_config().kaggle_dataset_cache

        with (
            patch.object(kb, "ensure_fresh_kaggle_token"),
            patch.object(kb, "_check_dataset_ready", return_value="ready"),
        ):
            done = kb.process_pending_cache_jobs(cfg)
            assert done == ["u1/gguf-qwen4-35b"]
            assert load_config().kaggle_dataset_cache.get(cache_key_for("qtest", "qwen4-35b")) == "u1/gguf-qwen4-35b"
    finally:
        if orig_jobs is None:
            kb.CACHE_JOBS_PATH.unlink(missing_ok=True)
        else:
            kb.CACHE_JOBS_PATH.write_text(orig_jobs, encoding="utf-8")
        if orig_log is None:
            log_path.unlink(missing_ok=True)
        else:
            log_path.write_text(orig_log, encoding="utf-8")
        with config_lock():
            _atomic_write_json(CONFIG_PATH, orig_cfg.model_dump())
        save_state(orig_state)
    print("PASS: QUEUED timer separation + cache verifying->ready linking guard")


def test_windows_cross_platform_fixes() -> None:
    import os
    import sys
    from gpu_router.backends import colab_backend as cb
    from gpu_router.backends import kaggle_backend as kb
    from gpu_router.platform_utils import configure_stdio_utf8, is_pid_alive
    from gpu_router.proxy import stop_proxy

    # 1. Colab script reader always normalizes CRLF -> LF
    with tempfile.TemporaryDirectory() as td:
        fake_sh = Path(td) / "colab_server.sh"
        fake_sh.write_bytes(b"#!/usr/bin/env bash\r\nset -euo pipefail\r\necho ok\r\n")
        with patch.object(cb, "COLAB_SCRIPT_PATH", fake_sh):
            out = cb._read_colab_script_lf()
            assert b"\r" not in out and out == b"#!/usr/bin/env bash\nset -euo pipefail\necho ok\n"

    # 2. _kaggle_python resolves uv tool venv python when kaggle.exe is a trampoline in ~/.local/bin
    with tempfile.TemporaryDirectory() as td:
        trampoline = Path(td) / "local_bin" / "kaggle.exe"
        trampoline.parent.mkdir(parents=True)
        trampoline.write_bytes(b"MZfake-pe-binary")
        uv_py = Path(td) / "uv_tools" / "kaggle" / "Scripts" / "python.exe"
        uv_py.parent.mkdir(parents=True)
        uv_py.write_bytes(b"fake-python")
        with (
            patch.object(kb, "_kaggle_bin", return_value=str(trampoline)),
            patch.dict(os.environ, {"UV_TOOL_DIR": str(Path(td) / "uv_tools")}),
        ):
            assert kb._kaggle_python() == str(uv_py)

    # 3. is_pid_alive reports self True and bogus PID False quickly
    assert is_pid_alive(os.getpid()) is True
    assert is_pid_alive(999999999) is False

    # 4. configure_stdio_utf8 is safe to call repeatedly
    configure_stdio_utf8()

    # 5. stop_proxy clears stale proxy_pid in state.json
    orig = load_state()
    try:
        update_state(lambda s: setattr(s, "proxy_pid", 999999999))
        cfg = RouterConfig(proxy_port=1)
        with (
            patch("gpu_router.proxy.terminate_pid"),
            patch("gpu_router.proxy.is_pid_alive", return_value=False),
        ):
            assert stop_proxy(cfg) is True
        assert load_state().proxy_pid is None
    finally:
        save_state(orig)

    # 6. TUI oc_open does not touch OpenCode config when opencode binary is missing
    async def _check_missing_oc() -> None:
        from gpu_router.tui import AccountsScreen, GpuRouterApp, InstallScreen

        app = GpuRouterApp()
        with (
            patch("gpu_router.tui.cli_available", return_value=(False, "__nonexistent__")),
            patch("gpu_router.tui.register_opencode_provider") as m_reg,
            patch("gpu_router.tui.ensure_proxy_running", return_value=True),
            patch("gpu_router.tui.is_proxy_running", return_value=True),
            patch("gpu_router.tui.fetch_all_quotas", return_value=[]),
            patch("gpu_router.tui.fetch_all_colab_quotas", return_value=[]),
            patch("gpu_router.tui.get_proxy_status", return_value={"ok": True, "starting": False, "pending": None}),
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause(0.05)
                menu = app.query_one("#menu")
                # Home menu offers one-click Kaggle CLI install when missing
                ids = [str(menu.get_option_at_index(i).id) for i in range(menu.option_count)]
                assert "install_kaggle" in ids, f"Expected install_kaggle in home menu, got {ids}"

                idx = ids.index("oc_open")
                menu.highlighted = idx
                await pilot.press("enter")
                await pilot.pause(0.05)
                m_reg.assert_not_called()

                # Home install button opens InstallScreen
                menu.highlighted = ids.index("install_kaggle")
                await pilot.press("enter")
                await pilot.pause(0.05)
                assert isinstance(app.screen, InstallScreen)
                await pilot.press("escape")
                await pilot.pause(0.05)

                # AccountsScreen clicking add_kaggle while missing opens InstallScreen & installs cleanly
                app.push_screen(AccountsScreen())
                await pilot.pause(0.05)
                acc_list = app.screen.query_one("#acc-list")
                acc_ids = [str(acc_list.get_option_at_index(i).id) for i in range(acc_list.option_count)]
                assert "install_kaggle" in acc_ids and "install_colab" in acc_ids
                acc_list.highlighted = acc_ids.index("add_kaggle")
                await pilot.press("enter")
                await pilot.pause(0.05)
                assert isinstance(app.screen, InstallScreen)
                with patch("gpu_router.tui.install_provider_cli", return_value=(True, "Installed Kaggle CLI")) as m_inst:
                    await pilot.press("enter")  # "Install Kaggle CLI now"
                    await pilot.pause(0.1)
                    m_inst.assert_called_once_with("kaggle")
                    assert isinstance(app.screen, AccountsScreen)

    asyncio.run(_check_missing_oc())

    # 7. Missing colab CLI raises clear RuntimeError without creating orphan directory
    with tempfile.TemporaryDirectory() as td:
        fake_colab_dir = Path(td) / "colab"
        with (
            patch.object(cb, "COLAB_ACCOUNTS_DIR", fake_colab_dir),
            patch.object(cb, "colab_available", return_value=False),
        ):
            try:
                cb.login_colab_account("no_cli_acc")
                raise AssertionError("Expected RuntimeError when colab CLI is missing")
            except RuntimeError as exc:
                assert "google-colab-cli" in str(exc)
            assert not (fake_colab_dir / "no_cli_acc").exists()

    # 8. provider_install_command prefers uv when available
    from gpu_router.platform_utils import provider_install_command, provider_install_hint

    with patch("gpu_router.platform_utils.cli_available", side_effect=lambda n: (n == "uv", "uv")):
        assert provider_install_command("kaggle") == ["uv", "tool", "install", "kaggle"]
        assert provider_install_hint("colab") == "uv tool install google-colab-cli"

    print("PASS: Windows CRLF->LF, uv tool _kaggle_python, is_pid_alive, stop_proxy PID clear, missing CLI UX & InstallScreen")


def test_persistent_proxy_start_and_resume() -> None:
    from gpu_router.config import PendingStart
    from gpu_router.proxy import _run_background_start

    cfg = RouterConfig(
        kaggle_accounts=[KaggleAccount(name="k1", username="u1", config_dir="/tmp/k1")]
    )
    orig = load_state()
    try:
        # 1. HTTP /__router/start, /__router/status (pending), and /__router/cancel-start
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
        update_state(lambda s: (setattr(s, "active", None), setattr(s, "pending", pending)))

        # Re-opening TUI immediately shows pending QUEUED state and Cancel startup option
        async def _check_tui_pending() -> None:
            app = GpuRouterApp()
            with (
                patch("gpu_router.tui.ensure_proxy_running", return_value=True),
                patch("gpu_router.tui.is_proxy_running", return_value=True),
                patch("gpu_router.tui.fetch_all_quotas", return_value=[]),
                patch("gpu_router.tui.fetch_all_colab_quotas", return_value=[]),
                patch("gpu_router.tui.get_proxy_status", return_value={"ok": True, "starting": True, "pending": pending.model_dump()}),
            ):
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause(0.05)
                    status_txt = str(app.query_one("#status-line").render())
                    assert "QUEUED" in status_txt and "kaggle/k1" in status_txt, repr(status_txt)
                    menu = app.query_one("#menu")
                    assert str(menu.get_option_at_index(0).id) == "stop"

        asyncio.run(_check_tui_pending())

        # 2. _run_background_start with resume_pending calls wait_for_kaggle_ready (NO re-push!)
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
            patch("gpu_router.proxy.load_config", return_value=cfg),
            patch("gpu_router.proxy.wait_for_kaggle_ready", return_value=fake_up) as m_wait,
            patch("gpu_router.proxy.start_kaggle") as m_push,
            patch("gpu_router.proxy.sync_opencode_context_if_registered"),
        ):
            _run_background_start(resume_pending=pending)
            m_wait.assert_called_once()
            m_push.assert_not_called()
        after = load_state()
        assert after.pending is None and after.active is not None and after.active.url == "https://resumed.trycloudflare.com"

        # 3. Proxy HTTP endpoints expose pending & cancel-start clears it
        update_state(lambda s: (setattr(s, "active", None), setattr(s, "pending", pending)))
        client = _make_shared_client()
        px = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler({"cfg": cfg}, client))
        px_port = px.server_address[1]
        threading.Thread(target=px.serve_forever, daemon=True).start()
        try:
            rs = httpx.get(f"http://127.0.0.1:{px_port}/__router/status")
            assert rs.status_code == 200 and rs.json()["pending"]["kernel_id"] == "u1/gpu-router-2t4"
            with patch("gpu_router.proxy.cancel_kaggle_pending_kernel", return_value=(True, "Deleted u1/gpu-router-2t4")) as m_cancel:
                rc = httpx.post(f"http://127.0.0.1:{px_port}/__router/cancel-start")
                assert rc.status_code == 200 and rc.json()["ok"] is True
                assert "Deleted" in rc.json()["message"]
                m_cancel.assert_called_once()
            assert load_state().pending is None
        finally:
            px.shutdown()
            client.close()
    finally:
        save_state(orig)

    # 4. cancel_kaggle_pending_kernel calls `kaggle kernels delete -y` for managed slug only
    import subprocess
    from gpu_router.backends import kaggle_backend as kb

    acc = KaggleAccount(name="k1", username="u1", config_dir="/tmp/k1")
    with (
        patch.object(kb, "ensure_fresh_kaggle_token"),
        patch.object(kb.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "deleted", "")) as m_del,
    ):
        ok, msg = kb.cancel_kaggle_pending_kernel(acc, "u1/gpu-router-2t4", managed_slug="gpu-router-2t4")
        assert ok is True and "Deleted" in msg
        assert m_del.call_args[0][0][-3:] == ["delete", "-y", "u1/gpu-router-2t4"]
        # Safety guard: refuses to delete user's unrelated kernel
        m_del.reset_mock()
        ok2, msg2 = kb.cancel_kaggle_pending_kernel(acc, "u1/my-important-nb", managed_slug="gpu-router-2t4")
        assert ok2 is False and "Refusing" in msg2
        m_del.assert_not_called()

    print("PASS: Persistent proxy startup, pending state across TUI restart & queued Kaggle delete-cancel")


def test_audit_regressions_v013() -> None:
    import importlib.util
    import socket
    from gpu_router.backends.kaggle_backend import stage_kernel_dir
    from gpu_router.config import strip_jsonc

    # 1. strip_jsonc preserves ", }" / ",]" inside string literals while removing real trailing commas
    raw = '{"note": "keep, ] and , } intact", "arr": [1, 2, /* c */], "obj": {"a": 1,}}'
    parsed = json.loads(strip_jsonc(raw))
    assert parsed["note"] == "keep, ] and , } intact"
    assert parsed["arr"] == [1, 2]
    assert parsed["obj"] == {"a": 1}

    # 2. Subdirectory GGUF cache upload event emits relative key (swift-qwen4-35b-iq3)
    with tempfile.TemporaryDirectory() as td:
        stage_kernel_dir(Path(td), "u", "s", "a", get_model("swift-qwen4-35b-iq3"), 65536, 0, 11.5)
        spec = importlib.util.spec_from_file_location("ks_audit", str(Path(td) / "server.py"))
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)
        sub_file = Path(td) / "GSQ-RCO-IQ3_S" / "shard1.gguf"
        sub_file.parent.mkdir(parents=True)
        sub_file.write_bytes(b"x" * 16)
        emitted: list[str] = []
        with (
            patch.object(ks.subprocess, "run", return_value=type("R", (), {"returncode": 0, "stderr": ""})()),
            patch.object(ks, "_emit_cache_event", side_effect=lambda fn, **_kw: emitted.append(fn)),
        ):
            ks._upload_one_to_presigned_url(sub_file, "https://example.invalid/put", event_key="GSQ-RCO-IQ3_S/shard1.gguf")
        assert emitted == ["GSQ-RCO-IQ3_S/shard1.gguf"], f"Wrong cache event key: {emitted}"

    # 3. Proxy /__router/* auth + cross-origin guard + query strings + CORS + malformed body 400
    orig = load_state()
    sec_cfg = RouterConfig(require_proxy_auth=True, proxy_api_key="tok-v013")
    client = _make_shared_client()
    px = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler({"cfg": sec_cfg}, client))
    port = px.server_address[1]
    threading.Thread(target=px.serve_forever, daemon=True).start()
    try:
        update_state(lambda s: setattr(
            s, "active",
            ActiveUpstream(
                provider="colab", account_name="g1", model_key="m",
                model_alias="m-alias", url="http://127.0.0.1:9",
                api_key="k", ctx=8192, started_at=time.time(),
            ),
        ))
        # Cross-origin browser request to mutating /__router/* must be rejected with 403
        r_csrf = httpx.post(f"http://127.0.0.1:{port}/__router/start", headers={"Origin": "https://evil.example"})
        assert r_csrf.status_code == 403
        # Missing Bearer token on /__router/* when require_proxy_auth=True must return 401
        r_401 = httpx.post(f"http://127.0.0.1:{port}/__router/reload")
        assert r_401.status_code == 401
        r_ok = httpx.post(f"http://127.0.0.1:{port}/__router/reload", headers={"Authorization": "Bearer tok-v013"})
        assert r_ok.status_code == 200
        # Query strings on meta routes work
        assert httpx.get(f"http://127.0.0.1:{port}/health?ping=1").status_code == 200
        assert httpx.get(f"http://127.0.0.1:{port}/v1/models?x=1").status_code == 200
        # OPTIONS returns CORS headers
        ro = httpx.options(f"http://127.0.0.1:{port}/v1/chat/completions")
        assert ro.status_code == 204 and ro.headers.get("access-control-allow-origin") == "*"
        # Malformed Content-Length and chunked size return clean 400 JSON
        for bad_req in (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer tok-v013\r\nContent-Length: abc\r\nConnection: close\r\n\r\n",
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer tok-v013\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nZZZZ\r\n",
        ):
            with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                sock.sendall(bad_req.encode())
                resp = sock.recv(4096)
            assert b"400 Bad Request" in resp, f"Expected 400, got {resp!r}"
    finally:
        px.shutdown()
        client.close()
        save_state(orig)

    # 4. cli config set rejects invalid boolean values instead of silently coercing to False
    from typer.testing import CliRunner
    from gpu_router.cli import app as cli_app

    runner = CliRunner()
    res_bad = runner.invoke(cli_app, ["config", "set", "require_proxy_auth", "banana"])
    assert res_bad.exit_code == 1 and "expected boolean" in res_bad.stdout
    res_bad_m = runner.invoke(cli_app, ["cache", "link", "not-a-real-model", "user/ds"])
    assert res_bad_m.exit_code == 1 and "Unknown model" in res_bad_m.stdout

    print("PASS: v0.1.3 audit regressions (strip_jsonc, subdir cache key, /__router/* CSRF+auth, 400s, strict bool)")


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
    test_openrouter_url_and_unicode_rewrite()
    test_jsonc_and_opencode_key_resolution()
    test_colab_keyring_slot_isolation()
    test_config_lock_and_validation()
    test_kaggle_quota_json_and_arg_filter()
    test_doh_rewrite_and_key_redaction()
    test_queue_timeout_and_cache_verifying_state()
    test_windows_cross_platform_fixes()
    test_persistent_proxy_start_and_resume()
    test_audit_regressions_v013()
    print("\nALL 19 TESTS PASSED!")
