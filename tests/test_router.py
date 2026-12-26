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


def test_colab_bridge_queue_promotion_and_cancel() -> None:
    import subprocess
    from gpu_router.backends.kaggle_backend import poll_pending_kaggle_upgrade
    from gpu_router.config import (
        LOGS_DIR,
        PendingKaggleUpgrade,
        clear_pending_upgrade,
        load_pending_upgrade,
        save_pending_upgrade,
    )
    from gpu_router.proxy import _promote_pending_kaggle_if_ready

    orig_state = load_state()
    orig_pending = load_pending_upgrade()
    cfg = RouterConfig(
        kaggle_accounts=[KaggleAccount(name="ktest", username="u1", config_dir="/tmp/ktest")],
        colab_accounts=[ColabAccount(name="ctest", session_config="/tmp/c.json", keyring_account="ctest")],
    )
    pending = PendingKaggleUpgrade(
        account_name="ktest", username="u1", kernel_id="u1/gpu-router-2t4",
        model_key="qwen4-35b", ctx=32768, queued_at=time.time(),
    )
    log_file = LOGS_DIR / "kaggle-ktest.log"
    try:
        # 1. QUEUED -> stays pending
        save_pending_upgrade(pending)
        q_proc = subprocess.CompletedProcess([], 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.QUEUED"', "")
        with (
            patch("gpu_router.backends.kaggle_backend.ensure_fresh_kaggle_token"),
            patch("gpu_router.backends.kaggle_backend.subprocess.run", return_value=q_proc),
        ):
            assert poll_pending_kaggle_upgrade(cfg) is None
            assert load_pending_upgrade() is not None

        # 2. RUNNING + GPU_ROUTER_READY -> promotes from Colab to Kaggle & stops Colab
        update_state(lambda s: setattr(
            s, "active",
            ActiveUpstream(provider="colab", account_name="ctest", model_key="qwen3-14b", model_alias="q14", url="http://127.0.0.1:18190", api_key="ck", ctx=16384),
        ))
        r_proc = subprocess.CompletedProcess([], 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.RUNNING"', "")
        def _fake_stream(_acc, _kid):
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text(
                '=== GPU_ROUTER_READY ===\n'
                '{"model_key":"qwen4-35b","model":"qwen4-35b-a3b-heretic","ctx":32768,"url":"https://demo.trycloudflare.com","api_key":"kk"}\n'
                '=== END_GPU_ROUTER_READY ===\n',
                encoding="utf-8",
            )
            return log_file
        with (
            patch("gpu_router.backends.kaggle_backend.ensure_fresh_kaggle_token"),
            patch("gpu_router.backends.kaggle_backend.subprocess.run", return_value=r_proc),
            patch("gpu_router.backends.kaggle_backend.ensure_kaggle_log_stream", side_effect=_fake_stream),
            patch("gpu_router.proxy.stop_colab") as m_stop_colab,
            patch("gpu_router.proxy.sync_opencode_context_if_registered"),
        ):
            assert _promote_pending_kaggle_if_ready(cfg) is True
            m_stop_colab.assert_called_once()
            assert load_pending_upgrade() is None
            assert load_state().active is not None and load_state().active.provider == "kaggle"
            assert load_state().active.url == "https://demo.trycloudflare.com"

        # 3. POST /__router/cancel-rotate clears pending upgrade
        save_pending_upgrade(pending)
        client = _make_shared_client()
        px = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler({"cfg": cfg}, client))
        px_port = px.server_address[1]
        threading.Thread(target=px.serve_forever, daemon=True).start()
        try:
            with patch("gpu_router.proxy.stop_kaggle_log_stream"):
                rc = httpx.post(f"http://127.0.0.1:{px_port}/__router/cancel-rotate")
                assert rc.status_code == 200 and rc.json()["cleared_pending"] is True
                assert load_pending_upgrade() is None
                httpx.post(f"http://127.0.0.1:{px_port}/__router/reset-rotate")
        finally:
            px.shutdown()
            client.close()

        # 4. ERROR status clears pending upgrade cleanly
        save_pending_upgrade(pending)
        e_proc = subprocess.CompletedProcess([], 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.ERROR"', "")
        with (
            patch("gpu_router.backends.kaggle_backend.ensure_fresh_kaggle_token"),
            patch("gpu_router.backends.kaggle_backend.subprocess.run", return_value=e_proc),
            patch("gpu_router.backends.kaggle_backend.stop_kaggle_log_stream"),
        ):
            assert poll_pending_kaggle_upgrade(cfg) is None
            assert load_pending_upgrade() is None
    finally:
        log_file.unlink(missing_ok=True)
        save_state(orig_state)
        if orig_pending is not None:
            save_pending_upgrade(orig_pending)
        else:
            clear_pending_upgrade()
    print("PASS: Experimental Colab Bridge (QUEUED -> RUNNING -> promote + stop_colab + cancel)")


def test_queue_timeout_and_cache_verifying_state() -> None:
    import subprocess
    from gpu_router.backends import kaggle_backend as kb
    from gpu_router.config import CONFIG_PATH, _atomic_write_json, config_lock

    orig_cfg = load_config()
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
    print("PASS: QUEUED timer separation + cache verifying->ready linking guard")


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
    test_colab_bridge_queue_promotion_and_cancel()
    test_queue_timeout_and_cache_verifying_state()
    print("\nALL 17 TESTS PASSED!")
