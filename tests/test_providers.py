"""Kaggle and Colab backend unit tests (pooling, parsing, caching, keyring, cancellation)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from gpu_router.backends import QuotaInfo
from gpu_router.backends import colab_backend as cb
from gpu_router.backends import kaggle_backend as kb
from gpu_router.catalog import get_model
from gpu_router.config import (
    CONFIG_PATH,
    ColabAccount,
    KaggleAccount,
    RouterConfig,
    _atomic_write_json,
    cache_key_for,
    config_lock,
    load_config,
    load_state,
    save_state,
)
from gpu_router.platform_utils import rewrite_url_with_doh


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
        assert kb.select_best_account(cfg)[0].name == "k2"
        cfg.kaggle_selection_strategy = "soonest_refresh"
        assert kb.select_best_account(cfg)[0].name == "k1"
    assert cb.select_best_colab_account(cfg).name == "c2"


def test_url_rotation_log_parser() -> None:
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "kaggle-default.log"
        log.write_text(
            'noise\n=== GPU_ROUTER_READY ===\n{"url":"https://old.trycloudflare.com","api_key":"k1"}\n=== END_GPU_ROUTER_READY ===\n'
            'restart\n=== GPU_ROUTER_READY ===\n{"url":"https://new.trycloudflare.com","api_key":"k2"}\n=== END_GPU_ROUTER_READY ===\n',
            encoding="utf-8",
        )
        res = kb.parse_latest_ready_from_log(log)
        assert res["url"] == "https://new.trycloudflare.com" and res["api_key"] == "k2"


def test_dataset_cache_staging_and_subdir_event_key() -> None:
    with tempfile.TemporaryDirectory() as td:
        kid = kb.stage_kernel_dir(
            Path(td),
            "demo-user",
            "gpu-router-2t4",
            "default",
            get_model("swift-qwen4-35b-iq3"),
            65536,
            0,
            11.5,
            dataset_sources=["demo-user/gguf-swift-qwen4-35b-iq3"],
        )
        assert kid == "demo-user/gpu-router-2t4"
        meta = json.loads((Path(td) / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["dataset_sources"] == ["demo-user/gguf-swift-qwen4-35b-iq3"]
        spec = importlib.util.spec_from_file_location("ks_cache", str(Path(td) / "server.py"))
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)
        assert hasattr(ks, "_find_in_kaggle_input")

        sub_file = Path(td) / "GSQ-RCO-IQ3_S" / "shard1.gguf"
        sub_file.parent.mkdir(parents=True)
        sub_file.write_bytes(b"x" * 16)
        emitted: list[str] = []
        with (
            patch.object(ks.subprocess, "run", return_value=type("R", (), {"returncode": 0, "stderr": ""})()),
            patch.object(ks, "_emit_cache_event", side_effect=lambda fn, **_kw: emitted.append(fn)),
        ):
            ks._upload_one_to_presigned_url(sub_file, "https://example.invalid/put", event_key="GSQ-RCO-IQ3_S/shard1.gguf")
        assert emitted == ["GSQ-RCO-IQ3_S/shard1.gguf"]


def test_persistent_stream_pid_cleanup() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pf = kb._stream_pid_file("__test__")
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text(str(proc.pid), encoding="utf-8")
    kb.stop_kaggle_log_stream("__test__")
    proc.wait(timeout=5)
    assert not pf.exists()


def test_colab_keyring_slot_isolation() -> None:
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
        with cb._colab_account_slot(acc_b):
            assert fake_get(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER) is None
        assert (cb.KEYRING_POOL_SERVICE, "acc_b") not in store
        assert store[(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER)] == "tok-acc-a"

        try:
            with cb._colab_account_slot(acc_b, is_new_login=True):
                assert fake_get(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER) is None
                raise RuntimeError("login aborted")
        except RuntimeError:
            pass
        assert store[(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER)] == "tok-acc-a"

        store[(cb.KEYRING_POOL_SERVICE, "acc_b")] = "tok-acc-b"
        with cb._colab_account_slot(acc_b, restore_previous=True):
            assert store[(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER)] == "tok-acc-b"
        assert store[(cb.KEYRING_COLAB_SERVICE, cb.KEYRING_COLAB_USER)] == "tok-acc-a"


def test_kaggle_quota_json_and_arg_filter() -> None:
    sample_json = json.dumps([
        {"resource": "GPU", "used": "0.46h", "remaining": "29.54h", "total": "30.00h", "refreshAt": "2026-12-26T00:00:00+00:00"},
    ])
    q = kb.parse_kaggle_quota_output(sample_json, "default", username="u1")
    assert q.ok and q.remaining_hours == 29.54 and q.total_hours == 30.0
    q2 = kb.parse_kaggle_quota_output("GPU  1.50h  28.50h  30.00h  2026-12-26T00:00:00Z\n", "default", username="u1")
    assert q2.ok and q2.remaining_hours == 28.5

    with tempfile.TemporaryDirectory() as td:
        kb.stage_kernel_dir(Path(td), "u", "s", "a", get_model("qwen3-coder-30b"), 32768, 20, 11.5)
        spec = importlib.util.spec_from_file_location("ks_filter", str(Path(td) / "server.py"))
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)
        assert ks.filter_supported_args(["-ot", "x=CPU"], "some --other shot option") == []
        assert ks.filter_supported_args(["-ot", "x=CPU"], "  -ot, --override-tensor STR") == ["-ot", "x=CPU"]


def test_doh_rewrite_and_key_redaction() -> None:
    assert rewrite_url_with_doh("https://example.com/v1/models") is None
    assert rewrite_url_with_doh("http://abc.trycloudflare.com/health") is None
    with patch("gpu_router.platform_utils.resolve_doh_ipv4", return_value="104.16.231.132"):
        res = rewrite_url_with_doh("https://demo-tunnel.trycloudflare.com/v1/chat/completions")
        assert res == (
            "https://104.16.231.132/v1/chat/completions",
            {"Host": "demo-tunnel.trycloudflare.com"},
            {"sni_hostname": "demo-tunnel.trycloudflare.com"},
        )
    with tempfile.TemporaryDirectory() as td:
        kb.stage_kernel_dir(Path(td), "u", "s", "a", get_model("qwen3-coder-30b"), 32768, 20, 11.5)
        spec = importlib.util.spec_from_file_location("ks_redact", str(Path(td) / "server.py"))
        ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ks)
        out = ks.redact_cmd(["llama-server", "--api-key", "sk-kr-secret", "-ngl", "99"])
        assert "sk-kr-secret" not in out and "--api-key ***" in out


def test_queue_timeout_and_cache_verifying_state() -> None:
    orig_cfg = load_config()
    orig_state = load_state()
    orig_jobs = kb.CACHE_JOBS_PATH.read_text(encoding="utf-8") if kb.CACHE_JOBS_PATH.exists() else None
    log_path = kb.LOGS_DIR / "kaggle-qtest.log"
    orig_log = log_path.read_text(encoding="utf-8") if log_path.exists() else None
    acc = KaggleAccount(name="qtest", username="u1", config_dir="/tmp/qtest")
    cfg = RouterConfig(kaggle_accounts=[acc])
    seq_now = [0.0]
    calls = {"n": 0}

    def fake_run(cmd, **_kw):
        calls["n"] += 1
        if "push" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "pushed", "")
        if calls["n"] <= 3:
            seq_now[0] += 30.0
            return subprocess.CompletedProcess(cmd, 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.QUEUED"', "")
        return subprocess.CompletedProcess(cmd, 0, 'u1/gpu-router-2t4 has status "KernelWorkerStatus.RUNNING"', "")

    def fake_stream(_acc, _kid):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            '=== GPU_ROUTER_READY ===\n{"model_key":"qwen4-35b","model":"qwen4-target","ctx":65536,"url":"https://ok.trycloudflare.com","api_key":"kk"}\n=== END_GPU_ROUTER_READY ===\n',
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
            patch.object(kb.time, "time", side_effect=lambda: seq_now[0]),
            patch.object(kb.time, "sleep"),
        ):
            up = kb.start_kaggle(cfg, acc, get_model("qwen4-35b"), timeout_s=5)
            assert up.url == "https://ok.trycloudflare.com" and up.ctx == 65536

        log_path.write_text('=== GPU_ROUTER_CACHE_UPLOADED ===\n{"file":"shard1.gguf","ok":true}\n=== END_GPU_ROUTER_CACHE_UPLOADED ===\n', encoding="utf-8")
        kb.CACHE_JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
        kb.CACHE_JOBS_PATH.write_text(
            json.dumps([{
                "account_name": "qtest", "model_key": "qwen4-35b", "username": "u1",
                "slug": "gguf-qwen4-35b", "title": "gguf-qwen4-35b", "state": "uploading",
                "created_at": time.time(), "files": {"shard1.gguf": {"token": "tok1", "uploaded": False}},
            }]),
            encoding="utf-8",
        )
        with (
            patch.object(kb, "ensure_fresh_kaggle_token"),
            patch.object(kb, "finalize_dataset_upload", return_value="u1/gguf-qwen4-35b"),
            patch.object(kb, "_check_dataset_ready", return_value="pending"),
        ):
            assert kb.process_pending_cache_jobs(cfg) == []
            assert json.loads(kb.CACHE_JOBS_PATH.read_text(encoding="utf-8"))[0]["state"] == "verifying"
            assert cache_key_for("qtest", "qwen4-35b") not in load_config().kaggle_dataset_cache
        with (
            patch.object(kb, "ensure_fresh_kaggle_token"),
            patch.object(kb, "_check_dataset_ready", return_value="ready"),
        ):
            assert kb.process_pending_cache_jobs(cfg) == ["u1/gguf-qwen4-35b"]
            assert load_config().kaggle_dataset_cache.get(cache_key_for("qtest", "qwen4-35b")) == "u1/gguf-qwen4-35b"
    finally:
        kb.CACHE_JOBS_PATH.write_text(orig_jobs, encoding="utf-8") if orig_jobs is not None else kb.CACHE_JOBS_PATH.unlink(missing_ok=True)
        log_path.write_text(orig_log, encoding="utf-8") if orig_log is not None else log_path.unlink(missing_ok=True)
        with config_lock():
            _atomic_write_json(CONFIG_PATH, orig_cfg.model_dump())
        save_state(orig_state)


def test_cancel_kaggle_pending_kernel_and_missing_colab() -> None:
    acc = KaggleAccount(name="k1", username="u1", config_dir="/tmp/k1")
    with (
        patch.object(kb, "ensure_fresh_kaggle_token"),
        patch.object(kb.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "deleted", "")) as m_del,
    ):
        ok, msg = kb.cancel_kaggle_pending_kernel(acc, "u1/gpu-router-2t4", managed_slug="gpu-router-2t4")
        assert ok is True and "Deleted" in msg
        assert m_del.call_args[0][0][-3:] == ["delete", "-y", "u1/gpu-router-2t4"]
        m_del.reset_mock()
        ok2, msg2 = kb.cancel_kaggle_pending_kernel(acc, "u1/my-important-nb", managed_slug="gpu-router-2t4")
        assert ok2 is False and "Refusing" in msg2
        m_del.assert_not_called()

    with tempfile.TemporaryDirectory() as td:
        fake_colab_dir = Path(td) / "colab"
        with (
            patch.object(cb, "COLAB_ACCOUNTS_DIR", fake_colab_dir),
            patch.object(cb, "colab_available", return_value=False),
        ):
            try:
                cb.login_colab_account("no_cli_acc")
                raise AssertionError("Expected RuntimeError")
            except RuntimeError as exc:
                assert "google-colab-cli" in str(exc)
            assert not (fake_colab_dir / "no_cli_acc").exists()
