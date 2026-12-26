"""Config, locking, JSONC, OpenCode key resolution, and cache scoping tests."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from gpu_router.config import (
    CONFIG_PATH,
    KaggleAccount,
    RouterConfig,
    _atomic_write_json,
    cache_key_for,
    config_lock,
    get_cached_dataset,
    load_config,
    load_state,
    parse_cache_key,
    resolve_openrouter_api_key,
    save_state,
    strip_jsonc,
    update_config,
    update_state,
    validate_account_name,
)
from gpu_router.opencode import get_opencode_status, register_opencode_provider, unset_opencode_default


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
    save_state(orig)
    assert after.total_requests == base + 60


def test_config_lock_and_validation() -> None:
    assert validate_account_name("work-2_acc") == "work-2_acc"
    for bad in ("../etc", "a/b", "my acc", "", "-bad"):
        with pytest.raises(ValueError):
            validate_account_name(bad)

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


def test_dataset_cache_account_scoping() -> None:
    cfg = RouterConfig(
        kaggle_accounts=[
            KaggleAccount(name="primary", username="alice", config_dir="/tmp/a"),
            KaggleAccount(name="backup", username="bob", config_dir="/tmp/b"),
        ],
        kaggle_dataset_cache={
            cache_key_for("primary", "qwen3-coder-30b"): "alice/gguf-qwen3-coder-30b",
            "qwen4-35b": "alice/gguf-qwen4-35b",
        },
    )
    assert get_cached_dataset(cfg, "primary", "qwen3-coder-30b", username="alice") == "alice/gguf-qwen3-coder-30b"
    assert get_cached_dataset(cfg, "backup", "qwen3-coder-30b", username="bob") is None
    assert get_cached_dataset(cfg, "primary", "qwen4-35b", username="alice") == "alice/gguf-qwen4-35b"
    assert get_cached_dataset(cfg, "backup", "qwen4-35b", username="bob") is None
    assert parse_cache_key("primary:qwen3-coder-30b") == ("primary", "qwen3-coder-30b")
    assert parse_cache_key("qwen4-35b") == (None, "qwen4-35b")


def test_strip_jsonc_preserves_strings() -> None:
    raw = '{"note": "keep, ] and , } intact", "arr": [1, 2, /* c */], "obj": {"a": 1,}}'
    parsed = json.loads(strip_jsonc(raw))
    assert parsed["note"] == "keep, ] and , } intact"
    assert parsed["arr"] == [1, 2]
    assert parsed["obj"] == {"a": 1}


def test_jsonc_and_opencode_key_resolution() -> None:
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
        with (
            patch("gpu_router.opencode.default_opencode_config_dir", return_value=oc_dir),
            patch("gpu_router.config.default_opencode_config_dir", return_value=oc_dir),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}),
        ):
            cfg = RouterConfig()
            assert resolve_openrouter_api_key(cfg) == "sk-test-jsonc"
            path = register_opencode_provider(cfg, set_default=True)
            assert path == oc_dir / "opencode.jsonc"
            st = get_opencode_status(cfg)
            assert st["registered"] is True and st["is_default"] is True
            unset_opencode_default()
            assert get_opencode_status(cfg)["is_default"] is False
