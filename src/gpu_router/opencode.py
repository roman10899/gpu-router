"""Safe OpenCode config patcher with dynamic context limit syncing."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from gpu_router.catalog import get_model
from gpu_router.config import CONFIG_DIR, RouterConfig, strip_jsonc
from gpu_router.platform_utils import default_opencode_config_dir, file_lock

OPENCODE_LOCK_PATH = CONFIG_DIR / "opencode.lock"


def _opencode_config_dir() -> Path:
    return default_opencode_config_dir()


def _resolve_opencode_config_path() -> Path:
    oc_dir = _opencode_config_dir()
    jsonc = oc_dir / "opencode.jsonc"
    if jsonc.exists():
        return jsonc
    j = oc_dir / "opencode.json"
    if j.exists():
        return j
    return jsonc


def _resolve_context_limit(cfg: RouterConfig, ctx_override: int | None = None) -> int:
    if ctx_override and ctx_override > 0:
        return int(ctx_override)
    try:
        return get_model(cfg.default_kaggle_model).default_ctx
    except Exception:
        return 32768


def register_opencode_provider(
    cfg: RouterConfig,
    set_default: bool = False,
    context_limit: int | None = None,
) -> Path:
    with file_lock(OPENCODE_LOCK_PATH):
        _opencode_config_dir().mkdir(parents=True, exist_ok=True)
        target = _resolve_opencode_config_path()
        data: dict = {"$schema": "https://opencode.ai/config.json"}
        if target.exists():
            bak = target.with_name(target.name + ".bak")
            if not bak.exists():
                shutil.copy2(target, bak)
            raw = target.read_text(encoding="utf-8").strip()
            if raw:
                data = json.loads(strip_jsonc(raw))

        data.setdefault("$schema", "https://opencode.ai/config.json")
        providers = data.setdefault("providers", {})

        ctx_lim = _resolve_context_limit(cfg, context_limit)
        out_lim = min(16384, max(4096, ctx_lim // 4))
        base_url = f"http://{cfg.proxy_host}:{cfg.proxy_port}/v1"
        providers["gpu-router"] = {
            "name": "Free GPU Router (Kaggle/Colab)",
            "package": "@ai-sdk/openai-compatible",
            "settings": {
                "baseURL": base_url,
                "apiKey": cfg.proxy_api_key,
            },
            "models": {
                cfg.virtual_model_name: {
                    "name": "Uncensored Auto (Kaggle 2xT4 → Colab → OpenRouter)",
                    "capabilities": {
                        "tools": True,
                        "input": ["text"],
                        "output": ["text"],
                        "reasoning": {
                            "supported": True,
                            "toggle": True,
                        },
                    },
                    "limit": {
                        "context": ctx_lim,
                        "output": out_lim,
                    },
                }
            },
        }

        if set_default:
            data["model"] = f"gpu-router/{cfg.virtual_model_name}"

        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(target)
        return target


def sync_opencode_context_if_registered(cfg: RouterConfig, context_limit: int) -> None:
    st = get_opencode_status(cfg)
    if st["registered"]:
        register_opencode_provider(cfg, set_default=bool(st["is_default"]), context_limit=context_limit)


def get_opencode_status(cfg: RouterConfig) -> dict[str, object]:
    target = _resolve_opencode_config_path()
    expected = f"gpu-router/{cfg.virtual_model_name}"
    if not target.exists():
        return {"path": str(target), "registered": False, "is_default": False, "model": ""}
    try:
        raw = target.read_text(encoding="utf-8").strip()
        data = json.loads(strip_jsonc(raw)) if raw else {}
    except Exception:
        return {"path": str(target), "registered": False, "is_default": False, "model": ""}
    registered = "gpu-router" in (data.get("providers") or {})
    cur_model = str(data.get("model") or "")
    return {
        "path": str(target),
        "registered": registered,
        "is_default": cur_model == expected,
        "model": cur_model,
    }


def unset_opencode_default() -> Path:
    with file_lock(OPENCODE_LOCK_PATH):
        target = _resolve_opencode_config_path()
        if not target.exists():
            return target
        raw = target.read_text(encoding="utf-8").strip()
        data = json.loads(strip_jsonc(raw)) if raw else {}
        if "model" in data and str(data["model"]).startswith("gpu-router/"):
            del data["model"]
            tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(target)
        return target
