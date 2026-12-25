"""OpenRouter :free instant fallback backend adapter."""

from __future__ import annotations

import time

from gpu_router.config import ActiveUpstream, RouterConfig, resolve_openrouter_api_key


def build_openrouter_upstream(cfg: RouterConfig) -> ActiveUpstream | None:
    if not cfg.openrouter_enabled:
        return None
    key = resolve_openrouter_api_key(cfg)
    if not key:
        return None
    base = cfg.openrouter_base_url.rstrip("/")
    if base.endswith("/api/v1"):
        base = base[:-7]
    elif base.endswith("/v1"):
        base = base[:-3]
    elif base.endswith("/api"):
        base = base[:-4]
    return ActiveUpstream(
        provider="openrouter",
        account_name="default",
        model_key=cfg.openrouter_model,
        model_alias=cfg.openrouter_model,
        url=base,
        api_key=key,
        ctx=131072,
        started_at=time.time(),
        is_fallback=True,
    )
