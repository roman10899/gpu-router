"""Shared types for gpu-router backends."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QuotaInfo:
    provider: str
    account: str
    username: str = ""
    used_hours: float = 0.0
    remaining_hours: float = 0.0
    total_hours: float = 0.0
    refresh_at: str = ""
    ok: bool = True
    error: str = ""
