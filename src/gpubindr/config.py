"""Persistent configuration, flock-safe runtime state, and Kaggle/Colab account pools."""

from __future__ import annotations

import json
import os
import re
import secrets
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

from pydantic import BaseModel, Field

from gpubindr.platform_utils import (
    default_colab_sessions_path,
    default_config_dir,
    default_opencode_config_dir,
    file_lock,
    safe_chmod,
)

CONFIG_DIR = default_config_dir()
CONFIG_PATH = CONFIG_DIR / "config.json"
CONFIG_LOCK_PATH = CONFIG_DIR / "config.lock"
STATE_PATH = CONFIG_DIR / "state.json"
STATE_LOCK_PATH = CONFIG_DIR / "state.lock"
CACHE_JOBS_PATH = CONFIG_DIR / "cache_jobs.json"
CACHE_JOBS_LOCK_PATH = CONFIG_DIR / "cache_jobs.lock"
PENDING_UPGRADE_PATH = CONFIG_DIR / "pending_upgrade.json"
PENDING_UPGRADE_LOCK_PATH = CONFIG_DIR / "pending_upgrade.lock"
KAGGLE_ACCOUNTS_DIR = CONFIG_DIR / "kaggle"
COLAB_ACCOUNTS_DIR = CONFIG_DIR / "colab"
LOGS_DIR = CONFIG_DIR / "logs"

ACCOUNT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


def validate_account_name(name: str) -> str:
    """Validate short account labels to prevent path traversal and invalid filenames."""
    clean = name.strip()
    if not ACCOUNT_NAME_RE.match(clean):
        raise ValueError(
            f"Invalid account name '{name}'. Use 1-32 chars: letters, digits, '-' or '_', starting with letter/digit."
        )
    return clean


def strip_jsonc(raw: str) -> str:
    """Strip // and /* */ comments and trailing commas from JSONC text safely (string-aware)."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_str = False
    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch == ",":
            # Drop trailing comma only outside strings (next non-ws char is } or ])
            j = i + 1
            while j < n and raw[j] in " \t\r\n":
                j += 1
            # Also skip a comment right between trailing comma and closing bracket
            while j < n:
                if raw[j] == "/" and j + 1 < n and raw[j + 1] == "/":
                    j += 2
                    while j < n and raw[j] != "\n":
                        j += 1
                    while j < n and raw[j] in " \t\r\n":
                        j += 1
                elif raw[j] == "/" and j + 1 < n and raw[j + 1] == "*":
                    j += 2
                    while j + 1 < n and not (raw[j] == "*" and raw[j + 1] == "/"):
                        j += 1
                    j += 2
                    while j < n and raw[j] in " \t\r\n":
                        j += 1
                else:
                    break
            if j < n and raw[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


class KaggleAccount(BaseModel):
    name: str
    username: str = ""
    config_dir: str
    enabled: bool = True
    priority: int = 100
    cooldown_until: float = 0.0
    last_error: str = ""
    last_remaining_hours: float | None = None
    last_total_hours: float | None = None
    last_refresh_at: str = ""


class ColabAccount(BaseModel):
    name: str
    email: str = ""
    session_config: str  # isolated --config sessions.json path
    keyring_account: str  # encrypted slot name in OS keyring ("gpu-router-colab", <slot>)
    enabled: bool = True
    priority: int = 100
    cooldown_until: float = 0.0
    last_error: str = ""
    last_balance_cu: float | None = None
    last_eligible_gpus: list[str] = Field(default_factory=list)


class RouterConfig(BaseModel):
    proxy_host: str = "127.0.0.1"
    proxy_port: int = 18100
    proxy_api_key: str = Field(default_factory=lambda: f"sk-gpurouter-{secrets.token_urlsafe(16)}")
    require_proxy_auth: bool = False  # set True to enforce Bearer token on local /v1/*
    virtual_model_name: str = "uncensored"
    idle_minutes: int = 120
    max_session_hours: float = 11.5
    min_kaggle_hours: float = 0.25
    kaggle_selection_strategy: Literal["most_remaining", "soonest_refresh", "priority"] = "most_remaining"
    default_kaggle_model: str = "qwen3-coder-30b"
    default_colab_model: str = "qwen38-27b-iq3"
    kaggle_kernel_slug: str = "gpu-router-2t4"
    colab_session_name: str = "gpu-router-t4"
    backend_order: list[Literal["kaggle", "colab", "openrouter"]] = Field(
        default_factory=lambda: ["kaggle", "colab", "openrouter"]
    )
    openrouter_enabled: bool = True
    openrouter_model: str = "z-ai/glm-5.3-flash:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key_env: str = "OPENROUTER_API_KEY"
    auto_failover: bool = True
    auto_rotate_quota: bool = True
    auto_cache_kaggle: bool = False
    bridge_colab_on_queue: bool = True
    queue_bridge_delay_s: int = 25
    quota_check_interval_s: int = 180
    kaggle_dataset_cache: dict[str, str] = Field(default_factory=dict)  # "account:model_key" -> owner/dataset-slug
    kaggle_accounts: list[KaggleAccount] = Field(default_factory=list)
    colab_accounts: list[ColabAccount] = Field(default_factory=list)


class ActiveUpstream(BaseModel):
    provider: Literal["kaggle", "colab", "openrouter"]
    account_name: str = ""
    username: str = ""
    kernel_id: str = ""
    model_key: str = ""
    model_alias: str = ""
    url: str = ""
    api_key: str = ""
    ctx: int = 32768
    started_at: float = 0.0
    is_fallback: bool = False


class PendingStart(BaseModel):
    provider: Literal["kaggle", "colab", "openrouter"] = "kaggle"
    account_name: str = ""
    username: str = ""
    kernel_id: str = ""
    model_key: str = ""
    ctx: int = 32768
    started_at: float = 0.0
    run_started_at: float | None = None
    phase: Literal["pushing", "queued", "running", "provisioning"] = "pushing"
    message: str = ""


class PendingKaggleUpgrade(BaseModel):
    """Tracks a QUEUED/warming Kaggle kernel while Colab Free T4 bridges traffic."""

    account_name: str
    username: str = ""
    kernel_id: str
    model_key: str
    ctx: int = 32768
    queued_at: float = 0.0
    run_started_at: float | None = None
    stream_started: bool = False
    phase: Literal["queued", "running"] = "queued"
    message: str = ""


class RouterState(BaseModel):
    proxy_pid: int | None = None
    active: ActiveUpstream | None = None
    pending: PendingStart | None = None
    last_request_at: float = 0.0
    total_requests: int = 0
    history: list[dict[str, Any]] = Field(default_factory=list)


def ensure_dirs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    KAGGLE_ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    COLAB_ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def config_lock() -> Iterator[None]:
    ensure_dirs()
    with file_lock(CONFIG_LOCK_PATH):
        yield


@contextmanager
def state_lock() -> Iterator[None]:
    ensure_dirs()
    with file_lock(STATE_LOCK_PATH):
        yield


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    safe_chmod(tmp, 0o600)
    tmp.replace(path)


def detect_default_kaggle_username(cfg_dir: Path) -> str:
    kj = cfg_dir / "kaggle.json"
    if kj.exists():
        try:
            d = json.loads(kj.read_text(encoding="utf-8"))
            if d.get("username"):
                return str(d["username"]).strip()
        except Exception as exc:
            from gpubindr.logging_utils import get_logger

            get_logger("gpubindr.config").debug("Failed reading kaggle.json: %s", exc)
    return ""


def _read_config_unlocked() -> tuple[RouterConfig, bool]:
    if CONFIG_PATH.exists():
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cfg = RouterConfig.model_validate(raw)
        changed = False
    else:
        cfg = RouterConfig()
        changed = True
        default_kaggle_dir = Path.home() / ".kaggle"
        if (default_kaggle_dir / "credentials.json").exists() or (default_kaggle_dir / "kaggle.json").exists():
            cfg.kaggle_accounts.append(
                KaggleAccount(
                    name="default",
                    username=detect_default_kaggle_username(default_kaggle_dir),
                    config_dir=str(default_kaggle_dir),
                    priority=10,
                )
            )
    # Auto-register default Colab entry if absent and colab CLI config dir exists
    if not cfg.colab_accounts:
        default_colab_sessions = default_colab_sessions_path()
        if default_colab_sessions.parent.exists():
            cfg.colab_accounts.append(
                ColabAccount(
                    name="default",
                    session_config=str(default_colab_sessions),
                    keyring_account="default",
                    priority=10,
                )
            )
            changed = True
    return cfg, changed


def load_config() -> RouterConfig:
    ensure_dirs()
    with config_lock():
        cfg, changed = _read_config_unlocked()
        if changed:
            _atomic_write_json(CONFIG_PATH, cfg.model_dump())
        return cfg


def save_config(cfg: RouterConfig) -> None:
    ensure_dirs()
    with config_lock():
        _atomic_write_json(CONFIG_PATH, cfg.model_dump())


def update_config(fn: Callable[[RouterConfig], None]) -> RouterConfig:
    """Atomically read-modify-write config.json under an exclusive file lock."""
    ensure_dirs()
    with config_lock():
        cfg, _ = _read_config_unlocked()
        fn(cfg)
        _atomic_write_json(CONFIG_PATH, cfg.model_dump())
        return cfg


def _read_state_unlocked() -> RouterState:
    if STATE_PATH.exists():
        try:
            return RouterState.model_validate(json.loads(STATE_PATH.read_text(encoding="utf-8")))
        except Exception as exc:
            from gpubindr.logging_utils import get_logger

            get_logger("gpubindr.config").warning("Failed loading state.json (resetting): %s", exc)
    return RouterState()


def load_state() -> RouterState:
    ensure_dirs()
    with state_lock():
        return _read_state_unlocked()


def save_state(state: RouterState) -> None:
    ensure_dirs()
    with state_lock():
        _atomic_write_json(STATE_PATH, state.model_dump())


def update_state(fn: Callable[[RouterState], None]) -> RouterState:
    """Atomically read-modify-write state.json under an exclusive flock."""
    ensure_dirs()
    with state_lock():
        st = _read_state_unlocked()
        fn(st)
        _atomic_write_json(STATE_PATH, st.model_dump())
        return st


def find_kaggle_account(cfg: RouterConfig, name: str) -> KaggleAccount | None:
    return next((a for a in cfg.kaggle_accounts if a.name == name), None)


def find_colab_account(cfg: RouterConfig, name: str) -> ColabAccount | None:
    return next((a for a in cfg.colab_accounts if a.name == name), None)


def load_pending_upgrade() -> PendingKaggleUpgrade | None:
    ensure_dirs()
    with file_lock(PENDING_UPGRADE_LOCK_PATH):
        if not PENDING_UPGRADE_PATH.exists():
            return None
        try:
            raw = PENDING_UPGRADE_PATH.read_text(encoding="utf-8").strip()
            if not raw:
                return None
            return PendingKaggleUpgrade.model_validate(json.loads(raw))
        except Exception as exc:
            from gpubindr.logging_utils import get_logger

            get_logger("gpubindr.config").debug("Failed loading pending_upgrade.json: %s", exc)
            return None


def save_pending_upgrade(pending: PendingKaggleUpgrade) -> None:
    ensure_dirs()
    with file_lock(PENDING_UPGRADE_LOCK_PATH):
        _atomic_write_json(PENDING_UPGRADE_PATH, pending.model_dump())


def clear_pending_upgrade() -> PendingKaggleUpgrade | None:
    ensure_dirs()
    with file_lock(PENDING_UPGRADE_LOCK_PATH):
        prev = None
        if PENDING_UPGRADE_PATH.exists():
            try:
                raw = PENDING_UPGRADE_PATH.read_text(encoding="utf-8").strip()
                if raw:
                    prev = PendingKaggleUpgrade.model_validate(json.loads(raw))
            except Exception as exc:
                from gpubindr.logging_utils import get_logger

                get_logger("gpubindr.config").debug("Failed parsing pending_upgrade.json on clear: %s", exc)
            PENDING_UPGRADE_PATH.unlink(missing_ok=True)
        return prev


def cache_key_for(account_name: str, model_key: str) -> str:
    """Return the scoped dataset cache key for an (account, model) pair."""
    return f"{account_name}:{model_key}"


def parse_cache_key(key: str) -> tuple[str | None, str]:
    """Split a cache key into (account_name_or_None, model_key)."""
    if ":" in key:
        acc, model_key = key.split(":", 1)
        return (acc or None), model_key
    return None, key


def get_cached_dataset(
    cfg: RouterConfig,
    account_name: str,
    model_key: str,
    username: str = "",
) -> str | None:
    """Resolve cached Kaggle dataset slug scoped to (account, model).

    Lookup order:
    1. Exact scoped key ``"<account_name>:<model_key>"``.
    2. Legacy unscoped key ``"<model_key>"``, ONLY when dataset owner matches
       ``username`` (prevents attaching account A's private dataset to account B).
    """
    cache = cfg.kaggle_dataset_cache or {}
    scoped = cache.get(cache_key_for(account_name, model_key))
    if scoped:
        return scoped
    legacy = cache.get(model_key)
    if legacy and username and "/" in legacy:
        owner = legacy.split("/", 1)[0].strip().lower()
        if owner == username.strip().lower():
            return legacy
    return None


def resolve_openrouter_api_key(cfg: RouterConfig) -> str:
    env_val = os.environ.get(cfg.openrouter_api_key_env, "").strip()
    if env_val:
        return env_val
    oc_dir = default_opencode_config_dir()
    for p in (oc_dir / "opencode.jsonc", oc_dir / "opencode.json", oc_dir / "config.json"):
        if p.exists():
            try:
                raw = p.read_text(encoding="utf-8").strip()
                data = json.loads(strip_jsonc(raw)) if raw else {}
                or_prov = (data.get("providers") or {}).get("openrouter") or {}
                key = (
                    (or_prov.get("settings") or {}).get("apiKey")
                    or (or_prov.get("options") or {}).get("apiKey")
                    or ""
                )
                if key and not str(key).startswith("{env:"):
                    return str(key).strip()
            except Exception as exc:
                from gpubindr.logging_utils import get_logger

                get_logger("gpubindr.config").debug("Failed reading OpenCode config %s: %s", p, exc)
    return ""
