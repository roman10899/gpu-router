"""Multi-account Kaggle 2x Tesla T4 backend manager."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import httpx

from gpu_router.backends import QuotaInfo
from gpu_router.catalog import ModelProfile
from gpu_router.config import (
    ActiveUpstream,
    KaggleAccount,
    RouterConfig,
    LOGS_DIR,
    get_cached_dataset,
    update_config,
)
from gpu_router.platform_utils import find_cli, is_pid_alive, rewrite_url_with_doh, spawn_detached_kwargs, terminate_pid

REMOTE_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "remote" / "kaggle_server.py"


class StartCancelled(RuntimeError):
    """Raised when Kaggle kernel startup or quota rotation is cancelled by the user."""


def _kaggle_bin() -> str:
    return find_cli("kaggle")


def _account_env(account: KaggleAccount) -> dict[str, str]:
    env = os.environ.copy()
    env["KAGGLE_CONFIG_DIR"] = str(Path(account.config_dir).expanduser())
    return env


def get_account_username(account: KaggleAccount) -> str:
    if account.username:
        return account.username
    cfg_dir = Path(account.config_dir).expanduser()
    kj = cfg_dir / "kaggle.json"
    if kj.exists():
        try:
            d = json.loads(kj.read_text(encoding="utf-8"))
            if d.get("username"):
                return str(d["username"]).strip()
        except Exception:
            pass
    res = subprocess.run(
        [_kaggle_bin(), "config", "view"],
        env=_account_env(account),
        capture_output=True,
        text=True,
        timeout=15,
    )
    for line in (res.stdout + "\n" + res.stderr).splitlines():
        if "username:" in line.lower():
            val = line.split(":", 1)[1].strip()
            if val and val.lower() not in ("none", "null", "-"):
                return val
    return ""


def _parse_hours(val: str) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", val)
    return float(m.group(1)) if m else 0.0


def parse_kaggle_quota_output(stdout: str, account_name: str, username: str = "") -> QuotaInfo:
    """Parse `kaggle quota --format json` output, falling back to table format."""
    text = stdout.strip()
    if text.startswith("["):
        try:
            items = json.loads(text)
            for item in items:
                if str(item.get("resource", "")).upper() == "GPU":
                    return QuotaInfo(
                        provider="kaggle",
                        account=account_name,
                        username=username,
                        used_hours=_parse_hours(str(item.get("used", "0"))),
                        remaining_hours=_parse_hours(str(item.get("remaining", "0"))),
                        total_hours=_parse_hours(str(item.get("total", "0"))),
                        refresh_at=str(item.get("refreshAt", "")),
                        ok=True,
                    )
        except Exception:
            pass

    for line in stdout.splitlines():
        if line.strip().startswith("GPU"):
            parts = line.split()
            if len(parts) >= 5:
                return QuotaInfo(
                    provider="kaggle",
                    account=account_name,
                    username=username,
                    used_hours=_parse_hours(parts[1]),
                    remaining_hours=_parse_hours(parts[2]),
                    total_hours=_parse_hours(parts[3]),
                    refresh_at=parts[4],
                    ok=True,
                )
    return QuotaInfo(
        provider="kaggle",
        account=account_name,
        username=username,
        ok=False,
        error=f"GPU line not found in quota output: {text[:120]}",
    )


def fetch_account_quota(account: KaggleAccount) -> QuotaInfo:
    try:
        username = get_account_username(account)
        res = subprocess.run(
            [_kaggle_bin(), "quota", "--format", "json"],
            env=_account_env(account),
            capture_output=True,
            text=True,
            timeout=25,
        )
        if res.returncode != 0:
            # Older kaggle CLI versions may not support --format json
            err_msg = (res.stderr or res.stdout).strip()
            if "--format" in err_msg or "unrecognized arguments" in err_msg.lower():
                res = subprocess.run(
                    [_kaggle_bin(), "quota"],
                    env=_account_env(account),
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
            if res.returncode != 0:
                err = (res.stderr or res.stdout).strip()[:200]
                return QuotaInfo(provider="kaggle", account=account.name, username=username, ok=False, error=err)

        return parse_kaggle_quota_output(res.stdout, account.name, username=username)
    except Exception as exc:
        return QuotaInfo(provider="kaggle", account=account.name, ok=False, error=str(exc))


def fetch_all_quotas(cfg: RouterConfig) -> list[QuotaInfo]:
    if not cfg.kaggle_accounts:
        return []
    with ThreadPoolExecutor(max_workers=min(len(cfg.kaggle_accounts), 6)) as pool:
        results = list(pool.map(fetch_account_quota, cfg.kaggle_accounts))

    by_name = {q.account: q for q in results}

    def _apply(latest: RouterConfig) -> None:
        for acc in latest.kaggle_accounts:
            q = by_name.get(acc.name)
            if q and q.ok:
                if q.username:
                    acc.username = q.username
                acc.last_remaining_hours = q.remaining_hours
                acc.last_total_hours = q.total_hours
                acc.last_refresh_at = q.refresh_at
                acc.last_error = ""
            elif q:
                acc.last_error = q.error

    updated = update_config(_apply)
    cfg.kaggle_accounts = updated.kaggle_accounts
    return results


def select_best_account(
    cfg: RouterConfig,
    preferred_name: str | None = None,
    exclude_names: set[str] | None = None,
) -> tuple[KaggleAccount | None, QuotaInfo | None]:
    exclude = exclude_names or set()
    now = time.time()
    candidates = [
        acc for acc in cfg.kaggle_accounts
        if acc.enabled and acc.name not in exclude and acc.cooldown_until <= now
    ]
    if preferred_name:
        candidates = [acc for acc in candidates if acc.name == preferred_name]
    if not candidates:
        return None, None

    # Only query the preferred candidate(s) instead of the entire pool
    if preferred_name and len(candidates) == 1:
        q = fetch_account_quota(candidates[0])
        qmap = {q.account: q}
    else:
        quotas = fetch_all_quotas(cfg)
        qmap = {q.account: q for q in quotas}

    eligible: list[tuple[KaggleAccount, QuotaInfo]] = []
    for acc in candidates:
        q = qmap.get(acc.name)
        if q and q.ok and q.remaining_hours >= cfg.min_kaggle_hours:
            eligible.append((acc, q))

    if not eligible:
        return None, None

    if cfg.kaggle_selection_strategy == "most_remaining":
        eligible.sort(key=lambda pair: (-pair[1].remaining_hours, pair[0].priority))
    elif cfg.kaggle_selection_strategy == "soonest_refresh":
        eligible.sort(key=lambda pair: (pair[1].refresh_at or "9999", -pair[1].remaining_hours))
    else:  # priority
        eligible.sort(key=lambda pair: (pair[0].priority, -pair[1].remaining_hours))
    return eligible[0]


def _stream_pid_file(account_name: str) -> Path:
    return LOGS_DIR / f"kaggle-stream-{account_name}.pid"


def read_log_tail(log_path: Path, max_bytes: int = 65536) -> str:
    """Read up to the last `max_bytes` of a UTF-8 log file in O(1) memory."""
    if not log_path.exists():
        return ""
    size = log_path.stat().st_size
    with open(log_path, "rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
        return fh.read().decode("utf-8", errors="replace")


def stop_kaggle_log_stream(account_name: str) -> None:
    pf = _stream_pid_file(account_name)
    if pf.exists():
        try:
            terminate_pid(int(pf.read_text(encoding="utf-8").strip()))
        except Exception:
            pass
        pf.unlink(missing_ok=True)


def ensure_kaggle_log_stream(account: KaggleAccount, kernel_id: str) -> Path:
    """Keep a detached `kaggle kernels logs -f` process alive for live logs & URL rotations."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOGS_DIR / f"kaggle-{account.name}.log"
    pf = _stream_pid_file(account.name)
    if pf.exists():
        try:
            if is_pid_alive(int(pf.read_text(encoding="utf-8").strip())):
                return log_file  # already running
        except Exception:
            pass
        pf.unlink(missing_ok=True)

    log_fh = open(log_file, "a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            [_kaggle_bin(), "kernels", "logs", kernel_id, "-f"],
            env=_account_env(account),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            **spawn_detached_kwargs(),
        )
    finally:
        log_fh.close()
    pf.write_text(str(proc.pid), encoding="utf-8")
    return log_file


def stage_kernel_dir(
    dst_dir: Path,
    username: str,
    slug: str,
    account_name: str,
    model: ModelProfile,
    ctx: int,
    idle_minutes: int,
    max_hours: float,
    dataset_sources: list[str] | None = None,
) -> str:
    kernel_id = f"{username}/{slug}"
    meta = {
        "id": kernel_id,
        "title": slug,
        "code_file": "server.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": list(dataset_sources or []),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (dst_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    remote_cfg = {
        "model_key": model.key,
        "repo": model.repo,
        "filename": model.filename,
        "extra_files": list(model.extra_files),
        "extra_llama_args": list(model.extra_llama_args),
        "alias": model.alias,
        "vram_gb": model.vram_gb,
        "ram_table_gb": model.ram_table_gb,
        "ctx": ctx,
        "idle_minutes": idle_minutes,
        "max_hours": max_hours,
        "account_name": account_name,
    }
    script_src = REMOTE_SCRIPT_PATH.read_text(encoding="utf-8")
    cfg_block = f'CFG_JSON = """\n{json.dumps(remote_cfg, indent=2)}\n"""'
    patched = re.sub(
        r'CFG_JSON\s*=\s*"""[\s\S]*?"""',
        lambda _m: cfg_block,
        script_src,
        count=1,
    )
    (dst_dir / "server.py").write_text(patched, encoding="utf-8")
    return kernel_id


def start_kaggle(
    cfg: RouterConfig,
    account: KaggleAccount,
    model: ModelProfile,
    ctx: int | None = None,
    timeout_s: int = 900,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> ActiveUpstream:
    ctx_val = ctx or model.default_ctx
    username = get_account_username(account)
    if not username:
        raise RuntimeError(f"Could not determine username for Kaggle account '{account.name}'")

    if cancel_event and cancel_event.is_set():
        raise StartCancelled(f"Cancelled before pushing Kaggle kernel for '{account.name}'.")

    dataset_sources: list[str] = []
    cached_ds = get_cached_dataset(cfg, account.name, model.key, username=username)
    if cached_ds:
        dataset_sources.append(cached_ds)

    with tempfile.TemporaryDirectory(prefix="gpu-router-kaggle-") as tmp:
        stage = Path(tmp)
        kernel_id = stage_kernel_dir(
            dst_dir=stage,
            username=username,
            slug=cfg.kaggle_kernel_slug,
            account_name=account.name,
            model=model,
            ctx=ctx_val,
            idle_minutes=cfg.idle_minutes,
            max_hours=cfg.max_session_hours,
            dataset_sources=dataset_sources,
        )
        if on_progress:
            ds_note = f", cache={cached_ds}" if cached_ds else ""
            on_progress(f"Pushing private kernel {kernel_id} (account={account.name}, model={model.key}{ds_note})...")
        push = subprocess.run(
            [_kaggle_bin(), "kernels", "push", "-p", str(stage), "--accelerator", "NvidiaTeslaT4"],
            env=_account_env(account),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if push.returncode != 0:
            raise RuntimeError(f"kaggle kernels push failed:\n{push.stderr or push.stdout}")

    if cancel_event and cancel_event.is_set():
        raise StartCancelled(
            f"Cancelled after pushing {kernel_id} (remote idle auto-stop remains active; "
            f"to stop earlier open https://www.kaggle.com/code/{kernel_id})."
        )

    stop_kaggle_log_stream(account.name)
    log_file = LOGS_DIR / f"kaggle-{account.name}.log"
    log_file.write_text("", encoding="utf-8")
    ensure_kaggle_log_stream(account, kernel_id)

    t0 = time.time()
    last_line = ""
    keep_stream = False
    try:
        while time.time() - t0 < timeout_s:
            if cancel_event and cancel_event.is_set():
                ready_payload = parse_latest_ready_from_log(log_file)
                if ready_payload and ready_payload.get("url") and ready_payload.get("api_key"):
                    stop_kaggle_remote(
                        ActiveUpstream(
                            provider="kaggle",
                            account_name=account.name,
                            username=username,
                            kernel_id=kernel_id,
                            model_key=model.key,
                            model_alias=str(ready_payload.get("model", model.alias)),
                            url=str(ready_payload["url"]).rstrip("/"),
                            api_key=str(ready_payload["api_key"]),
                            ctx=int(ready_payload.get("ctx", ctx_val)),
                        )
                    )
                    raise StartCancelled(f"Cancelled startup of {kernel_id}; remote shutdown sent.")
                raise StartCancelled(
                    f"Cancelled startup of {kernel_id} before tunnel became ready "
                    f"(remote idle auto-stop remains active; cancel manually at https://www.kaggle.com/code/{kernel_id})."
                )

            txt = read_log_tail(log_file, max_bytes=131072)
            m = re.search(r"=== GPU_ROUTER_READY ===\s*(\{.*?\})\s*=== END_GPU_ROUTER_READY ===", txt, re.S)
            if m:
                payload = json.loads(m.group(1))
                upstream = ActiveUpstream(
                    provider="kaggle",
                    account_name=account.name,
                    username=username,
                    kernel_id=kernel_id,
                    model_key=model.key,
                    model_alias=payload["model"],
                    url=payload["url"].rstrip("/"),
                    api_key=payload["api_key"],
                    ctx=int(payload.get("ctx", ctx_val)),
                    started_at=time.time(),
                    is_fallback=False,
                )
                if cancel_event and cancel_event.is_set():
                    stop_kaggle_remote(upstream)
                    raise StartCancelled(f"Cancelled startup of {kernel_id}; remote shutdown sent.")
                keep_stream = True  # Keep live log stream running so URL rotations sync automatically!
                return upstream

            # Fail fast only on real pre-smoke crashes (never false-positive on non-fatal smoke-test output)
            in_smoke = "Smoke #" in txt or "llama-server healthy" in txt
            if "[NbConvertApp] Writing" in txt or (not in_smoke and "Traceback (most recent call last):" in txt):
                tail = "\n".join(txt.splitlines()[-30:])
                raise RuntimeError(f"Kaggle kernel crashed before ready:\n{tail}")

            pf = _stream_pid_file(account.name)
            alive = False
            if pf.exists():
                try:
                    alive = is_pid_alive(int(pf.read_text(encoding="utf-8").strip()))
                except Exception:
                    alive = False
                if not alive:
                    pf.unlink(missing_ok=True)
            if not alive:
                st = subprocess.run(
                    [_kaggle_bin(), "kernels", "status", kernel_id],
                    env=_account_env(account),
                    capture_output=True,
                    text=True,
                    timeout=15,
                ).stdout.strip()
                if any(k in st.upper() for k in ("ERROR", "CANCEL", "COMPLETE")):
                    tail = "\n".join(txt.splitlines()[-30:])
                    raise RuntimeError(f"Kaggle kernel ended ({st}):\n{tail}")
                ensure_kaggle_log_stream(account, kernel_id)

            lines = [ln.strip() for ln in txt.replace("\r", "\n").splitlines() if ln.strip()]
            if lines and lines[-1] != last_line:
                last_line = lines[-1]
                if on_progress:
                    on_progress(last_line[:110])
            if cancel_event:
                cancel_event.wait(3)
            else:
                time.sleep(3)

        tail = "\n".join(read_log_tail(log_file, max_bytes=32768).splitlines()[-30:])
        raise TimeoutError(f"Kaggle kernel {kernel_id} timed out after {timeout_s}s:\n{tail}")
    finally:
        if not keep_stream:
            stop_kaggle_log_stream(account.name)


def stop_kaggle_remote(active: ActiveUpstream) -> bool:
    """Stop detached log stream and send graceful remote shutdown to Kaggle control proxy."""
    if active.account_name:
        stop_kaggle_log_stream(active.account_name)
    if not active.url or not active.api_key:
        return False
    url = f"{active.url.rstrip('/')}/__control/shutdown"
    headers = {"Authorization": f"Bearer {active.api_key}"}
    try:
        r = httpx.post(url, headers=headers, timeout=10.0)
        return r.status_code == 200
    except httpx.ConnectError:
        alt = rewrite_url_with_doh(url)
        if not alt:
            return False
        ip_url, host_hdr, ext = alt
        try:
            with httpx.Client(timeout=10.0) as client:
                req = client.build_request("POST", ip_url, headers={**headers, **host_hdr}, extensions=ext)
                r = client.send(req)
                return r.status_code == 200
        except Exception:
            return False
    except Exception:
        return False


def get_kaggle_remote_status(active: ActiveUpstream) -> dict | None:
    if not active.url or not active.api_key:
        return None
    url = f"{active.url.rstrip('/')}/__control/status"
    headers = {"Authorization": f"Bearer {active.api_key}"}
    try:
        r = httpx.get(url, headers=headers, timeout=5.0)
        if r.status_code == 200:
            return r.json()
    except httpx.ConnectError:
        alt = rewrite_url_with_doh(url)
        if alt:
            ip_url, host_hdr, ext = alt
            try:
                with httpx.Client(timeout=5.0) as client:
                    req = client.build_request("GET", ip_url, headers={**headers, **host_hdr}, extensions=ext)
                    r = client.send(req)
                    if r.status_code == 200:
                        return r.json()
            except Exception:
                pass
    except Exception:
        pass
    return None


def parse_latest_ready_from_log(log_path: Path) -> dict | None:
    """Return the most recent GPU_ROUTER_READY JSON block (tail-reads last 64 KB)."""
    if not log_path.exists():
        return None
    try:
        txt = read_log_tail(log_path, max_bytes=65536)
        matches = re.findall(
            r"=== GPU_ROUTER_READY ===\s*(\{.*?\})\s*=== END_GPU_ROUTER_READY ===",
            txt,
            re.S,
        )
        if matches:
            return json.loads(matches[-1])
    except Exception:
        pass
    return None


def sync_active_kaggle_url(active: ActiveUpstream) -> ActiveUpstream | None:
    """Check if the active Kaggle kernel rotated its cloudflared URL and return updated upstream."""
    if active.provider != "kaggle" or not active.account_name:
        return None
    log_file = LOGS_DIR / f"kaggle-{active.account_name}.log"
    payload = parse_latest_ready_from_log(log_file)
    if not payload:
        return None
    new_url = str(payload.get("url", "")).rstrip("/")
    new_key = str(payload.get("api_key", ""))
    if new_url and (new_url != active.url or (new_key and new_key != active.api_key)):
        updated = active.model_copy(
            update={"url": new_url, "api_key": new_key or active.api_key}
        )
        return updated
    return None
