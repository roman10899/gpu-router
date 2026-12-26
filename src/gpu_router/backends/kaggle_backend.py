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
    CACHE_JOBS_LOCK_PATH,
    CACHE_JOBS_PATH,
    LOGS_DIR,
    ActiveUpstream,
    KaggleAccount,
    PendingStart,
    RouterConfig,
    _atomic_write_json,
    cache_key_for,
    get_cached_dataset,
    update_config,
    update_state,
)
from gpu_router.platform_utils import (
    file_lock,
    find_cli,
    is_pid_alive,
    no_window_kwargs,
    popen_detached,
    rewrite_url_with_doh,
    terminate_pid,
)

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
        encoding="utf-8",
        errors="replace",
        timeout=15,
        **no_window_kwargs(),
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


def ensure_fresh_kaggle_token(account: KaggleAccount, min_ttl_seconds: int = 1800) -> bool:
    """Proactively refresh Kaggle CLI OAuth access_token before expiry.

    Works around an upstream kagglesdk bug where `access_token_has_expired()` checks
    `now - 30m` instead of `now + 30m`, causing a 30-minute auth dead zone every 12h.
    """
    cfg_dir = Path(account.config_dir).expanduser()
    creds_path = cfg_dir / "credentials.json"
    if not creds_path.exists():
        return False
    try:
        from datetime import datetime, timezone

        data = json.loads(creds_path.read_text(encoding="utf-8"))
        exp_raw = data.get("access_token_expiration")
        if not data.get("refresh_token") or not exp_raw:
            return False
        exp = datetime.fromisoformat(str(exp_raw).replace("Z", "+00:00"))
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        remaining = (exp - datetime.now(timezone.utc)).total_seconds()
        if remaining > min_ttl_seconds:
            return False
        script = (
            "from kagglesdk.kaggle_client import KaggleClient\n"
            "from kagglesdk.kaggle_creds import KaggleCredentials\n"
            "with KaggleClient() as client:\n"
            "    creds = KaggleCredentials.load(client)\n"
            "    if creds is not None:\n"
            "        creds.refresh_access_token()\n"
        )
        res = subprocess.run(
            [_kaggle_python(), "-c", script],
            env=_account_env(account),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            **no_window_kwargs(),
        )
        return res.returncode == 0
    except Exception:
        return False


def fetch_account_quota(account: KaggleAccount) -> QuotaInfo:
    try:
        ensure_fresh_kaggle_token(account)
        username = get_account_username(account)
        res = subprocess.run(
            [_kaggle_bin(), "quota", "--format", "json"],
            env=_account_env(account),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
            **no_window_kwargs(),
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
                    encoding="utf-8",
                    errors="replace",
                    timeout=25,
                    **no_window_kwargs(),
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
        proc = popen_detached(
            [_kaggle_bin(), "kernels", "logs", kernel_id, "-f"],
            env=_account_env(account),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    finally:
        log_fh.close()
    pf.write_text(str(proc.pid), encoding="utf-8")
    return log_file


def _kaggle_python() -> str:
    """Locate the Python interpreter belonging to the installed `kaggle` CLI tool."""
    import sys

    kbin = Path(_kaggle_bin())
    if kbin.exists():
        # Direct venv / conda sibling python
        for cand in (kbin.parent / "python.exe", kbin.parent / "python"):
            if cand.exists():
                return str(cand)
        # POSIX shebang (e.g., uv tool / pipx wrapper script; skip Windows PE .exe trampolines)
        if kbin.suffix.lower() != ".exe":
            try:
                first_bytes = kbin.read_bytes()[:256]
                if first_bytes.startswith(b"#!"):
                    first = first_bytes.decode("utf-8", errors="ignore").splitlines()[0]
                    interp = first[2:].strip().split()[0]
                    if Path(interp).exists():
                        return interp
            except Exception:
                pass

    # uv tool / pipx isolated venv locations (especially Windows where ~/.local/bin/*.exe are trampolines)
    tool_candidates: list[Path] = []
    uv_tool_dir = os.environ.get("UV_TOOL_DIR")
    if uv_tool_dir:
        tool_candidates.append(Path(uv_tool_dir) / "kaggle" / "Scripts" / "python.exe")
        tool_candidates.append(Path(uv_tool_dir) / "kaggle" / "bin" / "python")
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            tool_candidates.append(Path(appdata) / "uv" / "tools" / "kaggle" / "Scripts" / "python.exe")
        tool_candidates.append(Path.home() / "pipx" / "venvs" / "kaggle" / "Scripts" / "python.exe")
        tool_candidates.append(Path.home() / ".local" / "share" / "uv" / "tools" / "kaggle" / "Scripts" / "python.exe")
    else:
        xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        tool_candidates.append(xdg_data / "uv" / "tools" / "kaggle" / "bin" / "python")
        tool_candidates.append(xdg_data / "pipx" / "venvs" / "kaggle" / "bin" / "python")
    for cand in tool_candidates:
        if cand.exists():
            return str(cand)

    return sys.executable


def fetch_hf_file_sizes(repo: str, filenames: list[str]) -> dict[str, int]:
    """Fetch exact byte lengths for model files from the HuggingFace API."""
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    r = httpx.get(url, headers={"User-Agent": "gpu-router"}, timeout=20.0, follow_redirects=True)
    r.raise_for_status()
    sizes: dict[str, int] = {}
    want = set(filenames)
    for sib in r.json().get("siblings") or []:
        fn = sib.get("rfilename", "")
        if fn in want:
            sz = int(sib.get("size") or 0)
            if sz > 0:
                sizes[fn] = sz
    missing = [fn for fn in filenames if fn not in sizes]
    if missing:
        raise RuntimeError(f"Could not determine HuggingFace file sizes for: {', '.join(missing)}")
    return sizes


def reserve_dataset_blob_uploads(
    account: KaggleAccount,
    model: ModelProfile,
) -> dict[str, dict[str, object]]:
    """Reserve pre-signed GCS resumable upload slots locally via kagglesdk.

    Only write-only single-file `create_url`s are passed to the private Kaggle kernel;
    Kaggle OAuth credentials and blob `token`s never leave the local machine.
    """
    filenames = [model.filename, *model.extra_files]
    sizes = fetch_hf_file_sizes(model.repo, filenames)
    script = (
        "import json, sys, time\n"
        "from kaggle.api.kaggle_api_extended import KaggleApi\n"
        "from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest, ApiBlobType\n"
        "sizes = json.loads(sys.argv[1])\n"
        "api = KaggleApi(); api.authenticate()\n"
        "out = {}\n"
        "now = int(time.time())\n"
        "with api.build_kaggle_client() as client:\n"
        "    for fn, sz in sizes.items():\n"
        "        req = ApiStartBlobUploadRequest()\n"
        "        req.type = ApiBlobType.DATASET\n"
        "        req.name = fn\n"
        "        req.content_length = int(sz)\n"
        "        req.last_modified_epoch_seconds = now\n"
        "        resp = client.blobs.blob_api_client.start_blob_upload(req)\n"
        "        out[fn] = {'create_url': resp.create_url, 'token': resp.token, 'size': int(sz)}\n"
        "print(json.dumps(out))\n"
    )
    res = subprocess.run(
        [_kaggle_python(), "-c", script, json.dumps(sizes)],
        env=_account_env(account),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        **no_window_kwargs(),
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to reserve Kaggle Dataset uploads:\n{res.stderr or res.stdout}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def finalize_dataset_upload(
    account: KaggleAccount,
    username: str,
    slug: str,
    title: str,
    tokens: list[str],
    subtitle: str = "Cached GGUF weights for gpu-router",
) -> str:
    """Create a private Kaggle Dataset (or new version if slug exists) from uploaded blob tokens."""
    payload = {
        "owner_slug": username,
        "slug": slug,
        "title": title,
        "subtitle": subtitle[:80],
        "tokens": tokens,
    }
    script = (
        "import json, sys\n"
        "from kaggle.api.kaggle_api_extended import KaggleApi\n"
        "from kagglesdk.datasets.types.dataset_api_service import (\n"
        "    ApiCreateDatasetRequest, ApiCreateDatasetVersionRequest,\n"
        "    ApiCreateDatasetVersionRequestBody, ApiDatasetNewFile,\n"
        ")\n"
        "p = json.loads(sys.argv[1])\n"
        "api = KaggleApi(); api.authenticate()\n"
        "files = []\n"
        "for tok in p['tokens']:\n"
        "    f = ApiDatasetNewFile(); f.token = tok; files.append(f)\n"
        "with api.build_kaggle_client() as client:\n"
        "    req = ApiCreateDatasetRequest()\n"
        "    req.owner_slug = p['owner_slug']\n"
        "    req.slug = p['slug']\n"
        "    req.title = p['title']\n"
        "    req.subtitle = p['subtitle']\n"
        "    req.license_name = 'other'\n"
        "    req.is_private = True\n"
        "    req.files = files\n"
        "    resp = client.datasets.dataset_api_client.create_dataset(req)\n"
        "    status = str(getattr(resp, 'status', '') or '')\n"
        "    err = str(getattr(resp, 'error', '') or '')\n"
        "    if err and 'already in use' in err.lower():\n"
        "        vreq = ApiCreateDatasetVersionRequest()\n"
        "        vreq.owner_slug = p['owner_slug']\n"
        "        vreq.dataset_slug = p['slug']\n"
        "        body = ApiCreateDatasetVersionRequestBody()\n"
        "        body.version_notes = 'Updated by gpu-router auto-cache'\n"
        "        body.files = files\n"
        "        vreq.body = body\n"
        "        vresp = client.datasets.dataset_api_client.create_dataset_version(vreq)\n"
        "        vstatus = str(getattr(vresp, 'status', '') or '')\n"
        "        verr = str(getattr(vresp, 'error', '') or '')\n"
        "        if verr or (vstatus and vstatus.lower() != 'ok'):\n"
        "            raise RuntimeError(f'create_dataset_version failed (status={vstatus!r}): {verr}')\n"
        "        print(json.dumps({'ok': True, 'ref': p['owner_slug'] + '/' + p['slug'], 'mode': 'version', 'status': vstatus}))\n"
        "    elif err or (status and status.lower() != 'ok'):\n"
        "        raise RuntimeError(f'create_dataset failed (status={status!r}): {err}')\n"
        "    else:\n"
        "        print(json.dumps({'ok': True, 'ref': p['owner_slug'] + '/' + p['slug'], 'mode': 'create', 'status': status}))\n"
    )
    res = subprocess.run(
        [_kaggle_python(), "-c", script, json.dumps(payload)],
        env=_account_env(account),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        **no_window_kwargs(),
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to finalize Kaggle Dataset:\n{res.stderr or res.stdout}")
    out = json.loads(res.stdout.strip().splitlines()[-1])
    return str(out["ref"])


def _load_cache_jobs_unlocked() -> list[dict]:
    if CACHE_JOBS_PATH.exists():
        try:
            return json.loads(CACHE_JOBS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def save_pending_cache_job(
    account_name: str,
    username: str,
    model_key: str,
    slug: str,
    reserved: dict[str, dict[str, object]],
) -> None:
    """Persist pending blob tokens strictly locally (0600) so proxy/CLI can finalize when uploads finish."""
    CACHE_JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(CACHE_JOBS_LOCK_PATH):
        jobs = [
            j for j in _load_cache_jobs_unlocked()
            if not (j.get("account_name") == account_name and j.get("model_key") == model_key)
        ]
        jobs.append(
            {
                "account_name": account_name,
                "username": username,
                "model_key": model_key,
                "slug": slug,
                "title": slug,
                "created_at": time.time(),
                "files": {fn: {"token": str(info["token"]), "uploaded": False, "failed": False} for fn, info in reserved.items()},
            }
        )
        _atomic_write_json(CACHE_JOBS_PATH, jobs)


def parse_cache_upload_events(log_path: Path) -> dict[str, dict]:
    """Parse all GPU_ROUTER_CACHE_UPLOADED events from a kernel log."""
    if not log_path.exists():
        return {}
    events: dict[str, dict] = {}
    try:
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        for raw in re.findall(
            r"=== GPU_ROUTER_CACHE_UPLOADED ===\s*(\{.*?\})\s*=== END_GPU_ROUTER_CACHE_UPLOADED ===",
            txt,
            re.S,
        ):
            ev = json.loads(raw)
            fn = str(ev.get("file", ""))
            if fn:
                events[fn] = ev
    except Exception:
        pass
    return events


def _check_dataset_ready(account: KaggleAccount, dataset_ref: str) -> str:
    """Return lowercase dataset status string ('ready', 'pending', 'error', etc.) or '' if unavailable."""
    try:
        res = subprocess.run(
            [_kaggle_bin(), "datasets", "status", dataset_ref],
            env=_account_env(account),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            **no_window_kwargs(),
        )
        if res.returncode == 0:
            return res.stdout.strip().lower()
    except Exception:
        pass
    return ""


def process_pending_cache_jobs(cfg: RouterConfig | None = None) -> list[str]:
    """Check kernel logs for completed GCS uploads, finalize private datasets, and link once ready."""
    from gpu_router.config import find_kaggle_account, load_config

    cur_cfg = cfg or load_config()
    if not CACHE_JOBS_PATH.exists():
        return []
    finalized: list[str] = []
    with file_lock(CACHE_JOBS_LOCK_PATH):
        jobs = _load_cache_jobs_unlocked()
        if not jobs:
            return []
        remaining: list[dict] = []
        changed = False
        for job in jobs:
            acc_name = str(job.get("account_name", ""))
            model_key = str(job.get("model_key", ""))
            username = str(job.get("username", ""))
            slug = str(job.get("slug", ""))
            state = str(job.get("state", "uploading"))
            acc = find_kaggle_account(cur_cfg, acc_name)
            if not acc:
                changed = True
                continue

            # Only link in config.json after Kaggle reports `ready` (avoids saving 403/failed refs!)
            if state == "verifying":
                ref = str(job.get("ref") or f"{username}/{slug}")
                ensure_fresh_kaggle_token(acc)
                ds_st = _check_dataset_ready(acc, ref)
                if "ready" in ds_st:
                    ck = cache_key_for(acc_name, model_key)
                    update_config(
                        lambda latest, _ck=ck, _ref=ref: latest.kaggle_dataset_cache.__setitem__(_ck, _ref)
                    )
                    print(f"[cache-auto] Verified READY & linked [{acc_name}] {model_key} -> {ref} (private)", flush=True)
                    finalized.append(ref)
                    changed = True
                    continue
                if "error" in ds_st:
                    print(f"[cache-auto] Kaggle rejected dataset {ref} (status={ds_st}); not linking.", flush=True)
                    changed = True
                    continue
                if time.time() - float(job.get("finalized_at", job.get("created_at", 0))) > 1200:
                    print(f"[cache-auto] Dataset {ref} still not ready after 20m (last status={ds_st!r}); not linking.", flush=True)
                    changed = True
                    continue
                remaining.append(job)
                continue

            files = job.get("files") or {}
            log_file = LOGS_DIR / f"kaggle-{acc_name}.log"
            events = parse_cache_upload_events(log_file)
            any_failed = False
            for fn, finfo in files.items():
                ev = events.get(fn)
                if ev:
                    if ev.get("ok"):
                        if not finfo.get("uploaded"):
                            finfo["uploaded"] = True
                            changed = True
                    else:
                        finfo["failed"] = True
                        finfo["error"] = str(ev.get("error", ""))
                        any_failed = True
                        changed = True
            if any_failed:
                print(f"[cache-auto] Aborting job {acc_name}:{model_key} due to upload error.", flush=True)
                changed = True
                continue
            if files and all(f.get("uploaded") for f in files.values()):
                ensure_fresh_kaggle_token(acc)
                tokens = [str(f["token"]) for f in files.values()]
                try:
                    ref = finalize_dataset_upload(acc, username, slug, str(job.get("title", slug)), tokens)
                    job["state"] = "verifying"
                    job["ref"] = ref
                    job["finalized_at"] = time.time()
                    print(f"[cache-auto] Created {ref} — waiting for Kaggle status 'ready' before linking...", flush=True)
                    changed = True
                    remaining.append(job)
                    continue
                except Exception as exc:
                    print(f"[cache-auto] Finalize retry pending for {acc_name}:{model_key}: {exc}", flush=True)
            if time.time() - float(job.get("created_at", 0)) > 6 * 3600:
                changed = True
                continue
            remaining.append(job)
        if changed:
            _atomic_write_json(CACHE_JOBS_PATH, remaining)
    return finalized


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
    cache_upload_urls: dict[str, str] | None = None,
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
        "cache_upload_urls": dict(cache_upload_urls or {}),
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


def _update_pending(
    kernel_id: str,
    phase: str | None = None,
    message: str | None = None,
    run_started_at: float | None = None,
) -> None:
    def _apply(st) -> None:
        if st.pending is None or (kernel_id and st.pending.kernel_id != kernel_id):
            return
        if phase is not None:
            st.pending.phase = phase
        if message is not None:
            st.pending.message = message[:140]
        if run_started_at is not None and st.pending.run_started_at is None:
            st.pending.run_started_at = run_started_at

    update_state(_apply)


def cancel_kaggle_pending_kernel(
    account: KaggleAccount,
    kernel_id: str,
    managed_slug: str = "gpu-router-2t4",
) -> tuple[bool, str]:
    """Delete a queued/pre-ready managed Kaggle kernel so it cannot hang in queue or burn quota.

    Kaggle's public API exposes `POST /api/v1/kernels/cancel-session/{kernel_session_id}`,
    but `push`/`status` do not return `kernel_session_id`. Because `gpu-router` regenerates
    its private managed kernel on every launch, deleting it via `kaggle kernels delete -y`
    is the reliable official CLI way to abort a QUEUED/warming run without opening a browser.
    """
    if not kernel_id or "/" not in kernel_id:
        return False, "No kernel ID to cancel."
    _owner, slug = kernel_id.split("/", 1)
    if managed_slug and slug != managed_slug:
        return False, f"Refusing to delete unmanaged kernel '{kernel_id}' (expected slug '{managed_slug}')."
    try:
        ensure_fresh_kaggle_token(account)
        res = subprocess.run(
            [_kaggle_bin(), "kernels", "delete", "-y", kernel_id],
            env=_account_env(account),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            **no_window_kwargs(),
        )
        if res.returncode == 0:
            return True, f"Deleted queued/pending Kaggle kernel {kernel_id} (quota protected)."
        err = (res.stderr or res.stdout).strip().splitlines()
        detail = err[-1][:120] if err else f"exit {res.returncode}"
        return False, f"Could not delete {kernel_id} ({detail}). Cancel at https://www.kaggle.com/code/{kernel_id}"
    except Exception as exc:
        return False, f"Could not delete {kernel_id} ({exc}). Cancel at https://www.kaggle.com/code/{kernel_id}"


def wait_for_kaggle_ready(
    account: KaggleAccount,
    username: str,
    kernel_id: str,
    model: ModelProfile,
    ctx_val: int,
    timeout_s: int | None = None,
    started_at: float | None = None,
    run_started_at: float | None = None,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    reset_log: bool = False,
    managed_slug: str = "gpu-router-2t4",
) -> ActiveUpstream:
    """Poll an already-pushed Kaggle kernel until GPU_ROUTER_READY appears or it fails/cancels."""
    total_gb = model.vram_gb + model.ram_table_gb
    eff_timeout = timeout_s if timeout_s is not None else (1200 if total_gb > 20.0 else 900)
    log_file = LOGS_DIR / f"kaggle-{account.name}.log"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if reset_log:
        stop_kaggle_log_stream(account.name)
        log_file.write_text("", encoding="utf-8")

    t0 = started_at if started_at and started_at > 0 else time.time()
    queue_timeout_s = 4 * 3600
    last_line = ""
    last_status = ""
    stream_started = False
    keep_stream = False
    try:
        while True:
            now = time.time()
            if run_started_at is not None and (now - run_started_at) >= eff_timeout:
                break
            if run_started_at is None and (now - t0) >= queue_timeout_s:
                raise TimeoutError(
                    f"Kaggle kernel {kernel_id} stayed in QUEUED for {queue_timeout_s // 60}m "
                    f"(no GPU quota was spent)."
                )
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
                _ok, cancel_msg = cancel_kaggle_pending_kernel(account, kernel_id, managed_slug=managed_slug)
                if on_progress:
                    on_progress(cancel_msg)
                raise StartCancelled(cancel_msg)

            if not stream_started:
                ensure_fresh_kaggle_token(account)
                st = subprocess.run(
                    [_kaggle_bin(), "kernels", "status", kernel_id],
                    env=_account_env(account),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                    **no_window_kwargs(),
                ).stdout.strip()
                st_up = st.upper()
                if "QUEUED" in st_up:
                    msg = "Waiting in Kaggle GPU queue (QUEUED)..."
                    if msg != last_status:
                        last_status = msg
                        _update_pending(kernel_id, phase="queued", message=msg)
                        if on_progress:
                            on_progress(msg)
                    if cancel_event:
                        cancel_event.wait(8)
                    else:
                        time.sleep(8)
                    continue
                if any(k in st_up for k in ("ERROR", "CANCEL", "COMPLETE")):
                    tail = "\n".join(read_log_tail(log_file, max_bytes=32768).splitlines()[-30:])
                    raise RuntimeError(f"Kaggle kernel ended ({st}):\n{tail}")
                if "RUNNING" in st_up:
                    if run_started_at is None:
                        run_started_at = time.time()
                    ensure_kaggle_log_stream(account, kernel_id)
                    stream_started = True
                    msg = "Kernel RUNNING — attaching live log stream..."
                    _update_pending(kernel_id, phase="running", message=msg, run_started_at=run_started_at)
                    if on_progress:
                        on_progress(msg)

            txt = read_log_tail(log_file, max_bytes=131072)
            # Ignore transient 400 from logs/stream when kernel just left QUEUED
            if stream_started and "400 Client Error: Bad Request" in txt and "GPU_ROUTER_READY" not in txt:
                st_chk = subprocess.run(
                    [_kaggle_bin(), "kernels", "status", kernel_id],
                    env=_account_env(account),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                    **no_window_kwargs(),
                ).stdout.strip()
                if "QUEUED" in st_chk.upper():
                    stop_kaggle_log_stream(account.name)
                    log_file.write_text("", encoding="utf-8")
                    stream_started = False
                    run_started_at = None
                    _update_pending(kernel_id, phase="queued", message="Waiting in Kaggle GPU queue (QUEUED)...")
                    if cancel_event:
                        cancel_event.wait(8)
                    else:
                        time.sleep(8)
                    continue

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

            if stream_started:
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
                    ensure_fresh_kaggle_token(account)
                    st = subprocess.run(
                        [_kaggle_bin(), "kernels", "status", kernel_id],
                        env=_account_env(account),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=15,
                        **no_window_kwargs(),
                    ).stdout.strip()
                    if any(k in st.upper() for k in ("ERROR", "CANCEL", "COMPLETE")):
                        tail = "\n".join(txt.splitlines()[-30:])
                        raise RuntimeError(f"Kaggle kernel ended ({st}):\n{tail}")
                    ensure_kaggle_log_stream(account, kernel_id)

            lines = [ln.strip() for ln in txt.replace("\r", "\n").splitlines() if ln.strip()]
            if lines and lines[-1] != last_line and "400 Client Error: Bad Request" not in lines[-1]:
                last_line = lines[-1]
                _update_pending(kernel_id, phase="running", message=last_line[:110])
                if on_progress:
                    on_progress(last_line[:110])
            if cancel_event:
                cancel_event.wait(3)
            else:
                time.sleep(3)

        tail = "\n".join(read_log_tail(log_file, max_bytes=32768).splitlines()[-30:])
        raise TimeoutError(f"Kaggle kernel {kernel_id} timed out after {eff_timeout}s of RUNNING:\n{tail}")
    finally:
        if not keep_stream:
            stop_kaggle_log_stream(account.name)


def start_kaggle(
    cfg: RouterConfig,
    account: KaggleAccount,
    model: ModelProfile,
    ctx: int | None = None,
    timeout_s: int | None = None,
    on_progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    cache_auto: bool = False,
) -> ActiveUpstream:
    ctx_val = ctx or model.default_ctx
    ensure_fresh_kaggle_token(account)
    username = get_account_username(account)
    if not username:
        raise RuntimeError(f"Could not determine username for Kaggle account '{account.name}'")

    if cancel_event and cancel_event.is_set():
        raise StartCancelled(f"Cancelled before pushing Kaggle kernel for '{account.name}'.")

    dataset_sources: list[str] = []
    cached_ds = get_cached_dataset(cfg, account.name, model.key, username=username)
    if cached_ds:
        dataset_sources.append(cached_ds)

    cache_upload_urls: dict[str, str] = {}
    if cache_auto and not cached_ds:
        ds_slug = f"gguf-{model.key}"
        if on_progress:
            on_progress(f"Reserving private Kaggle Dataset upload slots ({username}/{ds_slug})...")
        try:
            reserved = reserve_dataset_blob_uploads(account, model)
            cache_upload_urls = {fn: str(info["create_url"]) for fn, info in reserved.items()}
            save_pending_cache_job(account.name, username, model.key, ds_slug, reserved)
            if on_progress:
                on_progress(f"Auto-cache armed for {len(reserved)} file(s) -> {username}/{ds_slug} (private)")
        except Exception as exc:
            if on_progress:
                on_progress(f"Auto-cache reservation skipped ({exc}); continuing normal launch...")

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
            cache_upload_urls=cache_upload_urls,
        )
        if on_progress:
            ds_note = f", cache={cached_ds}" if cached_ds else ""
            on_progress(f"Pushing private kernel {kernel_id} (account={account.name}, model={model.key}{ds_note})...")
        push = subprocess.run(
            [_kaggle_bin(), "kernels", "push", "-p", str(stage), "--accelerator", "NvidiaTeslaT4"],
            env=_account_env(account),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            **no_window_kwargs(),
        )
        if push.returncode != 0:
            raise RuntimeError(f"kaggle kernels push failed:\n{push.stderr or push.stdout}")

    if cancel_event and cancel_event.is_set():
        _ok, cancel_msg = cancel_kaggle_pending_kernel(account, kernel_id, managed_slug=cfg.kaggle_kernel_slug)
        raise StartCancelled(cancel_msg)

    pending = PendingStart(
        provider="kaggle",
        account_name=account.name,
        username=username,
        kernel_id=kernel_id,
        model_key=model.key,
        ctx=ctx_val,
        started_at=time.time(),
        phase="queued",
        message="Pushed — waiting for Kaggle status...",
    )
    update_state(lambda s: setattr(s, "pending", pending))

    try:
        return wait_for_kaggle_ready(
            account=account,
            username=username,
            kernel_id=kernel_id,
            model=model,
            ctx_val=ctx_val,
            timeout_s=timeout_s,
            started_at=pending.started_at,
            on_progress=on_progress,
            cancel_event=cancel_event,
            reset_log=True,
            managed_slug=cfg.kaggle_kernel_slug,
        )
    except Exception:
        update_state(lambda s: setattr(s, "pending", None) if (s.pending and s.pending.kernel_id == kernel_id) else None)
        raise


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
