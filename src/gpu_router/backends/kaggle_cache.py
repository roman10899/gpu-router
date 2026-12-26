"""Private Kaggle Dataset auto-cache management (blob upload, finalization, verification)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import httpx

from gpu_router.catalog import ModelProfile
from gpu_router.config import (
    CACHE_JOBS_LOCK_PATH,
    CACHE_JOBS_PATH,
    LOGS_DIR,
    KaggleAccount,
    RouterConfig,
    _atomic_write_json,
    cache_key_for,
    update_config,
)
from gpu_router.logging_utils import get_logger
from gpu_router.platform_utils import file_lock, no_window_kwargs

log = get_logger("gpu_router.kaggle_cache")


def _kb():
    # Lazy reference preserves test patches targeting gpu_router.backends.kaggle_backend.*
    from gpu_router.backends import kaggle_backend

    return kaggle_backend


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
    """Reserve pre-signed GCS resumable upload slots locally via kagglesdk."""
    kb = _kb()
    filenames = [model.filename, *model.extra_files]
    sizes = kb.fetch_hf_file_sizes(model.repo, filenames)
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
    res = kb.subprocess.run(
        [kb._kaggle_python(), "-c", script, json.dumps(sizes)],
        env=kb._account_env(account),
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
    kb = _kb()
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
    res = kb.subprocess.run(
        [kb._kaggle_python(), "-c", script, json.dumps(payload)],
        env=kb._account_env(account),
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
        except Exception as exc:
            log.warning("Failed reading cache_jobs.json: %s", exc)
    return []


def save_pending_cache_job(
    account_name: str,
    username: str,
    model_key: str,
    slug: str,
    reserved: dict[str, dict[str, object]],
) -> None:
    """Persist pending blob tokens strictly locally so proxy/CLI can finalize when uploads finish."""
    CACHE_JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(CACHE_JOBS_LOCK_PATH):
        jobs = [
            j
            for j in _load_cache_jobs_unlocked()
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
                "files": {
                    fn: {"token": str(info["token"]), "uploaded": False, "failed": False}
                    for fn, info in reserved.items()
                },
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
    except Exception as exc:
        log.debug("Failed parsing cache upload events from %s: %s", log_path, exc)
    return events


def _check_dataset_ready(account: KaggleAccount, dataset_ref: str) -> str:
    """Return lowercase dataset status string ('ready', 'pending', 'error', etc.) or '' if unavailable."""
    kb = _kb()
    try:
        res = kb.subprocess.run(
            [kb._kaggle_bin(), "datasets", "status", dataset_ref],
            env=kb._account_env(account),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            **no_window_kwargs(),
        )
        if res.returncode == 0:
            return res.stdout.strip().lower()
    except Exception as exc:
        log.debug("datasets status check failed for %s: %s", dataset_ref, exc)
    return ""


def process_pending_cache_jobs(cfg: RouterConfig | None = None) -> list[str]:
    """Check kernel logs for completed GCS uploads, finalize private datasets, and link once ready."""
    from gpu_router.config import find_kaggle_account, load_config

    kb = _kb()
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

            if state == "verifying":
                ref = str(job.get("ref") or f"{username}/{slug}")
                kb.ensure_fresh_kaggle_token(acc)
                ds_st = kb._check_dataset_ready(acc, ref)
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
                kb.ensure_fresh_kaggle_token(acc)
                tokens = [str(f["token"]) for f in files.values()]
                try:
                    ref = kb.finalize_dataset_upload(acc, username, slug, str(job.get("title", slug)), tokens)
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
