#!/usr/bin/env python3
"""
Self-contained Kaggle 2x Tesla T4 LLM server for gpu-router.
Uses ONLY Python stdlib (zero pip install delay on Kaggle).

Features:
- Prebuilt llama.cpp b13710 (CUDA 12.8) with automatic sm_75 source-build fallback
- Multi-shard model support (e.g., Qwen4-35B-A3B n-gram table on CPU RAM)
- Safe llama-server flag probing against `--help`
- Live tailing of llama-server.log during startup
- Text + OpenAI JSON tool-call smoke test
- Lightweight control reverse-proxy behind Cloudflare Quick Tunnel:
    - Full SSE streaming proxy to llama-server (:8080)
    - Bearer-protected GET  /__control/status
    - Bearer-protected POST /__control/shutdown  (instant stop from CLI!)
    - Automatic idle shutdown after IDLE_MINUTES
"""

from __future__ import annotations

import hmac
import http.client
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# === CONFIG (gpu-router patches this JSON block before pushing) ===
CFG_JSON = """
{
  "model_key": "qwen3-coder-30b",
  "repo": "mradermacher/Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated-GGUF",
  "filename": "Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated.Q4_K_M.gguf",
  "extra_files": [],
  "extra_llama_args": [],
  "alias": "qwen3-coder-30b-a3b-uncensored",
  "vram_gb": 17.28,
  "ram_table_gb": 0.0,
  "ctx": 32768,
  "idle_minutes": 120,
  "max_hours": 11.5,
  "account_name": "default"
}
"""
# === END CONFIG ===

CFG = json.loads(CFG_JSON)

LLAMA_RELEASE_TAG = "b13710"
LLAMA_BASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}"
LLAMA_BIN_TGZ = f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CUDART_TGZ = f"cudart-llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)

LLAMA_PORT = 8080
CONTROL_PORT = 8081

# Shared runtime state for the control proxy
_STATE_LOCK = threading.Lock()
_SHUTDOWN_EVENT = threading.Event()
_RUNTIME = {
    "started_at": time.time(),
    "last_request_at": time.time(),
    "request_count": 0,
    "active_requests": 0,
    "api_key": "",
    "shutdown_reason": "",
    "smoke_tps": 0.0,
    "tool_call_ok": False,
    "cache_upload_status": {},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, text=True, **kwargs)


def pick_workdir(min_free_gb: float) -> Path:
    candidates = [Path("/tmp/llm-work"), Path("/kaggle/temp/llm-work"), Path("/kaggle/working/llm-work")]
    best_path = None
    best_free = 0.0
    for p in candidates:
        probe = p.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free_gb = shutil.disk_usage(probe).free / (1024**3)
        log(f"Disk {probe}: {free_gb:.1f} GiB free")
        if free_gb > best_free:
            best_free = free_gb
            best_path = p
    if best_path is None or best_free < min_free_gb:
        raise RuntimeError(f"Not enough disk space: {best_free:.1f} GiB < {min_free_gb:.1f} GiB")
    best_path.mkdir(parents=True, exist_ok=True)
    log(f"Using workdir: {best_path}")
    return best_path


def get_gpu_info() -> tuple[int, int, list[str]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    driver_major = 0
    if lines:
        m = re.search(r"(\d+)\.\d+", lines[0].split(",")[-1])
        if m:
            driver_major = int(m.group(1))
    return len(lines), driver_major, lines


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    log(f"Downloading {dst.name} ...")
    t0 = time.time()
    aria = shutil.which("aria2c")
    if aria:
        run_cmd(
            [
                aria, "-x", "16", "-s", "16", "-k", "1M",
                "--file-allocation=none", "--allow-overwrite=true",
                "--continue=true", "--summary-interval=0",
                "--console-log-level=warn", "--max-tries=5", "--retry-wait=3",
                "-d", str(tmp.parent), "-o", tmp.name, url,
            ]
        )
    else:
        run_cmd(
            [
                "curl", "-fSLsS", "--retry", "5", "--retry-delay", "3",
                "-C", "-", "-o", str(tmp), url,
            ]
        )
    tmp.replace(dst)
    sz = dst.stat().st_size / (1024**3)
    dt = max(time.time() - t0, 0.1)
    log(f"Downloaded {dst.name} ({sz:.2f} GiB, {sz * 1024 / dt:.0f} MB/s)")


def find_llama_server(search_dir: Path) -> Path | None:
    for p in search_dir.rglob("llama-server"):
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def make_llama_env(llama_bin: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_dirs = {str(llama_bin.parent)}
    for so in llama_bin.parent.parent.rglob("*.so*"):
        lib_dirs.add(str(so.parent))
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + (f":{existing}" if existing else "")
    return env


def test_llama_binary(llama_bin: Path) -> tuple[bool, str]:
    env = make_llama_env(llama_bin)
    try:
        res = subprocess.run([str(llama_bin), "--version"], env=env, capture_output=True, text=True, timeout=20)
        if res.returncode != 0:
            return False, (res.stdout + "\n" + res.stderr).strip()
        dev = subprocess.run([str(llama_bin), "--list-devices"], env=env, capture_output=True, text=True, timeout=20)
        dev_out = (dev.stdout + "\n" + dev.stderr).strip()
        if "CUDA" not in dev_out.upper():
            return False, f"No CUDA devices:\n{dev_out}"
        return True, dev_out
    except Exception as exc:
        return False, str(exc)


def install_llama_server(workdir: Path, driver_major: int) -> Path:
    llama_dir = workdir / "llama"
    llama_dir.mkdir(parents=True, exist_ok=True)
    cached = find_llama_server(llama_dir)
    if cached:
        ok, _ = test_llama_binary(cached)
        if ok:
            log(f"Reusing cached llama-server: {cached}")
            return cached

    if driver_major >= 570:
        log(f"Driver {driver_major} >= 570: downloading prebuilt llama.cpp {LLAMA_RELEASE_TAG} (CUDA 12.8)")
        try:
            bin_tgz = workdir / LLAMA_BIN_TGZ
            crt_tgz = workdir / LLAMA_CUDART_TGZ
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_bin = pool.submit(download_file, f"{LLAMA_BASE_URL}/{LLAMA_BIN_TGZ}", bin_tgz)
                f_crt = pool.submit(download_file, f"{LLAMA_BASE_URL}/{LLAMA_CUDART_TGZ}", crt_tgz)
                f_bin.result()
                f_crt.result()
            run_cmd(["tar", "-xzf", str(bin_tgz), "-C", str(llama_dir)])
            run_cmd(["tar", "-xzf", str(crt_tgz), "-C", str(llama_dir)])
            bin_tgz.unlink(missing_ok=True)
            crt_tgz.unlink(missing_ok=True)
            srv = find_llama_server(llama_dir)
            if srv:
                ok, info = test_llama_binary(srv)
                if ok:
                    log(f"Prebuilt llama-server OK:\n{info}")
                    return srv
                log(f"Prebuilt check failed, falling back to build:\n{info}")
        except Exception as exc:
            log(f"Prebuilt download failed ({exc}); falling back to source build")
    else:
        log(f"Driver {driver_major} < 570: building llama.cpp for sm_75")

    src_dir = workdir / "llama.cpp"
    if not (src_dir / "CMakeLists.txt").exists():
        shutil.rmtree(src_dir, ignore_errors=True)
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(src_dir)])
    env = os.environ.copy()
    env["PATH"] = f"/usr/local/cuda/bin:{env.get('PATH', '')}"
    run_cmd(
        [
            "cmake", "-S", str(src_dir), "-B", str(src_dir / "build"),
            "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        ],
        env=env,
    )
    run_cmd(["cmake", "--build", str(src_dir / "build"), "--target", "llama-server", "-j", str(os.cpu_count() or 4)], env=env)
    srv = find_llama_server(src_dir / "build")
    if not srv:
        raise RuntimeError("llama-server not found after build")
    ok, info = test_llama_binary(srv)
    if not ok:
        raise RuntimeError(f"Built llama-server failed CUDA check:\n{info}")
    log(f"Built llama-server OK:\n{info}")
    return srv


def _find_in_kaggle_input(filename: str) -> Path | None:
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    for match in root.rglob(filename):
        if match.is_file() and match.stat().st_size > 100 * 1024 * 1024:
            return match
    return None


def _emit_cache_event(filename: str, ok: bool, error: str = "", elapsed_s: float = 0.0) -> None:
    payload = {"file": filename, "ok": ok, "error": error[:300], "elapsed_s": round(elapsed_s, 1)}
    print("", flush=True)
    print("=== GPU_ROUTER_CACHE_UPLOADED ===", flush=True)
    print(json.dumps(payload), flush=True)
    print("=== END_GPU_ROUTER_CACHE_UPLOADED ===", flush=True)


def _upload_one_to_presigned_url(file_path: Path, upload_url: str, event_key: str = "") -> None:
    fn = event_key or file_path.name
    size = file_path.stat().st_size
    if size <= 0:
        raise RuntimeError(f"Empty file: {fn}")
    log(f"[cache-upload] Starting background upload of {fn} ({size / (1024**3):.2f} GiB) -> private Kaggle Dataset...")
    with _STATE_LOCK:
        _RUNTIME["cache_upload_status"][fn] = "uploading"
    t0 = time.time()
    # Pass URL via curl stdin config (-K -) so pre-signed query params never appear in argv/ps
    escaped_url = upload_url.replace("\\", "\\\\").replace('"', '\\"')
    curl_cfg = f'url = "{escaped_url}"\n'
    res = subprocess.run(
        [
            "curl", "-fSLsS", "--retry", "3", "--retry-delay", "5", "--max-time", "3600",
            "-X", "PUT",
            "-H", f"Content-Length: {size}",
            "-T", str(file_path),
            "-K", "-",
        ],
        input=curl_cfg,
        text=True,
        capture_output=True,
    )
    dt = max(time.time() - t0, 0.1)
    if res.returncode != 0:
        # Never print raw URL; log only curl exit code and sanitized stderr tail
        err = re.sub(r"https?://\S+", "<redacted-url>", (res.stderr or "").strip())[-200:]
        with _STATE_LOCK:
            _RUNTIME["cache_upload_status"][fn] = f"failed:rc={res.returncode}"
        log(f"[cache-upload] FAILED {fn} after {dt:.1f}s (rc={res.returncode}): {err}")
        _emit_cache_event(fn, ok=False, error=f"rc={res.returncode} {err}", elapsed_s=dt)
        return
    mb_s = (size / (1024**2)) / dt
    with _STATE_LOCK:
        _RUNTIME["cache_upload_status"][fn] = "done"
    log(f"[cache-upload] DONE {fn} ({size / (1024**3):.2f} GiB in {dt:.1f}s, {mb_s:.0f} MB/s)")
    _emit_cache_event(fn, ok=True, elapsed_s=dt)


def start_cache_uploads(workdir: Path) -> threading.Thread | None:
    """Upload newly downloaded GGUF files to pre-signed GCS URLs in the background."""
    upload_urls = CFG.get("cache_upload_urls") or {}
    if not upload_urls:
        return None
    models_dir = workdir / "models"
    tasks: list[tuple[Path, str, str]] = []
    for fn, url in upload_urls.items():
        if not url:
            continue
        p = models_dir / fn
        if not p.exists():
            continue
        if p.is_symlink():
            log(f"[cache-upload] Skipping {fn} (already mounted from /kaggle/input/)")
            with _STATE_LOCK:
                _RUNTIME["cache_upload_status"][fn] = "skipped_cached"
            continue
        tasks.append((p, url, fn))
    if not tasks:
        return None

    def _runner() -> None:
        for p, url, fn in tasks:
            try:
                _upload_one_to_presigned_url(p, url, event_key=fn)
            except Exception as exc:
                err = re.sub(r"https?://\S+", "<redacted-url>", str(exc))[:200]
                with _STATE_LOCK:
                    _RUNTIME["cache_upload_status"][fn] = f"failed:{err}"
                log(f"[cache-upload] ERROR {fn}: {err}")
                _emit_cache_event(fn, ok=False, error=err)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    return t


def download_model_files(workdir: Path) -> Path:
    models_dir = workdir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    repo = CFG["repo"]
    all_files = [CFG["filename"], *CFG.get("extra_files", [])]
    main_path = models_dir / CFG["filename"]
    to_download: list[tuple[str, Path]] = []
    for fn in all_files:
        dst = models_dir / fn
        if dst.exists() and dst.stat().st_size > 100 * 1024 * 1024:
            log(f"Cached model file: {fn} ({dst.stat().st_size / (1024**3):.2f} GiB)")
            continue
        # Zero-download fast path: check attached private Kaggle Datasets (/kaggle/input/*)
        cached_input = _find_in_kaggle_input(fn)
        if cached_input is not None:
            dst.unlink(missing_ok=True)
            os.symlink(cached_input, dst)
            log(f"Mounted from Kaggle Dataset (0s download!): {cached_input} ({cached_input.stat().st_size / (1024**3):.2f} GiB)")
            continue
        to_download.append((fn, dst))
    if to_download:
        with ThreadPoolExecutor(max_workers=min(len(to_download), 4)) as pool:
            futs = [
                (fn, dst, pool.submit(download_file, f"https://huggingface.co/{repo}/resolve/main/{fn}", dst))
                for fn, dst in to_download
            ]
            for fn, dst, fut in futs:
                fut.result()
                log(f"Ready {fn}: {dst.stat().st_size / (1024**3):.2f} GiB")
    return main_path


def filter_supported_args(args: list[str], help_text: str) -> list[str]:
    """Keep only extra CLI flags supported by this llama-server build (token-boundary match)."""
    out: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok.startswith("-"):
            pat = re.compile(rf"(?<![\w-]){re.escape(tok)}(?![\w-])")
            if pat.search(help_text):
                out.append(tok)
                if i + 1 < len(args) and not args[i + 1].startswith("-"):
                    out.append(args[i + 1])
                    i += 1
            else:
                log(f"Skipping unsupported llama-server flag: {tok}")
                if i + 1 < len(args) and not args[i + 1].startswith("-"):
                    i += 1
        i += 1
    return out


def install_cloudflared(workdir: Path) -> Path:
    cf = workdir / "cloudflared"
    if not cf.exists():
        download_file(CLOUDFLARED_URL, cf)
        cf.chmod(0o755)
    return cf


def wait_for_llama(proc: subprocess.Popen, log_path: Path, timeout_s: int = 360) -> None:
    t0 = time.time()
    last_pos = 0
    while time.time() - t0 < timeout_s:
        if log_path.exists():
            try:
                content = log_path.read_text(encoding="utf-8", errors="replace")
                if len(content) > last_pos:
                    chunk = content[last_pos:].strip()
                    last_pos = len(content)
                    for ln in chunk.splitlines()[-8:]:
                        if ln.strip():
                            log(f"[llama] {ln.strip()[:160]}")
            except Exception:
                pass

        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=3) as resp:
                if resp.status == 200:
                    log(f"llama-server healthy in {time.time() - t0:.1f}s")
                    return
        except Exception:
            pass
        time.sleep(3)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
    raise RuntimeError(f"llama-server timed out after {timeout_s}s:\n{tail}")


def redact_cmd(cmd: list[str]) -> str:
    """Render a command line for logs with any --api-key value masked."""
    masked = list(cmd)
    for i, tok in enumerate(masked):
        if tok == "--api-key" and i + 1 < len(masked):
            masked[i + 1] = "***"
    return " ".join(masked)


def warmup_llama(api_key: str, model_alias: str, llama_log: Path | None = None) -> None:
    """Fast 8-token warmup (absorbs first-prompt CUDA JIT + lazy n-gram table fault-in)."""
    base = f"http://127.0.0.1:{LLAMA_PORT}"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    try:
        payload = json.dumps(
            {
                "model": model_alias,
                "messages": [{"role": "user", "content": "OK"}],
                "max_tokens": 8,
                "temperature": 0.0,
            }
        ).encode()
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=payload, headers=headers)
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read().decode())
        dt = max(time.time() - t0, 0.01)
        text = (data["choices"][0]["message"].get("content") or "").strip()
        log(f"Smoke #1 warmup OK ({dt:.1f}s incl. CUDA JIT): {text!r}")
    except Exception as exc:
        log(f"Smoke #1 warmup WARN: {exc}")
        if llama_log and llama_log.exists():
            log("[llama tail]\n" + llama_log.read_text(encoding="utf-8", errors="replace")[-1200:])


def smoke_probes_background(api_key: str, model_alias: str) -> None:
    """Run speed & tool-call probes asynchronously AFTER emit_ready (skipped if user is active)."""
    with _STATE_LOCK:
        if _RUNTIME["active_requests"] > 0 or _RUNTIME["request_count"] > 0:
            return
    base = f"http://127.0.0.1:{LLAMA_PORT}"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    # 1b. Post-warmup decode throughput probe (accurate tok/s)
    try:
        spd_payload = json.dumps(
            {
                "model": model_alias,
                "messages": [{"role": "user", "content": "List numbers 1 to 20 separated by spaces."}],
                "max_tokens": 48,
                "temperature": 0.0,
            }
        ).encode()
        sreq = urllib.request.Request(f"{base}/v1/chat/completions", data=spd_payload, headers=headers)
        t0 = time.time()
        with urllib.request.urlopen(sreq, timeout=90) as resp:
            sdata = json.loads(resp.read().decode())
        dt = max(time.time() - t0, 0.01)
        toks = sdata.get("usage", {}).get("completion_tokens", 0)
        timings = sdata.get("timings") or {}
        pred_tps = timings.get("predicted_per_second")
        tps = float(pred_tps) if pred_tps else (toks / dt if toks else 0.0)
        _RUNTIME["smoke_tps"] = round(tps, 1)
        log(f"Smoke #1b speed OK (decode={tps:.1f} tok/s, {toks} toks in {dt:.2f}s)")
    except Exception as exc:
        log(f"Smoke #1b speed WARN: {exc}")

    with _STATE_LOCK:
        if _RUNTIME["active_requests"] > 0 or _RUNTIME["request_count"] > 0:
            return

    # 2. Tool-call JSON smoke test (critical for OpenCode)
    try:
        tool_payload = json.dumps(
            {
                "model": model_alias,
                "messages": [{"role": "user", "content": "Read the file README.md using the read_file tool."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a file from disk",
                            "parameters": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": 128,
                "temperature": 0.0,
            }
        ).encode()
        treq = urllib.request.Request(f"{base}/v1/chat/completions", data=tool_payload, headers=headers)
        with urllib.request.urlopen(treq, timeout=90) as resp:
            tdata = json.loads(resp.read().decode())
        tcalls = tdata["choices"][0]["message"].get("tool_calls") or []
        ok = len(tcalls) > 0 and tcalls[0].get("function", {}).get("name") == "read_file"
        _RUNTIME["tool_call_ok"] = ok
        log(f"Smoke #2 tool-call {'OK' if ok else 'WARN (no tool_call returned)'}: {tcalls[:1]}")
    except Exception as exc:
        _RUNTIME["tool_call_ok"] = False
        log(f"Smoke #2 tool-call WARN: {exc}")


def smoke_tests(api_key: str, model_alias: str, llama_log: Path | None = None) -> None:
    """Non-fatal startup smoke tests: warmup + speed & tool-calling probes."""
    warmup_llama(api_key, model_alias, llama_log=llama_log)
    smoke_probes_background(api_key, model_alias)


class ControlProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        return  # quiet access logs

    def _authorized(self) -> bool:
        expected = _RUNTIME["api_key"]
        auth = self.headers.get("Authorization", "")
        return bool(expected) and hmac.compare_digest(auth, f"Bearer {expected}")

    def _send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle_control(self) -> bool:
        if self.path == "/__control/status" and self.command == "GET":
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return True
            now = time.time()
            with _STATE_LOCK:
                idle_s = max(0.0, now - _RUNTIME["last_request_at"])
                idle_limit_s = CFG["idle_minutes"] * 60
                req_count = _RUNTIME["request_count"]
                active = _RUNTIME["active_requests"]
            idle_rem = round(max(0.0, idle_limit_s - idle_s), 1) if idle_limit_s > 0 else None
            try:
                _, _, gpu_lines = get_gpu_info()
            except Exception:
                gpu_lines = []
            self._send_json(
                200,
                {
                    "ok": True,
                    "account": CFG.get("account_name", ""),
                    "model_key": CFG["model_key"],
                    "model": CFG["alias"],
                    "ctx": CFG["ctx"],
                    "uptime_s": round(now - _RUNTIME["started_at"], 1),
                    "idle_s": round(idle_s, 1),
                    "idle_remaining_s": idle_rem,
                    "idle_disabled": idle_limit_s <= 0,
                    "request_count": req_count,
                    "active_requests": active,
                    "smoke_tps": _RUNTIME["smoke_tps"],
                    "tool_call_ok": _RUNTIME["tool_call_ok"],
                    "cache_upload_status": dict(_RUNTIME["cache_upload_status"]),
                    "gpus": gpu_lines,
                },
            )
            return True

        if self.path == "/__control/shutdown" and self.command == "POST":
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return True
            log("Received remote POST /__control/shutdown -- stopping Kaggle session now!")
            _RUNTIME["shutdown_reason"] = "remote_shutdown"
            self._send_json(200, {"ok": True, "status": "shutting_down"})
            _SHUTDOWN_EVENT.set()
            return True

        return False

    def _forward(self) -> None:
        if self._handle_control():
            return

        is_inference = self.path.startswith("/v1/chat") or self.path.startswith("/v1/completions") or self.path.startswith("/v1/messages")
        if is_inference:
            with _STATE_LOCK:
                _RUNTIME["last_request_at"] = time.time()
                _RUNTIME["request_count"] += 1
                _RUNTIME["active_requests"] += 1

        content_len = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(content_len) if content_len > 0 else None

        fwd_headers = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in ("host", "connection", "transfer-encoding", "keep-alive", "content-length"):
                continue
            fwd_headers[k] = v
        if body is not None:
            fwd_headers["Content-Length"] = str(len(body))

        conn = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=300)
        try:
            conn.request(self.command, self.path, body=body, headers=fwd_headers)
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason)
            is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
            for hk, hv in resp.getheaders():
                hkl = hk.lower()
                if hkl in ("transfer-encoding", "connection", "keep-alive"):
                    continue
                self.send_header(hk, hv)
            if is_sse:
                self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()

            while True:
                chunk = resp.read1(8192) if hasattr(resp, "read1") else resp.read(4096)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
                if is_inference:
                    with _STATE_LOCK:
                        _RUNTIME["last_request_at"] = time.time()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                self._send_json(502, {"error": f"llama-server proxy error: {exc}"})
            except Exception:
                pass
        finally:
            conn.close()
            if is_inference:
                with _STATE_LOCK:
                    _RUNTIME["active_requests"] = max(0, _RUNTIME["active_requests"] - 1)

    def do_GET(self) -> None:
        self._forward()

    def do_POST(self) -> None:
        self._forward()

    def do_OPTIONS(self) -> None:
        self._forward()


def start_tunnel(cf_bin: Path, log_path: Path, timeout_s: int = 90) -> tuple[subprocess.Popen, str]:
    log_path.write_text("", encoding="utf-8")
    f = open(log_path, "w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            [str(cf_bin), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{CONTROL_PORT}"],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    finally:
        f.close()
    pattern = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            txt = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"cloudflared exited early (rc={proc.returncode}):\n{txt}")
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        m = pattern.search(txt)
        if m:
            return proc, m.group(0)
        time.sleep(1)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    raise RuntimeError("cloudflared URL not found")


def emit_ready(url: str, api_key: str) -> None:
    payload = {
        "provider": "kaggle",
        "account": CFG.get("account_name", ""),
        "model_key": CFG["model_key"],
        "model": CFG["alias"],
        "ctx": CFG["ctx"],
        "url": url,
        "openai_base_url": f"{url}/v1",
        "api_key": api_key,
        "smoke_tps": _RUNTIME["smoke_tps"],
        "tool_call_ok": _RUNTIME["tool_call_ok"],
        "idle_minutes": CFG["idle_minutes"],
    }
    print("", flush=True)
    print("=== GPU_ROUTER_READY ===", flush=True)
    print(json.dumps(payload), flush=True)
    print("=== END_GPU_ROUTER_READY ===", flush=True)
    print("", flush=True)


def main() -> None:
    log(f"gpu-router Kaggle server starting: account={CFG.get('account_name')} model={CFG['model_key']} ({CFG['alias']}) ctx={CFG['ctx']}")
    gpu_count, driver_major, gpu_lines = get_gpu_info()
    for i, ln in enumerate(gpu_lines):
        log(f"GPU {i}: {ln}")
    if gpu_count == 0:
        raise RuntimeError("No NVIDIA GPU detected (check machine_shape=NvidiaTeslaT4)")

    need_disk = float(CFG["vram_gb"]) + float(CFG.get("ram_table_gb", 0.0)) + 5.0
    workdir = pick_workdir(need_disk)

    # Fetch llama.cpp, model weights, and cloudflared IN PARALLEL
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_llama = pool.submit(install_llama_server, workdir, driver_major)
        f_model = pool.submit(download_model_files, workdir)
        f_cf = pool.submit(install_cloudflared, workdir)
        llama_bin = f_llama.result()
        model_path = f_model.result()
        cf_bin = f_cf.result()

    help_res = subprocess.run(
        [str(llama_bin), "--help"],
        env=make_llama_env(llama_bin),
        capture_output=True,
        text=True,
        timeout=20,
    )
    help_text = help_res.stdout + "\n" + help_res.stderr

    # Start background upload to private Kaggle Dataset IN PARALLEL with llama-server loading
    start_cache_uploads(workdir)

    api_key = f"sk-kr-{secrets.token_urlsafe(18)}"
    _RUNTIME["api_key"] = api_key
    llama_log = workdir / "llama-server.log"
    cf_log = workdir / "cloudflared.log"

    cmd = [
        str(llama_bin),
        "-m", str(model_path),
        "--alias", CFG["alias"],
        "--host", "127.0.0.1",
        "--port", str(LLAMA_PORT),
        "--api-key", api_key,
        "-ngl", "99",
        "-np", "1",
        "-c", str(CFG["ctx"]),
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "2048",
        "-ub", "512",
        "--jinja",
    ]
    if gpu_count >= 2:
        cmd += ["--split-mode", "layer", "--tensor-split", ",".join(["1"] * gpu_count)]
    if "--flash-attn" in help_text or "-fa " in help_text:
        cmd += ["-fa", "auto" if "[on|off|auto]" in help_text else "on"]
    extra_args = CFG.get("extra_llama_args") or []
    if extra_args:
        cmd += filter_supported_args(list(extra_args), help_text)

    log(f"Launching llama-server: {redact_cmd(cmd)}")
    llama_f = open(llama_log, "w", encoding="utf-8")
    try:
        llama_proc = subprocess.Popen(cmd, env=make_llama_env(llama_bin), stdout=llama_f, stderr=subprocess.STDOUT)
    finally:
        llama_f.close()

    httpd = ThreadingHTTPServer(("127.0.0.1", CONTROL_PORT), ControlProxyHandler)
    httpd_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    httpd_thread.start()

    cf_proc = None
    try:
        # Start Cloudflare Quick Tunnel IN PARALLEL with llama-server loading
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_wait = pool.submit(wait_for_llama, llama_proc, llama_log, 360)
            f_tun = pool.submit(start_tunnel, cf_bin, cf_log)
            f_wait.result()
            cf_proc, tunnel_url = f_tun.result()
        warmup_llama(api_key, CFG["alias"], llama_log=llama_log)
        _RUNTIME["last_request_at"] = time.time()
        emit_ready(tunnel_url, api_key)
        # Run speed & tool-call probes asynchronously so users aren't blocked waiting for them
        threading.Thread(
            target=smoke_probes_background,
            args=(api_key, CFG["alias"]),
            daemon=True,
        ).start()

        deadline = time.time() + float(CFG["max_hours"]) * 3600
        idle_limit_s = float(CFG["idle_minutes"]) * 60
        last_hb = time.time()

        while time.time() < deadline and not _SHUTDOWN_EVENT.is_set():
            if llama_proc.poll() is not None:
                tail = llama_log.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(f"llama-server exited unexpectedly (rc={llama_proc.returncode}):\n{tail}")
            if cf_proc.poll() is not None:
                log("cloudflared dropped; restarting tunnel...")
                cf_proc, tunnel_url = start_tunnel(cf_bin, cf_log)
                emit_ready(tunnel_url, api_key)
            with _STATE_LOCK:
                idle_s = time.time() - _RUNTIME["last_request_at"]
                active = _RUNTIME["active_requests"]
                reqs = _RUNTIME["request_count"]
            if active == 0 and idle_limit_s > 0 and idle_s >= idle_limit_s:
                log(f"Idle limit reached ({CFG['idle_minutes']}m, total requests={reqs}). Auto-shutting down to save quota!")
                break
            if time.time() - last_hb >= 300:
                log(f"Heartbeat | reqs={reqs} | idle={int(idle_s)}s/{int(idle_limit_s)}s | {tunnel_url}")
                last_hb = time.time()
            _SHUTDOWN_EVENT.wait(2)
        log("Shutdown complete.")
    finally:
        httpd.shutdown()
        for p in (cf_proc, llama_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    main()
