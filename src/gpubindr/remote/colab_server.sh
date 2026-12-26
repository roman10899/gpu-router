#!/usr/bin/env bash
# Remote provisioning script for Google Colab Free (1x Tesla T4, ~14.5 GiB VRAM, ~12.7 GiB RAM).
# Runs llama-server on 127.0.0.1:8091 behind a tiny stdlib control proxy on 127.0.0.1:8090
# (port 8080 is occupied on Colab) providing:
#   - Full SSE streaming proxy
#   - Bearer-protected GET  /__control/status
#   - Bearer-protected POST /__control/shutdown
#   - Real automatic idle shutdown after IDLE_MINUTES
set -euo pipefail

HF_REPO="$1"
MODEL_FILE="$2"
MODEL_ALIAS="$3"
CTX="$4"
API_KEY="$5"
IDLE_MINUTES="${6:-120}"

WORKDIR="/content/gpu-router"
LLAMA_TAG="b13710"
PUBLIC_PORT="8090"
LLAMA_PORT="8091"
mkdir -p "$WORKDIR/llama" "$WORKDIR/models"

echo "[colab] Checking GPU..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

DRIVER_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1 | tr -d ' ')"
LLAMA_BIN="$(find "$WORKDIR/llama" -type f -name llama-server -executable 2>/dev/null | head -n1 || true)"
MODEL_PATH="$WORKDIR/models/$MODEL_FILE"

fast_download() {
  local url="$1" dst="$2"
  local tmp="${dst}.part"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x 16 -s 16 -k 1M --file-allocation=none --allow-overwrite=true \
      --continue=true --summary-interval=0 --console-log-level=warn \
      --max-tries=5 --retry-wait=3 -d "$(dirname "$tmp")" -o "$(basename "$tmp")" "$url"
  else
    curl -fSLsS --retry 5 --retry-delay 3 -C - -o "$tmp" "$url"
  fi
  mv -f "$tmp" "$dst"
}

# Start model download IN PARALLEL with llama.cpp binary fetch/extract
MODEL_DL_PID=""
BIN_PID=""
CRT_PID=""
trap 'kill ${MODEL_DL_PID:-} ${BIN_PID:-} ${CRT_PID:-} 2>/dev/null || true' EXIT
NEED_MODEL=0
if [ ! -s "$MODEL_PATH" ] || [ "$(stat -c%s "$MODEL_PATH" 2>/dev/null || echo 0)" -lt 104857600 ]; then
  NEED_MODEL=1
  rm -f "$WORKDIR/models/"*.gguf "$WORKDIR/models/"*.part
  echo "[colab] Downloading $MODEL_FILE (parallel)..."
  (
    fast_download "https://huggingface.co/${HF_REPO}/resolve/main/${MODEL_FILE}" "$MODEL_PATH"
    echo "[colab] Downloaded $MODEL_FILE"
  ) &
  MODEL_DL_PID=$!
fi

if [ -z "$LLAMA_BIN" ]; then
  if [ "${DRIVER_MAJOR:-0}" -ge 570 ]; then
    echo "[colab] Installing prebuilt llama.cpp ${LLAMA_TAG} (CUDA 12.8)..."
    fast_download "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" "$WORKDIR/llama.tgz" &
    BIN_PID=$!
    fast_download "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/cudart-llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" "$WORKDIR/cudart.tgz" &
    CRT_PID=$!
    wait "$BIN_PID"
    BIN_PID=""
    wait "$CRT_PID"
    CRT_PID=""
    tar -xzf "$WORKDIR/llama.tgz" -C "$WORKDIR/llama"
    tar -xzf "$WORKDIR/cudart.tgz" -C "$WORKDIR/llama"
    rm -f "$WORKDIR/llama.tgz" "$WORKDIR/cudart.tgz"
    LLAMA_BIN="$(find "$WORKDIR/llama" -type f -name llama-server -executable | head -n1)"
  else
    echo "[colab] Driver ${DRIVER_MAJOR} < 570; building llama.cpp for sm_75..."
    apt-get -qq update && apt-get -qq install -y cmake ninja-build build-essential >/dev/null
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$WORKDIR/llama.cpp"
    PATH="/usr/local/cuda/bin:$PATH" cmake -G Ninja -S "$WORKDIR/llama.cpp" -B "$WORKDIR/llama.cpp/build" \
      -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    PATH="/usr/local/cuda/bin:$PATH" cmake --build "$WORKDIR/llama.cpp/build" --target llama-server -j "$(nproc)"
    LLAMA_BIN="$WORKDIR/llama.cpp/build/bin/llama-server"
  fi
fi

if [ "$NEED_MODEL" -eq 1 ]; then
  wait "$MODEL_DL_PID"
  MODEL_DL_PID=""
fi
trap - EXIT

pkill -f "llama-server" 2>/dev/null || true
pkill -f "colab_control_proxy.py" 2>/dev/null || true
sleep 1

LIB_PATH="$(find "$WORKDIR/llama" -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | paste -sd: -)"
export LD_LIBRARY_PATH="${LIB_PATH}:${LD_LIBRARY_PATH:-}"

FA_FLAG=""
if "$LLAMA_BIN" --help 2>&1 | grep -q "\[on|off|auto\]"; then
  FA_FLAG="-fa auto"
elif "$LLAMA_BIN" --help 2>&1 | grep -q -- "-fa "; then
  FA_FLAG="-fa on"
fi

echo "[colab] Starting llama-server on 127.0.0.1:${LLAMA_PORT} (ctx=${CTX}, idle=${IDLE_MINUTES}m)..."
# shellcheck disable=SC2086
nohup "$LLAMA_BIN" \
  -m "$MODEL_PATH" \
  --alias "$MODEL_ALIAS" \
  --host 127.0.0.1 \
  --port "$LLAMA_PORT" \
  --api-key "$API_KEY" \
  -ngl 99 \
  -np 1 \
  -c "$CTX" \
  -ctk q8_0 -ctv q8_0 \
  -b 1024 -ub 256 \
  $FA_FLAG \
  --jinja \
  > "$WORKDIR/llama-server.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$WORKDIR/llama.pid"

for i in $(seq 1 120); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[colab] llama-server exited early:" >&2
    tail -n 40 "$WORKDIR/llama-server.log" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

if ! curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
  echo "[colab] Timed out waiting for llama-server:" >&2
  tail -n 40 "$WORKDIR/llama-server.log" >&2 || true
  exit 1
fi

echo "[colab] Warming up CUDA kernels (1 token)..."
curl -sf --max-time 180 "http://127.0.0.1:${LLAMA_PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d "{\"model\":\"${MODEL_ALIAS}\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":1,\"temperature\":0}" \
  >/dev/null 2>&1 || true

# Start lightweight control + idle-watchdog proxy on 127.0.0.1:8090
cat > "$WORKDIR/colab_control_proxy.py" <<'PY'
import hmac, http.client, json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PUBLIC_PORT, LLAMA_PORT = int(sys.argv[1]), int(sys.argv[2])
API_KEY, MODEL_ALIAS, CTX, IDLE_MIN, LLAMA_PID = sys.argv[3], sys.argv[4], int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])

LOCK = threading.Lock()
STOP = threading.Event()
ST = {"started_at": time.time(), "last_req": time.time(), "reqs": 0, "active": 0}

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _auth(self): return bool(API_KEY) and hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {API_KEY}")
    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        try:
            self.wfile.write(b)
        except (BrokenPipeError, ConnectionResetError):
            pass
    def _fwd(self):
        route = self.path.split("?", 1)[0]
        if route == "/__control/status" and self.command == "GET":
            if not self._auth(): return self._json(401, {"error": "unauthorized"})
            now = time.time()
            with LOCK:
                idle_s = max(0.0, now - ST["last_req"])
                idle_rem = round(max(0.0, IDLE_MIN * 60 - idle_s), 1) if IDLE_MIN > 0 else None
                return self._json(200, {
                    "ok": True, "model": MODEL_ALIAS, "ctx": CTX,
                    "uptime_s": round(now - ST["started_at"], 1),
                    "idle_s": round(idle_s, 1),
                    "idle_remaining_s": idle_rem,
                    "idle_disabled": IDLE_MIN <= 0,
                    "request_count": ST["reqs"], "active_requests": ST["active"],
                })
        if route == "/__control/shutdown" and self.command == "POST":
            if not self._auth(): return self._json(401, {"error": "unauthorized"})
            self._json(200, {"ok": True, "status": "shutting_down"})
            STOP.set()
            return
        is_inf = self.path.startswith(("/v1/chat", "/v1/completions", "/v1/messages"))
        if is_inf:
            with LOCK:
                ST["last_req"] = time.time(); ST["reqs"] += 1; ST["active"] += 1
        ln = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(ln) if ln > 0 else None
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "transfer-encoding", "keep-alive", "content-length")}
        if body is not None: hdrs["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=300)
        try:
            conn.request(self.command, self.path, body=body, headers=hdrs)
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in ("transfer-encoding", "connection", "keep-alive"):
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            while True:
                ch = resp.read1(8192) if hasattr(resp, "read1") else resp.read(4096)
                if not ch: break
                self.wfile.write(ch); self.wfile.flush()
                if is_inf:
                    with LOCK: ST["last_req"] = time.time()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                self._json(502, {"error": f"llama-server proxy error: {exc}"})
            except Exception:
                pass
        finally:
            conn.close()
            if is_inf:
                with LOCK: ST["active"] = max(0, ST["active"] - 1)
    def do_GET(self): self._fwd()
    def do_POST(self): self._fwd()
    def do_OPTIONS(self): self._fwd()

srv = ThreadingHTTPServer(("127.0.0.1", PUBLIC_PORT), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
while not STOP.is_set():
    if STOP.wait(5):
        break
    try:
        os.kill(LLAMA_PID, 0)
    except OSError:
        break
    with LOCK:
        idle = time.time() - ST["last_req"]
        act = ST["active"]
    if act == 0 and IDLE_MIN > 0 and idle >= IDLE_MIN * 60:
        break
srv.shutdown()
try: os.kill(LLAMA_PID, signal.SIGTERM)
except ProcessLookupError: pass
PY

nohup python3 "$WORKDIR/colab_control_proxy.py" \
  "$PUBLIC_PORT" "$LLAMA_PORT" "$API_KEY" "$MODEL_ALIAS" "$CTX" "$IDLE_MINUTES" "$PID" \
  > "$WORKDIR/control-proxy.log" 2>&1 < /dev/null &

for i in $(seq 1 20); do
  if curl -sf "http://127.0.0.1:${PUBLIC_PORT}/health" >/dev/null 2>&1; then
    echo "[colab] READY on 127.0.0.1:${PUBLIC_PORT} (llama=$PID, idle=${IDLE_MINUTES}m)"
    exit 0
  fi
  sleep 0.5
done
echo "[colab] Control proxy failed to start" >&2
tail -n 20 "$WORKDIR/control-proxy.log" >&2 || true
exit 1
