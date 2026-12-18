#!/usr/bin/env bash
# Pre-registered interleaved ABBA benchmark on Linux CUDA (RTX 2070 SUPER 8 GB):
#   Arm A: -backend cuda -direct-load -quant q4k  (zero-sidecar GGUF Q4_K_M)
#   Arm B: -backend cuda                          (pre-built .int4.cuda.v19.giw sidecar)
# Model: Qwen2.5-Coder-1.5B-Instruct Q4_K_M (NVMe ~/models)
# Order: 6 interleaved pairs (A B B A A B B A A B B A = 12 fresh-process runs)
set -euo pipefail

SERVE_BIN="${1:?usage: $0 <goinfer-serve-cuda-bin> <out-dir>}"
OUT_DIR="${2:?usage: $0 <goinfer-serve-cuda-bin> <out-dir>}"
GGUF="${GGUF_PATH:-$HOME/models/qwen15/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf}"
GIW="${GIW_PATH:-$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.int4.cuda.v19.giw}"
BASE_PORT="${BASE_PORT:-18200}"

mkdir -p "$OUT_DIR"
CSV="$OUT_DIR/abba.csv"
echo "run_idx,arm,quant,resident_bytes,load_ms,vram_mib,rss_mib,ttft_512_ms,ttft_2048_ms,decode_tok_s,decode_tokens,loadavg_pre,loadavg_post,memavail_mib,void_reason" > "$CSV"

for f in "$GGUF" "$GIW"; do
  real=$(readlink -f "$f")
  if [[ "$real" == /srv/models* ]]; then
    echo "ABORT: $f resolves to $real (/srv/models forbidden for timing)" >&2
    exit 1
  fi
  if [ ! -f "$real" ]; then
    echo "ABORT: missing model file $real" >&2
    exit 1
  fi
done

ACTIVE_PID=""
cleanup_all() {
  if [ -n "${ACTIVE_PID:-}" ] && kill -0 "$ACTIVE_PID" 2>/dev/null; then
    kill "$ACTIVE_PID" 2>/dev/null || true
    wait "$ACTIVE_PID" 2>/dev/null || true
  fi
}
trap cleanup_all EXIT INT TERM

ARMS=(A B B A A B B A A B B A)

run_one() {
  local idx="$1"
  local arm="$2"
  local port=$((BASE_PORT + idx))
  local log="$OUT_DIR/run_${idx}_${arm}.log"

  local load_pre
  load_pre=$(awk '{print $1}' /proc/loadavg)
  local memavail
  memavail=$(awk '/MemAvailable:/ {printf "%.0f", $2/1024}' /proc/meminfo)

  local extra_flags=()
  local model_path=""
  local want_quant=""
  if [ "$arm" = "A" ]; then
    model_path="$GGUF"
    extra_flags=(-direct-load -quant q4k)
    want_quant="q4k"
  else
    model_path="$GIW"
    want_quant="int4"
  fi

  local t0
  t0=$(python3 -c 'import time; print(int(time.monotonic()*1000))')
  "$SERVE_BIN" -model "$model_path" -backend cuda -ctx 4096 -addr "127.0.0.1:$port" "${extra_flags[@]}" >"$log" 2>&1 &
  local pid=$!
  ACTIVE_PID="$pid"

  local ready=0
  for _ in $(seq 1 1200); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "run $idx ($arm): server exited early" >&2
      tail -n 30 "$log" >&2
      return 1
    fi
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 0.05
  done
  if [ "$ready" -ne 1 ]; then
    echo "run $idx ($arm): server timed out" >&2
    return 1
  fi
  local t1
  t1=$(python3 -c 'import time; print(int(time.monotonic()*1000))')
  local load_ms=$((t1 - t0))

  # Verify quant and resident_bytes from /v1/models
  local meta
  meta=$(python3 - "$port" "$want_quant" <<'PYEOF'
import json, sys, urllib.request
port, want = sys.argv[1], sys.argv[2]
m = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"][0]
q = m.get("quant", "")
rb = m.get("resident_bytes", 0)
if q != want:
    raise SystemExit(f"quant mismatch: got {q!r}, want {want!r}")
print(f"{q},{rb}")
PYEOF
)

  local rss_mib
  rss_mib=$(awk '/VmRSS:/ {printf "%.1f", $2/1024}' "/proc/$pid/status" 2>/dev/null || echo "0")
  local vram_mib
  vram_mib=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F',' -v p="$pid" '$1+0==p {gsub(/ /,"",$2); print $2; found=1} END{if(!found) print 0}')

  local metrics
  metrics=$(python3 - "$port" <<'PYEOF'
import json, sys, time, urllib.request

port = sys.argv[1]
models_resp = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())
model_id = models_resp["data"][0]["id"]
url = f"http://127.0.0.1:{port}/v1/chat/completions"

def make_prompt(approx_tokens):
    unit = "func sumSlice(xs []int) int { total := 0; for _, x := range xs { total += x }; return total }\n"
    reps = max(1, approx_tokens // 24)
    return "Explain the following Go functions briefly:\n" + (unit * reps)

def req(prompt, max_tokens):
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
    }).encode()
    r = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t_start = time.monotonic()
    t_first = None
    chunks = 0
    with urllib.request.urlopen(r, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            delta = obj.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                if t_first is None:
                    t_first = time.monotonic()
                chunks += 1
    t_end = time.monotonic()
    ttft_ms = (t_first - t_start) * 1000.0 if t_first else -1.0
    dec_s = (t_end - t_first) if (t_first and t_end > t_first) else 0.0
    tok_s = ((chunks - 1) / dec_s) if (chunks > 1 and dec_s > 0) else 0.0
    return ttft_ms, tok_s, chunks

req("Say hi.", 8)
ttft_512, tok_s, n_tok = req(make_prompt(512), 128)
ttft_2048, _, _ = req(make_prompt(2048), 8)
print(f"{ttft_512:.1f},{ttft_2048:.1f},{tok_s:.2f},{n_tok}")
PYEOF
)

  local vram_after
  vram_after=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F',' -v p="$pid" '$1+0==p {gsub(/ /,"",$2); print $2; found=1} END{if(!found) print 0}')
  if [ "${vram_after:-0}" -gt "${vram_mib:-0}" ] 2>/dev/null; then
    vram_mib="$vram_after"
  fi
  local rss_after
  rss_after=$(awk '/VmRSS:/ {printf "%.1f", $2/1024}' "/proc/$pid/status" 2>/dev/null || echo "$rss_mib")
  if awk -v a="$rss_after" -v b="$rss_mib" 'BEGIN{exit !(a>b)}'; then
    rss_mib="$rss_after"
  fi

  local load_post
  load_post=$(awk '{print $1}' /proc/loadavg)
  local void_reason=""
  if awk -v a="$load_pre" -v b="$load_post" 'BEGIN{exit !(a>=4.0 || b>=4.0)}'; then
    void_reason="high_loadavg"
  fi
  if [ "$memavail" -lt 4096 ]; then
    void_reason="${void_reason:+$void_reason;}low_mem"
  fi

  echo "${idx},${arm},${meta},${load_ms},${vram_mib},${rss_mib},${metrics},${load_pre},${load_post},${memavail},${void_reason}" >> "$CSV"
  echo "run $idx ($arm): meta=${meta} load=${load_ms}ms vram=${vram_mib}MiB rss=${rss_mib}MiB metrics=${metrics} loadavg=${load_pre}->${load_post} void=${void_reason:-none}"

  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  ACTIVE_PID=""
  sleep 1
}

for i in "${!ARMS[@]}"; do
  run_one $((i + 1)) "${ARMS[$i]}"
done

echo "DONE: $CSV"
