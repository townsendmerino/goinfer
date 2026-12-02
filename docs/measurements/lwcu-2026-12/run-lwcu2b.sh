#!/usr/bin/env bash
# LW-cu addendum, amendment 1 (registration-amendment-1.md beside this file): the cells the 2026-12-01 run did not read.
# Phi-3 with graphs off and no -require-backend, then Qwen 1.5B and 7B with CUDA graphs on under MPS. Same two pinned builds, A B B A, 5 quads.
#   python3 scripts/timing_lock.py run --wait 14400 --label lwcu2b -- bash <this file> <goinfer checkout> <new out dir>
set -euo pipefail
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
REPO=${1:?goinfer checkout}
OUT=${2:?out dir}
[ ! -e "$OUT" ] || { echo "$OUT exists: give a new directory"; exit 1; }
mkdir -p "$OUT"
BINS=${LWCU2_BINS:-$HOME/goinfer-bench/lwcu2-2026-12-01/bins}
D=$REPO/docs/measurements/kv4-cuda-2026-10-21
sha256sum "$BINS/serve-cuda-old" "$BINS/serve-cuda-new" | tee "$OUT/binaries.sha256"
grep -q '^d918577ae36150d2442020ff5cd7f6e95d08cc2cd33db05609bb98ad49c7f7e8 .*serve-cuda-old$' "$OUT/binaries.sha256" || { echo "serve-cuda-old is not the registered build"; exit 1; }
grep -q '^1d50ae1cc1ac40153547560e7061ef954e15d1fe54e18023e49dda843c3d59ef .*serve-cuda-new$' "$OUT/binaries.sha256" || { echo "serve-cuda-new is not the registered build"; exit 1; }
cd "$REPO"
python3 scripts/night.py status > "$OUT/night-status.txt" 2>&1 || true
head -1 "$OUT/night-status.txt" | grep -q '^idle, 0 queued' || { echo "night queue is not idle and empty"; exit 1; }
others() { nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v kwin_wayland || true; }
card_free() { [ -z "$(others)" ] || { echo "another CUDA process holds the card: $(others)"; exit 1; }; }
card_free
# By live process: the control daemon leaves its pid file behind when it quits.
! cat /proc/[0-9]*/comm 2>/dev/null | grep -q '^nvidia-cuda-mps' || { echo "an MPS daemon this script did not start is running"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,compute_mode --format=csv | tee "$OUT/gpu.txt"

MPS=0
SAMPLER=
mps_up() {
  card_free
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log GOINFER_CUDA_GRAPHS=1
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d
  MPS=1
}
mps_down() {
  echo quit | nvidia-cuda-mps-control || true
  MPS=0
  for _ in $(seq 60); do [ -z "$(others)" ] && break; sleep 1; done
  unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY GOINFER_CUDA_GRAPHS
  card_free
}
cleanup() { [ -z "$SAMPLER" ] || kill "$SAMPLER" 2>/dev/null || true; [ "$MPS" = 0 ] || echo quit | nvidia-cuda-mps-control || true; }
trap cleanup EXIT

# Every load in a log must have enabled graphs, and none may have declined afterwards (the enable line precedes capture and the self-test).
graphs_ok() {
  # A load builds the resident several times and prints one enable line per build, all before its "decode path:" line.
  local loads on off
  read -r loads on < <(awk '/CUDA graphs enabled/{seen=1} /decode path:/{loads++; if (seen) on++; seen=0} END{print loads+0, on+0}' "$1")
  off=$(grep -cE 'CUDA graphs.*(DECLINED|FORCED)' "$1" || true)
  echo "$1: loads $loads, loads with graphs enabled $on, declined or forced $off"
  [ "$loads" -gt 0 ] && [ "$on" = "$loads" ] && [ "$off" = 0 ]
}

# Untimed probe: both arms must run graphs on both models, or the script stops before any timed cell.
probe() { # probe <label> <gguf>
  local arm log pid
  for arm in old new; do
    log=$OUT/probe-$1-$arm.log
    "$BINS/serve-cuda-$arm" -model "bench=$2" -backend cuda -addr 127.0.0.1:18931 -ctx 4096 -quant int4 -require-backend > "$log" 2>&1 &
    pid=$!
    for _ in $(seq 120); do grep -q 'goinfer serving on' "$log" && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
    kill $pid 2>/dev/null || true
    wait $pid 2>/dev/null || true
    graphs_ok "$log" | tee -a "$OUT/probe.txt" || { echo "probe: graphs are not on for $1 $arm; nothing timed"; exit 3; }
  done
}
mps_up
probe 1.5B "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
probe 7B "$HOME/models/qwen2.5-7b-instruct-q4_k_m.gguf"
mps_down

python3 "$D/procmem_sampler.py" "$OUT/procmem.jsonl" serve-cuda-old serve-cuda-new &
SAMPLER=$!
export GOINFER_SERVE_CUDA=$BINS/serve-cuda-new GOINFER_SERVE_CUDA_OLD=$BINS/serve-cuda-old
export BENCH_ENGINES=goinfer,goinfer_old BENCH_BACKENDS=cuda BENCH_ABBA=5 BENCH_DEPTHS=2048
idle() { for _ in $(seq 90); do awk '{exit !($1 < 0.9)}' /proc/loadavg && return 0; sleep 10; done; echo "box not idle after 15 min"; return 1; }
record() { echo "$(date '+%F %T %Z') start $1: load1 $(cut -d' ' -f1 /proc/loadavg), MemAvailable $(awk '/MemAvailable/{print $2/1024 " MB"}' /proc/meminfo), swap used $(free -m | awk '/Swap/{print $3}') MB" | tee -a "$OUT/cell-starts.log"; }
cell() { # cell <phase> <model key> <require-backend 0|1>
  idle; record "$1-$2"
  BENCH_REQUIRE_BACKEND=$3 BENCH_SERVE_LOG_DIR="$OUT/serve-logs-$1-$2" BENCH_MODELS=$2 \
    python3 scripts/bench_peer.py "$OUT/decode-$1-$2.json" 2>&1 | tee "$OUT/decode-$1-$2.log" || echo "bench_peer exited non-zero for $1-$2" | tee -a "$OUT/cell-starts.log"
}
cell graphsoff phi3-mini 0
# bench_peer's preflight counts a live MPS server as a second tenant, so each model gets a fresh daemon.
for m in 1.5B 7B; do mps_up; cell graphson "$m" 1; mps_down; done
for f in "$OUT"/serve-logs-graphson-*/*.log; do graphs_ok "$f" || echo "VOID-GRAPHS $f"; done | tee "$OUT/graphs-check.txt"
kill "$SAMPLER" 2>/dev/null || true
SAMPLER=
python3 "$D/score_speed.py" "$OUT/procmem.jsonl" "$OUT"/decode-*.json 2>&1 | tee "$OUT/score.txt"
echo LWCU2B-DONE
