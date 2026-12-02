#!/usr/bin/env bash
# LW-cu addendum (registration.md beside this file): serve-cuda-old (0df3294dc, 90e4d44f8's parent) against serve-cuda-new
# (90e4d44f8), A B B A, 5 quads per cell group, decode at depths 128 and 2,048. Phase 1 graphs off (phi3-mini, E2B); phase 2
# graphs on under the CUDA MPS control daemon (1.5B, 7B). The whole run holds the exclusive timing lock:
#   python3 scripts/timing_lock.py run --label lwcu2 -- bash <this file> <goinfer checkout at main> <out dir>
set -euo pipefail
REPO=${1:?goinfer checkout}
OUT=${2:?out dir}
mkdir -p "$OUT"
BINS=${LWCU2_BINS:-$HOME/goinfer-bench/lwcu2-2026-12-01/bins}
D=$REPO/docs/measurements/kv4-cuda-2026-10-21
sha256sum "$BINS/serve-cuda-old" "$BINS/serve-cuda-new" | tee "$OUT/binaries.sha256"
grep -q d918577ae36150d2442020ff5cd7f6e95d08cc2cd33db05609bb98ad49c7f7e8 "$OUT/binaries.sha256" || { echo "serve-cuda-old is not the registered build"; exit 1; }
grep -q 1d50ae1cc1ac40153547560e7061ef954e15d1fe54e18023e49dda843c3d59ef "$OUT/binaries.sha256" || { echo "serve-cuda-new is not the registered build"; exit 1; }
cd "$REPO"
python3 scripts/night.py status 2>&1 | tee "$OUT/night-status.txt" | head -1 | grep -q '^idle' || { echo "night queue not idle"; exit 1; }
others() { nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | grep -v kwin_wayland || true; }
[ -z "$(others)" ] || { echo "another CUDA process holds the card:"; others; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,compute_mode --format=csv | tee "$OUT/gpu.txt"
python3 "$D/procmem_sampler.py" "$OUT/procmem.jsonl" serve-cuda-old serve-cuda-new &
SAMPLER=$!
MPS=0
cleanup() { kill $SAMPLER 2>/dev/null || true; [ $MPS = 1 ] && { echo quit | nvidia-cuda-mps-control || true; }; }
trap cleanup EXIT
export GOINFER_SERVE_CUDA=$BINS/serve-cuda-new GOINFER_SERVE_CUDA_OLD=$BINS/serve-cuda-old
export BENCH_ENGINES=goinfer,goinfer_old BENCH_BACKENDS=cuda BENCH_ABBA=5 BENCH_REQUIRE_BACKEND=1 BENCH_DEPTHS=2048
idle() { for _ in $(seq 90); do awk '{exit !($1 < 0.9)}' /proc/loadavg && return 0; sleep 10; done; echo "box not idle after 15 min"; return 1; }
record() { echo "$(date '+%F %T %Z') start $1: load1 $(cut -d' ' -f1 /proc/loadavg), MemAvailable $(awk '/MemAvailable/{print $2/1024 " MB"}' /proc/meminfo), swap used $(free -m | awk '/Swap/{print $3}') MB" | tee -a "$OUT/cell-starts.log"; }
cell() { # cell <phase> <model key>
  idle; record "$1-$2"
  BENCH_SERVE_LOG_DIR="$OUT/serve-logs-$1-$2" BENCH_MODELS=$2 python3 scripts/bench_peer.py "$OUT/decode-$1-$2.json" 2>&1 | tee "$OUT/decode-$1-$2.log" || echo "bench_peer exited non-zero for $1-$2" | tee -a "$OUT/cell-starts.log"
}
# Phase 1: graphs off (Default compute mode, no MPS): the PLE and layer-scale launches (E2B) and Phi-3's own walk.
for m in phi3-mini E2B; do cell graphsoff "$m"; done
# Phase 2: graphs on. Only this run's servers may be CUDA clients while the daemon is up.
[ -z "$(others)" ] || { echo "another CUDA process appeared before the MPS phase:"; others; exit 1; }
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d && MPS=1
echo "$(date '+%F %T %Z') MPS control daemon started" | tee -a "$OUT/cell-starts.log"
for m in 1.5B 7B; do cell graphson "$m"; done
echo quit | nvidia-cuda-mps-control; MPS=0
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
echo "$(date '+%F %T %Z') MPS control daemon stopped" | tee -a "$OUT/cell-starts.log"
# Graphs-on cells count only where every server of both arms printed the enable line.
{ for f in "$OUT"/serve-logs-graphson-*/*; do
    [ -f "$f" ] || continue
    grep -q 'CUDA graphs enabled' "$f" && echo "graphs-on $f" || echo "VOID-GRAPHS (no enable line) $f"
  done; } | tee "$OUT/graphs-check.txt"
python3 "$D/score_speed.py" "$OUT/procmem.jsonl" "$OUT"/decode-*.json 2>&1 | tee "$OUT/score.txt"
echo LWCU2-DONE
