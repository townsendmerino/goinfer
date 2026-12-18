#!/usr/bin/env bash
# profile.sh <whisper-small|whisper-large-v3-turbo> <outdir>: one lock hold, about 2 to 5 minutes
set -uo pipefail
m=$1; out=$2; mkdir -p "$out"
W=$HOME/goinfer-work/is-p50; WT=$HOME/mycode/goinfer/.claude/worktrees/is-p50-wt
clips=$HOME/goinfer-bench/librispeech-dummy; peer=$HOME/models/is-b6-peers/$m-ggml/ggml-model.bin
if pgrep -x immich-go >/dev/null; then echo "immich import running"; exit 75; fi
trap '"$HOME/bin/immich-resume"' EXIT
"$HOME/bin/immich-pause"
for _ in $(seq 60); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l<=8)}" && break; sleep 5; done
state() { echo "cell $1 $(date '+%F %T %Z') load $(cut -d' ' -f1-3 /proc/loadavg) $(grep MemAvailable /proc/meminfo) gpu $(nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader)"; }
goi() { # name classes
  state "$1"
  (cd "$WT/backend/cuda/internal/towers" && GOINFER_HEAVY_TESTS=1 P50_DIR=$HOME/models/$m P50_CLIPS=$clips P50_OUT=$out/$1.jsonl P50_CLASSES=$2 \
     "$W/towers.test" -test.run '^TestP50Profile$' -test.v -test.timeout 10m) >"$out/$1.log" 2>&1
  echo "  exit $?"; }
peer() { state "$1"
  "$W/whisper-cli" -m "$peer" -l en -nt -bs 1 -bo 2 -f $(ls $clips/*.wav | sed 's/^/ /' | tr '\n' ' ') >"$out/$1.txt" 2>"$out/$1.log"
  echo "  exit $?"; }
goi g1 0; peer p1; peer p2; goi g2 0; goi classes 1
state end
