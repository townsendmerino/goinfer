#!/usr/bin/env bash
# run-large-v3.sh <smoke|gate> <towers test binary> <outdir>: whisper-large-v3 through IS-P53's gate in two passes, because both precisions do not fit an 8 GB card
# at once: the f32 decoder (arms f32 and enc), then the f16 decoder (arm f16). The caller takes the lock, shared: nothing here is timed.
set -uo pipefail
what=$1; bin=$2; out=$3; mkdir -p "$out"
W=$HOME/goinfer-work/is-p53; WT=$HOME/mycode/goinfer/.claude/worktrees/is-p53-wt; model=$HOME/models/whisper-large-v3
case $what in
smoke) grep -E '"set": "(known|stress)"' "$W/data/gate.jsonl" | awk 'NR<=3 || /zeros|full-scale-noise/' >"$out/in.jsonl" ;;
gate) cp "$W/data/gate.jsonl" "$out/in.jsonl" ;;
*) exit 2 ;;
esac
sha256sum "$bin" | cut -c1-64
for arms in f32,enc f16; do
  echo "pass $arms $(date '+%F %T %Z') load $(cut -d' ' -f1-3 /proc/loadavg) $(grep MemAvailable /proc/meminfo) gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  (cd "$WT/backend/cuda/internal/towers" && "$bin" -test.run '^TestP53_arms$' -test.v -test.timeout 60m -p53.stream -p53.arms "$arms" -p53.model "$model" -p53.manifest "$out/in.jsonl" -p53.out "$out/rows-$arms.jsonl") 2>&1 | tee "$out/run-$arms.log"
  rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || { echo "exit $rc"; exit "$rc"; }
done
cat "$out/rows-f32,enc.jsonl" "$out/rows-f16.jsonl" >"$out/rows.jsonl"
echo "end $(date '+%F %T %Z')"; echo "exit 0"
