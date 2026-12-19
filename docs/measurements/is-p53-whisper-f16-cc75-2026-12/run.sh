#!/usr/bin/env bash
# run.sh <smoke|gate|time> <towers test binary> <outdir>: IS-P53's runs, one exclusive lock hold each (the caller takes the lock).
#   gate  the registered transcripts, about 15 min    time  ten pairs a comparison over 15 clips, in process, about 5 min
set -uo pipefail
what=$1; bin=$2; out=$3; mkdir -p "$out"
W=$HOME/goinfer-work/is-p53; WT=$HOME/mycode/goinfer/.claude/worktrees/is-p53-wt; model=$HOME/models/whisper-large-v3-turbo
if pgrep -x immich-go >/dev/null; then echo "immich import running"; exit 75; fi
trap '"$HOME/bin/immich-resume"' EXIT
"$HOME/bin/immich-pause"
for _ in $(seq 60); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l<=8)}" && break; sleep 5; done
state() { echo "$1 $(date '+%F %T %Z') load $(cut -d' ' -f1-3 /proc/loadavg) $(grep MemAvailable /proc/meminfo) gpu $(nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv,noheader)"; }
case $what in
smoke) grep -E '"set": "(known|stress)"' "$W/data/gate.jsonl" | awk 'NR<=3 || /zeros|full-scale-noise/' >"$out/in.jsonl"; extra= ;;
gate) cp "$W/data/gate.jsonl" "$out/in.jsonl"; extra= ;;
time) grep '"set": "known"' "$W/data/gate.jsonl" | head -15 >"$out/in.jsonl"; extra="-p53.rounds 10" ;;
*) exit 2 ;;
esac
sha256sum "$bin" | cut -c1-64
state start
(cd "$WT/backend/cuda/internal/towers" && "$bin" -test.run '^TestP53_arms$' -test.v -test.timeout 40m -p53.model "$model" -p53.manifest "$out/in.jsonl" -p53.out "$out/rows.jsonl" $extra) 2>&1 | tee "$out/run.log"
rc=${PIPESTATUS[0]}
state end
echo "exit $rc"; exit "$rc"
