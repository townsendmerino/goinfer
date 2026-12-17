#!/bin/bash
# PT21 fix: cold and warm loads of the 26B per binary, sampled every 0.5 s. Usage: run2.sh <outdir> <arm>... where an arm is
# <binary>:<cold|warm>. Run under the timing lock with Immich paused.
set -u
OUT=$1; shift
M=~/models/gemma4-26b-gguf/gemma-4-26B_q4_0-it.gguf
S=~/models/gemma4-26b-gguf/gemma-4-26B_q4_0-it.int4.cuda.v19.giw
mkdir -p $OUT
settle() {
  for i in $(seq 1 240); do
    a=$(awk '/^some/{split($2,x,"="); print x[2]}' /proc/pressure/memory)
    python3 -c "import sys; sys.exit(0 if float('$a') < 1.0 else 1)" && { echo "settled: some avg10=$a after $((i/2)) s"; return; }
    sleep 0.5
  done; echo "NOT settled: some avg10=$a"
}
n=0
for arm in "$@"; do
  n=$((n+1)); bin=${arm%%:*}; mode=${arm##*:}; tag=$(printf '%02d' $n)-$bin-$mode
  echo "== $tag $(TZ=America/Los_Angeles date +%H:%M:%S)"
  if [ $mode = cold ]; then python3 ~/goinfer-work/pt21/fadvise.py cold "$S" "$M"; else
    t0=$(date +%s); python3 ~/goinfer-work/pt21/fadvise.py warm "$S"; echo "warm read $(( $(date +%s)-t0 )) s"; fi
  fincore "$S" | tail -1
  settle
  echo "start: load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB"
  python3 ~/goinfer-work/pt21/psi_sample.py $OUT/$tag -- ~/goinfer-work/pt21/bin/chat-$bin --model $M --temp 0 --max 16 -p "Write a Go function that reverses a string."
  grep -E 'reading its|TRIPPED|expert cache on|loaded 30-layer|tok/s' $OUT/$tag.out | cut -c1-200
done
