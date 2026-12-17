#!/bin/bash
# PT21: the 26B CUDA load under the memory-pressure guard, warm then cold, sampled every 0.5 s. Run under the timing lock.
set -u
B=~/goinfer-work/pt21/bin/chat-933df4e9e
M=~/models/gemma4-26b-gguf/gemma-4-26B_q4_0-it.gguf
S=~/models/gemma4-26b-gguf/gemma-4-26B_q4_0-it.int4.cuda.v19.giw
L=~/goinfer-logs/pt21
settle() {  # wait until system PSI some avg10 < 1.0, up to 120 s
  for i in $(seq 1 240); do
    a=$(awk '/^some/{split($2,x,"="); print x[2]}' /proc/pressure/memory)
    python3 -c "import sys; sys.exit(0 if float('$a') < 1.0 else 1)" && { echo "settled: some avg10=$a after $((i/2)) s"; return; }
    sleep 0.5
  done; echo "NOT settled: some avg10=$a"
}
for arm in warm cold; do
  echo "== $arm $(TZ=America/Los_Angeles date +%H:%M:%S)"
  python3 ~/goinfer-work/pt21/fadvise.py $arm "$S" "$M"
  fincore "$S" "$M"
  settle
  echo "load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB"
  python3 ~/goinfer-work/pt21/psi_sample.py $L/$arm -- $B --model $M --temp 0 --max 16 -p "Write a Go function that reverses a string."
  grep -E 'swap guard|TRIPPED|tok/s\]|loaded|expert cache' $L/$arm.out | cut -c1-260
done
