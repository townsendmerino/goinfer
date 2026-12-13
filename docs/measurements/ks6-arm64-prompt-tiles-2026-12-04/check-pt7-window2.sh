#!/bin/bash
# The PT7 second window's planted checks, no model (this folder's README, "Amendment, 2026-12-13"): the verdict selftest; a planted green
# (a 64 MiB stand-in process, sampled by pt7-cell.py, reads compressed 0 and grades valid); and the two verdict-level reds (a long-lived
# process of this user whose own compressed figure is above 0 grades void-compressed; a host swap-out delta of +1 grades void-swapout).
# Prints one CHECK line each and a last CHECKS line; exit 1 on any mismatch. Seconds.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); PY=/usr/bin/python3; CELL=$HERE/pt7-cell.py; H=$HOME/goinfer-work/pt7/bin/hostmem
OUT=${1:-${TMPDIR:-/tmp}/pt7-checks}; mkdir -p "$OUT" || exit 1
bad=0
say() { echo "CHECK $1: $2 (want $3) $4"; [ "$2" = "$3" ] || bad=$((bad+1)); }
swapouts() { vm_stat | awk '/^Swapouts/{gsub(/\./,"",$2); print $2}'; }
field() { echo "$1" | sed -n "s/.* $2=\([0-9.-]*\).*/\1/p"; }
v() { $PY "$CELL" verdict "$@"; }
echo "checks start $(date '+%F %H:%M:%S %Z') hostmem $(shasum -a 256 "$H" | cut -c1-12)"

$PY "$CELL" selftest | tee "$OUT/selftest.txt" | tail -1
grep -q '^SELFTEST PASS' "$OUT/selftest.txt" || bad=$((bad+1))

# Planted green: a fresh 64 MiB process, every page touched, alive about 8 s.
so0=$(swapouts)
$PY -c 'import time; b=bytearray(64<<20); [b.__setitem__(i,1) for i in range(0,len(b),16384)]; time.sleep(8)' &
sp=$!; sleep 0.2
s=$($PY "$CELL" sample $sp "$OUT/green.task.tsv"); wait $sp; so1=$(swapouts); echo "$s"
g=$(v passed=1 fwd=1 capped=0 d_swapouts=$((so1-so0)) samples=$(field "$s" samples) life_s=$(field "$s" life_s) read_fails=$(field "$s" read_fails) \
  max_compressed=$(field "$s" max_compressed) max_compressed_peak=$(field "$s" max_compressed_peak))
say "planted green (64 MiB stand-in)" "$g" valid "max_compressed=$(field "$s" max_compressed) max_compressed_peak=$(field "$s" max_compressed_peak) samples=$(field "$s" samples) life_s=$(field "$s" life_s) d_swapouts=$((so1-so0))"

# Planted red (a): the long-lived process of this user with the largest own compressed figure, sampled 5 s (read only; nothing is changed).
best=0; bp=0
for p in $(ps -U "$(id -u)" -o pid=); do
  c=$("$H" -pid "$p" 2>/dev/null | awk '{for(i=1;i<NF;i++) if($i=="compressed") print $(i+1)}')
  [ -n "$c" ] && [ "$c" -gt "$best" ] && { best=$c; bp=$p; }
done
if [ "$bp" -gt 0 ]; then
  s=$($PY "$CELL" sample $bp "$OUT/red-compressed.task.tsv" --for 5); echo "$s"
  r=$(v passed=1 fwd=1 capped=0 d_swapouts=0 samples=$(field "$s" samples) life_s=$(field "$s" life_s) read_fails=$(field "$s" read_fails) \
    max_compressed=$(field "$s" max_compressed) max_compressed_peak=$(field "$s" max_compressed_peak))
  say "planted red (a), a long-lived process with compressed memory" "$r" void-compressed "[expected] max_compressed=$(field "$s" max_compressed) samples=$(field "$s" samples)"
else say "planted red (a)" "no process of this user has compressed memory" void-compressed ""; fi

# Planted red (b): the green's own numbers with a host swap-out delta of +1.
r=$(v passed=1 fwd=1 capped=0 d_swapouts=1 samples=8 life_s=8.0 read_fails=0 max_compressed=0 max_compressed_peak=0)
say "planted red (b), host swap-outs +1" "$r" void-swapout "[expected]"

# PT7_CHECK_PLAN=1 (under the exclusive timing lock): an OBSERVED line, not a check: the sampler on a real test process, arm B's own 128-token plan check, launched
# as run-pt7-window2.sh's cell() launches a cell (the test binary is the child of /usr/bin/time).
if [ "${PT7_CHECK_PLAN:-0}" = 1 ]; then
  B=$HOME/goinfer-work/pt7/bin/ks6-decoder-B.test; raw=$OUT/plan-B.raw; so0=$(swapouts)
  GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_REPS=1 KS0_DEPTHS=128 KS0_DECODE=1 \
    KS0_MODELS="phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k" \
    /usr/bin/time -l "$B" -test.run '^TestKS0_attribution$' -test.v -test.timeout 3m > "$raw" 2>&1 &
  tp=$!; pid=""; for i in $(seq 1 100); do pid=$(pgrep -P $tp | head -1); [ -n "$pid" ] && break; sleep 0.02; done
  s=$($PY "$CELL" sample "${pid:-0}" "$OUT/plan-B.task.tsv"); wait $tp; so1=$(swapouts); echo "$s"
  grep -E "decoder: |--- |SPLIT|peak memory" "$raw" | cut -c1-300
  fwd=$(sed -n 's/.*SPLIT fwd \([0-9.]*\).*/\1/p' "$raw" | head -1); passed=0; capped=0
  grep -q -- '--- PASS' "$raw" && passed=1; grep -q "context capped" "$raw" && capped=1
  r=$(v passed=$passed fwd="${fwd:--}" capped=$capped d_swapouts=$((so1-so0)) samples=$(field "$s" samples) life_s=$(field "$s" life_s) \
    read_fails=$(field "$s" read_fails) max_compressed=$(field "$s" max_compressed) max_compressed_peak=$(field "$s" max_compressed_peak))
  echo "OBSERVED sampler on arm B's 128-token plan process: $r (a reading, not a planted check: by day it depends on the host's memory) passed=$passed capped=$capped fwd=${fwd:--} samples=$(field "$s" samples) life_s=$(field "$s" life_s) max_compressed=$(field "$s" max_compressed) max_compressed_peak=$(field "$s" max_compressed_peak) d_swapouts=$((so1-so0))"
fi

echo "CHECKS $([ $bad -eq 0 ] && echo PASS || echo "MISMATCH $bad") $(date '+%F %H:%M:%S %Z')"
[ $bad -eq 0 ]
