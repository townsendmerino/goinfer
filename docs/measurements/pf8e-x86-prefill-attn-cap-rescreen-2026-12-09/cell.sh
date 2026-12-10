#!/bin/bash
# cell.sh OUT TAG BIN MODEL DEPTH REPS: one process of the harness test (TestPFAudit, pfaudit_test.go.txt) as one cell.
#
# The process starts only when the machine is idle and goinfer's void rule allows it, waiting up to PF_GATE_WAIT seconds:
#   - all-CPU busy no more than PF_BUSY_MAX percent over 3 s;
#   - on the laptop, AC power and no thermal or performance warning;
#   - `repotool void-rule start`: the 1-minute load average not above half the core count, and the fit guard's available
#     memory not below the model's need (models.sh).
# It is void when system swap grows at all while it runs (`void-rule watch` and `end`), when it exits non-zero, or when
# it prints fewer timed readings than REPS. Exit 0 valid, 75 void.
#
# Environment: PF_BIN (the directory of the test binaries and of repotool), PF_DECODER (the decoder package directory the
# test runs in), PF_LOAD_CAP (the load cap, where half the logical CPU count is not half the core count), PF_BUSY_MAX
# (default 10), PF_GATE_WAIT (default 600). PFA_* variables pass through to the test.
set -u
D=$(cd "$(dirname "$0")" && pwd); . "$D/models.sh"
OUT=$1; TAG=$2; BIN=$3; MODEL=$4; DEPTH=$5; REPS=$6
SPEC=$(spec "$MODEL") && NEED=$(need "$MODEL") || { echo "unknown model $MODEL"; exit 2; }
RT=$PF_BIN/repotool
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
export GOINFER_MEASURE_TESTS=1 PFA_MODEL="$SPEC" PFA_DEPTH=$DEPTH PFA_REPS=$REPS
ST=$OUT/$TAG.start.json; EN=$OUT/$TAG.end.json; PK=$OUT/$TAG.swap.json; RD=$OUT/$TAG.ready

field() { # FILE KEY...: the named readings of a void-rule snapshot
  python3 -c 'import json, sys
d = json.load(open(sys.argv[1]))
print(" ".join(f"{k}={d.get(k)}" for k in sys.argv[2:]))' "$@" 2>/dev/null
}
busy() { # all-CPU busy percent over 3 s
  if [ "$(uname)" = Darwin ]; then
    top -l 2 -s 3 -n 0 | awk '/^CPU usage/ {v = $7} END {sub("%", "", v); printf "%.1f", 100 - v}'
  else
    read -r _ u n s i w q sq st _ < /proc/stat; t0=$((u + n + s + i + w + q + sq + st)); i0=$((i + w)); sleep 3
    read -r _ u n s i w q sq st _ < /proc/stat; t1=$((u + n + s + i + w + q + sq + st)); i1=$((i + w))
    awk -v t=$((t1 - t0)) -v i=$((i1 - i0)) 'BEGIN {printf "%.1f", 100 * (1 - i / (t > 0 ? t : 1))}'
  fi
}

rm -f "$RD" "$PK"
"$RT" void-rule watch --json-out "$PK" --ready-file "$RD" & W=$!
"$RT" void-rule wait --ready-file "$RD" > /dev/null 2>&1 || { kill $W 2>/dev/null; echo "CELL $TAG VOID: the swap watcher did not start"; exit 75; }
g0=$(date +%s); ok=0
while :; do
  why=; b=$(busy)
  if [ "$(uname)" = Darwin ]; then
    pmset -g batt | grep -q 'AC Power' || why="not on AC power"
    th=$(pmset -g therm)
    case $th in *'No thermal warning level has been recorded'*) ;; *) why="thermal warning";; esac
    case $th in *'No performance warning level has been recorded'*) ;; *) why="performance warning";; esac
  fi
  [ -z "$why" ] && awk -v b="$b" -v m="${PF_BUSY_MAX:-10}" 'BEGIN {exit !(b > m)}' && why="all-CPU busy $b%"
  if [ -z "$why" ]; then
    why=$("$RT" void-rule start --need-mb "$NEED" --need-source "peak resident memory of this process in earlier runs" \
      ${PF_LOAD_CAP:+--load-cap "$PF_LOAD_CAP"} --json-out "$ST" 2>&1 > /dev/null) && { ok=1; break; }
  fi
  [ $(($(date +%s) - g0)) -ge "${PF_GATE_WAIT:-600}" ] && break
  sleep 5
done
if [ $ok -ne 1 ]; then
  kill $W 2>/dev/null; wait $W 2>/dev/null
  echo "GATE $TAG $(date '+%H:%M:%S') VOID after $(($(date +%s) - g0))s: $why"
  echo "CELL $TAG VOID: not started"
  exit 75
fi
echo "GATE $TAG $(date '+%H:%M:%S') PASS busy=$b% waited=$(($(date +%s) - g0))s $(field "$ST" load1 available_mb reclaimable_mb swap_mb need_mb)"

cd "$PF_DECODER" || exit 2
echo "CELL $TAG start $(date '+%H:%M:%S') bin=$(basename "$BIN")"
if [ "$(uname)" = Darwin ]; then tm=(/usr/bin/time -l); else tm=(/usr/bin/time -v); fi
"${tm[@]}" "$BIN" -test.run '^TestPFAudit$' -test.v -test.timeout 30m > "$OUT/$TAG.out" 2>&1; rc=$?
kill -TERM $W 2>/dev/null; wait $W 2>/dev/null
why=$("$RT" void-rule end --start-json "$ST" --peak-json "$PK" --json-out "$EN" 2>&1 > /dev/null); erc=$?
grep -E 'ttft|mem:|attention workers|--- |FAIL|panic|maximum resident set size|peak memory footprint|Maximum resident set size' "$OUT/$TAG.out" | sed "s/^/  $TAG /"
echo "END $TAG $(date '+%H:%M:%S') $(field "$EN" load1 available_mb reclaimable_mb swap_mb)"
n=$(grep -c ': ttft ' "$OUT/$TAG.out")
void=
[ $rc -ne 0 ] && void="the process exited $rc"
[ -z "$void" ] && [ "$n" -ne "$REPS" ] && void="$n timed readings, want $REPS"
[ -z "$void" ] && [ $erc -ne 0 ] && void=${why:-"void-rule end exited $erc"}
if [ -n "$void" ]; then echo "CELL $TAG VOID: $void"; exit 75; fi
echo "CELL $TAG end $(date '+%H:%M:%S') valid"
