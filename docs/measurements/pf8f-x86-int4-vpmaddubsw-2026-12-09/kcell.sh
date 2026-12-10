#!/bin/bash
# kcell.sh OUT TAG BIN: one process of aikit's int4 prefill tile benchmark (BenchmarkMatmulBTW4A8TilePrefill: gate and
# down at M 32 and 512, on one worker and on 12) as one cell, pinned to cores 0-11, under the same gate as the prefill
# cells (../pf8c-prefill-attn-units-2026-12-09/cell.sh): it starts only with all-CPU busy no more than PF_BUSY_MAX percent over 3 s and `repotool void-rule start`
# passing (1-minute load average not above PF_LOAD_CAP), waiting up to PF_GATE_WAIT seconds, and it is void when system
# swap grows while it runs, when it exits non-zero, or when it prints fewer than eight readings. Exit 0 valid, 75 void.
#
# Environment: PF_BIN (the directory of repotool), PF_LINALG (aikit's linalg directory, where the benchmark runs),
# PF_LOAD_CAP, PF_BUSY_MAX (default 10), PF_GATE_WAIT (default 600), PF_BENCHTIME (default 1s).
set -u
OUT=$1; TAG=$2; BIN=$3
RT=$PF_BIN/repotool
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
ST=$OUT/$TAG.start.json; EN=$OUT/$TAG.end.json; PK=$OUT/$TAG.swap.json; RD=$OUT/$TAG.ready

field() { # FILE KEY...: the named readings of a void-rule snapshot
  python3 -c 'import json, sys
d = json.load(open(sys.argv[1]))
print(" ".join(f"{k}={d.get(k)}" for k in sys.argv[2:]))' "$@" 2>/dev/null
}
busy() { # all-CPU busy percent over 3 s
  read -r _ u n s i w q sq st _ < /proc/stat; t0=$((u + n + s + i + w + q + sq + st)); i0=$((i + w)); sleep 3
  read -r _ u n s i w q sq st _ < /proc/stat; t1=$((u + n + s + i + w + q + sq + st)); i1=$((i + w))
  awk -v t=$((t1 - t0)) -v i=$((i1 - i0)) 'BEGIN {printf "%.1f", 100 * (1 - i / (t > 0 ? t : 1))}'
}

rm -f "$RD" "$PK"
"$RT" void-rule watch --json-out "$PK" --ready-file "$RD" & W=$!
"$RT" void-rule wait --ready-file "$RD" > /dev/null 2>&1 || { kill $W 2>/dev/null; echo "CELL $TAG VOID: the swap watcher did not start"; exit 75; }
g0=$(date +%s); ok=0
while :; do
  why=; b=$(busy)
  awk -v b="$b" -v m="${PF_BUSY_MAX:-10}" 'BEGIN {exit !(b > m)}' && why="all-CPU busy $b%"
  if [ -z "$why" ]; then
    why=$("$RT" void-rule start --need-mb 200 --need-source "a benchmark of an 8,960 x 1,536 int4 weight and 512 activation rows" \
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
echo "GATE $TAG $(date '+%H:%M:%S') PASS busy=$b% waited=$(($(date +%s) - g0))s $(field "$ST" load1 available_mb swap_mb)"

cd "$PF_LINALG" || exit 2
echo "CELL $TAG start $(date '+%H:%M:%S') bin=$(basename "$BIN")"
GOMAXPROCS=12 taskset -c 0-11 "$BIN" -test.run '^$' -test.bench 'MatmulBTW4A8TilePrefill' -test.benchtime "${PF_BENCHTIME:-1s}" -test.benchmem > "$OUT/$TAG.out" 2>&1; rc=$?
kill -TERM $W 2>/dev/null; wait $W 2>/dev/null
why=$("$RT" void-rule end --start-json "$ST" --peak-json "$PK" --json-out "$EN" 2>&1 > /dev/null); erc=$?
awk -v t="$TAG" '/^Benchmark/ { n = $1; sub(/^BenchmarkMatmulBTW4A8TilePrefill\//, "", n); sub(/-[0-9]+$/, "", n)
  for (i = 2; i <= NF; i++) { if ($i == "GMAC/s") g = $(i - 1); if ($i == "ns/op") o = $(i - 1); if ($i == "allocs/op") a = $(i - 1) }
  print "  READ", t, n, g, "GMAC/s", o, "ns/op", a, "allocs/op" }' "$OUT/$TAG.out"
echo "END $TAG $(date '+%H:%M:%S') $(field "$EN" load1 available_mb swap_mb)"
n=$(grep -c '^Benchmark' "$OUT/$TAG.out")
void=
[ $rc -ne 0 ] && void="the process exited $rc"
[ -z "$void" ] && [ "$n" -ne 8 ] && void="$n readings, want 8"
[ -z "$void" ] && [ $erc -ne 0 ] && void=${why:-"void-rule end exited $erc"}
if [ -n "$void" ]; then echo "CELL $TAG VOID: $void"; exit 75; fi
echo "CELL $TAG end $(date '+%H:%M:%S') valid"
