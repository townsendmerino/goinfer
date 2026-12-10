#!/bin/bash
# bench.sh DIR PAIRS BENCHTIME: BenchmarkAttendTileFused_prefill, old against new, interleaved base new new base, PAIRS/2
# rounds. DIR holds attn-base.test, attn-new.test and the aikit tree (the benchmark runs from linalg/attn). One line a
# reading: arm, shape, ns/score.
set -u
D=$1; R=$(( $2 / 2 )); T=$3
cd "$D/aikit/linalg/attn" || exit 2
echo "BENCH start $(date '+%Y-%m-%d %H:%M:%S %Z') load $(cut -d' ' -f1-3 /proc/loadavg)"
for r in $(seq 1 "$R"); do
  for arm in base new new base; do
    "$D/attn-$arm.test" -test.run '^$' -test.bench 'AttendTileFused_prefill/.*/.*/.*/f64exp$' -test.benchtime "$T" 2>&1 |
      awk -v a="$arm" -v r="$r" '/^Benchmark/ { sub(/^BenchmarkAttendTileFused_prefill\//, "", $1); sub(/\/f64exp-[0-9]+$/, "", $1); print "READ", r, a, $1, $(NF-1) }'
  done
  echo "ROUND $r done $(date '+%H:%M:%S') load $(cut -d' ' -f1-3 /proc/loadavg)"
done
echo "BENCH end $(date '+%H:%M:%S %Z')"
