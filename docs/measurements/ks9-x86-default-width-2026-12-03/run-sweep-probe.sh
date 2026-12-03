#!/bin/bash
# KS9 amendments 5 (prefill width sweep with the clock) and 6 (ks-prefill's shared-tile probe). One process per cell; clock instruments as
# amendment 1 (aperf/mperf per CPU, package energy, Tctl). The caller holds the timing lock: "build" under the shared lock, "sweep" and
# "probe" under the exclusive lock.
# Quiet gate: these cells are short, and the 1-min load average only shows the previous cell's tail. Instead, each cell waits until the
# box is >= 97% idle over 2 s (max 5 min), and records the load averages. A cell that starts before that is marked VOID.
set -u
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
K=$HOME/goinfer-bench/ks; D=$K/ks9/sweep; mkdir -p $D

quiet() {  # prints idle % over 2 s
  local a b; a=($(head -1 /proc/stat)); sleep 2; b=($(head -1 /proc/stat))
  python3 - "${a[*]}" "${b[*]}" <<'EOF'
import sys
a=[int(x) for x in sys.argv[1].split()[1:]]; b=[int(x) for x in sys.argv[2].split()[1:]]
d=[y-x for x,y in zip(a,b)]; print(f"{100*(d[3]+d[4])/sum(d):.1f}")
EOF
}

cell() {  # $1 tag; rest: command
  local tag=$1; shift; local v="VOID(not quiet)"
  for w in $(seq 1 60); do local q=$(quiet); awk -v q=$q 'BEGIN{exit !(q>=97)}' && { v=""; break; }; sleep 3; done
  echo "CELL $tag start=$(date -Iseconds) idle=$q loads=$(cut -d' ' -f1-3 /proc/loadavg) $v"
  perf stat -a -A -x, -e msr/aperf/,msr/mperf/,msr/tsc/ -I 500 -o $D/$tag-freq.csv & local p1=$!
  perf stat -a -x, -e power/energy-pkg/ -I 500 -o $D/$tag-energy.csv & local p2=$!
  ( while :; do echo "$(date +%s.%N) $(sensors 2>/dev/null | awk '/^Tctl|^Tccd/{printf "%s%s ", $1, $2}')"; sleep 1; done ) > $D/$tag-temp.log & local p3=$!
  "$@" > $D/$tag.out 2>&1; local rc=$?
  kill -INT $p1 $p2; kill $p3; wait $p1 $p2 2>/dev/null
  echo "DONE $tag rc=$rc $(grep -oE 'ttft_ms=[0-9.]+|[0-9.]+ GMAC/s' $D/$tag.out | tr '\n' ' ')"
  (cd $D && python3 $K/ks9/freq.py $tag)
}

case $1 in
build)
  cd $K && [ -d aikit-ks9-probe ] || git -C $K/aikit-rel-1.85.0 worktree add -q --detach $K/aikit-ks9-probe ea987400
  cd $K/aikit-ks9-probe && git log -1 --format='probe tree %h %s' && GOWORK=off GOTOOLCHAIN=go1.27.4 go test -c -o $K/ks9/probe.test ./linalg/ && echo "PROBE BUILD OK"
  ;;
sweep)
  # amendment 5: goinfer's 1.5B prefill, K 512, fan-out width 8..32, then 12 and 32 again as an order check
  cd $K/ks5b-wt/decoder
  i=0
  for w in 8 12 16 20 24 28 32 12 32; do
    i=$((i+1))
    cell $(printf 'w%d-%02d' $w $i) env GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_MODELS=1.5B KS0_K=512 KS0_WIDTH=$w \
      $K/ks5b/decoder.test -test.v -test.run 'TestKS0_prefill$' -test.timeout 10m
  done
  echo "SWEEP END $(date -Iseconds)"
  ;;
probe)
  # amendment 6: BenchmarkKS9SharedTile, modes x {W12, W32}, forward then backward
  cd $K/aikit-ks9-probe/linalg
  i=0
  fwd=(); for m in small private panel out outline; do for w in 12 32; do fwd+=("$m $w"); done; done
  rev=(); for ((j=${#fwd[@]}-1; j>=0; j--)); do rev+=("${fwd[j]}"); done
  for s in "${fwd[@]}" "${rev[@]}"; do
    i=$((i+1)); set -- $s
    cell $(printf 'p%02d-%s-w%d' $i $1 $2) env GOMAXPROCS=32 taskset -c 0-31 \
      $K/ks9/probe.test -test.run '^$' -test.bench "BenchmarkKS9SharedTile/^$1\$/^W$2\$" -test.benchtime 4s
  done
  echo "PROBE END $(date -Iseconds)"
  ;;
esac
