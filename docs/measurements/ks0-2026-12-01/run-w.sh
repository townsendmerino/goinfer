#!/bin/bash
# KS0 window $W on nobara (amendment 2). W=2: a3 phi3-mini depth-128 re-run, a4 prefill, bytes. W=3: b widths and the 1.5B attention arm. W=4: the phi3-mini attention arm.
# Holds the exclusive timing lock for the whole window. Pre-registration: goinfer-notes tasks/task-cpu-kernel-speed-2026-12.md § "KS0".
set -u
W=${W:?set W to 2, 3 or 4}
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
KS=$HOME/goinfer-bench/ks
BIN=$KS/ks0
LOG=$KS/ks0/logs
GI=$KS/ks-lead-ks0
AK=$KS/aikit-ks-lead-ks0
mkdir -p "$LOG"
cell() { # name: record load, memory, temperatures at a cell's start; wait (max 5 min) for the 1-min load to fall under 1.0
  for i in $(seq 1 30); do read l _ < /proc/loadavg; awk -v l=$l 'BEGIN{exit !(l<1.0)}' && break; sleep 10; done
  read l1 l5 l15 _ < /proc/loadavg
  ma=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  tc=$(sensors 2>/dev/null | awk '/Tctl|Tccd/{printf "%s%s ", $1, $2}')
  v=""; awk -v l=$l1 'BEGIN{exit !(l>=1.0)}' && v=" VOID(load)"
  echo "CELL $1 start=$(date -Iseconds) load=$l1/$l5/$l15 memavail_mb=$ma temps=$tc$v"
}
echo "KS0 window $W start $(date -Iseconds) host=$(hostname) cpu=$(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2);print $2}') kernel=$(uname -r) gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) driver=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver) thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled) smt=$(cat /sys/devices/system/cpu/smt/control) goinfer=$(git -C $GI rev-parse --short HEAD) aikit=$(git -C $AK rev-parse --short HEAD)"
grep -m1 microcode /proc/cpuinfo

T=$BIN/decoder.test
run() { # run VAR=val ... -- test-flags...
  local envs=() ; while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  (cd $GI/decoder && env GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 "${envs[@]}" timeout 3000 $T -test.v -test.timeout 50m "$@" 2>&1)
  echo "rc=$?"
}
case $W in
2)
  cell a3-phi3-mini-128-rerun; run KS0_MODELS=phi3-mini KS0_DEPTHS=128 -- -test.run 'TestKS0_decodeAttribution$'
  for m in 0.5B 1.5B phi3-mini; do cell "a4-$m"; run KS0_MODELS=$m -- -test.run 'TestKS0_prefill$'; done
  for m in 0.5B 1.5B phi3-mini; do cell "bytes-$m"; run KS0_MODELS=$m -- -test.run 'TestKS0_bytes$'; done
  ;;
3)
  for m in 0.5B 1.5B phi3-mini; do cell "b-$m-128"; run KS0_MODELS=$m KS0_DEPTHS=128 -- -test.run 'TestKS0_widthSweepLanes$'; done
  cell b-1.5B-3900; run KS0_MODELS=1.5B KS0_DEPTHS=3900 -- -test.run 'TestKS0_widthSweepLanes$'
  for c in 6 8 12 16 24 32 32 24 16 12 8 6; do cell "battn-1.5B-cap$c"; run KS0_MODELS=1.5B KS0_ATTN_CAP=$c -- -test.run 'TestKS0_attnWidth$'; done
  ;;
4)
  for c in 6 8 12 16 24 32; do cell "battn-phi3-mini-cap$c"; run KS0_MODELS=phi3-mini KS0_ATTN_CAP=$c -- -test.run 'TestKS0_attnWidth$'; done
  for c in 6 7 14 16 16 14 7 6; do cell "battn-0.5B-cap$c"; run KS0_MODELS=0.5B KS0_ATTN_CAP=$c -- -test.run 'TestKS0_attnWidth$'; done
  ;;
esac
echo "KS0 window $W end $(date -Iseconds)"
