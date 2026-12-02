#!/bin/bash
# KS0 window 1 on nobara: a1 read ladder, a2 roofs (int8 probe + aikit tools/roofline), a3 decode attribution.
# Holds the exclusive timing lock for the whole window. Pre-registration: goinfer-notes tasks/task-cpu-kernel-speed-2026-12.md § "KS0".
set -u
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
echo "KS0 window 1 start $(date -Iseconds) host=$(hostname) cpu=$(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2);print $2}') kernel=$(uname -r) gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) driver=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver) thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled) smt=$(cat /sys/devices/system/cpu/smt/control) goinfer=$(git -C $GI rev-parse --short HEAD) aikit=$(git -C $AK rev-parse --short HEAD)"
grep -m1 microcode /proc/cpuinfo

cell a1-spread
READBW_THREADS=1,2,4,6,8,12,16,24,32 OMP_PLACES=cores OMP_PROC_BIND=spread $BIN/readbw 2>&1
cell a1-packed
READBW_THREADS=1,2,4,6,8,12,16,24,32 OMP_PLACES=threads OMP_PROC_BIND=close $BIN/readbw 2>&1
cell a2-int8probe
taskset -c 2 $BIN/int8peak
cell a2-roofline
(cd $AK && GOWORK=off go run -C tools ./roofline --int8-roof 154.2 --int8-roof-source "goinfer docs/measurements/ks0-2026-12-01/int8peak.c, VPMADDWD ymm, measured on this core 2026-12-01" 2>&1)
for m in 0.5B 1.5B phi3-mini; do
  cell "a3-$m"
  (cd $GI/decoder && GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_MODELS=$m timeout 2400 $BIN/decoder.test -test.v -test.run 'TestKS0_decodeAttribution$' -test.timeout 40m 2>&1)
  echo "a3-$m rc=$?"
done
echo "KS0 window 1 end $(date -Iseconds)"
