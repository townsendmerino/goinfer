#!/bin/bash
# window.sh OUT "cells": the timed window, then the memory runs.   cells: model:depth:reps ...
#
# Six processes a cell, A K F F K A, each through cell.sh:
#   A  dec-base.test   goinfer main with the aikit it pins
#   K  dec-aikit.test  the same goinfer code with only the aikit pin moved; it shows which part does what and decides nothing
#   F  dec-final.test  this change
# A void process voids its cell: the cell stops there and runs again, whole and in the same order, after the others,
# once. Its void files move to OUT/void and a RERUN line tells pairs.py to drop the cell's earlier readings.
#
# The memory runs are one-prompt processes at 3,900 tokens (no warm-up, one generation), three an arm for each Qwen
# model: under cell.sh on the laptop, whose `time -l` reports the peak memory footprint, and under rsswatch.py on Linux,
# with transparent huge pages as the system has them and again with them off for the process.
#
# The caller holds the machine's timing lock, exclusive. Environment: as cell.sh.
set -u
D=$(cd "$(dirname "$0")" && pwd); . "$D/models.sh"
O=$1; cells=$2
mkdir -p "$O/cells" "$O/mem"; O=$(cd "$O" && pwd)
bin() { case $1 in A*) echo "$PF_BIN/dec-base.test";; K*) echo "$PF_BIN/dec-aikit.test";; F*) echo "$PF_BIN/dec-final.test";; esac; }
sha() { (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -c1-16; }
n=0
run_cell() { # MODEL DEPTH REPS: the six processes of one cell; 75 when one was void
  local m=$1 d=$2 r=$3 arm
  for arm in A1 K1 F1 F2 K2 A2; do
    n=$((n + 1)); echo "== process $n: $m at $d tokens, $arm ($(basename "$(bin $arm)"))"
    "$D/cell.sh" "$O/cells" "$arm-$m-$d" "$(bin $arm)" "$m" "$d" "$r" || return 75
  done
}

echo "WINDOW start $(date '+%Y-%m-%d %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
if [ "$(uname)" = Linux ]; then
  echo "MACHINE $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) logical CPUs; boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null);" \
    "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null); driver $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null);" \
    "transparent huge pages $(cat /sys/kernel/mm/transparent_hugepage/enabled); Linux $(uname -r | cut -d- -f1) $(uname -m)"
else
  echo "MACHINE $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) CPUs, $(($(sysctl -n hw.memsize) >> 30)) GB; $(pmset -g batt | head -1); macOS $(sw_vers -productVersion) $(uname -m)"
fi
echo "SETTINGS GOMAXPROCS=${GOMAXPROCS:-unset} load cap ${PF_LOAD_CAP:-half the logical CPUs} busy max ${PF_BUSY_MAX:-10}%"
for f in base aikit final; do echo "BINARY dec-$f.test sha256 $(sha "$PF_BIN/dec-$f.test")"; done

redo=
for c in $cells; do
  IFS=: read -r m d r <<< "$c"
  run_cell "$m" "$d" "$r" || { echo "VOIDCELL $m@$d: void; the cell runs again after the others"; redo="$redo $c"; }
done
for c in $redo; do
  IFS=: read -r m d r <<< "$c"
  mkdir -p "$O/void"
  for f in "$O"/cells/*-"$m-$d".*; do [ -e "$f" ] && mv "$f" "$O/void/"; done
  echo "RERUN $m@$d"
  run_cell "$m" "$d" "$r" || echo "VOIDCELL $m@$d: void again; not run a third time"
done
echo "WINDOW timed cells end $(date '+%H:%M:%S %Z')"

echo "MEMORY start $(date '+%H:%M:%S %Z')"
if [ "$(uname)" = Linux ]; then
  export GOINFER_MEASURE_TESTS=1 PFA_DEPTH=3900 PFA_REPS=1 PFA_NOWARM=1
  cd "$PF_DECODER" || exit 2
  for m in 0.5B 1.5B; do
    for mode in thp nothp; do
      for i in 1 2 3; do
        for arm in A F; do
          flag=; [ $mode = nothp ] && flag=--nothp
          out=$O/mem/$arm-$m-$mode-$i.out
          line=$(PFA_MODEL="$(spec $m)" RSSWATCH_OUT="$out" python3 "$D/rsswatch.py" $flag "$(bin $arm)" -test.run '^TestPFAudit$' -test.v -test.timeout 30m)
          echo "MEM $m@3900 $mode $arm $i: $line | $(grep -o 'mallocs.*heap in use' "$out" | head -1) | $(grep -o 'ttft [0-9.]* ms' "$out" | head -1)"
        done
      done
    done
  done
else
  for i in 1 2 3; do
    for m in 0.5B 1.5B; do
      for arm in A F; do
        PFA_NOWARM=1 "$D/cell.sh" "$O/mem" "m$arm$i-$m-3900" "$(bin $arm)" "$m" 3900 1
      done
    done
  done
fi
echo "WINDOW end $(date '+%H:%M:%S %Z')"
