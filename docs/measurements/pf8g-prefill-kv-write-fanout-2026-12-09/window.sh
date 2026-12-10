#!/bin/bash
# window.sh OUT "cells": the timed window, then the memory runs.   cells: model:depth:reps ...
#
# Four processes a cell, A F F A, each through PF8c's cell.sh (its gate, void rule and readings; `models.sh` there names
# the files):
#   A  dec-base.test   goinfer main
#   F  dec-final.test  main with Cache.AppendRows
# A void process voids its cell: the cell runs again, whole and in the same order, after the others, once; its void files
# move to OUT/void and a RERUN line tells PF8c's pairs.py to drop the cell's earlier readings.
#
# The memory runs are one-prompt processes at 3,900 tokens on Phi-3-mini (no warm-up, one generation), three an arm, A F
# A F A F, each under cell.sh (`time -v` reports the peak resident set).
#
# The caller holds the machine's timing lock, exclusive. Environment: as cell.sh (PF_BIN holds the test binaries and
# repotool; PF_DECODER is the decoder package directory).
set -u
D=$(cd "$(dirname "$0")" && pwd); P=$D/../pf8c-prefill-attn-units-2026-12-09; . "$P/models.sh"
O=$1; cells=$2
mkdir -p "$O/cells" "$O/mem"; O=$(cd "$O" && pwd)
bin() { case $1 in A*) echo "$PF_BIN/dec-base.test";; F*) echo "$PF_BIN/dec-final.test";; esac; }
sha() { (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -c1-16; }
n=0
run_cell() { # MODEL DEPTH REPS: the four processes of one cell; 75 when one was void
  local m=$1 d=$2 r=$3 arm
  for arm in A1 F1 F2 A2; do
    n=$((n + 1)); echo "== process $n: $m at $d tokens, $arm ($(basename "$(bin $arm)"))"
    "$P/cell.sh" "$O/cells" "$arm-$m-$d" "$(bin $arm)" "$m" "$d" "$r" || return 75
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
for f in base final; do echo "BINARY dec-$f.test sha256 $(sha "$PF_BIN/dec-$f.test")"; done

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
for i in 1 2 3; do
  for arm in A F; do
    PFA_NOWARM=1 "$P/cell.sh" "$O/mem" "m$arm$i-phi3-mini-3900" "$(bin $arm)" phi3-mini 3900 1
  done
done
echo "WINDOW end $(date '+%H:%M:%S %Z')"
