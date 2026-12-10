#!/bin/bash
# window.sh OUT "cells": the timed window.   cells: model:depth:reps ...
#
# The prefill part of the window (the kernel part is kwindow.sh): four processes a cell, A K K A, each through the PF8c cell.sh:
#   A  dec-main.test   goinfer main built against aikit at the commit the kernel branch starts from
#   K  dec-final.test  the same goinfer code built against the kernel branch
# A void process voids its cell, which runs again whole, once, after the others; a RERUN line tells pairs.py to drop
# the cell's earlier readings.
#
# The caller holds the machine's timing lock, exclusive. Environment: as kcell.sh and cell.sh.
set -u
D=$(cd "$(dirname "$0")" && pwd); C=$D/../pf8c-prefill-attn-units-2026-12-09
O=$1; cells=$2
mkdir -p "$O/cells"; O=$(cd "$O" && pwd)
sha() { sha256sum "$1" | cut -c1-16; }

echo "WINDOW start $(date '+%Y-%m-%d %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
echo "MACHINE $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) logical CPUs; boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null);" \
  "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null); driver $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null);" \
  "transparent huge pages $(cat /sys/kernel/mm/transparent_hugepage/enabled); Linux $(uname -r | cut -d- -f1) $(uname -m)"
echo "SETTINGS GOMAXPROCS=${GOMAXPROCS:-unset} load cap ${PF_LOAD_CAP:-half the logical CPUs} busy max ${PF_BUSY_MAX:-10}%"
for f in dec-main dec-final; do echo "BINARY $f.test sha256 $(sha "$PF_BIN/$f.test")"; done

n=0
bin() { case $1 in A*) echo "$PF_BIN/dec-main.test";; K*) echo "$PF_BIN/dec-final.test";; esac; }
run_cell() { # MODEL DEPTH REPS: the four processes of one cell; 75 when one was void
  local m=$1 d=$2 r=$3 arm
  for arm in A1 K1 K2 A2; do
    n=$((n + 1)); echo "== process $n: $m at $d tokens, $arm ($(basename "$(bin $arm)"))"
    "$C/cell.sh" "$O/cells" "$arm-$m-$d" "$(bin $arm)" "$m" "$d" "$r" || return 75
  done
}
echo "PREFILL start $(date '+%H:%M:%S %Z')"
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
echo "WINDOW end $(date '+%H:%M:%S %Z')"
