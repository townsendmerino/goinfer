#!/bin/bash
# window.sh OUT "cells": the timed window.   cells: model:depth:reps ...
#
# Part 1, the kernel: five rounds of four processes of aikit's fused-tile benchmark, old new new old, each through
# kcell.sh. In a round the first old is matched with the first new and the second new with the second old: 10 pairs a
# shape. A void process voids its round, which runs again whole, once, after the others.
#
# Part 2, the prefill: four processes a cell, A K K A, each through the PF8c cell.sh:
#   A  dec-main.test   goinfer main built against aikit at the commit the kernel branch starts from
#   K  dec-final.test  the same goinfer code built against the kernel branch
# A void process voids its cell, which runs again whole, once, after the others; a RERUN line tells pairs.py to drop
# the cell's earlier readings.
#
# The caller holds the machine's timing lock, exclusive. Environment: as kcell.sh and cell.sh.
set -u
D=$(cd "$(dirname "$0")" && pwd); C=$D/../pf8c-prefill-attn-units-2026-12-09
O=$1; cells=$2
mkdir -p "$O/kernel" "$O/cells"; O=$(cd "$O" && pwd)
sha() { sha256sum "$1" | cut -c1-16; }

echo "WINDOW start $(date '+%Y-%m-%d %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
echo "MACHINE $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) logical CPUs; boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null);" \
  "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null); driver $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null);" \
  "transparent huge pages $(cat /sys/kernel/mm/transparent_hugepage/enabled); Linux $(uname -r | cut -d- -f1) $(uname -m)"
echo "SETTINGS GOMAXPROCS=${GOMAXPROCS:-unset} load cap ${PF_LOAD_CAP:-half the logical CPUs} busy max ${PF_BUSY_MAX:-10}% benchtime ${PF_BENCHTIME:-2s}"
for f in attn-base attn-new dec-main dec-final; do echo "BINARY $f.test sha256 $(sha "$PF_BIN/$f.test")"; done

n=0
kround() { # ROUND: its four processes; 75 when one was void
  local r=$1 arm
  for arm in base1 new1 new2 base2; do
    n=$((n + 1)); echo "== process $n: kernel round $r, $arm"
    "$D/kcell.sh" "$O/kernel" "r$r-$arm" "$PF_BIN/attn-${arm%[12]}.test" || return 75
  done
}
echo "KERNEL start $(date '+%H:%M:%S %Z')"
redo=
for r in 1 2 3 4 5; do
  kround $r || { echo "VOIDROUND $r: void; the round runs again after the others"; redo="$redo $r"; }
done
for r in $redo; do
  mkdir -p "$O/void"
  for f in "$O"/kernel/r$r-*; do [ -e "$f" ] && mv "$f" "$O/void/"; done
  echo "KRERUN $r"
  kround $r || echo "VOIDROUND $r: void again; not run a third time"
done
echo "KERNEL end $(date '+%H:%M:%S %Z')"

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
