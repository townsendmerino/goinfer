#!/bin/bash
# kwindow.sh OUT: the kernel part of the window: five rounds of four processes of aikit's int4 prefill tile benchmark,
# old new new old, each through kcell.sh. In a round the first old is matched with the first new and the second new with
# the second old: 10 pairs a shape. A void process voids its round, which runs again whole, once, after the others.
# The caller holds the machine's timing lock, exclusive. Environment: as kcell.sh, plus PF_BIN holding base.test (aikit
# at the commit the branch starts from), new.test (the branch) and repotool.
set -u
D=$(cd "$(dirname "$0")" && pwd)
O=$1
mkdir -p "$O/kernel"; O=$(cd "$O" && pwd)
sha() { sha256sum "$1" | cut -c1-16; }

echo "WINDOW start $(date '+%Y-%m-%d %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
echo "MACHINE $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) logical CPUs; boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null);" \
  "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null); driver $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null);" \
  "transparent huge pages $(cat /sys/kernel/mm/transparent_hugepage/enabled); Linux $(uname -r | cut -d- -f1) $(uname -m)"
echo "SETTINGS GOMAXPROCS=12 taskset 0-11 load cap ${PF_LOAD_CAP:-half the logical CPUs} busy max ${PF_BUSY_MAX:-10}% benchtime ${PF_BENCHTIME:-1s}"
for f in base new; do echo "BINARY $f.test sha256 $(sha "$PF_BIN/$f.test")"; done

n=0
kround() { # ROUND: its four processes; 75 when one was void
  local r=$1 arm
  for arm in base1 new1 new2 base2; do
    n=$((n + 1)); echo "== process $n: kernel round $r, $arm"
    "$D/kcell.sh" "$O/kernel" "r$r-$arm" "$PF_BIN/${arm%[12]}.test" || return 75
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
echo "WINDOW end $(date '+%H:%M:%S %Z')"
