#!/bin/bash
# screen.sh OUT: the screen. One process an arm, one binary (dec.test, built from pfaudit_test.go.txt): caps 12, 16, 24
# and 32 through the test hook (PFA_ATTN_CAP), forward at 512 tokens and backward at 3,900 so drift does not follow the
# cap; then, at 512 on the two Qwen models, 16 and 24 workers forced through GOINFER_PREFILL_ATTN_WORKERS, which the
# worker rule's unit count would otherwise hold at the head count. Every process is a cell of cell.sh, under the void
# rule. Run under the exclusive timing lock. Env as cell.sh; GOMAXPROCS is left unset.
set -u
D=$(cd "$(dirname "$0")" && pwd); O=$1; mkdir -p "$O"
echo "SCREEN start $(date '+%Y-%m-%d %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
echo "MACHINE $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'), $(nproc) logical CPUs; boost $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null); governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null); driver $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null); transparent huge pages $(cat /sys/kernel/mm/transparent_hugepage/enabled); $(uname -s) $(uname -r | cut -d- -f1) $(uname -m)"
echo "SETTINGS GOMAXPROCS=${GOMAXPROCS:-unset} load cap ${PF_LOAD_CAP:-half the logical CPUs} busy max ${PF_BUSY_MAX:-10}%"
echo "BINARY dec.test sha256 $(sha256sum "$PF_BIN/dec.test" | cut -c1-16)"
n=0; void=0
for c in "0.5B 512 2" "1.5B 512 2" "phi3-mini 512 2" "0.5B 3900 1" "1.5B 3900 1" "phi3-mini 3900 1"; do
  set -- $c; m=$1; d=$2; reps=$3
  caps="12 16 24 32"; [ "$d" = 3900 ] && caps="32 24 16 12"
  for k in $caps; do
    n=$((n+1)); echo "== process $n: $m at $d tokens, cap $k"
    PFA_ATTN_CAP=$k "$D/cell.sh" "$O/cells" "c$k-$m-$d" "$PF_BIN/dec.test" "$m" "$d" "$reps" || { void=$((void+1)); echo "VOIDCELL c$k-$m-$d"; }
  done
done
for m in 0.5B 1.5B; do
  for w in 16 24; do
    n=$((n+1)); echo "== process $n: $m at 512 tokens, $w workers forced"
    PFA_ATTN_CAP=$w GOINFER_PREFILL_ATTN_WORKERS=$w "$D/cell.sh" "$O/cells" "w$w-$m-512" "$PF_BIN/dec.test" "$m" 512 2 || { void=$((void+1)); echo "VOIDCELL w$w-$m-512"; }
  done
done
echo "SCREEN end $(date '+%H:%M:%S %Z') processes $n void $void"
