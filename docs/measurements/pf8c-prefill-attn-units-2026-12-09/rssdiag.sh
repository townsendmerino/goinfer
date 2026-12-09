#!/bin/bash
# rssdiag.sh OUT: why the three-pass 0.5B process at 3,900 tokens peaks higher in resident memory on the new build on
# Linux although its Go heap is smaller. For the old and the new build, two processes each: the peak resident memory and
# what it was made of (rsswatch.py), with transparent huge pages as the system has them and off, and the Go
# scavenger's own count of memory returned to the OS (GODEBUG=scavtrace=1). Untimed: the caller holds the timing lock
# shared. Env: PF_BIN (the binaries), PF_DECODER (the decoder package directory); GOMAXPROCS as in the window.
set -u
D=$(cd "$(dirname "$0")" && pwd); . "$D/models.sh"
O=$1; mkdir -p "$O"
export GOINFER_MEASURE_TESTS=1 PFA_MODEL="$(spec 0.5B)" PFA_DEPTH=3900 PFA_REPS=2 GOMAXPROCS=${GOMAXPROCS:-12} GODEBUG=scavtrace=1
cd "$PF_DECODER" || exit 2
echo "RSSDIAG start $(date '+%Y-%m-%d %H:%M:%S %Z')"
for mode in thp nothp; do
  for i in 1 2; do
    for arm in base final; do
      flag=; [ $mode = nothp ] && flag=--nothp
      out=$O/$arm-$mode-$i.out
      line=$(RSSWATCH_OUT="$out" python3 "$D/rsswatch.py" $flag "$PF_BIN/dec-$arm.test" -test.run '^TestPFAudit$' -test.v -test.timeout 30m)
      echo "DIAG $mode $arm $i: $line | $(grep -o 'heap sys [0-9.]* MB  sys [0-9.]* MB' "$out" | tail -1) | last $(grep '^scav ' "$out" | tail -1) | scav lines $(grep -c '^scav ' "$out")"
    done
  done
done
echo "RSSDIAG end $(date '+%H:%M:%S %Z')"
