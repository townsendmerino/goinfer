#!/bin/bash
# KS9 FFN IPC window: widths 32, 12, 1; each plain, trace, perf; one process a cell. Run under the exclusive timing lock.
set -u; O=${1:?outdir}; D=$(cd "$(dirname "$0")" && pwd); s=$(date +%s); n=0
for w in 32 12 1; do for k in plain trace perf; do n=$((n+1))
  echo "== $n of 9: width $w $k, $(( ($(date +%s)-s)/60 )) min in"
  python3 "$D/cell.py" w$w-$k "$O" $w $k || { echo "CELL w$w-$k FAILED or VOID"; }
done; done
echo "KS9 WINDOW END $(( ($(date +%s)-s)/60 )) min"
