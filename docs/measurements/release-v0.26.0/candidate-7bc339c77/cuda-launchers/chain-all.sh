#!/usr/bin/env bash
# After the v18 rebuild: run 1 (the CUDA GPU gate, re-run) then runs 2-4 (chain-2-4.sh), one at a time. Stops if the rebuild did not finish clean.
set -uo pipefail
D=$HOME/goinfer-logs/relgate-2026-11-28
while kill -0 "$(cat $D/giw-v18/rebuild.pid)" 2>/dev/null; do sleep 30; done
grep -q 'ALL DONE .* bad=0' $D/giw-v18/rebuild.out || { echo "STOP $(date '+%F %T %Z'): the rebuild did not finish clean; see giw-v18/rebuild.out"; exit 2; }
echo "== $(date '+%F %T %Z') rebuild clean; run 1 (GPU gate) starts"
bash $D/run1-gate-gpu.sh > $D/run1-gate-gpu.out 2>&1
echo "== $(date '+%F %T %Z') run 1 rc=$?"
echo 999999999 > $D/run1.pid
exec bash $D/chain-2-4.sh
