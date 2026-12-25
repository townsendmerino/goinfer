#!/usr/bin/env bash
# linux deferred tests: gate quick -full against v0.27.0, 120 m per cell, cgo on. The record is moved out of the worktree.
set -uo pipefail
. "$(dirname "$0")/env.sh"; need_rev; start quick
O=$L/quick-full; mkdir -p $O $L/records
prov "quick -full start" | tee $O/provenance.txt
go run ./cmd/gate quick -full -base v0.27.0 -timeout 120m 2>&1 | tee $O/gate-quick-full.log
rc=${PIPESTATUS[0]}
R=$(ls -dt $TMPDIR/gate-quick-*/ 2>/dev/null | head -1); [ -n "$R" ] && cp -a "$R" $O/rundir
mv docs/measurements/quick-full/linux-amd64-*-56a31680.json $L/records/ 2>/dev/null || echo "no quick -full record written"
prov "quick -full end rc=$rc" | tee -a $O/provenance.txt
sed 's/\x1b\[[0-9;]*m//g' $O/gate-quick-full.log > $O/plain.txt
counts=$(grep -E '^ +(tests|lint|goldens|cells) ' $O/plain.txt | sed 's/^ *//; s/  */ /g' | tr '\n' ';')
reds=$(grep -h -E -- '^--- FAIL: ' $O/rundir/test_*.log 2>/dev/null | awk '{print $3}' | sort -u | tr '\n' ' ')
cells=$(grep -E '^ +\[[0-9]+/[0-9]+\] +FAIL' $O/plain.txt | sed -E 's/^ +\[[0-9/]+\] +FAIL +//; s/  .*//' | tr '\n' ';')
verdict quick "$([ $rc = 0 ] && echo GREEN || echo RED) rc=$rc; $counts${reds:+ red tests: $reds}${cells:+ red cells: $cells}"
exit $rc
