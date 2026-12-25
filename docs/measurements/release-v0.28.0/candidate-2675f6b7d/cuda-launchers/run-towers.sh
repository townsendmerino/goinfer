#!/usr/bin/env bash
# The CUDA image towers' real-checkpoint tests, which no gate cell runs (evidence, not a gate record).
set -uo pipefail
. "$(dirname "$0")/env.sh"; need_rev; start towers
O=$L/towers-heavy; mkdir -p $O $L/records
prov "towers start" | tee $O/provenance.txt
GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 30m -tags 'cuda goinfer_testhooks' -v ./backend/cuda/internal/towers/ 2>&1 | tee $O/towers-heavy.log
rc=${PIPESTATUS[0]}
p=$(grep -cE '^--- PASS' $O/towers-heavy.log); s=$(grep -cE '^--- SKIP' $O/towers-heavy.log); f=$(grep -cE '^--- FAIL' $O/towers-heavy.log)
ap=$(grep -cE '^ *--- PASS' $O/towers-heavy.log); as=$(grep -cE '^ *--- SKIP' $O/towers-heavy.log); af=$(grep -cE '^ *--- FAIL' $O/towers-heavy.log)
reds=$(grep -E -- '^--- FAIL: ' $O/towers-heavy.log | awk '{print $3}' | tr '\n' ' ')
prov "towers end rc=$rc" | tee -a $O/provenance.txt
verdict towers "rc=$rc; with subtests $ap pass $as skip $af fail (top-level $p/$s/$f)${reds:+; red: $reds}"
exit $rc
