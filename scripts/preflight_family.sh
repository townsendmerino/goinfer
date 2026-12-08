#!/usr/bin/env bash
# Fast (~30s) pre-flight for model-family PRs before pushing:
#   1. quality_scan allowlist/ratchet checks (requires -tags quality_scan; untagged skips silently)
#   2. fast guard/oracle tests in decoder (admission, matrices, Metal scratch oracle, parity freshness)
#   3. CUDA pipeline, FMA, and PTX lint tests (pure-Go gpudev FMA lint everywhere; -tags cuda on Linux)
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

echo "==> quality_scan (-tags quality_scan)"
go test -count=1 -tags quality_scan ./internal/guard/qualityscan/

echo "==> internal/layout import arrows"
go test -count=1 ./internal/layout -run '^TestLayout_arrows$'

echo "==> decoder fast guard/oracle tests"
go test -count=1 ./decoder -run '^(TestMetalDecodeScratch_fromTheDeclarations|TestAdmit_table|TestSupportTable_fresh|TestCapabilityMatrix|TestHardwareMatrix_fresh|TestParityManifest_fresh|TestGatedGELUErf_sparkNamesIt|TestMetalTable_noOverclaim)$'

echo "==> backend/cuda/internal/gpudev FMA lint"
go test -count=1 ./backend/cuda/internal/gpudev -run '^TestKernelFMALint'

if [[ "$(uname -s)" == "Linux" ]]; then
    echo "==> backend/cuda pipeline & PTX lint (-tags 'cuda goinfer_testhooks')"
    go test -count=1 -tags 'cuda goinfer_testhooks' ./backend/cuda -run '^(TestPipelineLint_boundKernelsAreLaunched|TestPTX)'
    echo "==> backend/cuda/kernels FMA lint (-tags cuda)"
    go test -count=1 -tags cuda ./backend/cuda/kernels -run '^TestKernelFMALint'
else
    echo "==> skip ./backend/cuda and ./backend/cuda/kernels (-tags cuda builds on Linux only; host is $(uname -s))"
fi

echo "VERDICT: PASS — preflight_family"
