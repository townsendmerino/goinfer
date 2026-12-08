#!/usr/bin/env bash
# Regenerate all derived capability/hardware/support/KV/option-grid docs and JSONs
# deterministically from code. Useful after merging origin/main when generated tables conflict.
#
# Usage:
#   scripts/regen_matrices.sh              # regenerate in place
#   scripts/regen_matrices.sh --reset      # reset generated files to HEAD first (clears merge conflict markers), then regenerate
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

GENERATED_FILES=(
    docs/capability-matrix.md
    docs/capability-matrix.json
    pull/capability-matrix.json
    docs/hardware-matrix.md
    docs/multimodal.md
    README.md
    docs/kv-precision-matrix.md
    docs/option-state-grid.md
)

if [[ "${1:-}" == "--reset" || "${1:-}" == "--accept-ours" ]]; then
    echo "==> resetting generated matrix/table files to HEAD"
    git checkout --ours -- "${GENERATED_FILES[@]}" 2>/dev/null || git checkout HEAD -- "${GENERATED_FILES[@]}"
fi

echo "==> regenerating matrices and support tables"
go test -count=1 ./decoder \
    -run '^(TestCapabilityMatrix|TestHardwareMatrix_fresh|TestSupportTable_fresh|TestKVPrecisionMatrix_fresh|TestOptionStateGrid_fresh)$' \
    -update

echo "==> verifying generated files are fresh"
go test -count=1 ./decoder \
    -run '^(TestCapabilityMatrix|TestHardwareMatrix_fresh|TestSupportTable_fresh|TestKVPrecisionMatrix_fresh|TestOptionStateGrid_fresh)$'

echo "VERDICT: PASS — regen_matrices"
