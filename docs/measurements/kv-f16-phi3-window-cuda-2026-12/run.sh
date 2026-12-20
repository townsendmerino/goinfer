#!/usr/bin/env bash
# The gate of this folder's README.md: PHASE=ref writes the CPU references (shared timing lock), PHASE=gate runs the three cells (exclusive lock).
# RT is a repotool binary, WAIT the seconds to wait for the lock. Untimed; a phase stops at its first failure.
set -euo pipefail
cd "$(dirname "$0")/../../.."; RT=${RT:?repotool}; OUT=${OUT:?log folder}; mkdir -p "$OUT"; say() { echo "== $(date '+%F %T %Z') $*"; }
export CGO_ENABLED=0 GOINFER_HEAVY_TESTS=1 GOINFER_PREFILL_GATE_PROMPTS=b; unset GOINFER_CPU_MODEL_P3M
say "tree $(git rev-parse HEAD), dirty files: $(git status --porcelain -uno | wc -l); load $(cut -d' ' -f1-3 /proc/loadavg)"
case ${PHASE:?ref or gate} in
ref) GOINFER_CPU_REF_MODELS=P3M GOINFER_CPU_REF_KS=1900,2560,3900 "$RT" timing-lock run --shared --wait ${WAIT:-18000} --label phi3-f16-ref -- \
    go test -count=1 -tags goinfer_testhooks -run '^TestPrefillGateReference$' -v -timeout 3h ./decoder/ 2>&1 | tee "$OUT/ref.log"
  [ "$(grep -c ': 0 of 10 prompts already in the reference cache' "$OUT/ref.log")" = 3 ] && grep -q -- '--- PASS: TestPrefillGateReference/P3M ' "$OUT/ref.log" ;;
gate) nvidia-smi --query-gpu=driver_version,name,memory.used --format=csv,noheader
  for k in 3900 1900 2560; do say "cell $k"; GOINFER_CUDA_FLASH_DECODE=16 GOINFER_KV4B_GATE_K=$k GOINFER_KV4B_GATE_N=10 "$RT" timing-lock run --wait ${WAIT:-18000} --label phi3-f16-gate -- \
    go test -count=1 -tags 'cuda goinfer_testhooks' -run '^TestKV4bGate_P3M$' -v -timeout 1h ./backend/cuda/ > "$OUT/gate-$k.log" 2>&1 || true # a cell that does not pass is a result
    grep -E '^=== KV16 GATE|PRECONDITION|worst' "$OUT/gate-$k.log"; grep -q '^=== KV16 GATE' "$OUT/gate-$k.log" || { say "cell $k gave no verdict"; exit 1; }; done ;;
esac
say "PHASE=$PHASE done"
