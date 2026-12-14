#!/usr/bin/env bash
# PF7-fidelity: the registered q4k fast-prefill fidelity cells and the owed PF7/PF5b device tests, in one process tree.
# Run it under the exclusive timing lock from the worktree root:
#   repotool timing-lock run --label pf7-fidelity -- bash docs/measurements/pf7-q4k-fidelity-2026-12-14/run.sh <test binary>
# The test binary is built beforehand with: go test -c -tags 'cuda goinfer_testhooks' -o <test binary> ./backend/cuda/
set -uo pipefail
BIN=${1:?test binary}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$ROOT/docs/measurements/pf7-q4k-fidelity-2026-12-14
cd "$ROOT/backend/cuda"

conditions() {
	echo "=== $1 start $(date '+%F %T %Z')"
	echo "loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"
	grep MemAvailable /proc/meminfo
	nvidia-smi --query-gpu=driver_version,memory.used,temperature.gpu,clocks.sm --format=csv,noheader
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
}

MODELS="phi3:$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf
qwen15:$HOME/models/qwen15/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
qwen7:$HOME/models/qwen2.5-7b-instruct-q4_k_m.gguf"

# Fit check first: load each model with the run's options and log its resident plan (or the refusal), no cells.
{
	for m in $MODELS; do
		conditions "fit ${m%%:*}"
		GOINFER_HEAVY_TESTS=1 GOINFER_Q4K_FIDELITY_GGUF=${m#*:} GOINFER_Q4K_FIDELITY_DEPTHS=plan \
			"$BIN" -test.run 'TestQ4KFastPrefill_modelFidelity$' -test.v -test.count=1 -test.timeout 10m
		echo "=== fit ${m%%:*} exit $?"
	done
} >"$OUT/fit-check.log" 2>&1

rc=0
for m in $MODELS; do
	name=${m%%:*} path=${m#*:}
	(
		conditions "fidelity $name"
		GOINFER_HEAVY_TESTS=1 GOINFER_Q4K_FIDELITY_GGUF=$path GOINFER_Q4K_FIDELITY_DEPTHS=512,1024,max \
			"$BIN" -test.run 'TestQ4KFastPrefill_modelFidelity$' -test.v -test.count=1 -test.timeout 60m
		s=$?
		echo "=== fidelity $name exit $s end $(date '+%F %T %Z')"
		exit $s
	) >"$OUT/fidelity-$name.log" 2>&1 || rc=1
done

{
	conditions "device tests"
	"$BIN" -test.run 'TestGemmG32MMA_|TestChoosePassKernels_g32OptIn|TestFusedAttnNote_namesOnlyLoadedG32Gemm|TestGemmMMA_selector|TestFastPrefillFloor_selector' \
		-test.v -test.count=1 -test.timeout 20m
	s1=$?
	echo "=== PF7 device tests exit $s1"
	"$BIN" -test.run 'TestMoEExpertMajorGemma4CUDA_bitIdentical$|TestMoEExpertMajorCUDA_residualIdentical$' \
		-test.v -test.count=1 -test.timeout 20m
	s2=$?
	echo "=== PF5b device tests exit $s2 end $(date '+%F %T %Z')"
	[ "$s1" -eq 0 ] && [ "$s2" -eq 0 ]
} >"$OUT/device-tests.log" 2>&1 || rc=1
exit $rc
