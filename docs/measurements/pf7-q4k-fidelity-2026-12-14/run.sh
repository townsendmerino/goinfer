#!/usr/bin/env bash
# PF7-fidelity: the registered q4k fast-prefill fidelity cells and the owed PF7/PF5b device tests, in one process tree.
# Run it under the exclusive timing lock from the worktree root:
#   repotool timing-lock run --label pf7-fidelity -- bash docs/measurements/pf7-q4k-fidelity-2026-12-14/run.sh <test binary>
# It vets and builds the test binary itself, inside the lock, so no compile runs beside another session's timed run.
set -uo pipefail
BIN=${1:?test binary path to build}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$ROOT/docs/measurements/pf7-q4k-fidelity-2026-12-14
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
PHI3=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf

conditions() {
	echo "=== $1 start $(date '+%F %T %Z')"
	echo "loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"
	grep MemAvailable /proc/meminfo
	nvidia-smi --query-gpu=driver_version,memory.used,temperature.gpu,clocks.sm --format=csv,noheader
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
}

# The machine's photo server is paused for the run (it skews timings) unless an import is uploading; it resumes on exit.
if [ -x "$HOME/bin/immich-pause" ] && ! pgrep -x immich-go >/dev/null; then
	"$HOME/bin/immich-pause" >"$OUT/immich.log" 2>&1 && echo "paused $(date '+%F %T %Z')" >>"$OUT/immich.log"
	trap '"$HOME/bin/immich-resume" >>"$OUT/immich.log" 2>&1; echo "resumed $(date "+%F %T %Z")" >>"$OUT/immich.log"' EXIT
fi

(
	echo "=== build start $(date '+%F %T %Z') at $(git -C "$ROOT" rev-parse HEAD)"
	cd "$ROOT" && go vet -tags 'cuda goinfer_testhooks' ./backend/cuda/ &&
		go test -c -tags 'cuda goinfer_testhooks' -o "$BIN" ./backend/cuda/
	s=$?
	echo "=== build exit $s end $(date '+%F %T %Z')"
	exit $s
) >"$OUT/build.log" 2>&1 || exit 1
cd "$ROOT/backend/cuda"

MODELS="phi3:$PHI3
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

# The owed device tests: PR #1758's four groups, then PF5b (#1754).
dev() {
	local label=$1 run=$2 timeout=$3
	shift 3
	conditions "device $label"
	env "$@" "$BIN" -test.run "$run" -test.v -test.count=1 -test.timeout "$timeout"
	local s=$?
	echo "=== device $label exit $s end $(date '+%F %T %Z')"
	return $s
}
(
	s=0
	dev pf7-selectors 'TestGemmG32MMA_|TestChoosePassKernels_g32OptIn|TestFastPrefillQ4K_optionReachesThePass|TestFusedAttnNote_namesOnlyLoadedG32Gemm|TestGemmMMA_selector|TestFastPrefillFloor_selector' 20m || s=1
	dev pf7-census 'TestBackendMemoryCensus_cuda|TestBackendAdmissionCensus_cuda' 20m || s=1
	dev pf7-moerows-attn 'TestMoERows_gemma4RouterEqualsPerRow|TestAttnFused_vsExact' 20m || s=1
	dev pf7-phi3 'TestQ4KFastPrefill_phi3FidelityAndSpeed|TestFastPrefillQ4K_phi3LoadOptIn|TestQ4K_phi3ResidentMatchesCPU' 60m \
		GOINFER_HEAVY_TESTS=1 GOINFER_PHI3_MINI_GGUF="$PHI3" || s=1
	dev pf5b 'TestMoEExpertMajorGemma4CUDA_bitIdentical$|TestMoEExpertMajorCUDA_residualIdentical$' 20m || s=1
	exit $s
) >"$OUT/device-tests.log" 2>&1 || rc=1
exit $rc
