#!/usr/bin/env bash
# PF7-fidelity: the registered Qwen max cell as first registered (5 prompts, do-nothing arm on each), run after the amended 2-prompt cell once its cost was measured.
# Run under the exclusive timing lock from the worktree root:
#   repotool timing-lock run --label pf7-fidelity-qwen -- bash docs/measurements/pf7-q4k-fidelity-2026-12-14/run-qwen-max.sh <test binary>
set -uo pipefail
BIN=${1:?test binary path to build}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$ROOT/docs/measurements/pf7-q4k-fidelity-2026-12-14
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH

conditions() {
	echo "=== $1 start $(date '+%F %T %Z')"
	echo "loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"
	grep MemAvailable /proc/meminfo
	nvidia-smi --query-gpu=driver_version,memory.used,temperature.gpu,clocks.sm --format=csv,noheader
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
}

if [ -x "$HOME/bin/immich-pause" ] && ! pgrep -x immich-go >/dev/null; then
	"$HOME/bin/immich-pause" >>"$OUT/immich.log" 2>&1 && echo "paused $(date '+%F %T %Z')" >>"$OUT/immich.log"
	trap '"$HOME/bin/immich-resume" >>"$OUT/immich.log" 2>&1; echo "resumed $(date "+%F %T %Z")" >>"$OUT/immich.log"' EXIT
fi

(
	echo "=== build start $(date '+%F %T %Z') at $(git -C "$ROOT" rev-parse HEAD)"
	cd "$ROOT" && go vet -tags 'cuda goinfer_testhooks' ./backend/cuda/ &&
		go test -c -tags 'cuda goinfer_testhooks' -o "$BIN" ./backend/cuda/
	s=$?
	echo "=== build exit $s end $(date '+%F %T %Z')"
	exit $s
) >"$OUT/build-qwen-max.log" 2>&1 || exit 1
cd "$ROOT/backend/cuda"

rc=0
for m in qwen15:$HOME/models/qwen15/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf qwen7:$HOME/models/qwen2.5-7b-instruct-q4_k_m.gguf; do
	name=${m%%:*} path=${m#*:}
	(
		conditions "fidelity $name max"
		GOINFER_HEAVY_TESTS=1 GOINFER_Q4K_FIDELITY_GGUF=$path GOINFER_Q4K_FIDELITY_DEPTHS=max \
			"$BIN" -test.run 'TestQ4KFastPrefill_modelFidelity$' -test.v -test.count=1 -test.timeout 90m
		s=$?
		echo "=== fidelity $name exit $s end $(date '+%F %T %Z')"
		exit $s
	) >"$OUT/fidelity-$name-max.log" 2>&1 || rc=1
done

exit $rc
