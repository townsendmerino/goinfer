#!/usr/bin/env bash
# Apple M1 Pro Metal agent checks and multi-model unload/reload drain soak (README.md beside this file).
#
#   run.sh <goinfer-serve binary built from backend/metal/cmd/serve> <hostmem binary> <out dir> [cycles] [phases]
#
# Run under the exclusive timing lock so nothing shares the GPU during the checks or soak.
set -uo pipefail

BIN=$1
HM=$2
OUT=$3
CYCLES=${4:-20}
PHASES=${5:-1 2}
HERE=$(cd "$(dirname "$0")" && pwd)
M=${MODELS:-$HOME/models}
PORT=18442
BASE=http://127.0.0.1:$PORT
mkdir -p "$OUT"
T0=$(date +%s)
say() { echo "[$(( $(date +%s) - T0 ))s] $*"; }

start() { # start <tag> <serve flags...>
	local tag=$1
	shift
	"$BIN" --addr 127.0.0.1:$PORT --backend metal --require-backend --ctx 4096 "$@" >"$OUT/$tag.serve.log" 2>&1 &
	echo $! >"$OUT/$tag.pid"
	for _ in $(seq 1 300); do
		curl -sf -H "Authorization: Bearer ${PROBE_API_KEY:-}" "$BASE/health" >/dev/null 2>&1 && {
			say "$tag: serving (pid $(cat "$OUT/$tag.pid"))"
			return 0
		}
		kill -0 "$(cat "$OUT/$tag.pid")" 2>/dev/null || {
			say "$tag: server exited"
			tail -20 "$OUT/$tag.serve.log"
			return 1
		}
		sleep 1
	done
	say "$tag: not serving after 300s"
	return 1
}

stop() { # stop <tag>
	local pid
	pid=$(cat "$OUT/$1.pid")
	kill "$pid" 2>/dev/null
	wait "$pid" 2>/dev/null
	# Let macOS IOGPU finish reclaiming wired Metal device pages before the next server probes available memory.
	sleep 3
}

# Phase 1: goinfer-serve check and two-turn KV-reuse probe across locally cached Metal-resident families.
FAMILIES=(
	"qwen2_coder_1_5b|$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf|"
	"gemma3_4b|$M/gemma-3-4b-it-gguf/gemma-3-4b-it-Q4_K_M.gguf|--quant int4"
	"phi3_mini|$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf|"
)

if [[ " $PHASES " == *" 1 "* ]]; then
	say "phase 1: serve check over ${#FAMILIES[@]} Metal-resident families"
	rm -f "$OUT/multiturn.tsv"
	n=0
	for f in "${FAMILIES[@]}"; do
		IFS='|' read -r fam path extra <<<"$f"
		n=$((n + 1))
		say "phase 1: family $n/${#FAMILIES[@]} $fam ($path $extra)"
		# shellcheck disable=SC2086
		start "check-$fam" --model "$path" $extra || continue
		grep -E "decode path:|fit:|KV plan:" "$OUT/check-$fam.serve.log" | head -4
		"$BIN" check "$BASE" >"$OUT/check-$fam.txt" 2>&1
		say "phase 1: $fam check exit $?: $(tail -1 "$OUT/check-$fam.txt")"
		python3 "$HERE/probe.py" multiturn "$BASE" "$fam" "$OUT/multiturn.tsv"
		stop "check-$fam"
	done
fi

if [[ " $PHASES " != *" 2 "* ]]; then
	say "done"
	exit 0
fi

# Phase 2: two Metal-resident models in one server, CYCLES of concurrent chat, in-flight unload, drain, and reload.
say "phase 2: Metal drain soak, $CYCLES cycles"
SOAK=(
	"coder=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
	"small=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
)
PROBE_API_KEY=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
export PROBE_API_KEY
start soak --allow-admin --api-key "$PROBE_API_KEY" --kv-host-bytes 0 --model "${SOAK[0]}" --model "${SOAK[1]}" || exit 1
python3 "$HERE/probe.py" soak "$BASE" "$(cat "$OUT/soak.pid")" "$CYCLES" "$OUT/soak-$CYCLES.tsv" "$HM" "${SOAK[@]}"
rc=$?
say "phase 2: soak exit $rc"

# Capture goroutine count via SIGQUIT at exit (as in cuda-agent-and-drain-2026-12-20).
SPID=$(cat "$OUT/soak.pid")
kill -QUIT "$SPID" 2>/dev/null
wait "$SPID" 2>/dev/null
GOROUTINES=$(grep -c '^goroutine [0-9]' "$OUT/soak.serve.log" || true)
printf "cycles\tgoroutines_at_exit\n%d\t%d\n" "$CYCLES" "$GOROUTINES" >"$OUT/goroutines.tsv"
say "phase 2: goroutines at exit = $GOROUTINES"
exit "$rc"
