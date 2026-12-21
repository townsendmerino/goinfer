#!/usr/bin/env bash
# CUDA agent checks and the load/unload drain soak; README.md beside this file says what each phase records.
#
#   run.sh <goinfer-serve binary built with -tags cuda> <out dir> [cycles] [phases]
#
# phases is "1 2" by default; "2" runs the soak alone.
# Run it under the exclusive timing lock (it holds the card throughout). Models are read from $MODELS (default ~/models),
# which must be local disk.
set -uo pipefail
BIN=$1
OUT=$2
CYCLES=${3:-20}
PHASES=${4:-1 2}
HERE=$(cd "$(dirname "$0")" && pwd)
M=${MODELS:-$HOME/models}
PORT=18440
BASE=http://127.0.0.1:$PORT
mkdir -p "$OUT"
T0=$(date +%s)
say() { echo "[$(( $(date +%s) - T0 ))s] $*"; }

start() { # start <tag> <serve flags...>
	local tag=$1
	shift
	"$BIN" --addr 127.0.0.1:$PORT --backend cuda --require-backend --ctx 8192 "$@" >"$OUT/$tag.serve.log" 2>&1 &
	echo $! >"$OUT/$tag.pid"
	for _ in $(seq 1 600); do
		curl -sf -H "Authorization: Bearer ${PROBE_API_KEY:-}" "$BASE/health" >/dev/null 2>&1 && { say "$tag: serving (pid $(cat "$OUT/$tag.pid"))"; return 0; }
		kill -0 "$(cat "$OUT/$tag.pid")" 2>/dev/null || { say "$tag: server exited"; tail -20 "$OUT/$tag.serve.log"; return 1; }
		sleep 1
	done
	say "$tag: not serving after 600s"
	return 1
}
stop() { # stop <tag>
	local pid
	pid=$(cat "$OUT/$1.pid")
	kill "$pid" 2>/dev/null
	wait "$pid" 2>/dev/null
}

# Phase 1: goinfer-serve check and a two-turn reuse probe, one family at a time.
FAMILIES=(
	"qwen2|$M/qwen2.5-7b-instruct-q4_k_m.gguf|"
	"qwen3|$M/qwen3-8b-gguf/Qwen3-8B-Q4_K_M.gguf|"
	"llama|$M/llama-3.2-1b-instruct-q4_k_m.gguf|"
	"gpt_oss|$M/gpt-oss-20b-MXFP4.gguf|--moe-cache-experts"
)
[[ " $PHASES " == *" 1 "* ]] && say "phase 1: serve check over ${#FAMILIES[@]} families"
n=0
[[ " $PHASES " == *" 1 "* ]] && for f in "${FAMILIES[@]}"; do
	IFS='|' read -r fam path extra <<<"$f"
	n=$((n + 1))
	say "phase 1: family $n/${#FAMILIES[@]} $fam ($path $extra)"
	# shellcheck disable=SC2086
	start "check-$fam" --model "$path" $extra || continue
	grep -E "decode path|expert cache:" "$OUT/check-$fam.serve.log" | head -3
	"$BIN" check "$BASE" >"$OUT/check-$fam.txt" 2>&1
	say "phase 1: $fam check exit $?: $(tail -1 "$OUT/check-$fam.txt")"
	python3 "$HERE/probe.py" multiturn "$BASE" "$fam" "$OUT/multiturn.tsv"
	stop "check-$fam"
done

# Phase 2: two models in one server, CYCLES of concurrent chat, unload (the first with requests in flight), reload.
[[ " $PHASES " == *" 2 "* ]] || { say "done"; exit 0; }
say "phase 2: drain soak, $CYCLES cycles"
SOAK=("coder=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf" "llama=$M/llama-3.2-1b-instruct-q4_k_m.gguf")
# --allow-admin needs --api-key: a key for this run only.
PROBE_API_KEY=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
export PROBE_API_KEY
start soak --allow-admin --api-key "$PROBE_API_KEY" --model "${SOAK[0]}" --model "${SOAK[1]}" || exit 1
python3 "$HERE/probe.py" soak "$BASE" "$(cat "$OUT/soak.pid")" "$CYCLES" "$OUT/soak.tsv" "${SOAK[@]}"
say "phase 2: soak exit $?"
# The server exposes no goroutine count; SIGQUIT's dump at the end is the one reading of it.
pid=$(cat "$OUT/soak.pid")
kill -QUIT "$pid"
wait "$pid" 2>/dev/null
grep -c '^goroutine ' "$OUT/soak.serve.log" | sed 's/^/goroutines at exit: /' | tee "$OUT/goroutines.txt"
say "done"
