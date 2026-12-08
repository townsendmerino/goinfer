#!/bin/bash
# G10 acceptance (README.md here), run through night.py (it holds the timing lock). Arms: T = the template's own rule
# ($G10_T, before #1667), M = main with #1667 ($G10_M), B = this branch. Reuse replays on Qwen3.6-35B-A3B and Qwen3-8B in both
# thinking modes (M and B); the answer check on the 35B with thinking off (T and B). Outputs go to $G10_OUT.
set -u
D=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$D/../../.." && pwd)
T_REV=${G10_T:-11af829ab}
M_REV=${G10_M:-e2821a0fb}
OUT=${G10_OUT:-$HOME/goinfer-bench/g10b-out}
M35=$HOME/models/qwen3.6-35b-a3b-q4_k_m.gguf
M8=$HOME/models/qwen3-8b-gguf/Qwen3-8B-Q4_K_M.gguf
A35="-backend cuda -moe-cache-experts"
A8="-backend cuda --kv i8"
NA=${G10_NA:-30}
NR=${G10_NR:-4}
PORT=18610
mkdir -p "$OUT"
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
log() { echo "$(date '+%F %T %Z') $*" | tee -a "$OUT/run.log"; }
log "start: B $(git -C "$REPO" rev-parse --short HEAD), M $M_REV, T $T_REV"
tree() { # tree NAME REV: a detached worktree at REV with its go.work
  local w=$HOME/goinfer-bench/g10-$1
  [ -d "$w" ] || git -C "$REPO" worktree add -q --detach "$w" "$2" || return 1
  (cd "$w" && git checkout -q --detach "$2" && bash scripts/make_work.sh >/dev/null) || return 1
  echo "$w"
}
build() { (cd "$1" && CGO_ENABLED=0 go build -tags cuda -o "$2" github.com/townsendmerino/goinfer/backend/cuda/cmd/serve); }
build "$(tree T "$T_REV")" "$OUT/serve-T" && build "$(tree M "$M_REV")" "$OUT/serve-M" && build "$REPO" "$OUT/serve-B" || { log "build failed"; exit 1; }
log "built T, M, B"
up() { # up ARM MODEL ARGS...: start serve, wait until it answers, check the load is on CUDA
  local arm=$1 model=$2; shift 2
  "$OUT/serve-$arm" -model "$model" -ctx 32768 "$@" -addr 127.0.0.1:$PORT >"$OUT/serve-$arm-$(basename "$model").log" 2>&1 &
  SPID=$!
  for _ in $(seq 1 240); do
    curl -sf 127.0.0.1:$PORT/v1/models >/dev/null && break
    kill -0 $SPID 2>/dev/null || { log "serve $arm $(basename "$model") exited"; return 1; }
    sleep 5
  done
  local l="$OUT/serve-$arm-$(basename "$model").log"
  grep -E 'decode path|fit:|context:' "$l" | head -4 | tee -a "$OUT/run.log"
  if grep -q 'running on cpu' "$l"; then log "VOID: $arm $(basename "$model") fell back to the CPU"; return 1; fi
  log "serving $arm $(basename "$model") (pid $SPID)"
}
down() { kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; }
drive() { python3 "$D/drive.py" http://127.0.0.1:$PORT "$OUT/$1.jsonl" "$2" "$3" 2>&1 | tee -a "$OUT/run.log"; [ "${PIPESTATUS[0]}" = 0 ]; }
set -o pipefail
for arm in M B; do
  up $arm "$M8" $A8 || exit 1
  drive reuse-8b-$arm-off "$NR" off && drive reuse-8b-$arm-on "$NR" on || { down; exit 1; }
  down
done
for arm in M B; do
  up $arm "$M35" $A35 || exit 1
  drive reuse-35b-$arm-off "$NR" off && drive reuse-35b-$arm-on "$NR" on || { down; exit 1; }
  if [ $arm = B ]; then drive answers-35b-B "$NA" off || { down; exit 1; }; fi
  down
done
up T "$M35" $A35 || exit 1
drive answers-35b-T "$NA" off || { down; exit 1; }
down
python3 "$D/reuse.py" $(for f in "$OUT"/reuse-*.jsonl "$OUT"/answers-*.jsonl; do echo "$(basename "$f" .jsonl)=$f"; done) | tee "$OUT/reuse.md"
python3 "$D/score.py" "$OUT/answers-35b-T.jsonl" "$OUT/answers-35b-B.jsonl" | tee "$OUT/score.txt"
log "end"
