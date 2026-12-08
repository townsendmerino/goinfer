#!/bin/bash
# G10 answer check (README.md here): arm A is main at the branch base, arm B this branch; Qwen3.6-35B-A3B q4_k_m on CUDA,
# thinking off, greedy. Queued with night.py (it holds the timing lock). Outputs go to $G10_OUT.
set -u
D=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$D/../../.." && pwd)
BASE=${G10_BASE:-11af829ab}
OUT=${G10_OUT:-$HOME/goinfer-bench/g10-out}
MODEL=${G10_MODEL:-$HOME/models/qwen3.6-35b-a3b-q4_k_m.gguf}
N=${G10_N:-30}
PORT=18610
mkdir -p "$OUT"
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
log() { echo "$(date '+%F %T %Z') $*" | tee -a "$OUT/run.log"; }
log "start: B $(git -C "$REPO" rev-parse --short HEAD), A $BASE, model $MODEL, N=$N"
A=$HOME/goinfer-bench/g10-main
[ -d "$A" ] || git -C "$REPO" worktree add -q --detach "$A" "$BASE" || exit 1
(cd "$A" && git checkout -q --detach "$BASE" && bash scripts/make_work.sh >/dev/null) || exit 1
build() { (cd "$1" && CGO_ENABLED=0 go build -tags cuda -o "$2" github.com/townsendmerino/goinfer/backend/cuda/cmd/serve); }
build "$A" "$OUT/serve-A" || { log "build A failed"; exit 1; }
build "$REPO" "$OUT/serve-B" || { log "build B failed"; exit 1; }
log "built both arms"
for arm in A B; do
  "$OUT/serve-$arm" -model "$MODEL" -ctx 8192 -thinking off -addr 127.0.0.1:$PORT >"$OUT/serve-$arm.log" 2>&1 &
  pid=$!
  up=0
  for _ in $(seq 1 180); do
    if curl -sf 127.0.0.1:$PORT/v1/models >/dev/null; then up=1; break; fi
    kill -0 $pid 2>/dev/null || break
    sleep 5
  done
  if [ $up = 0 ]; then log "arm $arm: serve did not come up"; tail -20 "$OUT/serve-$arm.log" | tee -a "$OUT/run.log"; kill $pid 2>/dev/null; exit 1; fi
  log "arm $arm serving (pid $pid)"
  grep -E 'fit:|KV plan|decode path|context:' "$OUT/serve-$arm.log" | head -6 | tee -a "$OUT/run.log"
  python3 "$D/drive.py" http://127.0.0.1:$PORT "$OUT/arm-$arm.jsonl" "$N" 2>&1 | tee -a "$OUT/run.log"
  rc=${PIPESTATUS[0]}
  kill $pid; wait $pid 2>/dev/null
  log "arm $arm done (driver rc=$rc)"
  [ "$rc" = 0 ] || exit 1
done
python3 "$D/score.py" "$OUT/arm-A.jsonl" "$OUT/arm-B.jsonl" | tee "$OUT/score.txt"
log "end"
