#!/bin/bash
# G10 reuse replays on this branch only, both models and thinking modes, with -log-token-ids on every server so each miss is
# read by explain.py. Run through night.py. Outputs go to $G10_OUT.
set -u
D=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$D/../../.." && pwd)
OUT=${G10_OUT:-$HOME/goinfer-bench/g10c-out}
NR=${G10_NR:-4}
PORT=18610
mkdir -p "$OUT"
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
log() { echo "$(date '+%F %T %Z') $*" | tee -a "$OUT/run.log"; }
log "start: B $(git -C "$REPO" rev-parse --short HEAD)"
(cd "$REPO" && CGO_ENABLED=0 go build -tags cuda -o "$OUT/serve-B" github.com/townsendmerino/goinfer/backend/cuda/cmd/serve) || { log "build failed"; exit 1; }
set -o pipefail
for m in "8b|$HOME/models/qwen3-8b-gguf/Qwen3-8B-Q4_K_M.gguf|-backend cuda --kv i8|$HOME/models/qwen3-4b/tokenizer.json" \
         "35b|$HOME/models/qwen3.6-35b-a3b-q4_k_m.gguf|-backend cuda -moe-cache-experts|$HOME/models/qwen3.6-35b-a3b/tokenizer.json"; do
  IFS='|' read -r name model args tok <<<"$m"
  "$OUT/serve-B" -model "$model" -ctx 32768 $args -log-token-ids "$OUT/ids-$name.jsonl" -addr 127.0.0.1:$PORT >"$OUT/serve-$name.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 240); do curl -sf 127.0.0.1:$PORT/v1/models >/dev/null && break; kill -0 $pid 2>/dev/null || { log "serve $name exited"; exit 1; }; sleep 5; done
  grep -E 'decode path' "$OUT/serve-$name.log" | head -1 | tee -a "$OUT/run.log"
  if grep -q 'running on cpu' "$OUT/serve-$name.log"; then log "VOID: $name fell back to the CPU"; kill $pid; exit 1; fi
  for mode in off on; do
    python3 "$D/drive.py" http://127.0.0.1:$PORT "$OUT/reuse-$name-B-$mode.jsonl" "$NR" $mode 2>&1 | tee -a "$OUT/run.log" || { kill $pid; exit 1; }
  done
  kill $pid; wait $pid 2>/dev/null
  python3 -I "$D/explain.py" "$tok" "$OUT/ids-$name.jsonl" "$OUT/reuse-$name-B-off.jsonl" "$OUT/reuse-$name-B-on.jsonl" | tee "$OUT/misses-$name.txt"
done
python3 "$D/reuse.py" $(for f in "$OUT"/reuse-*.jsonl; do echo "$(basename "$f" .jsonl)=$f"; done) | tee "$OUT/reuse.md"
log "end"
