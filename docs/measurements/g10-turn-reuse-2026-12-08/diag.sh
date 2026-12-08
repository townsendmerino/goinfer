#!/bin/bash
# G10 diagnostic: Qwen3-8B on this branch with -log-token-ids, both thinking modes, so a request whose reuse stops at the
# previous reply can be read token by token. Run through night.py. Outputs go to $G10_OUT.
set -u
D=$(cd "$(dirname "$0")" && pwd)
OUT=${G10_OUT:-$HOME/goinfer-bench/g10b-diag}
PORT=18610
mkdir -p "$OUT"
BIN=${G10_BIN:-$HOME/goinfer-bench/g10b-out/serve-B}
"$BIN" -model "$HOME/models/qwen3-8b-gguf/Qwen3-8B-Q4_K_M.gguf" -ctx 32768 -backend cuda --kv i8 -log-token-ids "$OUT/ids.jsonl" -addr 127.0.0.1:$PORT >"$OUT/serve.log" 2>&1 &
pid=$!
for _ in $(seq 1 120); do curl -sf 127.0.0.1:$PORT/v1/models >/dev/null && break; kill -0 $pid || exit 1; sleep 3; done
python3 "$D/drive.py" http://127.0.0.1:$PORT "$OUT/off.jsonl" 4 off && python3 "$D/drive.py" http://127.0.0.1:$PORT "$OUT/on.jsonl" 4 on
rc=$?
kill $pid; wait $pid 2>/dev/null
exit $rc
