#!/bin/bash
# KS0M d2: the M1 Pro comparison redo (registered in the KS task doc, 2026-12-03). Run under one exclusive timing lock.
set -u
K=$HOME/bench; R=$HOME/goinfer; OUT=$K/runs/d2-$(date +%Y%m%d-%H%M)
BIN=$K/serve-cpu-0b4f121c5
mkdir -p $OUT
unset GOMAXPROCS OMP_NUM_THREADS OLLAMA_NUM_THREADS
export TMPDIR=$K/tmp PATH=/usr/local/go/bin:/opt/homebrew/bin:$PATH
export GOINFER_SERVE_CPU=$BIN LLAMACPP_BIN=$K/llama.cpp/build-cpu/bin/llama-server
export OLLAMA_BIN=/opt/homebrew/bin/ollama OLLAMA_MODELS=$HOME/.ollama/models
cd $R
echo "D2 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC') goinfer $(git rev-parse --short HEAD) out=$OUT"
rc=0
cell() { # label, then the command
  local label=$1; shift
  pmset -g batt | grep -q "AC Power" || { echo "D2 NOT ON AC $(date +%T)"; exit 75; }
  python3 $K/gate.py $label || { echo "D2 SKIP $label (gate void)"; rc=1; return; }
  echo "D2 begin $label $(date +%T) swap: $(sysctl -n vm.swapusage)"
  env BENCH_SERVE_LOG_DIR=$OUT/serve-logs/$label "$@" || { echo "D2 FAIL $label"; rc=1; }
  echo "D2 done $label $(date +%T) swap: $(sysctl -n vm.swapusage)"
}
# llama.cpp's thread count, from its own banner (the harness discards its output); untimed
( $LLAMACPP_BIN --model $HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --port 18099 --host 127.0.0.1 --ctx-size 4096 -ngl 0 >$OUT/llamacpp-banner.log 2>&1 & p=$!; sleep 10; kill $p; wait $p 2>/dev/null )
grep -o "n_threads[^|]*| *[0-9]*\|n_threads = [0-9]*" $OUT/llamacpp-banner.log | head -2
ENG=BENCH_ENGINES=goinfer,llamacpp,ollama
for m in 0.5B 1.5B phi3-mini; do
  cell d128-$m env $ENG BENCH_ABBA=1 BENCH_RUNS=2 BENCH_PHASES=A BENCH_BACKENDS=cpu BENCH_MODELS=$m \
    python3 -u scripts/bench_peer.py $OUT/decode-128-$m.json
done
for m in 0.5B 1.5B; do
  cell d3900-$m env $ENG BENCH_ABBA=1 BENCH_RUNS=2 BENCH_PHASES=B BENCH_BACKENDS=cpu BENCH_DEPTH_BACKEND=cpu BENCH_DEPTHS=3900 BENCH_MODELS=$m \
    python3 -u scripts/bench_peer.py $OUT/decode-3900-$m.json
done
for m in 0.5B 1.5B; do
  cell prefill-$m python3 -u scripts/bench_peer_prefill.py $OUT/prefill-$m.json --backend cpu --models $m --depths 512,3900
done
cell d3900-phi3-mini env $ENG BENCH_ABBA=1 BENCH_RUNS=2 BENCH_PHASES=B BENCH_BACKENDS=cpu BENCH_DEPTH_BACKEND=cpu BENCH_DEPTHS=3900 BENCH_MODELS=phi3-mini \
  python3 -u scripts/bench_peer.py $OUT/decode-3900-phi3-mini.json
echo "D2 end $(date '+%H:%M:%S %Z') rc=$rc"
exit $rc
