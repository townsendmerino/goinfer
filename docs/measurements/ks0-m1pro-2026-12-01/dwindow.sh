#!/bin/bash
# KS0M d: the M1 Pro before rows (registered in the KS task doc, 2026-12-01). Run under one exclusive timing lock.
set -u
K=$HOME/goinfer-work/ks-mac; R=$HOME/goinfer-work/goinfer-wt/ks-mac-ks0; OUT=$K/runs/d-$(date +%Y%m%d-%H%M)
mkdir -p $OUT
export TMPDIR=$K/tmp PATH=/usr/local/go/bin:/opt/homebrew/bin:$PATH
export GOINFER_SERVE_CPU=$K/serve-cpu-3b07842d1 LLAMACPP_BIN=$K/llama.cpp/build-cpu/bin/llama-server
export OLLAMA_BIN=/opt/homebrew/bin/ollama OLLAMA_MODELS=$HOME/.ollama/models BENCH_SERVE_LOG_DIR=$OUT/serve-logs
cd $R
echo "D start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC') goinfer $(git rev-parse --short HEAD)"
ac() { pmset -g batt | grep -q "AC Power" || { echo "D NOT ON AC $(date +%T)"; exit 75; }; }
rc=0
ac; python3 $K/gate.py d-decode128 && \
  BENCH_PHASES=A BENCH_BACKENDS=cpu BENCH_MODELS=0.5B,1.5B,phi3-mini BENCH_ENGINES=goinfer,llamacpp,ollama \
  python3 scripts/bench_peer.py $OUT/decode-128.json || rc=1
ac; python3 $K/gate.py d-decode3900 && \
  BENCH_PHASES=B BENCH_BACKENDS=cpu BENCH_DEPTH_BACKEND=cpu BENCH_DEPTHS=3900 BENCH_MODELS=1.5B BENCH_ENGINES=goinfer,llamacpp,ollama \
  python3 scripts/bench_peer.py $OUT/decode-3900.json || rc=1
ac; python3 $K/gate.py d-prefill-1.5B && \
  python3 scripts/bench_peer_prefill.py $OUT/prefill-1.5B.json --backend cpu --models 1.5B --depths 512,3900 || rc=1
echo "D end $(date '+%H:%M:%S %Z') rc=$rc"
exit $rc
