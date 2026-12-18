#!/bin/bash
# The head-dim-96 fidelity gate: run-gate.sh <metal test binary> <log dir>, from backend/metal, under the exclusive timing lock.
# Steel arm (the decision cells, then set B's 3,900 confirmation cell), then today's kernel on the decision cells.
set -u
bin=$1 out=$2; mkdir -p "$out"
M=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4
export GOINFER_HEAVY_TESTS=1 GOINFER_METAL_GATE_MODELS=P3M GOINFER_METAL_GATE_QUANT=q4k
export GOINFER_METAL_MODEL_P3M=$M.q4k.metal.v19.giw GOINFER_METAL_MODEL_P3M_TOKENIZER=$M.gguf
arm() {
  local n=$1; shift
  echo "== $n start $(date) load $(sysctl -n vm.loadavg) $(sysctl -n vm.swapusage)"
  env "$@" "$bin" -test.run '^TestPrefillGateVsReference$' -test.v -test.timeout 110m 2>&1 | tee "$out/gate-$n.log"
  echo "== $n end $(date) rc ${PIPESTATUS[0]} $(sysctl -n vm.swapusage)"
}
arm steel A=1
arm fused GOINFER_METAL_R19_BASELINE=1 GOINFER_METAL_GATE_CONFIRM=0
