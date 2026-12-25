#!/usr/bin/env bash
# Each red of the release rows, run alone once (and the coordinator's FAST_PREFILL=0 A/B arms), one after another
# inside one exclusive timing-lock hold (rerun-locked.sh). Evidence, not records. Same tags and env as the gate cell
# that ran each test; nothing in the tree is changed.
set -uo pipefail
. "$(dirname "$0")/env.sh"; need_rev
O=$L/reruns; mkdir -p $O; start reruns
M=$HOME/models
one() { # name, env (space-separated K=V or -), pkg, tags, timeout, test
  local n=$1 e=$2 pkg=$3 tags=$4 to=$5 t=$6 f=$O/$1.log
  { prov "rerun $n start: test $t pkg $pkg tags '$tags' env: $e"
    echo "\$ env $e go test -count=1 -timeout $to -tags '$tags' -run '^$t\$' -v $pkg"; } > $f
  [ "$e" = - ] && e=""
  env $e go test -count=1 -timeout $to -tags "$tags" -run "^$t\$" -v $pkg >> $f 2>&1; local rc=$?
  prov "rerun $n end rc=$rc" >> $f
  local r=$(grep -E -- "^--- (PASS|FAIL|SKIP): $t " $f | tail -1 | awk '{print $2}')
  echo "$n: ${r:-NO RESULT} rc=$rc ($t)" | tee -a $O/summary.txt
}
: > $O/summary.txt
CU='cuda goinfer_testhooks'; HV="CGO_ENABLED=0 GOINFER_HEAVY_TESTS=1 GOINFER_ISOLATE_DEFER=1"
one census            CGO_ENABLED=0 ./backend/cuda/ "$CU" 20m TestKernelLocalMemoryCensus
one launch-golden     CGO_ENABLED=0 ./backend/cuda/ "$CU" 35m TestPrefillLaunch_sequencesHoldTheGolden
one mixtral           -             ./decoder/      goinfer_testhooks 20m TestMixtral_forwardParity
one kv8               "$HV"         ./backend/cuda/ "$CU" 30m TestKV8Real_cutEqualsUninterrupted
one kv8-fastprefill0  "$HV GOINFER_CUDA_FAST_PREFILL=0" ./backend/cuda/ "$CU" 30m TestKV8Real_cutEqualsUninterrupted
one op6c              "$HV"         ./backend/cuda/ "$CU" 30m TestOP6C_q4kPassBitIdentity
one op6c-fastprefill0 "$HV GOINFER_CUDA_FAST_PREFILL=0" ./backend/cuda/ "$CU" 30m TestOP6C_q4kPassBitIdentity
one kso1c             "$HV"         ./backend/cuda/ "$CU" 20m TestKSO1C_sidecarCarriesNative
one nemotron3nano     "GOINFER_HEAVY_TESTS=1 GOINFER_NEMOTRON3NANO_GGUF=$M/nemotron3nano-gguf/nvidia_Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf" ./decoder/ realckpt 20m TestNemotron3NanoMoEReal_gate
one qwen38            "GOINFER_HEAVY_TESTS=1 GOINFER_QWEN38=$M/qwen3.8-27b" ./decoder/ realckpt 40m TestQwen38Real_gate
verdict reruns "$(tr '\n' ';' < $O/summary.txt)"
