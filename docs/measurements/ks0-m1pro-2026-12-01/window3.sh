#!/bin/bash
# KS0M window 3: b (width sweep), one gated cell per model.
set -u
K=$HOME/goinfer-work/ks-mac
export TMPDIR=$K/tmp GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1
echo "W3 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
cd $HOME/goinfer-work/goinfer-wt/ks-mac-ks0/decoder
rc=0
for spec in '0.5B=$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4' '1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4' 'phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k'; do
  name=${spec%%=*}
  python3 $K/gate.py "b-$name" || { echo "W3 $name VOID"; rc=75; continue; }
  pmset -g therm | tail -2
  KS0_MODELS="$spec" $K/decoder.test -test.run '^TestKS0_widthSweep$' -test.v -test.timeout 30m || rc=1
  pmset -g therm | tail -2
done
spec='1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4'
python3 $K/gate.py b-1.5B-3900 && KS0_DEPTHS=3900 KS0_MODELS="$spec" $K/decoder.test -test.run '^TestKS0_widthSweep$' -test.v -test.timeout 30m || rc=1
echo "W3 end $(date '+%H:%M:%S %Z') rc=$rc"
exit $rc
