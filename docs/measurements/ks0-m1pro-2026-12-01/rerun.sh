#!/bin/bash
# KS0M: the five re-runs owed by the 5% spread rule, one each (listed beside the first readings).
set -u
K=$HOME/goinfer-work/ks-mac
export TMPDIR=$K/tmp GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1
cd $HOME/goinfer-work/goinfer-wt/ks-mac-ks0/decoder
Q05='0.5B=$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4'
Q15='1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4'
P3='phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k'
echo "RR start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
rc=0
run() { name=$1; shift; pmset -g batt | grep -q "AC Power" || { echo "RR NOT ON AC"; exit 75; }
  python3 $K/gate.py "rr-$name" || { echo "RR $name VOID"; rc=75; return; }
  env "$@" || rc=1; }
run 1.5B-128  KS0_MODELS="$Q15" KS0_DEPTHS=128 $K/decoder.test -test.run '^TestKS0_attribution$' -test.v -test.timeout 20m
run 0.5B-512  KS0_MODELS="$Q05" KS0_DEPTHS=512 $K/decoder.test -test.run '^TestKS0_attribution$' -test.v -test.timeout 20m
run phi3-512  KS0_MODELS="$P3"  KS0_DEPTHS=512 $K/decoder.test -test.run '^TestKS0_attribution$' -test.v -test.timeout 20m
run b-1.5B-128  KS0_MODELS="$Q15" KS0_DEPTHS=128 $K/decoder.test -test.run '^TestKS0_widthSweep$' -test.v -test.timeout 20m
run b-1.5B-3900 KS0_MODELS="$Q15" KS0_DEPTHS=3900 $K/decoder.test -test.run '^TestKS0_widthSweep$' -test.v -test.timeout 20m
echo "RR end $(date '+%H:%M:%S %Z') rc=$rc"; exit $rc
