#!/bin/bash
# KS6 T1 component A/B: A = goinfer main, aikit v1.84.0; B = the SwiGLU kernel; C = B with the activation fan-out off. Depth 128.
K=$HOME/goinfer-work/ks-mac
export TMPDIR=$K/tmp GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_DEPTHS=128 KS0_REPS=4 KS0_DECODE=64
end=$(( $(date +%s) + 1200 )); voids=0
echo "T1C start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
cd $HOME/goinfer-work/goinfer-wt/ks-mac-ks0/decoder
run() { # model-spec round arms...
  export KS0_MODELS="$1"; m=${1%%=*}; r=$2; shift 2
  [ $(date +%s) -lt $end ] || { echo "T1C DEADLINE at $m round $r"; exit 0; }
  pmset -g batt | grep -q "AC Power" || { echo "T1C NOT ON AC"; exit 75; }
  until python3 $K/gate60.py t1c-$m-r$r; do voids=$((voids+1)); [ $voids -ge 2 ] && { echo "T1C VOID twice, stopping"; exit 75; }; done
  for arm in "$@"; do echo "ARM $m round=$r $arm $(date +%T)"
    $K/decoder-t1$arm.test -test.run '^TestKS0_attribution$' -test.v -test.timeout 5m 2>&1 | grep -E "KS0 .*(ttft|SPLIT)|--- FAIL"; done
}
for r in 1 2 3 4 5; do
  run '0.5B=$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4' $r A B B A
  run '1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4' $r A B C C B A
done
pmset -g therm | tail -2; echo "T1C end $(date '+%H:%M:%S %Z')"
