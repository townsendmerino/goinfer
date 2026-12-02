#!/bin/bash
K=$HOME/goinfer-work/ks-mac
echo "T0C1 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
pmset -g batt | grep -q "AC Power" || { echo "T0C1 NOT ON AC"; exit 75; }

export TMPDIR=$K/tmp GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_DEPTHS=128 KS0_REPS=2 KS0_DECODE=24
export KS0_MODELS='phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k'
cd $HOME/goinfer-work/goinfer-wt/ks-mac-ks0/decoder
for arm in A B B A; do
  pmset -g batt | grep -q "AC Power" || { echo "T0C1 NOT ON AC"; exit 75; }
  python3 $K/gate.py t0c1-comp-$arm || { echo "T0C1 $arm VOID"; continue; }
  bin=$K/decoder-base.test; [ $arm = B ] && bin=$K/decoder-1c.test
  echo "CARM $arm $(date +%T)"
  $bin -test.run '^TestKS0_attribution$' -test.v -test.timeout 15m 2>&1 | grep -E "KS0 .*(ttft|SPLIT)|--- (PASS|FAIL)"
done
pmset -g therm | tail -2
echo "T0C1 end $(date '+%H:%M:%S %Z')"
