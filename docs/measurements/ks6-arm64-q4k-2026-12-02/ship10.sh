#!/bin/bash
# The ship rule's 10 timed pairs: phi3-mini q4k, depth 128, goinfer at aikit v1.82.0 (A) against the ship branch (B).
K=$HOME/goinfer-work/ks-mac
export TMPDIR=$K/tmp GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_DEPTHS=128 KS0_REPS=1 KS0_DECODE=24
export KS0_MODELS='phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k'
echo "SHIP10 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
cd $HOME/goinfer-work/goinfer-wt/ks-mac-ks0/decoder
i=0
for arm in A B B A A B B A A B B A A B B A A B B A; do
  i=$((i+1))
  pmset -g batt | grep -q "AC Power" || { echo "SHIP10 NOT ON AC"; exit 75; }
  python3 $K/gate.py ship10-$i-$arm || { echo "SHIP10 $i $arm VOID"; continue; }
  bin=$K/decoder-base.test; [ $arm = B ] && bin=$K/decoder-ship.test
  echo "ARM $i $arm $(date +%T)"
  $bin -test.run '^TestKS0_attribution$' -test.v -test.timeout 15m 2>&1 | grep -E "KS0 .*(ttft|SPLIT)|--- (PASS|FAIL)"
done
echo "SHIP10 end $(date '+%H:%M:%S %Z')"
