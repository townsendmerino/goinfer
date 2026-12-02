#!/bin/bash
# The remaining 8 of the ship rule's 10 timed pairs (pairs 3-10), hard-stopped 20 minutes after start.
K=$HOME/goinfer-work/ks-mac
export TMPDIR=$K/tmp GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_DEPTHS=128 KS0_REPS=1 KS0_DECODE=24
export KS0_MODELS='phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k'
end=$(( $(date +%s) + 1200 ))
echo "SHIP8 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
cd $HOME/goinfer-work/goinfer-wt/ks-mac-ks0/decoder
i=0
for arm in A B B A A B B A A B B A A B B A; do
  i=$((i+1)); pair=$(( (i+1)/2 + 2 ))
  while :; do
    [ $(date +%s) -lt $end ] || { echo "SHIP8 DEADLINE at arm $i, stopping $(date +%T)"; exit 0; }
    pmset -g batt | grep -q "AC Power" || { echo "SHIP8 NOT ON AC"; exit 75; }
    python3 $K/gate60.py ship8-p$pair-$arm && break
  done
  bin=$K/decoder-base.test; [ $arm = B ] && bin=$K/decoder-ship.test
  echo "ARM pair=$pair $arm $(date +%T)"
  $bin -test.run '^TestKS0_attribution$' -test.v -test.timeout 5m 2>&1 | grep -E "KS0 .*(ttft|SPLIT)|--- (PASS|FAIL)"
done
pmset -g therm | tail -2
echo "SHIP8 end $(date '+%H:%M:%S %Z')"
