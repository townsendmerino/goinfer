#!/bin/bash
# KS6 T1 amd64 no-regression check. Usage: t1-amd64.sh <dir with A.test and B.test> <goinfer tree>/decoder ; run under the exclusive lock.
D=$1; cd "$2" || exit 1
export GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_DEPTHS=128 KS0_REPS=4 KS0_DECODE=64
echo "T1X start $(date '+%F %T %Z')"
for r in 1 2 3 4 5; do for m in '0.5B=$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4' '1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4'; do
  echo "LOAD $(cut -d' ' -f1-3 /proc/loadavg)"
  for arm in A B B A; do echo "ARM ${m%%=*} round=$r $arm $(date +%T)"
    KS0_MODELS="$m" "$D/$arm.test" -test.run '^TestKS0_attribution$' -test.v -test.timeout 5m 2>&1 | grep -E "KS0 .*(ttft|SPLIT)|--- FAIL"; done; done; done
echo "T1X end $(date '+%F %T %Z')"
