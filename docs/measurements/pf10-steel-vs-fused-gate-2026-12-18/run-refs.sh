#!/usr/bin/env bash
# Builds set C's CPU f32 references for Phi-3 mini. usage: run-refs.sh <decoder.test> <repotool> <logdir>, from decoder/ of the tree that built them.
# Each chunk waits until no job holds the box's timing lock (after two hours, until only jobs that share it do), then holds it shared and lets it
# go. Finished references are kept, so a rerun resumes.
set -u
T=$1 R=$2 L=$3
export GOINFER_HEAVY_TESTS=1 GOINFER_PREFILL_GATE_PROMPTS=c GOINFER_CPU_REF_MODELS=P3M GOINFER_CPU_REF_WORKERS=4
chunk() { # name, depths, prompts-at
  local busy=0 free='^free ('
  until "$R" timing-lock status 2>&1 | grep -q "$free" && [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 36 ]; do
    [ $((busy % 15)) = 0 ] && echo "$(date) $1 waiting: $("$R" timing-lock status 2>&1 | head -2 | tr '\n' ' ')"
    busy=$((busy + 1)); [ $busy -lt 120 ] || free='^free'; sleep 60
  done
  echo "$(date) $1 start"
  GOINFER_CPU_REF_KS=$2 GOINFER_CPU_REF_PROMPTS_AT=$3 "$R" timing-lock run --shared --wait 43200 --label "pf10-refs-$1" -- \
    "$T" -test.run '^TestPrefillGateReference$' -test.v -test.timeout 4h >>"$L/refs-$1.log" 2>&1
  local rc=$?
  echo "$(date) $1 end rc $rc"
  [ $rc = 0 ] || exit $rc
}
chunk short 256,512,1024 ""
chunk deep-8 3900 3900:8
chunk deep-16 3900 3900:16
chunk deep-20 3900 ""
echo "$(date) ALL DONE: $(ls "$HOME"/goinfer-logs/prefill-ref-c/P3M-K*.bin | wc -l) references"
