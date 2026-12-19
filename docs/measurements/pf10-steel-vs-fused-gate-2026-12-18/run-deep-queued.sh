#!/usr/bin/env bash
# The three 3,900-token chunks of run-refs.sh, waiting in the timing lock's queue (shared) instead of polling for a free box.
set -u
L=$HOME/goinfer-logs/pf10-vs-fused; T=$L/decoder.test; R=$L/repotool
export GOINFER_HEAVY_TESTS=1 GOINFER_PREFILL_GATE_PROMPTS=c GOINFER_CPU_REF_MODELS=P3M GOINFER_CPU_REF_WORKERS=4
chunk() { # name, prompts-at
  echo "$(date) $1 queued"
  GOINFER_CPU_REF_KS=3900 GOINFER_CPU_REF_PROMPTS_AT=$2 "$R" timing-lock run --shared --wait 43200 --label "pf10-refs-$1" -- bash -c '
    m=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); echo "$(date) start, $m GiB available"
    [ "$m" -ge 36 ] || { echo "under 36 GiB available"; exit 75; }
    exec "$0" -test.run "^TestPrefillGateReference$" -test.v -test.timeout 4h' "$T" >>"$L/refs-$1.log" 2>&1
  local rc=$?; echo "$(date) $1 end rc $rc"; return $rc
}
for c in "deep-8 3900:8" "deep-16 3900:16" "deep-20 "; do
  n=${c%% *} p=${c#* } rc=75 tries=0
  while [ $rc = 75 ] && [ $tries -lt 40 ]; do chunk "$n" "$p"; rc=$?; tries=$((tries+1)); [ $rc = 75 ] && sleep 300; done
  [ $rc = 0 ] || { echo "$(date) STOPPED at $n rc $rc"; exit $rc; }
done
echo "$(date) ALL DONE: $(ls "$HOME"/goinfer-logs/prefill-ref-c/P3M-K*.bin | wc -l) references"
