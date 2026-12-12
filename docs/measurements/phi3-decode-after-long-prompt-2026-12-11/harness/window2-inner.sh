#!/bin/bash
# Phi-3 mini decode after the 3,900-token prompt, six valid cells (then two extra), one exclusive window, hard stop 45 min after start.
# The cell is the earlier record's arm-B cell (TestKS0_attribution, depth 3900, one generation of 24 tokens a process), run from a
# binary built at the candidate. Run under: repotool timing-lock run -- bash window.sh
set -u
R=${R:?}; H=$R/harness; L=$R/logs; mkdir -p "$L"
export TMPDIR=${TMPDIR:?} GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_REPS=1 KS0_DECODE=24 KS0_DEPTHS=3900
export KS0_MODELS="phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k"
unset GOMAXPROCS
end=$(( $(date +%s) + 180 ))   # patience for a first cell once the lock is held; reset to 45 min at the first cell
NEED_F32=10150   # MiB reclaimable: the load's fit need 7.91 GiB (f32 KV) + 2 GiB
NEED_F16=8610    # MiB reclaimable: 7.91 - 1.51 GiB (half the KV) + 2 GiB
echo "window 2 lock held $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
first=1
voids=0
ready() { # label need_mib: AC power, the busy gate, 1-minute load <= 4.0 and reclaimable memory >= need, until the deadline
  while :; do
    [ $(date +%s) -lt $end ] || { echo "DEADLINE before $1 $(date +%T)"; return 1; }
    pmset -g batt | grep -q "AC Power" || { echo "NOT ON AC"; return 1; }
    python3 "$H/gate.py" "$1" || { voids=$((voids+1)); echo "VOID-GATE $1 $(date +%T)"; continue; }
    load=$(sysctl -n vm.loadavg | awk '{print $2}'); rec=$("$H/hostmem" -reclaimable -mb)
    if awk "BEGIN{exit !($load>4.0)}" || [ "$rec" -lt "$2" ]; then
      voids=$((voids+1)); echo "VOID-LOADMEM $1 $(date +%T) loadavg1=$load reclaimable_mib=$rec need_mib=$2"; sleep 15; continue
    fi
    echo "READY $1 $(date +%T) loadavg1=$load reclaimable_mib=$rec need_mib=$2"; return 0
  done
}
cell() { # n tag kv need
  ready "cell$1-$2" "$4" || return 2
  if [ $first -eq 1 ]; then first=0; end=$(( $(date +%s) + 2700 )); python3 "$H/status.py" STATE "running (phi3 window 2: first cell started $(date +%H:%M) PST)" NOW "phi3 decode-after-long-prompt window 2: first cell started $(date +%H:%M) PST; six cells expected done about $(date -v+15M +%H:%M) PST, hard stop $(date -r $end +%H:%M) PST (45 min from this first cell)" WAITING "none"; echo "first cell start $(date +%T), hard stop $(date -r $end +%T)"; fi
  echo "CELL $1 $2 KS0_KV='$3' start $(date '+%H:%M:%S')"
  KS0_KV=$3 /usr/bin/time -l "$H/ks0-decoder.test" -test.run '^TestKS0_attribution$' -test.v -test.timeout 12m > "$L/w2-cell-$1-$2.raw" 2>&1
  grep -E "KS0 .*(KV cache|ttft|SPLIT)|--- |maximum resident|peak memory|fit is|FAIL|panic" "$L/w2-cell-$1-$2.raw"
  grep -q 'SPLIT fwd' "$L/w2-cell-$1-$2.raw" && grep -q -- '--- PASS' "$L/w2-cell-$1-$2.raw"
}
valid=0; n=0; fails=0
while [ $valid -lt 6 ] && [ $fails -lt 3 ]; do
  n=$((n+1)); cell $n main "" $NEED_F32; rc=$?
  [ $rc -eq 2 ] && { [ $first -eq 1 ] && { echo "no first cell within the patience; releasing the lock"; exit 76; }; break; }
  if [ $rc -eq 0 ]; then valid=$((valid+1)); echo "VALID $valid of 6 (cell $n)"; else fails=$((fails+1)); echo "CELL $n FAILED to produce a reading"; fi
done
echo "main cells done: valid=$valid voids=$voids $(date +%T)"
if [ $valid -eq 6 ]; then
  for i in 1 2; do
    [ $(( end - $(date +%s) )) -gt 300 ] || { echo "no time for extra cell $i"; break; }
    n=$((n+1)); cell $n extra-auto auto $NEED_F16 && echo "EXTRA $i done (cell $n)"
  done
fi
pmset -g therm | tail -3
echo "window end $(date '+%H:%M:%S %Z') voids=$voids"
