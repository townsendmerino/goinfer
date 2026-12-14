#!/bin/bash
# Runs the prebuilt slice-test binary from decoder/ and samples its own VmHWM and peak VmSwap from /proc until it exits.
set -u
BIN=$1; LOG=$2; MEM=$3
cd "$4"
GOINFER_HEAVY_TESTS=1 "$BIN" -test.run '^TestQwen4Slice_realWeightOracle$' -test.v -test.timeout 30m -test.count 1 > "$LOG" 2>&1 &
pid=$!
peak_swap=0; hwm=0; rss=0
echo "start $(date -Is) pid $pid swap_total_kb $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print t-f}' /proc/meminfo)" > "$MEM"
while kill -0 $pid 2>/dev/null; do
  if [ -r /proc/$pid/status ]; then
    h=$(awk '/^VmHWM/{print $2}' /proc/$pid/status 2>/dev/null); s=$(awk '/^VmSwap/{print $2}' /proc/$pid/status 2>/dev/null)
    [ -n "$h" ] && hwm=$h; [ -n "$s" ] && [ "$s" -gt "$peak_swap" ] && peak_swap=$s
  fi
  sleep 0.2
done
wait $pid; rc=$?
echo "end $(date -Is) rc $rc VmHWM_kb $hwm peak_VmSwap_kb $peak_swap system_swap_used_kb $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print t-f}' /proc/meminfo)" >> "$MEM"
exit $rc
