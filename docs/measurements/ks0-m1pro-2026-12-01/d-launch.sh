#!/bin/bash
# Wait for the Mac to go quiet (all CPUs <= 10% busy over 3 s, two readings in a row), up to 90 min, then run d under the exclusive lock.
K=$HOME/goinfer-work/ks-mac
busy() { python3 $K/busy.py; }
end=$(( $(date +%s) + 5400 )); ok=0
echo "WAIT start $(date '+%H:%M:%S %Z')"
while [ $(date +%s) -lt $end ]; do
  b=$(busy); top=$(ps -Ao pcpu,comm -r | sed -n 2p | cut -c1-80)
  echo "WAIT $(date +%T) busy=${b}% top: $top"
  if awk "BEGIN{exit !($b <= 10)}"; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 2 ] && break
  sleep 50
done
[ $ok -ge 2 ] || { echo "WAIT gave up $(date +%T)"; exit 75; }
echo "QUIET $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC'); starting d"
caffeinate -i python3 $HOME/goinfer-runner/scripts/timing_lock.py run --wait 1800 --label ks-mac-KS0M-d -- $K/dwindow.sh
echo "LAUNCH end $(date +%T) rc=$?"
