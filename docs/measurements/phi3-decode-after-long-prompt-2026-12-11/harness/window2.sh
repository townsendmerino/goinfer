#!/bin/bash
# Window 2: wait for memory, holding nothing, then take the exclusive lock and run window2-inner.sh. Limit 15:30 PST.
# Polls hostmem -reclaimable and the busy gate about every 15 s; starts only once window 1 (which held the lock until its own stop) is over.
set -u
R=${R:?}; H=$R/harness; L=$R/logs; NEED=10150
limit=$(date -j -f '%Y-%m-%d %H:%M:%S' "$(date +%F) 15:30:00" +%s)
echo "window 2 waiting $(date '+%H:%M:%S %Z'), limit $(date -r $limit '+%H:%M:%S %Z'), need $NEED MiB reclaimable"
last=0
while :; do
  now=$(date +%s)
  [ $now -lt $limit ] || { echo "LIMIT passed $(date +%T) with no memory"; python3 $H/status.py STATE "waiting limit (15:30 PST) passed with no valid cell; the prepared night command is below for the coordinator" WAITING "limit passed $(date +%H:%M)"; exit 3; }
  if grep -q '^VALID' $L/window.log 2>/dev/null; then echo "window 1 produced valid cells; window 2 not needed"; exit 0; fi
  rec=$($H/hostmem -reclaimable -mb)
  if [ $((now-last)) -ge 60 ]; then last=$now; python3 $H/status.py STATE "waiting for memory (Francis closes apps about 12:45 PST)" WAITING "reclaimable $rec MiB, need $NEED MiB, missing $((NEED>rec?NEED-rec:0)) MiB (read $(date +%H:%M) PST); wait limit 15:30 PST"; fi
  if grep -q '^rc=' $L/window.log 2>/dev/null && [ "$rec" -ge $NEED ]; then
    pmset -g batt | grep -q "AC Power" && python3 $H/gate.py w2-wait >> $L/window2.log 2>&1 && {
      echo "memory reads $rec MiB $(date +%T); taking the lock"
      go -C $HOME/tmcode/goinfer run ./cmd/repotool timing-lock run --wait 300 --label 'phi3 decode after 3900-token prompt, window 2' -- caffeinate -i bash $H/window2-inner.sh
      rc=$?; echo "inner rc=$rc $(date +%T)"
      [ $rc -eq 76 ] && continue
      exit $rc
    }
  fi
  sleep 15
done
