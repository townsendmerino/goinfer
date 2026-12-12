#!/bin/bash
# Window 3 (run under launchd, needs no session). Phase 1, no lock: wait up to 10 min for the desktop app to be gone or reclaimable memory to
# reach the registered 10,150 MiB. Phase 2: take the exclusive timing lock and run six valid cells of the registered cell (window3-inner.sh).
# The approved deviation: a cell may start at 7,000 MiB reclaimable instead of 10,150, with paging counters before and after.
set -u
R=${R:?}; H=$R/harness; L=$R/logs; NEED=10150
limit=$(date -j -f '%Y-%m-%d %H:%M:%S' "$(date +%F) 15:30:00" +%s)
t0=$(date +%s)
echo "window 3 start $(date '+%H:%M:%S %Z'), phase 1 (no lock) up to $(date -r $((t0+600)) +%H:%M:%S)"
python3 $H/status.py STATE "running (phi3 window 3 launched $(date +%H:%M) PST; waiting up to 10 min for the app to quit or memory to rise, then six cells)" NOW "phi3 window 3 under launchd: phase 1 until $(date -r $((t0+600)) +%H:%M) PST at the latest; first cell starts after, floor 7000 MiB reclaimable (approved deviation), expected done about $(date -r $((t0+600+1500)) +%H:%M) PST" WAITING "none"
while :; do
  rec=$($H/hostmem -reclaimable -mb); now=$(date +%s)
  app=$(ps -Ao comm | grep -c '^/Applications/Claude.app/Contents/MacOS/Claude$')
  if [ "$app" -eq 0 ]; then echo "desktop app gone $(date +%T), reclaimable $rec; settling 25 s"; sleep 25; break; fi
  if [ "$rec" -ge $NEED ]; then echo "reclaimable $rec >= $NEED $(date +%T)"; break; fi
  if [ $((now-t0)) -ge 600 ]; then echo "10 min of phase 1 passed $(date +%T), reclaimable $rec; starting regardless"; break; fi
  sleep 10
done
while :; do
  [ $(date +%s) -lt $limit ] || { python3 $H/status.py STATE "phi3 window 3 hit the 15:30 PST limit with no run"; exit 3; }
  go -C $HOME/tmcode/goinfer run ./cmd/repotool timing-lock run --wait 300 --label 'phi3 decode after 3900-token prompt, window 3' -- caffeinate -i bash $H/window3-inner.sh
  rc=$?; echo "inner rc=$rc $(date +%T)"
  [ $rc -eq 76 ] || exit $rc
done
