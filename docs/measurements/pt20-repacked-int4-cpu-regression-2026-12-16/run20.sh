#!/bin/bash
# PT20 (v0.27.0 against main, both re-packed int4, 5 blocks), then the PT8 re-measure (native against re-packed, 4 blocks
# at each code point). python3 ~/goinfer-runner/scripts/timing_lock.py run --label pt20 -- bash run20.sh
set -u
cd "$(dirname "$0")"
if pgrep -x immich-go >/dev/null; then echo "immich-go is uploading; not pausing Immich"; exit 75; fi
~/bin/immich-pause
trap '~/bin/immich-resume; echo "immich resumed $(date)"' EXIT
echo "start $(date) $(cat /proc/loadavg)"
rc=0
echo "== PT20"; bash pairs.sh t0 bin/pt20-t0.test B main bin/pt20-main.test B 5 logs/pt20/run || rc=1
echo "== PT8 re-measure T0"; bash pairs.sh native bin/pt20-t0.test A repacked bin/pt20-t0.test B 4 logs/pt8r/t0 || rc=1
echo "== PT8 re-measure T1"; bash pairs.sh native bin/pt20-main.test A repacked bin/pt20-main.test B 4 logs/pt8r/t1 || rc=1
echo "end $(date) rc=$rc"
exit $rc
