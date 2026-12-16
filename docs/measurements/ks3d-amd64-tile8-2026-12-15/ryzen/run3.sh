#!/bin/bash
export TMPDIR=~/goinfer-work/ks3d-ryzen/tmp
cd ~/goinfer-bench/ks3d-ryzen-wt/linalg || exit 1
trap '~/bin/immich-resume >/dev/null 2>&1; echo "immich resumed $(date)"' EXIT
pgrep -x immich-go && { echo "immich-go running, not pausing"; exit 1; }
~/bin/immich-pause >/dev/null && sleep 20
T=~/goinfer-work/ks3d-ryzen/linalg.test
~/goinfer-work/ks3d-ryzen/repotool timing-lock run --label ks3d-ryzen-run3 -- $T -test.run 'TestW4A8Tile8ABBA$' -test.v -test.count=1 -test.timeout 30m -tile8.realdir ~/goinfer-work/ks3d-ryzen/mats/1.5b -tile8.abba ~/goinfer-work/ks3d-ryzen/logs/run3-1.5b-20261215-1547.csv
echo "1.5b exit $?"
~/goinfer-work/ks3d-ryzen/repotool timing-lock run --label ks3d-ryzen-run3-7b -- $T -test.run 'TestW4A8Tile8ABBA$' -test.v -test.count=1 -test.timeout 30m -tile8.realdir ~/goinfer-work/ks3d-ryzen/mats/7b -tile8.mats down -tile8.abba ~/goinfer-work/ks3d-ryzen/logs/run3-7b-20261215-1547.csv
echo "7b exit $?"
