#!/bin/bash
export TMPDIR=~/goinfer-work/ks3d-ryzen/tmp
cd ~/goinfer-bench/ks3d-ryzen-wt/linalg || exit 1
trap '~/bin/immich-resume >/dev/null 2>&1; echo "immich resumed $(date)"' EXIT
pgrep -x immich-go && { echo "immich-go running, not pausing"; exit 1; }
~/bin/immich-pause >/dev/null && sleep 20
T=~/goinfer-work/ks3d-ryzen/linalg-384f438.test
~/goinfer-work/ks3d-ryzen/repotool timing-lock run --label ks3d-ryzen-confirm4 -- $T -test.run 'TestW4A8Tile8ABBA$' -test.v -test.count=1 -test.timeout 30m -tile8.realdir ~/goinfer-work/ks3d-ryzen/mats/1.5b -tile8.abba ~/goinfer-work/ks3d-ryzen/logs/confirm4-1.5b-20261215-1708.csv -tile8.pairs 10
echo "1.5b exit $?"
