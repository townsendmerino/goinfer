#!/bin/bash
K=$HOME/goinfer-work/ks-mac
echo "T0 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
pmset -g batt | grep -q "AC Power" || { echo "T0 NOT ON AC"; exit 75; }
python3 $K/gate.py t0-killarm || exit 75
cd $HOME/goinfer-work/aikit-wt/ks-mac-km0/linalg
for arm in A B B A A B B A; do
  bin=$K/linalg-base.test; [ $arm = B ] && bin=$K/linalg-q4kdot.test
  echo "ARM $arm $(date +%T)"
  $bin -test.run '^$' -test.bench 'BenchmarkRooflineCensus/int8/WeightMat.q4k_M1/' -test.benchtime 300ms -test.count 1 2>&1 | grep -E "^Benchmark"
done
pmset -g therm | tail -2
echo "T0 end $(date '+%H:%M:%S %Z')"
