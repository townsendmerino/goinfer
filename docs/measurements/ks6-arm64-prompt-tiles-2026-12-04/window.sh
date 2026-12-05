#!/bin/bash
# KS6 T4: kill arm, then (only if a tile survives) the registered ship pairs. One exclusive window; hard stop 45 min after start.
set -u
K=$HOME/bench
export TMPDIR=$K/tmp GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_REPS=1 KS0_DECODE=24
export KS0_MODELS="phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k"
unset GOMAXPROCS
end=$(( $(date +%s) + 2700 ))
echo "T4 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
ready() { # label: AC power and the registered busy gate, until the deadline
  while :; do
    [ $(date +%s) -lt $end ] || { echo "T4 DEADLINE before $1 $(date +%T)"; exit 0; }
    pmset -g batt | grep -q "AC Power" || { echo "T4 NOT ON AC"; exit 75; }
    python3 $K/gate60.py $1 && return
  done
}
cd $HOME/aikit/linalg
i=0
for arm in A B B A A B B A; do
  i=$((i+1)); ready kill-$i-$arm
  echo "KILL $i $arm $(date +%T)"
  $K/t4-linalg-$arm.test -test.run '^$' -test.bench '^BenchmarkT4Kill$' -test.benchtime 2x -test.count 1 -test.timeout 5m 2>&1 | grep -E "^Benchmark"
done > $K/runs/t4-kill.txt 2>&1
cat $K/runs/t4-kill.txt
python3 $K/t4_grade.py kill $K/runs/t4-kill.txt || { echo "T4 KILLED, ship pairs not run $(date +%T)"; exit 0; }
cd $HOME/goinfer/decoder
arm() { # phase pair arm depths
  ready $1-p$2-$3
  echo "ARM $1 pair=$2 $3 $(date +%T)"
  KS0_DEPTHS=$4 /usr/bin/time -l $K/t4-decoder-$3.test -test.run '^TestKS0_attribution$' -test.v -test.timeout 12m 2>&1 | grep -E "KS0 .*(ttft|SPLIT)|--- |maximum resident|peak memory|^ok|FAIL|panic"
}
p=0; for o in "A B" "B A" "A B" "B A" "A B" "B A" "A B" "B A" "A B" "B A"; do p=$((p+1)); for x in $o; do arm k512 $p $x 128,512; done; done
p=0; for o in "A B" "B A"; do p=$((p+1)); for x in $o; do arm k3900 $p $x 3900; done; done
pmset -g therm | tail -2
echo "T4 end $(date '+%H:%M:%S %Z')"
