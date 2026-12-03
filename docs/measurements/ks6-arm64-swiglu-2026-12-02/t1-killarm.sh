#!/bin/bash
K=$HOME/goinfer-work/ks-mac
echo "T1 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
pmset -g batt | grep -q "AC Power" || { echo "T1 NOT ON AC"; exit 75; }
python3 $K/gate60.py t1-try1 || python3 $K/gate60.py t1-try2 || { echo "T1 VOID twice, stopping"; exit 75; }
cd $HOME/goinfer-work/aikit-wt/ks-mac-siluexp/linalg/elem
for arm in A B B A A B B A A B B A; do
  n=scalar; [ $arm = B ] && n=kernel
  echo "ARM $arm $($K/elem-siluexp.test -test.run '^$' -test.bench "^BenchmarkSwiGLUAcc64\$/^$n\$" -test.benchtime 500ms -test.count 1 2>&1 | grep '^Benchmark')"
done
python3 -c "import subprocess;print('busy after', subprocess.run(['python3','$K/busy.py'],capture_output=True,text=True).stdout.strip())"
pmset -g therm | tail -2; echo "T1 end $(date '+%H:%M:%S %Z')"
