#!/bin/bash
# PF10 run C: the 3,900 set again, because run B's base cut cell started at load 4.13 (void rule: above 4.0).
cd ~/goinfer-work/pf10-wt/backend/metal || exit 1
export TMPDIR=~/goinfer-work/tmp GOINFER_TEST_MEMLIMIT=off
R=~/goinfer-work/pf10/raw
( while :; do echo "$(date +%T) $(sysctl -n vm.loadavg) $(ps -Ao pcpu=,comm= -r | awk '$1>20{n=split($0,a,"/"); printf "%s:%s; ",$1,a[n]}')"; sleep 3; done ) > $R/contention-c.log & S=$!
echo "== phi3-3900 start $(date) load $(sysctl -n vm.loadavg)"
PF10_GGUF=~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf PF10_QUANT=q4k PF10_ARMS=base,steel96,both PF10_K=3900 PF10_PAIRS=1 \
  ~/goinfer-work/pf10/metal-pf10.test -test.run '^TestPF10$' -test.v -test.timeout 10m 2>&1 | tee $R/phi3-3900-rerun.log
echo "== phi3-3900 end $(date)"
kill $S
