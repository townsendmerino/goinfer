#!/bin/bash
# KS15 amendment 2, Q6_K kill arm: one process a cell, row tile tile row x 2. Binary: aikit c059172's linalg tests (linalg-B.test).
K=~/goinfer-bench/ks; cd $K/ks15/q6; O=$K/ks15/q6/kill; mkdir -p $O; s=$(date +%s)
cell() { # tag bench cpu
  b0=$(cat /sys/devices/system/cpu/cpufreq/boost); l=$(cut -d' ' -f1 /proc/loadavg)
  out=$(./linalg-B.test -test.run '^$' -test.bench "$2" -test.benchtime 10x -test.cpu $3 2>&1); g=$(echo "$out" | grep -o '[0-9.]* GMAC/s' | head -1)
  b1=$(cat /sys/devices/system/cpu/cpufreq/boost); v=""; [ "$b0$b1" != 00 ] && v="VOID boost"; [ -z "$g" ] && v="VOID norow"
  echo "{\"tag\":\"$1\",\"gmacs\":\"${g% GMAC/s}\",\"load1\":$l,\"void\":\"$v\"}" >> $O/cells.jsonl; echo "$(date +%T) $1 $g load $l $v"; echo "$out" > $O/$1.out; }
for M in 512 32; do i=0; echo "== Q6_K one core, M=$M"; for r in 1 2; do for x in row tile tile row; do i=$((i+1)); cell q6k-M$M-W1-$i-$x "BenchmarkQ6KTile/$x/M$M\$" 1; done; done; done
echo "KS15 Q6 KILL END $(( $(date +%s)-s )) s"
