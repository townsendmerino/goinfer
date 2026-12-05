#!/bin/bash
# KS15 kill arm (registered; amendment 1): one process a cell, A B B A x 2. Binary: aikit 0bd07ac's linalg test binary.
K=~/goinfer-bench/ks; cd $K/ks15; O=$K/ks15/kill; mkdir -p $O; s=$(date +%s)
cell() { # tag bench cpu
  b0=$(cat /sys/devices/system/cpu/cpufreq/boost); l=$(cut -d' ' -f1 /proc/loadavg)
  out=$(./linalg.test -test.run '^$' -test.bench "$2" -test.benchtime 10x -test.cpu $3 2>&1); g=$(echo "$out" | grep -o '[0-9.]* GMAC/s' | head -1)
  b1=$(cat /sys/devices/system/cpu/cpufreq/boost); v=""; [ "$b0$b1" != 00 ] && v="VOID boost"; [ -z "$g" ] && v="VOID norow"
  echo "{\"tag\":\"$1\",\"gmacs\":\"${g% GMAC/s}\",\"load1\":$l,\"void\":\"$v\"}" >> $O/cells.jsonl; echo "$(date +%T) $1 $g load $l $v"; echo "$out" > $O/$1.out; }
for M in 512 32; do i=0; echo "== one core, M=$M"; for r in 1 2; do for x in row tile tile row; do i=$((i+1)); cell q4k-M$M-W1-$i-$x "BenchmarkQ4KTile/$x/M$M\$" 1; done; done; done
i=0; echo "== panels, 16 workers, M=512"; for r in 1 2; do for x in tilenp tile tile tilenp; do i=$((i+1)); cell q4k-M512-W16-$i-$x "BenchmarkQ4KTile/$x/M512/W16\$" 32; done; done
echo "KS15 KILL END $(( $(date +%s)-s )) s"
