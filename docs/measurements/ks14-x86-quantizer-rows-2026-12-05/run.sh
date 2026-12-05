#!/bin/bash
# KS14: A = aikit main 3e9fb3b, B = the row split; goinfer a9f0b0c29 in both. A B B A, one process a run. Boost off throughout.
K=~/goinfer-bench/ks; cd $K/ks14; O=$K/ks14/ab; mkdir -p $O; s=$(date +%s)
run() { python3 -u cell.py $1 $O $2.test $3 $4 $5 $6 || exit 3; }
echo "== 1 of 3: phi3-mini at 512, 10 pairs"; i=0; for r in 1 2 3 4 5; do for x in A B B A; do i=$((i+1)); run phi3-mini-512-$i-$x $x phi3-mini 512 1 1; done; done
echo "== 2 of 3: 1.5B at 512, 4 pairs, $(( ($(date +%s)-s)/60 )) min in"; i=0; for r in 1 2; do for x in A B B A; do i=$((i+1)); run 1.5B-512-$i-$x $x 1.5B 512 3 1; done; done
echo "== 3 of 3: phi3-mini at 3900, 2 pairs, $(( ($(date +%s)-s)/60 )) min in"; i=0; for x in A B B A; do i=$((i+1)); run phi3-mini-3900-$i-$x $x phi3-mini 3900 1 1; done
echo "KS14 END $(( ($(date +%s)-s)/60 )) min"
