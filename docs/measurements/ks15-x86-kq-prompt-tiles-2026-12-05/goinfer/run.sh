#!/bin/bash
# KS15 goinfer ship-rule run: A = aikit 0dff79c (KS14), B = e1005ab (+ Q4_K and Q5_K tiles); goinfer a9f0b0c29. A B B A, one process a run.
K=~/goinfer-bench/ks; cd $K/ks15/gi; O=$K/ks15/gi/ab; mkdir -p $O; s=$(date +%s)
run() { python3 -u $K/ks14/cell.py $1 $O $2.test $3 $4 $5 $6 || exit 3; }
echo "== 1 of 2: phi3-mini at 512, 10 pairs"; i=0; for r in 1 2 3 4 5; do for x in A B B A; do i=$((i+1)); run phi3-mini-512-$i-$x $x phi3-mini 512 1 1; done; done
echo "== 2 of 2: phi3-mini at 3900, 2 pairs, $(( ($(date +%s)-s)/60 )) min in"; i=0; for x in A B B A; do i=$((i+1)); run phi3-mini-3900-$i-$x $x phi3-mini 3900 1 1; done
echo "KS15 GI END $(( ($(date +%s)-s)/60 )) min"
