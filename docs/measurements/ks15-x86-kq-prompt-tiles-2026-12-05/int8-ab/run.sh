#!/bin/bash
# v1.88.0 option 2: goinfer int8 (per-row W8A8) prompt reading, A = aikit v1.87.0, B = the v1.88.0 release tree (c9ee6f4); goinfer a9f0b0c29. A B B A, one process a cell.
K=~/goinfer-bench/ks; P=$K/ks15/pg2; cd $P; O=$P/ab; mkdir -p $O; s=$(date +%s)
run() { python3 -u $P/cell.py $1 $O $P/$2.test $3 $4 $5 $6 || exit 3; }
echo "== 1 of 2: 1.5B at int8, 512, 10 pairs"; i=0; for r in 1 2 3 4 5; do for x in A B B A; do i=$((i+1)); run int8-512-$i-$x $x 1.5B-int8 512 1 1; done; done
echo "== 2 of 2: 1.5B at int8, 128, 4 pairs, $(( ($(date +%s)-s)/60 )) min in"; i=0; for r in 1 2; do for x in A B B A; do i=$((i+1)); run int8-128-$i-$x $x 1.5B-int8 128 1 1; done; done
echo "PG2 END $(( ($(date +%s)-s)/60 )) min"
