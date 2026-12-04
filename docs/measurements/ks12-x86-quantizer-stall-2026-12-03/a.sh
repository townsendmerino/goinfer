#!/bin/bash
# KS12(a): A = aikit v1.86.0, B = the VEX moves; A B B A per pair of pairs.
cd ~/goinfer-bench/ks/ks12; O=a; mkdir -p $O; n=0
for c in "phi3-mini 512 1 1" "1.5B 512 3 1" "phi3-mini 128 1 24"; do set -- $c; n=$((n+1)); echo "== cell $n of 4: $1 at $2"
  i=0; for x in A B B A A B B A; do i=$((i+1)); python3 cell.py $1-$2-$i-$x $O $x.test $1 $2 $3 $4 || exit 3; done; done
echo "== cell 4 of 4: phi3-mini at 3900"; for x in A B; do python3 cell.py phi3-mini-3900-$x $O $x.test phi3-mini 3900 1 1 || exit 3; done; echo KS12A END
