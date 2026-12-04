#!/bin/bash
# KS12(b) screen: one process an arm, caps 6 8 12 16 32 forward at 512, backward at 3,900 so drift does not follow the cap. 0 (the build's own, which is 6) is not run.
cd ~/goinfer-bench/ks/ks12; O=b; mkdir -p $O; n=0
for c in "0.5B 512 3" "1.5B 512 3" "phi3-mini 512 1" "0.5B 3900 1" "1.5B 3900 1" "phi3-mini 3900 1"; do set -- $c; n=$((n+1)); echo "== cell $n of 6: $1 at $2"
  L="6 8 12 16 32"; [ $2 = 3900 ] && L="32 16 12 8 6"; for k in $L; do python3 cell.py $1-$2-c$k $O S.test $1 $2 $3 1 $k || exit 3; done; done; echo KS12B END
