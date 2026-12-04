#!/bin/bash
# KS12(b) gate: the screen's candidate against 6, A B B A; 4 pairs at 512, 2 at 3,900.
cd ~/goinfer-bench/ks/ks12; C=$(python3 pick.py) || { echo "STOP no candidate"; exit 3; }; echo "candidate cap $C (smallest within 3% of the best total)"; [ $C = 6 ] && { echo KS12C END; exit 0; }
O=c; mkdir -p $O; n=0
for c in "0.5B 512 3" "1.5B 512 3" "phi3-mini 512 1" "0.5B 3900 1" "1.5B 3900 1" "phi3-mini 3900 1"; do set -- $c; n=$((n+1)); echo "== gate cell $n of 6: $1 at $2"
  L="6 $C $C 6 6 $C $C 6"; [ $2 = 3900 ] && L="6 $C $C 6"; i=0; for k in $L; do i=$((i+1)); python3 cell.py $1-$2-$i-c$k $O S.test $1 $2 $3 1 $k || exit 3; done; done; echo KS12C END
