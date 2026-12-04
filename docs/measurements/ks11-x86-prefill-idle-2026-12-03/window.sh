#!/bin/bash
# KS11: each model and depth, traced then plain (the control for the trace's own cost), a process each; boost off.
cd ~/goinfer-bench/ks/ks11; O=$PWD/window; mkdir -p $O; s=$(date +%s)
n=0; for c in 0.5B:512:8 1.5B:512:5 phi3-mini:512:3 0.5B:3900:2 1.5B:3900:2 phi3-mini:3900:1; do IFS=: read m d r <<< "$c"; n=$((n+1))
  echo "== $n of 6: $m at $d, $r passes, $(( ($(date +%s)-s)/60 )) min in"
  for k in trace plain; do python3 run1.py $m-$d-$k $O $m $d $r $k || exit 3; done; done
echo "KS11 WINDOW END $(( ($(date +%s)-s)/60 )) min"
