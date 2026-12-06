#!/bin/bash
# KS16: waits (reads only) up to 6 h for Francis to turn boost off, then under the exclusive lock: (1) the peer window, (2) the profile of goinfer's prefill (KS11's cells). Boost off throughout.
K=~/goinfer-bench/ks; cd $K/ks16; export PATH=/usr/local/go/bin:$PATH TMPDIR=$HOME/goinfer-work/tmp; B=/sys/devices/system/cpu/cpufreq/boost
if [ "$1" != locked ]; then
  for i in $(seq 1 21600); do [ "$(cat $B)" = 0 ] && break; sleep 1; done
  [ "$(cat $B)" = 0 ] || { echo "KS16 WINDOW NOT RUN: no switch in 6 h"; exit 3; }
  echo "boost reads 0 at $(date -Iseconds)"; sleep 5
  python3 $K/ks12/note.py "SWITCH SEEN: boost reads 0. The comparison (KS16) starts by itself as soon as the box is free, and takes about 40 minutes from then. Please leave boost off until this file says RESTORE BOOST NOW."
  python3 $K/peer-wt/scripts/timing_lock.py run --wait 7200 --label "ks16 llama.cpp window and profile, boost off (ks-lead, Francis at the switch)" -- bash $K/ks16/window.sh locked; R=$?; echo "KS16 WINDOW rc=$R"
  python3 $K/ks12/note.py "RESTORE BOOST NOW. The comparison ended (rc $R, 0 is a complete run). At nobara's terminal:
     echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost"; exit $R
fi
python3 -u peer.py window $K/ks16/window || exit 3
s=$(date +%s); n=0
for c in phi3-mini:512:3 phi3-mini:3900:1 1.5B:512:5 1.5B:3900:2 0.5B:512:8 0.5B:3900:2; do IFS=: read m d r <<< "$c"; n=$((n+1)); echo "== PROFILE $n of 6: $m at $d, $r passes, $(( ($(date +%s)-s)/60 )) min in"
  for k in trace plain; do python3 -u run1.py $m-$d-$k $K/ks16/profile $m $d $r $k || exit 3; done; done
echo "KS16 PROFILE END $(( ($(date +%s)-s)/60 )) min"
