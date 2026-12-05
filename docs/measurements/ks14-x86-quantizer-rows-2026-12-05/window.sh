#!/bin/bash
# KS14: waits (reads only) up to 6 h for Francis to turn boost off, then runs run.sh under the exclusive lock and says when boost can go back on.
K=~/goinfer-bench/ks; cd $K/ks14; export PATH=/usr/local/go/bin:$PATH TMPDIR=$HOME/goinfer-work/tmp; B=/sys/devices/system/cpu/cpufreq/boost
for i in $(seq 1 21600); do [ "$(cat $B)" = 0 ] && break; sleep 1; done
[ "$(cat $B)" = 0 ] || { echo "KS14 WINDOW NOT RUN: no switch in 6 h"; exit 3; }
echo "boost reads 0 at $(date -Iseconds)"; sleep 5
python3 $K/ks12/note.py "SWITCH SEEN: boost reads 0. The quantizer A/B (KS14) starts by itself as soon as the box is free and takes about 30 minutes from then. Please leave boost off until this file says RESTORE BOOST NOW."
python3 $K/peer-wt/scripts/timing_lock.py run --wait 7200 --label "ks14 quantizer A/B, boost off (ks-lead, Francis at the switch)" -- bash $K/ks14/run.sh; R=$?; echo "KS14 WINDOW rc=$R"
python3 grade.py ab > ab/grade.txt 2>&1
python3 $K/ks12/note.py "RESTORE BOOST NOW. The quantizer A/B ended (rc $R, 0 is a complete run). At nobara's terminal:
     echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost"; exit $R
