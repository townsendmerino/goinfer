#!/bin/bash
# v1.88.0 option 2 (Francis, "2", relayed 2026-12-05): only once Francis has touched ~/goinfer-bench/ks/ks15/go4 and boost reads 0, under the exclusive lock.
K=~/goinfer-bench/ks; P=$K/ks15/pg2; cd $P; B=/sys/devices/system/cpu/cpufreq/boost
for i in $(seq 1 43200); do [ -e $K/ks15/go4 ] && [ "$(cat $B)" = 0 ] && break; sleep 1; done
{ [ -e $K/ks15/go4 ] && [ "$(cat $B)" = 0 ]; } || { echo "PG2 NOT RUN: no go in 12 h"; exit 3; }
python3 $K/ks12/note.py "PG2 GO SEEN: the v1.88.0 int8 A/B starts when the box is free (about 8 minutes). Please keep boost off until this file says RESTORE BOOST NOW (PG2)."
python3 $K/peer-wt/scripts/timing_lock.py run --wait 7200 --label "v1.88.0 option-2 int8 A/B, boost off (ks-lead, Francis at the switch)" -- bash run.sh; R=$?
python3 grade.py ab > ab/grade.txt 2>&1; cat ab/grade.txt; mv $K/ks15/go4 $K/ks15/go4.used
python3 $K/ks12/note.py "RESTORE BOOST NOW (PG2, rc $R). At nobara's terminal:
     echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost
$(cat ab/grade.txt)"; exit $R
