#!/bin/bash
# KS15 goinfer run: only once Francis has touched ~/goinfer-bench/ks/ks15/go2 and boost reads 0, under the exclusive lock.
K=~/goinfer-bench/ks; cd $K/ks15/gi; B=/sys/devices/system/cpu/cpufreq/boost
for i in $(seq 1 43200); do [ -e $K/ks15/go2 ] && [ "$(cat $B)" = 0 ] && break; sleep 1; done
{ [ -e $K/ks15/go2 ] && [ "$(cat $B)" = 0 ]; } || { echo "KS15 GI NOT RUN: no go in 12 h"; exit 3; }
python3 $K/ks12/note.py "KS15 GO SEEN: the phi3-mini run (KS15's ship rule) starts when the box is free and takes about 12 minutes. Please keep boost off until this file says RESTORE BOOST NOW (KS15 goinfer)."
python3 $K/peer-wt/scripts/timing_lock.py run --wait 7200 --label "ks15 goinfer ship-rule run, boost off (ks-lead, Francis at the switch)" -- bash run.sh; R=$?
python3 grade.py ab > ab/grade.txt 2>&1; mv $K/ks15/go2 $K/ks15/go2.used
python3 $K/ks12/note.py "RESTORE BOOST NOW (KS15 goinfer), unless the release's perfgate line above is still waiting for its switch. The run ended (rc $R). At nobara's terminal:
     echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost"; exit $R
