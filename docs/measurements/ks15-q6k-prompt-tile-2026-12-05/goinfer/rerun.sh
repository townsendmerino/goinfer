#!/bin/bash
# KS15 amendment 2's goinfer run, re-run in the same boost-off window after the 11:57 run voided (binaries without -tags goinfer_testhooks).
K=~/goinfer-bench/ks; cd $K/ks15/q6
python3 $K/peer-wt/scripts/timing_lock.py run --wait 1800 --label "ks15 q6 ship-rule re-run, boost off (ks-lead, Francis at the switch)" -- bash -c 'bash run.sh; R=$?; python3 grade.py ab > ab/grade.txt 2>&1; cat ab/grade.txt; exit $R'; R=$?
python3 $K/ks12/note.py "RESTORE BOOST NOW (KS15 Q6 re-run ended, rc $R). At nobara's terminal:
     echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost"; exit $R
