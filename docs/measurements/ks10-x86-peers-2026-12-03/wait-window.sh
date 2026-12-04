#!/bin/bash
# Waits (reads only) up to 6 h until Francis turns boost off, then runs KS10's window once under the exclusive lock and says so.
cd ~/mycode/goinfer
for i in $(seq 1 21600); do [ "$(cat /sys/devices/system/cpu/cpufreq/boost)" = 0 ] && break; sleep 1; done
[ "$(cat /sys/devices/system/cpu/cpufreq/boost)" = 0 ] || { echo "KS10 WINDOW NOT RUN: no switch in 6 h"; exit 3; }
echo "boost reads 0 at $(date -Iseconds)"; sleep 5
python3 scripts/timing_lock.py run --wait 1200 --label "ks10 peer window, boost off (ks-lead, Francis at the switch)" -- python3 -u ~/goinfer-bench/ks/ks10/peer.py window ~/goinfer-bench/ks/ks10/window
echo "KS10 WINDOW rc=$?"
