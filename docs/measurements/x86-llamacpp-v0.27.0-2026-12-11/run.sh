#!/bin/bash
# Driver for the v0.27.0 x86 llama.cpp re-run. Runs detached; reads only until the release gate queue is empty.
#  0. wait (reads only) for the night queue to be empty and the runner idle for 5 minutes running
#  1. prep under the SHARED lock: build serve at a932c0499, record llama.cpp's identity, load each model once (banner.py)
#  2. status: READY FOR BOOST OFF; wait (reads only) for boost to read 0
#  3. the comparison window (peer.py window, 20 cells, no profile) under the EXCLUSIVE lock
#  4. status: RESTORE BOOST NOW; grade with KS16's grader against KS16's own cells; wait for boost to read 1
R=~/goinfer-bench/rel27-x86-peers; W=~/goinfer-bench/rel27-x86-peers-wt; N=~/goinfer-runner/scripts
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH TMPDIR=$HOME/goinfer-work/tmp
B=/sys/devices/system/cpu/cpufreq/boost
st() { python3 $R/status.py "$@"; }
pt() { TZ=America/Los_Angeles date -d "@${1:-$(date +%s)}" +%H:%M; }
gates_done() {
  local q s; q=$(python3 $N/night.py list 2>&1 | head -1); s=$(python3 $N/night.py status 2>&1 | head -1)
  [[ "$q" == "the night queue is empty"* && "$s" == idle* ]]
}
echo "driver start $(date -Iseconds)"

# 0. the gate queue
last=0; quiet=0; t=$(date +%s)
while :; do
  if gates_done; then quiet=$((quiet + 1)); else quiet=0; fi
  (( quiet >= 5 )) && break
  if (( $(date +%s) - last >= 900 )); then
    st "waiting for the release gates" "Registration committed; harness written. Nothing of this run takes CPU, GPU or the lock until the gate queue is empty (runner: $(python3 $N/night.py status 2>&1 | head -1 | cut -c1-80)). Then: build and one load per model under the shared lock (about 10-15 min), then the boost-off request." "none yet: boost stays on until the gates end"
    last=$(date +%s)
  fi
  (( $(date +%s) - t > 12 * 3600 )) && { st "stopped" "The gate queue did not empty in 12 h; nothing was run." "none"; exit 3; }
  sleep 60
done
echo "gate queue empty and runner idle at $(date -Iseconds)"

# 1. prep
st "preparing" "Gate queue empty at $(pt) PST. Building serve at a932c0499 and loading each of the five models once (load banner, fit check, the v19 .giw bundles the 7B and gpt-oss 20B lack) under the shared lock; about 10-15 min, log $R/prep.log." "none yet: boost-off request follows the prep"
python3 $N/timing_lock.py run --shared --wait 3600 --label "rel27-x86-peers prep: build and banner loads (no timing)" -- bash $R/prep.sh > $R/prep.log 2>&1; rc=$?
echo "prep rc=$rc at $(date -Iseconds)"
if (( rc != 0 )); then st "blocked" "Prep failed (rc $rc) at $(pt) PST; see $R/prep.log. Nothing timed has run." "none: the prep failure is being looked at"; exit 3; fi
grep -h -E '^BANNER' $R/prep.log

# 2. boost off
gates_done || { st "blocked" "The gate queue is not empty again after the prep ($(pt) PST); not asking for boost off while the gates run." "none"; exit 3; }
ready=$(date +%s); last=0
while [ "$(cat $B)" != 0 ]; do
  if (( $(date +%s) - last >= 900 )); then
    n=$(date +%s); st "ready for boost off" "Prep done (build, llama.cpp identity, five banner loads: $R/prep.log). The comparison (20 cells, no profile) starts by itself under the exclusive lock once boost reads 0, and takes about 25-30 min (the 2026-12-05 window took 22.5 min; a void cell's re-run adds 1-3 min)." "READY FOR BOOST OFF. At the machine's terminal: echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost   If switched now ($(pt $n) PST): start about $(pt $((n + 60))), finish about $(pt $((n + 30 * 60))) PST. Leave boost off until this line says RESTORE BOOST NOW."
    last=$n
  fi
  (( $(date +%s) - ready > 8 * 3600 )) && { st "stopped" "Boost was not switched off within 8 h of the request; the window did not run." "none"; exit 3; }
  sleep 5
done
echo "boost reads 0 at $(date -Iseconds)"; sleep 5

# 3. the window
s=$(date +%s)
st "running" "Boost reads 0 at $(pt $s) PST. Window started about $(pt $s) PST under the exclusive lock (20 comparison cells, no profile); expected finish about $(pt $((s + 28 * 60))) PST. Heartbeat: $R/window.log" "KEEP BOOST OFF. RESTORE BOOST NOW comes on this line when the window ends (expected about $(pt $((s + 28 * 60))) PST)."
( while sleep 300; do
    [ -e $R/window.ended ] && break
    c=$(grep -c '^CELL' $R/window.log 2>/dev/null); l=$(grep -E '^(CELL|MODEL|VOID)' $R/window.log 2>/dev/null | tail -1 | cut -c1-110)
    st "running" "Window started $(pt $s) PST, $(( ($(date +%s) - s) / 60 )) min in, $c cells done of 20 (plus any void re-runs); expected finish about $(pt $((s + 28 * 60))) PST. Last: $l" "KEEP BOOST OFF. RESTORE BOOST NOW comes on this line when the window ends."
  done ) &
python3 $N/timing_lock.py run --wait 7200 --label "rel27-x86-peers: x86 llama.cpp window at a932c0499, boost off (the maintainer at the switch)" -- python3 -u $R/peer.py window $R/window > $R/window.log 2>&1; rc=$?
touch $R/window.ended; e=$(date +%s)
echo "window rc=$rc at $(date -Iseconds), $(( (e - s) / 60 )) min"

# 4. boost back on, grade
st "window done" "Window ended $(pt $e) PST (rc $rc, 0 is a complete run; $(( (e - s) / 60 )) min). Grading with the 2026-12-05 grader and writing the record." "RESTORE BOOST NOW. At the machine's terminal: echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost"
python3 $R/grade.py $R/window ~/goinfer-bench/ks/ks16/window > $R/grade.txt 2>&1; echo "grade rc=$?"
while [ "$(cat $B)" != 1 ]; do
  if [ -e $R/record.status ]; then mapfile -t S < $R/record.status; st "${S[0]}" "${S[1]} Boost still reads 0." "RESTORE BOOST NOW. At the machine's terminal: echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost"
  else st "window done" "Window ended $(pt $e) PST (rc $rc). Grade in $R/grade.txt; the record is being written." "RESTORE BOOST NOW. At the machine's terminal: echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost"; fi
  for i in $(seq 1 180); do [ "$(cat $B)" = 1 ] && break; sleep 5; done
done
b=$(date +%s); echo "boost reads 1 at $(date -Iseconds)"; echo "$(pt $b)" > $R/boost.restored
if [ -e $R/record.status ]; then mapfile -t S < $R/record.status; st "${S[0]}" "${S[1]} Boost restored: reads 1 since $(pt $b) PST." "none"
else st "window done" "Window ended $(pt $e) PST (rc $rc). Boost restored: reads 1 since $(pt $b) PST. The record is being written." "none"; fi
touch $R/driver.done
