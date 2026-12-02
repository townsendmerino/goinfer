#!/bin/bash
# OP6-MP speed cell (registration: goinfer-notes tasks/task-forward-and-memory-2026-11.md "OP6-MP: registration").
# Exclusive timing lock: a timed run. Each arm is bracketed by the void rule inside the test (voidWindow).
D=$HOME/goinfer-logs/op6mp-2026-11-20
export TMPDIR=$HOME/goinfer-work/tmp/mac-perf8
export PATH=/usr/local/go/bin:$HOME/go/bin:/opt/homebrew/bin:$PATH
cd $HOME/tmcode/perf8-wt/backend/metal || exit 1
echo "START $(date) commit $(git -C $HOME/tmcode/perf8-wt rev-parse --short HEAD)"
uptime
GOINFER_OP6MP_SPEED=1 caffeinate -i python3 $HOME/goinfer-runner/scripts/timing_lock.py run --label op6mp-speed -- \
  $D/metal.test -test.run '^TestOP6MP_q4kPassSpeed$' -test.v -test.count=1 -test.timeout 60m
echo "EXIT $? $(date)"
