#!/usr/bin/env bash
# The registered run. usage: run-gate.sh <metal.test> <repotool> <logdir>, from backend/metal of the tree that built them.
set -u
T=$1 R=$2 L=$3
export GOINFER_HEAVY_TESTS=1 PF10_POSITIONS=$L/positions.jsonl
echo "gate start $(date) load $(sysctl -n vm.loadavg) swap $(sysctl -n vm.swapusage)"
"$R" timing-lock run --label pf10-gate -- "$T" -test.run '^TestSteelVsFusedGate$' -test.v -test.timeout 2h
rc=$?
echo "gate end $(date) rc $rc load $(sysctl -n vm.loadavg) swap $(sysctl -n vm.swapusage)"
exit $rc
