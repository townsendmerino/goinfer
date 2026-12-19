#!/usr/bin/env bash
# The registered run from the night queue. usage: run-gate-night.sh <dir>: a directory holding metal.test, repotool, bin.sha256, p3m-setc-refs.sha256
# and tree/ (backend/metal, empty, and this record's prompts), all made before the job was queued.
# Exit 75, which the queue retries, only when the load was refused before the model was resident. Once a model has loaded, no later start runs the
# gate again: the first attempt that got that far is the one run. The test grades itself; its verdict lines end the log.
set -u
D=$1
export PATH=/usr/local/go/bin:/opt/homebrew/bin:$HOME/go/bin:/usr/bin:/bin:/usr/sbin:/sbin GOINFER_HEAVY_TESTS=1 TMPDIR=$D/tmp
mkdir -p "$TMPDIR"
unset GOINFER_NO_FIT_GUARD
if [ -e "$D/started" ]; then echo "an earlier attempt loaded the model ($(cat "$D/started")); the gate runs once, so this start does nothing"; exit 1; fi
(cd "$D" && shasum -a 256 -c bin.sha256) || { echo "the binaries differ from the queued ones"; exit 1; }
n=$(cd "$HOME/goinfer-logs/prefill-ref-c" && shasum -a 256 -c "$D/p3m-setc-refs.sha256" | grep -c ': OK$')
[ "$n" = 160 ] || { echo "only $n of 160 reference files match their checksums"; exit 1; }
echo "160 of 160 reference files match their checksums"
[ "${2:-}" = check ] && exit 0
log=$D/gate-$(date +%Y%m%d-%H%M%S).log
export PF10_POSITIONS=${log%.log}-positions.jsonl
cd "$D/tree/backend/metal" || exit 1
echo "gate start $(date), about 30 minutes, log $log; load $(sysctl -n vm.loadavg) swap $(sysctl -n vm.swapusage)"
"$D/repotool" timing-lock run --label pf10-gate -- "$D/metal.test" -test.run '^TestSteelVsFusedGate$' -test.v -test.timeout 2h >"$log" 2>&1
rc=$?
echo "gate end $(date) rc $rc; load $(sysctl -n vm.loadavg) swap $(sysctl -n vm.swapusage)"
if grep -qE 'weights aliased|\[kernel-gate\]' "$log"; then
  echo "$log" >"$D/started"
elif [ $rc != 0 ] && grep -q 'so it was NOT loaded' "$log"; then
  grep -E 'needs ~' "$log"
  echo "refused before either kernel ran; not a reading"
  exit 75
fi
grep -E '^\[kernel-gate\] (short|deep)|^=== kernel gate verdict|VOID|panic|--- (PASS|FAIL)|_test.go' "$log"
exit $rc
