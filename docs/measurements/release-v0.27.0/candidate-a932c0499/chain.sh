#!/usr/bin/env bash
# The three rows one after another; a red does not stop the next. Each launcher writes its own launcher.rc.
export REV=a932c049993e55ef908936b45602848d033e0a3e
L=$HOME/goinfer-logs/relgate-2026-12-11
for s in gate-gpu:run-relgate-gpu-mac.sh quick-full:qf-mac.sh device-suite:run-device-suite-mac.sh; do
  mkdir -p "$L/${s%%:*}"; rm -f "$L/${s%%:*}/launcher.rc"
  bash "/Users/francistownsend-merino/goinfer-work/release-v0.27.0/out-mac-a932c0499/docs/measurements/release-v0.27.0/candidate-a932c0499/${s#*:}" > "$L/${s%%:*}/launcher.log" 2>&1
done
echo "chain end $(date '+%F %T %Z')"
