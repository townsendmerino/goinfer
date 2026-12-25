#!/usr/bin/env bash
# The three rows one after another; a red does not stop the next. Each launcher writes its own launcher.rc.
export REV=2675f6b7d4552ab06b6083ca1b8333a955d5f6ef
L=$HOME/goinfer-logs/relgate-2026-12-24
D=$HOME/goinfer-work/release-v0.28.0/out-mac/docs/measurements/release-v0.28.0/candidate-2675f6b7d
for s in gate-gpu:run-relgate-gpu-mac.sh quick-full:qf-mac.sh device-suite:run-device-suite-mac.sh; do
  mkdir -p "$L/${s%%:*}"; rm -f "$L/${s%%:*}/launcher.rc"
  bash "$D/${s#*:}" > "$L/${s%%:*}/launcher.log" 2>&1
done
echo "chain end $(date '+%F %T %Z')"
