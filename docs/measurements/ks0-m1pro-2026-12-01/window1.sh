#!/bin/bash
# KS0M window 1: a1 (read ladder) + c (KM0 roofline). Run under the exclusive lock, inside caffeinate -i.
set -u
export TMPDIR=$HOME/goinfer-work/ks-mac/tmp PATH=/usr/local/go/bin:$HOME/go/bin:/opt/homebrew/bin:$PATH
K=$HOME/goinfer-work/ks-mac
echo "W1 start $(date '+%H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"; pmset -g therm | tail -3
python3 $K/gate.py a1 || { echo "W1 a1 VOID"; exit 75; }
$K/readbw_arm64 2048 7
pmset -g therm | tail -2
python3 $K/gate.py c || { echo "W1 c VOID"; exit 75; }
cd $HOME/goinfer-work/aikit-wt/ks-mac-km0 && git log --oneline -1 && go run -C tools ./roofline
rc=$?
pmset -g therm | tail -2
echo "W1 end $(date '+%H:%M:%S %Z') rc=$rc"
exit $rc
