#!/bin/bash
# gate.sh OUT "A-ENV" "F-ENV" "CELLS": the gate the screen's pick goes to. Arm A is today's default and arm F the pick,
# each a set of environment assignments for the one binary (for a cap: "PFA_ATTN_CAP=16" against "PFA_ATTN_CAP=24"; for
# a forced worker count: "" against "PFA_ATTN_CAP=24 GOINFER_PREFILL_ATTN_WORKERS=24"). Four processes a cell, A F F A,
# each cell "model:depth:reps". Tags are A1 F1 F2 A2 so pairs.py reads the log. Run under the exclusive timing lock.
set -u
D=$(cd "$(dirname "$0")" && pwd); O=$1; AENV=$2; FENV=$3; CELLS=$4; mkdir -p "$O"
echo "GATE-WINDOW start $(date '+%Y-%m-%d %H:%M:%S %Z') / $(date -u '+%H:%M:%S UTC')"
echo "ARMS A: ${AENV:-the build's own}  F: ${FENV:-the build's own}"
echo "SETTINGS GOMAXPROCS=${GOMAXPROCS:-unset} load cap ${PF_LOAD_CAP:-half the logical CPUs} busy max ${PF_BUSY_MAX:-10}%"
echo "BINARY dec.test sha256 $(sha256sum "$PF_BIN/dec.test" | cut -c1-16)"
again=
run_cell() {
  local m=$1 d=$2 reps=$3 t
  for t in A1 F1 F2 A2; do
    echo "== $m at $d tokens, $t"
    if [ "${t:0:1}" = A ]; then e=$AENV; else e=$FENV; fi
    env $e "$D/cell.sh" "$O/cells" "$t-$m-$d" "$PF_BIN/dec.test" "$m" "$d" "$reps" || return 1
  done
}
for c in $CELLS; do
  IFS=: read -r m d reps <<<"$c"
  run_cell "$m" "$d" "$reps" || { echo "VOIDCELL $m@$d"; again="$again $c"; }
done
for c in $again; do
  IFS=: read -r m d reps <<<"$c"
  mkdir -p "$O/void"; mv "$O"/cells/??-"$m-$d".* "$O/void/" 2>/dev/null
  echo "RERUN $m@$d"
  run_cell "$m" "$d" "$reps" || echo "VOIDCELL $m@$d again: not run a third time"
done
echo "GATE-WINDOW end $(date '+%H:%M:%S %Z')"
