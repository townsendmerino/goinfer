#!/usr/bin/env bash
# Runs the release rows one after another, all inside ONE exclusive timing-lock hold (chain-locked.sh is the entry point),
# so nothing else on this box (the night runner's device-suite job included) takes the card between rows.
set -uo pipefail
. "$(dirname "$0")/env.sh"; LA=$(cd "$(dirname "$0")" && pwd); export L
( while sleep 600; do python3 -I $LA/status.py working; done ) & HB=$!
trap 'kill $HB 2>/dev/null' EXIT
for row in quick parity gpu towers sde; do
  echo "== $(ts) chain: row $row start"; python3 -I $LA/status.py working
  bash $LA/run-$row.sh > $L/chain-$row.log 2>&1; rc=$?
  [ -f $L/verdicts/$row ] || verdict $row "rc=$rc; the launcher wrote no verdict (see chain-$row.log)"
  echo "== $(ts) chain: row $row end rc=$rc"; python3 -I $LA/status.py working
  [ $rc = 3 ] && { echo "chain: disk floor hit, stopping"; verdict stop "disk floor"; python3 -I $LA/status.py blocked; exit 3; }
done
echo "== $(ts) chain: all rows done"; python3 -I $LA/status.py "rows finished (session still writing the README section)"
