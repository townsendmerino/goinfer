#!/bin/bash
# window.sh OUTDIR MODEL...: per model, the 128-token cell (4 generations, 64 tokens out: first token at 128 and decode at 128) and the
# 3,900-token cell (1 generation, 64 tokens out: decode at 3,900), each as plain, trace, trace, plain, then one split cell (GOINFER_DECODE_TIMING).
# Run under the exclusive timing lock. Stops before a cell if the AC adapter is offline or it is past 20:40 Pacific.
OUT=$1; shift; R=$(dirname "$0")/run.py; mkdir -p "$OUT"
for m in "$@"; do
  for spec in "128 4" "3900 1"; do
    set -- $spec; d=$1; n=$2
    for k in plain:1 trace:1 trace:2 plain:2 split:1; do
      [ "$(cat /sys/class/power_supply/macsmc-ac/online)" = 1 ] || { echo "STOP: AC offline"; exit 4; }
      [ "$(TZ=America/Los_Angeles date +%H%M)" -lt 2040 ] || { echo "STOP: past 20:40 PST"; exit 5; }
      python3 "$R" "$m-$d-${k%%:*}${k##*:}" "$OUT" "$m" "$d" "$n" 64 "${k%%:*}"
    done
  done
done
echo "WINDOW DONE $(date -Is)"
