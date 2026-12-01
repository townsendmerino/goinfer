#!/usr/bin/env bash
# The key-tiled K A/B (README beside this file), comparisons in registered order, each its own A B B A x 5 under the exclusive lock.
# Resumable (each comparison appends to its own cells.tsv and skips cells it holds); run_ab.py stops itself at 21:25 PT.
# usage: run-ab.sh <decoder test binary> <out dir>
set -uo pipefail
BIN=$1 O=$2
cd "$(dirname "$0")/../../.."
AB=docs/measurements/cpu-kv-keytile-2026-12-01/run_ab.py
lock() { python3 scripts/timing_lock.py run --wait 14400 --label "$1" -- "${@:2}"; }
lock keytile-T1 python3 -u $AB --bin-a $BIN --bin-b $BIN --ktile-b --models Q05 --depths 3900 --out $O/T1 || exit 1
lock keytile-T2 python3 -u $AB --bin-a $BIN --bin-b $BIN --ktile-b --models Q15 --depths 3900 --out $O/T2 || exit 1
lock keytile-T3 python3 -u $AB --bin-a $BIN --bin-b $BIN --ktile-b --models P3M --depths 3900 --out $O/T3 || exit 1
lock keytile-R1 python3 -u $AB --bin-a $BIN --bin-b $BIN --ktile-b --models Q05 --depths 128 --out $O/R1 || exit 1
lock keytile-C1 python3 -u $AB --bin-a $BIN --bin-b $BIN --models Q05 --depths 3900 --out $O/C1 || exit 1
echo KEYTILE-AB-DONE
