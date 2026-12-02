#!/usr/bin/env bash
# The key-tiled K prefill check (README beside this file, § "Prefill check"), each comparison its own A B B A x 5 under the exclusive lock.
# usage: run-prefill.sh <decoder test binary> <out dir>
set -uo pipefail
BIN=$1 O=$2
cd "$(dirname "$0")/../../.."
AB=docs/measurements/cpu-kv-keytile-2026-12-01/run_prefill_ab.py
lock() { python3 scripts/timing_lock.py run --wait 14400 --label "$1" -- "${@:2}"; }
lock keytile-P1 python3 -u $AB --bin-a $BIN --bin-b $BIN --ktile-b --models Q15 --depths 3900 --tokens 2 --out $O/P1 || exit 1
lock keytile-P2 python3 -u $AB --bin-a $BIN --bin-b $BIN --ktile-b --models Q15 --depths 512 --tokens 8 --out $O/P2 || exit 1
lock keytile-P3 python3 -u $AB --bin-a $BIN --bin-b $BIN --ktile-b --models P3M --depths 3900 --tokens 1 --out $O/P3 || exit 1
echo KEYTILE-PREFILL-DONE
