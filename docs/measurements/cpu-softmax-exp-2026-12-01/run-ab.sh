#!/usr/bin/env bash
# The softmax-exp A/B (README beside this file), comparisons in registered order, each its own A B B A x 5 under the exclusive lock.
# Resumable (each comparison appends to its own cells.tsv and skips cells it holds); run_ab.py stops itself at 21:25 PT.
# usage: run-ab.sh <A: main's decoder test binary> <B: this branch's> <out dir>
set -uo pipefail
A=$1 B=$2 O=$3
cd "$(dirname "$0")/../../.."
AB=docs/measurements/cpu-softmax-exp-2026-12-01/run_ab.py
lock() { python3 scripts/timing_lock.py run --wait 14400 --label "$1" -- "${@:2}"; }
lock softexp-S1 python3 -u $AB --bin-a $A --bin-b $B --models Q05 --depths 3900 --out $O/S1 || exit 1
lock softexp-S2 python3 -u $AB --bin-a $A --bin-b $B --models Q15 --depths 3900 --out $O/S2 || exit 1
lock softexp-S3 python3 -u $AB --bin-a $A --bin-b $B --models P3M --depths 3900 --out $O/S3 || exit 1
lock softexp-R1 python3 -u $AB --bin-a $A --bin-b $B --models Q05 --depths 128 --out $O/R1 || exit 1
lock softexp-C1 python3 -u $AB --bin-a $A --bin-b $A --models Q05 --depths 3900 --out $O/C1 || exit 1
echo SOFTEXP-AB-DONE
