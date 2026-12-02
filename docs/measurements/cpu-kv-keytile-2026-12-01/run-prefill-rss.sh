#!/usr/bin/env bash
# Peak RSS of a Phi-3 mini prefill at 3,900 tokens (README beside this file, § "Prefill check: result"): rows, the tiled cache before the
# reservation fix, the tiled cache after it. Memory only, no speed is read. Run it from the repository root, under the lock.
# usage: run-prefill-rss.sh <test binary before the fix> <test binary after it> <out dir>
set -uo pipefail
OLD=$1 NEW=$2 O=$3
mkdir -p "$O"; cd "$(dirname "$0")/../../../decoder"
cat /sys/kernel/mm/transparent_hugepage/enabled
for rep in 1 2; do
  for arm in rows old new; do
    bin=$NEW kt=1
    [ $arm = rows ] && kt=
    [ $arm = old ] && bin=$OLD
    log=$O/$arm-$rep.log
    GOINFER_PREQUANT_GGUF=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf GOINFER_BENCH_QUANT=q4k GOINFER_BENCH_BACKEND=cpu \
      GOINFER_PREFILL_LEN=3900 GOINFER_BENCH_KTILE=$kt timeout 1800 /usr/bin/time -v "$bin" -test.run '^$' -test.bench '^BenchmarkPrefillLong$' -test.benchtime 1x > "$log" 2>&1
    echo "$(date +%T) rep $rep $arm rc=$? peak_kb=$(awk '/Maximum resident/{print $6}' "$log") minor=$(awk '/Minor/{print $NF}' "$log") $(grep -oE '[0-9.]+ ktile' "$log" | head -1)"
  done
done
echo RSS-DONE
