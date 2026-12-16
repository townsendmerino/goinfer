#!/bin/bash
# pairs.sh <labelA> <binA> <armA> <labelB> <binB> <armB> <blocks> <outdir>: A B B A over <blocks> blocks, one process per
# cell (arm A = NativeExperts on, B = re-packed int4); each process loads one model, runs one warmup cell, then one timed
# cell. GOINFER_TEST_MEMLIMIT=off removes the decoder test binary's 8 GiB soft GOMEMLIMIT and its 3 s FreeOSMemory
# reclaimer (decoder/suite_main_test.go), which no CLI has. The caller holds the timing lock.
set -u
la=$1 ba=$2 aa=$3 lb=$4 bb=$5 ab=$6 n=$7 out=$8
mkdir -p "$out"
GGUF=$HOME/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf
rc=0
for b in $(seq 1 "$n"); do
  s=0
  for x in A B B A; do
    s=$((s+1))
    if [ $x = A ]; then l=$la bin=$ba arm=$aa; else l=$lb bin=$bb arm=$ab; fi
    GOINFER_TEST_MEMLIMIT=off GOMAXPROCS=32 PT8_GGUF=$GGUF PT8_ONLY=$arm PT8_LABEL=$l PT8_BLOCK=$b PT8_SLOT=$s \
      PT8_OUT="$out/cell-$b-$s-$l.jsonl" "$bin" -test.run '^TestPT8$' -test.v -test.timeout 20m >> "$out/cells.log" 2>&1 \
      || { echo "cell $b/$s $l FAILED"; rc=1; }
    echo "$l $(grep "block $b/" "$out/cells.log" | grep -v warmup | tail -1 | cut -c1-170)"
  done
done
exit $rc
