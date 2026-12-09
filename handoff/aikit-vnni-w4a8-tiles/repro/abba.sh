#!/bin/bash
# Interleaved A B B A prefill timing of two decoder test binaries on one checkpoint.
# usage: abba.sh <checkpoint dir> <quant> <tokens> <pairs> <binary A> <binary B>
# Run from goinfer's decoder/ directory. Each run is one process and two repetitions; the line printed is the
# arm, the faster repetition's wall time in ms, and the logits hash.
model=$1; quant=$2; K=$3; pairs=$4; A=$5; B=$6
run() {
  PF_MODEL=$model PF_QUANT=$quant PF_K=$K PF_REPS=2 "$1" -test.run '^TestScratchPrefill$' -test.v -test.timeout 60m 2>&1 \
   | awk -v arm="$2" '/^PF K/ { for(i=1;i<=NF;i++){ if($i=="wall"){w=$(i+1)}; if($i ~ /^hash=/){h=$i} } if(min==""||w+0<min+0)min=w } END { print arm, min, h }'
}
for p in $(seq 1 "$pairs"); do
  if [ $((p % 2)) -eq 1 ]; then run "$A" A; run "$B" B; else run "$B" B; run "$A" A; fi
done
