#!/bin/bash
# PT14-r3: r3 then r2, each one process, under one exclusive timing lock. Binary built at 4f9eeaaad.
set -u
W=$HOME/goinfer-work/pt14-r3
cd $HOME/goinfer-bench/pt14-r3-wt/backend/cuda
cell() { # name K append
  echo "=== $1 start $(date -u +%FT%TZ) load: $(cat /proc/loadavg)"
  nvidia-smi --query-gpu=temperature.gpu,memory.used,clocks.sm --format=csv,noheader
  GOINFER_HEAVY_TESTS=1 GOINFER_DECOMP_MOECACHE=1 \
  GOINFER_DECOMP_MODEL=/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw GOINFER_DECOMP_K=$2 \
    $W/cuda.test -test.run '^TestPrefillDecomp$' -test.v -test.timeout 45m \
    -decomp.ctx 32768 -decomp.append $3 -decomp.nocold -decomp.rounds 6
  rc=$?
  echo "=== $1 end $(date -u +%FT%TZ) rc=$rc"
  nvidia-smi --query-gpu=temperature.gpu,memory.used,clocks.sm --format=csv,noheader
  return $rc
}
cell r3 26624 2048 > $W/r3.log 2>&1; a=$?
cell r2 24576 8192 > $W/r2.log 2>&1; b=$?
echo "r3=$a r2=$b" > $W/done
