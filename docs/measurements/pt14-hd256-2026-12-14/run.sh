#!/bin/bash
# PT14 hd256: the fidelity run, then r3 and r2 A B B A, each one process, under one exclusive timing lock (the caller holds it:
# repotool timing-lock run --label pt14-hd256 -- bash run.sh <cuda.test>). The binary is built once at the registration's commit.
set -u
BIN=${1:?usage: run.sh <cuda.test built at the registered commit>}
W=$HOME/goinfer-work/pt14
M=/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw
cd $HOME/goinfer-bench/pt14-hd256-wt/backend/cuda
stamp() { echo "=== $1 $(date -u +%FT%TZ) load: $(cat /proc/loadavg)"; nvidia-smi --query-gpu=temperature.gpu,memory.used,clocks.sm --format=csv,noheader; }
stamp fidelity-start
GOINFER_HEAVY_TESTS=1 PT14_REAL=1 $BIN -test.run '^TestPT14_hd256Fidelity$' -test.v -test.timeout 45m > $W/fidelity.log 2>&1
f=$?
stamp "fidelity-end rc=$f"
if grep -q 'PT14 hd256 fidelity: FAIL' $W/fidelity.log || [ $f -ne 0 ]; then
	echo "fidelity FAIL or run error: the timed cells are not run (registered stopping rule)"
	exit 1
fi
paused=0
if pgrep -x immich-go >/dev/null; then
	echo "immich-go is uploading: the photo server is NOT paused (disclosed in the record)"
else
	~/bin/immich-pause && paused=1 && echo "photo server paused $(date -u +%FT%TZ)"
fi
trap '[ $paused = 1 ] && ~/bin/immich-resume && echo "photo server resumed $(date -u +%FT%TZ)"' EXIT
cell() { # name K append
	stamp "$1-start"
	GOINFER_HEAVY_TESTS=1 GOINFER_DECOMP_MOECACHE=1 GOINFER_DECOMP_MODEL=$M GOINFER_DECOMP_K=$2 \
		$BIN -test.run '^TestPrefillDecomp$' -test.v -test.timeout 60m \
		-decomp.ctx 32768 -decomp.append $3 -decomp.nocold -decomp.ab hd256 > $W/$1.log 2>&1
	rc=$?
	stamp "$1-end rc=$rc"
	return $rc
}
cell r3 26624 2048; a=$?
cell r2 24576 8192; b=$?
echo "fidelity=$f r3=$a r2=$b"
