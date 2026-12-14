#!/bin/bash
# PT14-F: the fidelity gate, then (on PASS or AMBIGUOUS) r3 and r2 A B B A. The caller holds the exclusive timing lock:
#   repotool timing-lock run --label pt14f-gate -- bash run.sh <registered commit> [gate|speed]
# The binary is built at the registered commit inside a detached worktree, and the gate reads its corpus from that tree.
set -u
REV=${1:?usage: run.sh <registered commit> [gate|speed]}
PHASE=${2:-gate}
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
W=$HOME/goinfer-work/pt14f; mkdir -p $W; export TMPDIR=$W/tmp; mkdir -p $TMPDIR
T=$HOME/goinfer-bench/pt14f-run-$REV
M=/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw
stamp() { echo "=== $1 $(TZ=America/Los_Angeles date '+%F %T %Z') load: $(cat /proc/loadavg) $(grep MemAvailable /proc/meminfo | tr -s ' ')"; nvidia-smi --query-gpu=temperature.gpu,memory.used,clocks.sm --format=csv,noheader; }
if [ ! -d $T ]; then
	git -C $HOME/goinfer-bench/pt14-hd256-gem worktree add --detach $T $REV || exit 1
	(cd $T && bash scripts/make_work.sh >/dev/null 2>&1)
fi
cd $T/backend/cuda || exit 1
BIN=$W/cuda-$REV.test
[ -x $BIN ] || go test -c -tags 'cuda goinfer_testhooks' -o $BIN . || exit 1
if [ $PHASE = gate ]; then
	stamp gate-start
	GOINFER_HEAVY_TESTS=1 PT14_GATE=gate PT14_GATE_OUT=$W PT14_GATE_N=12 $BIN -test.run '^TestPT14_gate$' -test.v -test.timeout 3h > $W/gate.log 2>&1
	rc=$?
	stamp "gate-end rc=$rc"
	grep -E '^\[gate\] (cell|pooled|VERDICT)' $W/gate.log
	exit $rc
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
echo "r3=$a r2=$b"
