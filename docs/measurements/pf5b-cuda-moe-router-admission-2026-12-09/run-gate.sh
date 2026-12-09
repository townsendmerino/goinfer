#!/bin/bash
# PF5b timed gate on an RTX 2070 SUPER (8 GB): the batched router and resident-first admission in the expert-major
# prefill. Identities first, then ten interleaved pairs of TestPrefillDecomp's cold 2,048-token cell (Qwen3.6-35B-A3B
# int4 bundle, expert staging, -ctx 32768): old arm = main with PF5a, new arm = this change. One fresh process a cell,
# order old new / new old alternating; the timed number is the cell's unprofiled wall. Then one cell of the new binary
# with the batched router off (the admission order's share), and the new arm's decomposition at the PF0 record's cells.
# Rule (the standing bit-identical speed rule): same bits, new faster on >= 9 of 10 pairs, peak pass scratch not higher.
set -u
D=$L/pf5b-gate; OLD=$L/bin/cuda-test-pf5a; NEW=$L/bin/cuda-test-pf5b; CWD=$HOME/mycode/goinfer/.claude/worktrees/pf-cuda-35b-b/backend/cuda
MODEL=$HOME/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw
log() { echo "$(date '+%F %T') $*" | tee -a $D/pairs.log; }
box() { echo "load $(cut -d' ' -f1 /proc/loadavg) avail $(awk '/MemAvailable/ {printf "%.0fGB", $2/1048576}' /proc/meminfo) vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; }
log "identities start; $(box)"
(cd $CWD && GOINFER_HEAVY_TESTS=1 $NEW -test.run 'TestMoERows_.*|TestMoEExpertMajorCUDA_residualIdentical|TestMoEExpertMajorCUDA_residualIdenticalReal|TestPrefillMoE_.*|TestPipelineLint.*' -test.v -test.timeout 30m > $D/identity.log 2>&1)
rc=$?; log "identities rc=$rc; $(grep -c -- '--- PASS' $D/identity.log) pass, $(grep -c -- '--- FAIL' $D/identity.log) fail"
[ $rc -eq 0 ] || { log "FAILED identities"; exit 1; }
cell() { # arm binary tag K extra...
  local arm=$1 bin=$2 tag=$3 k=$4; shift 4
  for _ in $(seq 60); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 700 ] && break; sleep 1; done
  log "start $tag arm=$arm K=$k; $(box)"
  (cd $CWD && env GOINFER_HEAVY_TESTS=1 GOINFER_DECOMP_MODEL="$MODEL" GOINFER_DECOMP_MOECACHE=1 GOINFER_DECOMP_K="$k" GOINFER_DECOMP_RUNS=1 \
    $bin -test.run '^TestPrefillDecomp$' -test.v -test.timeout 150m -decomp.ctx 32768 "$@" > $D/$tag.log 2>&1)
  local rc=$?
  log "done $tag rc=$rc $(grep -E 'unprofiled wall' $D/$tag.log | sed 's/.*go:[0-9]*: //' | tr '\n' ';')"
  [ $rc -eq 0 ] || { log "FAILED $tag"; exit 1; }
}
log "pairs start; old $(sha256sum $OLD | cut -c1-16) new $(sha256sum $NEW | cut -c1-16)"
for i in 1 2 3 4 5 6 7 8 9 10; do
  if [ $((i % 2)) -eq 1 ]; then cell old $OLD pair$i-old 2048; cell new $NEW pair$i-new 2048
  else cell new $NEW pair$i-new 2048; cell old $OLD pair$i-old 2048; fi
  log "pairs done $i of 10"
done
cell new-route-off $NEW admit-only 2048 -decomp.off=route
log "decomposition, new arm, cells 2048,8192,16384 with 2048 appended (about 25 min)"
cell new $NEW decomp-new 2048,8192,16384 -decomp.append 2048
grep -hE '^\s+prefill_decomp_test' $D/admit-only.log $D/decomp-new.log | cut -c1-480 >> $D/pairs.log
log "ALL DONE"
