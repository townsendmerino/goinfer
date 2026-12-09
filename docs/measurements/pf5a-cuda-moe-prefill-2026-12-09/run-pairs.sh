#!/bin/bash
# PF5a timed gate on an RTX 2070 SUPER (8 GB): ten interleaved pairs of TestPrefillDecomp's cold 2,048-token cell
# (Qwen3.6-35B-A3B int4 bundle, expert staging, -ctx 32768), old arm = main with the split harness, new arm = PF5a.
# One fresh process a cell, order A B B A ...; the timed number is the cell's unprofiled wall. Then the new arm's
# decomposition at the PF0 record's cells. Rule (the standing bit-identical speed rule): new faster on >= 9 of 10 pairs,
# peak scratch not higher. Run under the exclusive timing lock.
set -u
D=${D:?}; OLD=${OLD:?}; NEW=${NEW:?}; CWD=${CWD:?}
MODEL=$HOME/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw
log() { echo "$(date '+%F %T') $*" | tee -a $D/pairs.log; }
box() { echo "load $(cut -d' ' -f1 /proc/loadavg) avail $(awk '/MemAvailable/ {printf "%.0fGB", $2/1048576}' /proc/meminfo) vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; }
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
log "pairs start; old $(sha256sum $OLD | cut -c1-16) new $(sha256sum $NEW | cut -c1-16); lock ${GOINFER_TIMING_LOCK:-none}"
for i in 1 2 3 4 5 6 7 8 9 10; do
  if [ $((i % 2)) -eq 1 ]; then cell old $OLD pair$i-old 2048; cell new $NEW pair$i-new 2048
  else cell new $NEW pair$i-new 2048; cell old $OLD pair$i-old 2048; fi
  log "pairs done $i of 10"
done
log "decomposition, new arm, cells 2048,8192,16384 with 2048 appended (about 30 min)"
cell new $NEW decomp-new 2048,8192,16384 -decomp.append 2048
grep -E '^\s+prefill_decomp_test' $D/decomp-new.log | cut -c1-460 >> $D/pairs.log
log "ALL DONE"
