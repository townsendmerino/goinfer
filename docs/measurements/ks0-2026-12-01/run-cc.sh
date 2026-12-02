#!/bin/bash
# KS3/KS3b component check (registered in goinfer-notes tasks/task-cpu-kernel-speed-2026-12.md before it runs): TestKS0_prefill
# at K=512, 3 passes a process, A B B A per model and GOMAXPROCS, base (aikit v1.82.0) against the candidate (aikit
# ks-prefill-mblock fb6cb540 for the Qwen int4 path, ks-prefill-q4ktile d2913da4 for phi3-mini's q4k). Exclusive lock held by the
# caller; each process waits for a 1-minute load under 1.0 (logged, VOID above it after 5 min).
set -u
C=$HOME/goinfer-bench/ks/cc; GI=$HOME/goinfer-bench/ks/cc-wt
cd $GI/decoder
echo "start $(date -Iseconds) goinfer $(git -C $GI rev-parse --short HEAD); base aikit v1.82.0; mblock $(git -C $HOME/goinfer-bench/ks/aikit-cc-mblock rev-parse --short HEAD); q4kt $(git -C $HOME/goinfer-bench/ks/aikit-cc-q4kt rev-parse --short HEAD)"
for g in 32 16; do
  for pair in "0.5B mblock" "1.5B mblock" "phi3-mini q4kt"; do
    set -- $pair; m=$1; cand=$2
    for arm in base $cand $cand base; do
      for i in $(seq 1 30); do read l _ < /proc/loadavg; awk -v l=$l 'BEGIN{exit !(l<1.0)}' && break; sleep 10; done
      read l1 _ < /proc/loadavg; v=""; awk -v l=$l1 'BEGIN{exit !(l>=1.0)}' && v=" VOID(load)"
      echo "CELL cc $m g$g $arm start=$(date -Iseconds) load=$l1$v"
      GOMAXPROCS=$g GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_MODELS=$m KS0_K=512 timeout 900 $C/decoder-$arm.test -test.v -test.run 'TestKS0_prefill$' -test.timeout 15m 2>&1 | grep -E 'KS0 PREFILL' | sed "s/^/cc $m g$g $arm /"
    done
  done
done
echo "end $(date -Iseconds)"
