#!/bin/bash
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
export TMPDIR=${TMPDIR:-/tmp}
export GOINFER_SERVE_CPU=${BIN_DIR:?the two serve binaries}/serve-head-99f228eaa
export GOINFER_SERVE_CPU_OLD=${BIN_DIR:?the two serve binaries}/serve-base-8924da61f
export BENCH_DEPTHS=none BENCH_ENGINES=goinfer,goinfer_old BENCH_BACKENDS=cpu BENCH_MODELS=0.5B BENCH_PHASES=A BENCH_ABBA=5
export BENCH_SERVE_LOG_DIR=${OUT_DIR:?where results go}/serve-logs
until awk '{exit !($1 < 0.9)}' /proc/loadavg; do sleep 15; done
date
python3 scripts/timing_lock.py run --label mod8c -- python3 scripts/bench_peer.py ${OUT_DIR:?where results go}/results.json
echo "exit=$?"
until awk '{exit !($1 < 0.9)}' /proc/loadavg; do sleep 15; done
date
