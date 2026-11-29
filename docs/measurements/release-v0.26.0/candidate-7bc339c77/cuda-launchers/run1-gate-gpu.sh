#!/usr/bin/env bash
# v0.26.0 release, row 4 (cuda): the CUDA GPU gate with its heavy tier at the candidate, under the exclusive timing lock.
set -uo pipefail
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH GOTOOLCHAIN=go1.27.4
export TMPDIR=$HOME/goinfer-work/relgate-v026/tmp
SRC=$HOME/goinfer-bench/relgate-v026/wt
cd "$SRC" || exit 2
[ "$(git rev-parse HEAD)" = 7bc339c77a652dfc06ff2fd0283544413209f7cc ] || { echo "FATAL: not 7bc339c77"; exit 2; }
echo "load: $(cat /proc/loadavg)  memavail: $(awk '/MemAvailable/{print $2/1048576 " GB"}' /proc/meminfo)"
echo "desktop: $(loginctl list-sessions --no-legend | wc -l) sessions; kwin CUDA ctx: $(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tr '\n' ';')"
exec python3 "$SRC/scripts/timing_lock.py" run --wait 600 --label "relgate v0.26.0 gate gpu cuda 7bc339c77" -- \
  env REV=7bc339c77a652dfc06ff2fd0283544413209f7cc WT=$HOME/goinfer-bench/relgate-v026/gpu-wt \
  bash "$SRC/docs/measurements/gate-gpu-night-2026-10-06/run-gate-gpu.sh" "$HOME/goinfer-logs/relgate-2026-11-28/gate-gpu"
