#!/usr/bin/env bash
# PF7 device tests outside ./backend/cuda/: the gemm_g32_mma kernel test (backend/cuda/kernels) and the launch-geometry
# check (backend/cuda/internal/launchgeom). Run under the exclusive timing lock from the worktree root.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
echo "=== start $(date '+%F %T %Z') at $(git rev-parse HEAD)"
echo "loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=driver_version,memory.used,temperature.gpu --format=csv,noheader
go test -tags 'cuda goinfer_testhooks' ./backend/cuda/kernels/ -run 'TestGemmG32MMA_' -count=1 -v -timeout 20m
s1=$?
go test ./backend/cuda/internal/launchgeom/ -run 'TestGemmG32MMA_' -count=1 -v -timeout 5m
s2=$?
echo "=== exit kernels=$s1 launchgeom=$s2 end $(date '+%F %T %Z')"
[ "$s1" -eq 0 ] && [ "$s2" -eq 0 ]
