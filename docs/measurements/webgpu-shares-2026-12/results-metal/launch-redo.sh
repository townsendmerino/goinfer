#!/usr/bin/env bash
export PATH=/usr/local/bin:/opt/homebrew/bin:/usr/local/go/bin:/usr/bin:/bin:/usr/sbin:/sbin
R=~/goinfer-bench/webgpu-shares-2026-12/results-metal; mkdir -p $R/attempt-1
for x in json log; do [ -e $R/decode-1.5B-2048.$x ] && mv $R/decode-1.5B-2048.$x $R/attempt-1/; done
cd ~/goinfer-work/webgpu-shares
exec caffeinate -i go run ./cmd/repotool timing-lock run --wait 14400 --label webgpu-shares -- env H=$HOME/goinfer-work/webgpu-shares-harness STEPS=decode-1.5B-2048 bash docs/measurements/webgpu-shares-2026-12/run.sh metal
