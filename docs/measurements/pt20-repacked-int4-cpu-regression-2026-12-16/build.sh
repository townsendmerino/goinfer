#!/bin/bash
# build.sh <rev> <out-binary>: the PT8/PT20 harness at <rev>, in a throwaway detached worktree, go.mod's own aikit pin.
set -eu
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
rev=$1 out=$2 S=$HOME/goinfer-work/pt8-scratch W=$HOME/goinfer-work/pt20-build
git -C ~/mycode/goinfer worktree remove --force $W 2>/dev/null || true
git -C ~/mycode/goinfer worktree add -q --detach $W "$rev"
cp $S/pt8_bench_test.go $W/decoder/
cd $W && python3 ~/goinfer-runner/scripts/timing_lock.py run --shared --label pt20-build -- env GOWORK=off go test -c -tags pt8 -o "$out" ./decoder/
cd $S; git -C ~/mycode/goinfer worktree remove --force $W
echo "built $rev -> $out ($(go version -m "$out" | grep 'aikit/v2' | awk '{print $3}'))"
