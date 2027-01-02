#!/usr/bin/env bash
# LC4c's goinfer half; run under the exclusive timing lock from the worktree root.
W=$HOME/goinfer-bench/lc-peer-2027-01; O=$PWD/_lc/out/lc4c-prompt-chunk/raw
export TMPDIR=$W/tmp LC4B_PROMPTS=$HOME/goinfer-bench/pt17-cuda-2026-12-13/prompts
python3 _lc/lc4c/drive.py $O/goinfer G-512 G-def G-2048@46 G-4096@40 G-8192@22 G-8192@22 G-4096@40 G-2048@46 G-def G-512 || exit 1
cd backend/cuda; T="$W/bin/lc4c.test -test.run ^TestLC4c\$ -test.v -test.timeout 9m"
$T > $O/profile-1024.log 2>&1; echo "profile 1024 rc $?"
GOINFER_PREFILL_CHUNK=4096 LC4C_SLOTS=40 $T > $O/profile-4096.log 2>&1; echo "profile 4096 rc $?"
LC4C_DECODE=1 $T > $O/profile-decode.log 2>&1; echo "profile decode rc $?"
