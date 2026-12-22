#!/usr/bin/env bash
# pause the photo server, wait for the box's timing lock (exclusive), run, resume
D=~/goinfer-bench/ks20-2026-12-20; RT=~/goinfer-bench/pt17-x86-2026-12-19/bin/repotool-0457a8df7
for i in $(seq 720); do
  $RT timing-lock status | head -1 | grep -q '^free ' && ! $RT timing-lock status | head -1 | grep -q 'loaders' && break; sleep 10
done
pgrep -x immich-go >/dev/null && { echo "photo import running"; exit 75; }
trap '~/bin/immich-resume; date' EXIT
$RT timing-lock run --label ks20-profile -- bash -c "~/bin/immich-pause; python3 $D/run.py"; echo "rc $?"
