#!/usr/bin/env bash
# The three red tests of the deferred-tests row, each alone, once, in that row's worktree at the candidate.
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH GOTOOLCHAIN=go1.27.5 TMPDIR=$HOME/goinfer-work/release-v0.28.0/tmp-mac
cd $HOME/goinfer-bench/relgate-v0280-2675-qf-wt/backend/metal || exit 2
for t in TestKV2_recordedClassIsTheClassThatRan TestOptionPathMetal_prefillChunk TestPrefillDispatch_sequencesHoldTheGolden; do
  echo "=== $t $(date '+%F %T %Z')"
  go test -count=1 -tags goinfer_testhooks -timeout 15m -run "^$t\$" -v . 2>&1 | tail -25; echo "rc=${PIPESTATUS[0]}"
done
