#!/usr/bin/env bash
# The CPU suites under Intel SDE: decoder test binary built at the candidate, linalg from aikit's v2.4.0 tag; the registered
# recipe, then the labelled extra GGUF K-quant leg.
set -uo pipefail
. "$(dirname "$0")/env.sh"; need_rev; start sde
O=$L/sde; AK=$HOME/mycode/aikit/aikit; AWT=$D/aikit-v2.4.0-wt; mkdir -p $O $L/records
mkdir -p $O/bin
git -C $AK worktree add -q --detach $AWT v2.4.0 || { verdict sde "FAILED: aikit worktree"; exit 2; }
{ prov "SDE start"; echo "aikit (go.mod): $(grep 'townsendmerino/aikit/v2 ' $WT/go.mod)"
  echo "aikit linalg rev: $(git -C $AWT rev-parse HEAD) ($(git -C $AWT describe --tags))"
  echo "sde: $($HOME/tools/sde/sde64 --version 2>&1 | grep -i version | head -1)"; } | tee $O/provenance.txt
DBIN=$O/bin/decoder-sde-2675f6b7d.test; LBIN=$O/bin/linalg-sde-v2.4.0.test
( cd $WT && GOWORK=off go test -c -o $DBIN ./decoder ) || { verdict sde "FAILED: decoder build"; exit 2; }
( cd $AWT && GOWORK=off go test -c -o $LBIN ./linalg ) || { verdict sde "FAILED: linalg build"; exit 2; }
echo "built: $(ts)" | tee -a $O/provenance.txt
rc=0
( cd $AWT/linalg && REPO=$WT OUT=$O/out DBIN=$DBIN LBIN=$LBIN bash $WT/docs/measurements/sde-2026-10-04/run-sde-goldens.sh ) || rc=1
echo "registered recipe done: $(ts) rc=$rc" | tee -a $O/provenance.txt
( cd $AWT/linalg && REPO=$WT OUT=$O/out-kquant DBIN=$DBIN LBIN=$LBIN RUN='^TestGGUF_' LSKIP='FMAPeak' bash $WT/docs/measurements/sde-2026-10-04/run-sde-goldens.sh ) || rc=1
prov "SDE end rc=$rc" | tee -a $O/provenance.txt
git -C $AK worktree remove --force $AWT
c() { grep -E 'pass=|overall' $1 | sed 's/ skip=/\//; s/ fail=/\//; s/ timeout=/\//; s/pass=//' | tr '\n' ';'; }
verdict sde "rc=$rc; registered (pass/skip/fail/timeout): $(c $O/out/summary.txt) K-quant leg: $(c $O/out-kquant/summary.txt)"
exit $rc
