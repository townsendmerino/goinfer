#!/usr/bin/env bash
# v0.26.0 release rows on the CUDA box, runs 2-4 at the candidate 7bc339c77, one at a time, each under the exclusive timing lock:
#   2. go run ./cmd/gate quick -full -base v0.25.0 -timeout 120m   (row 12 linux; cgo on; 120m because v0.25.0's decoder cells outran 45m here)
#   3. go run ./cmd/gate parity -logdir $D/parity -record $D/records  (row 11, §C1)
#   4. the CPU suites under Intel SDE (Pre-flight step 10): decoder test binary built at the candidate (aikit v1.82.0 from go.mod),
#      linalg from aikit's v1.82.0 tag; the registered recipe, then the labelled extra GGUF K-quant leg as v0.25.0 ran it.
# Waits for run 1 (the GPU gate). Each run's record is moved out of the worktree so the next run reads a clean tree.
set -uo pipefail
SHA=7bc339c77a652dfc06ff2fd0283544413209f7cc
D=$HOME/goinfer-logs/relgate-2026-11-28
WT=$HOME/goinfer-bench/relgate-v026/wt
LOCK="python3 $WT/scripts/timing_lock.py run --wait 3600"
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH GOTOOLCHAIN=go1.27.4 TMPDIR=$HOME/goinfer-work/relgate-v026/tmp
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.excludesFile GIT_CONFIG_VALUE_0=$D/untracked-fixtures.exclude
ts() { date '+%F %T %Z'; }
state() { echo "== $(ts) load $(cut -d' ' -f1-3 /proc/loadavg) memavail $(awk '/MemAvailable/{printf "%.1f GB", $2/1048576}' /proc/meminfo) $*"; }
while kill -0 "$(cat $D/run1.pid)" 2>/dev/null; do sleep 30; done
state "run 1 finished; checking the worktree"
cd "$WT" || exit 2
[ "$(git rev-parse HEAD)" = $SHA ] || { echo "FATAL: not $SHA"; exit 2; }
[ -e go.work ] || bash scripts/make_work.sh
echo "go: $(go version)  git status: $(git status --porcelain | wc -l) entries"; git status --porcelain | head -5

state "run 2 start: quick -full"
$LOCK --label "relgate v0.26.0 quick -full 7bc339c77" -- go run ./cmd/gate quick -full -base v0.25.0 -timeout 120m > $D/quick-full/gate-quick-full.log 2>&1
echo "run 2 rc=$?"; state "run 2 end"
R=$(ls -dt $TMPDIR/gate-quick-*/ 2>/dev/null | head -1); [ -n "$R" ] && cp -a "$R" $D/quick-full/rundir && echo "run dir $R copied"
mv docs/measurements/quick-full/linux-amd64-*-7bc339c7.json $D/records/ 2>/dev/null; ls $D/records
echo "git status: $(git status --porcelain | wc -l) entries"; git status --porcelain | head -5

state "run 3 start: parity sweep"
$LOCK --label "relgate v0.26.0 parity sweep 7bc339c77" -- go run ./cmd/gate parity -logdir $D/parity -record $D/records > $D/parity/parity-sweep.log 2>&1
echo "run 3 rc=$?"; state "run 3 end"; ls $D/records
echo "git status: $(git status --porcelain | wc -l) entries"; git status --porcelain | head -5

state "run 4 start: SDE"
L=$D/sde; AWT=$HOME/goinfer-bench/relgate-v026/aikit-v1.82.0-wt
git -C $HOME/mycode/aikit/aikit worktree remove --force $AWT 2>/dev/null
git -C $HOME/mycode/aikit/aikit worktree add -q --detach $AWT v1.82.0 || { echo "FATAL: aikit worktree"; exit 2; }
{ echo "goinfer rev: $(git -C $WT rev-parse HEAD)"; echo "aikit (go.mod): $(grep 'townsendmerino/aikit ' $WT/go.mod)"
  echo "aikit linalg rev: $(git -C $AWT rev-parse HEAD) ($(git -C $AWT describe --tags))"; echo "go: $(go version)"
  echo "sde: $($HOME/tools/sde/sde64 --version 2>&1 | grep -i version | head -1)"; echo "started: $(ts)"; } | tee $L/provenance.txt
DBIN=$L/bin/decoder-sde-${SHA:0:9}.test; LBIN=$L/bin/linalg-sde-v1.82.0.test
$LOCK --label "relgate v0.26.0 SDE goldens 7bc339c77" -- bash -c "
  ( cd $WT && GOWORK=off go test -c -o $DBIN ./decoder ) || { echo 'FATAL: decoder build'; exit 2; }
  ( cd $AWT && GOWORK=off go test -c -o $LBIN ./linalg ) || { echo 'FATAL: linalg build'; exit 2; }
  echo \"built: \$(date '+%F %T %Z')\" | tee -a $L/provenance.txt
  rc=0
  ( cd $AWT/linalg && REPO=$WT OUT=$L/out DBIN=$DBIN LBIN=$LBIN bash $WT/docs/measurements/sde-2026-10-04/run-sde-goldens.sh ) || rc=1
  echo \"registered recipe done: \$(date '+%F %T %Z') rc=\$rc\" | tee -a $L/provenance.txt
  ( cd $AWT/linalg && REPO=$WT OUT=$L/out-kquant DBIN=$DBIN LBIN=$LBIN RUN='^TestGGUF_' LSKIP='FMAPeak' bash $WT/docs/measurements/sde-2026-10-04/run-sde-goldens.sh ) || rc=1
  echo \"finished: \$(date '+%F %T %Z') rc=\$rc\" | tee -a $L/provenance.txt
  exit \$rc" > $L/sde.log 2>&1
echo "run 4 rc=$?"; state "run 4 end"
git -C $HOME/mycode/aikit/aikit worktree remove --force $AWT
echo "ALL DONE $(ts)"
