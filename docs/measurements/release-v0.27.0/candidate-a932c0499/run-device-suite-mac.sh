#!/usr/bin/env bash
# v0.27.0 on the Mac, evidence rather than a gate record: the whole backend/metal module with the device present, at REV,
# through the committed runner (docs/measurements/metal-device-suite-2026-11-17/run-metal-device-suite.sh, which takes the
# exclusive timing lock itself and, for a REV other than origin/main, files and closes no issue). WT is this run's own, so
# the daily job's worktree is left alone.
#   REV=<release candidate commit> bash run-device-suite-mac.sh
set -uo pipefail
: "${REV:?set REV to the release candidate commit}"
[ "$REV" != origin/main ] || { echo "FATAL: pin REV to a commit"; exit 2; }
SRC=$HOME/tmcode/goinfer
LOG=$HOME/goinfer-logs/relgate-2026-12-11/device-suite
export TMPDIR=$HOME/goinfer-work/release-v0.27.0/tmp-mac
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
export WT=$HOME/goinfer-bench/relgate-v0270-a932-devsuite-wt
mkdir -p "$LOG" "$TMPDIR"; rm -f "$LOG/launcher.rc"; cd "$SRC" || exit 2
export GOTOOLCHAIN=$(git show "$REV:go.mod" | awk '$1=="toolchain"{print $2}')
echo "launcher start $(date '+%F %T %Z') rev $REV load: $(uptime | sed 's/.*load averages: //')"
# HEAD and git status of the run's own worktree, read once the runner has placed the fixtures (it removes the tree at the end).
rm -f "$LOG/provenance.txt" "$LOG/worktree-state.txt"
( while [ ! -s "$LOG/provenance.txt" ]; do sleep 5; done
  { echo "git rev-parse HEAD:  $(git -C "$WT" rev-parse HEAD)"
    s=$(git -C "$WT" -c core.excludesFile="$LOG/untracked-fixtures.exclude" status --short)
    echo "git status --short:  ${s:-(clean)}"; } > "$LOG/worktree-state.txt"
  git -C "$WT" status --short --ignored -- testdata decoder/testdata > "$LOG/fixtures.list" ) &
WATCH=$!
caffeinate -i env REV="$REV" bash docs/measurements/metal-device-suite-2026-11-17/run-metal-device-suite.sh "$LOG"
rc=$?
kill "$WATCH" 2>/dev/null; wait "$WATCH" 2>/dev/null
[ -f "$LOG/worktree-state.txt" ] && cat "$LOG/worktree-state.txt" >> "$LOG/provenance.txt"
echo "launcher end $(date '+%F %T %Z') rc=$rc"
echo "$rc" > "$LOG/launcher.rc"
exit $rc
