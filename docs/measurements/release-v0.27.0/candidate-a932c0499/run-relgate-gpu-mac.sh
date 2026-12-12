#!/usr/bin/env bash
# v0.27.0 release row 4 on the Mac: `go run ./cmd/gate gpu` (Metal) at REV, through the committed runner
# (docs/measurements/gate-gpu-night-2026-10-06/run-gate-gpu.sh, which makes the fresh detached worktree and places the
# gitignored fixtures), under the exclusive timing lock.
#   REV=<release candidate commit> bash run-relgate-gpu-mac.sh
set -uo pipefail
export PATH=/usr/local/go/bin:$HOME/go/bin:/usr/local/bin:$PATH:/opt/homebrew/bin
python3 -c "import yaml" 2>/dev/null || { echo "FATAL: $(command -v python3) has no PyYAML; the gate derives CI's checks with it"; exit 2; }
: "${REV:?set REV to the release candidate commit}"
SRC=$HOME/tmcode/goinfer
LOG=$HOME/goinfer-logs/relgate-2026-12-11/gate-gpu
export TMPDIR=$HOME/goinfer-work/release-v0.27.0/tmp-mac
mkdir -p "$LOG" "$TMPDIR"
cd "$SRC" || exit 2
rm -f "$LOG/launcher.rc"
git cat-file -e "$REV^{commit}" 2>/dev/null || git fetch -q origin || exit 2
# go.mod's toolchain line at REV, the one CI runs.
TC=$(git show "$REV:go.mod" | awk '$1=="toolchain"{print $2}'); [ -n "$TC" ] || { echo "FATAL: go.mod names no toolchain"; exit 2; }
export GOTOOLCHAIN=$TC
machine="$(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $(sw_vers -productVersion)"
load=$(uptime | sed 's/.*load averages: //')
echo "launcher start $(date '+%F %T %Z') rev $REV load: $load"
export REV WT=$HOME/goinfer-bench/relgate-v0270-a932-gpu-wt
# HEAD and git status of the run's own worktree, read once the runner has placed the fixtures (it removes the tree at the end).
rm -f "$LOG/provenance.txt" "$LOG/worktree-state.txt"
( while [ ! -s "$LOG/provenance.txt" ]; do sleep 5; done
  { echo "git rev-parse HEAD:  $(git -C "$WT" rev-parse HEAD)"
    s=$(git -C "$WT" -c core.excludesFile="$LOG/untracked-fixtures.exclude" status --short)
    echo "git status --short:  ${s:-(clean)}"; } > "$LOG/worktree-state.txt"
  git -C "$WT" status --short --ignored -- testdata decoder/testdata > "$LOG/fixtures.list" ) &
WATCH=$!
caffeinate -i go run ./cmd/repotool timing-lock run --wait 2400 --label "release v0.27.0 gate gpu metal ${REV:0:9}" -- \
  bash docs/measurements/gate-gpu-night-2026-10-06/run-gate-gpu.sh "$LOG"
rc=$?
kill "$WATCH" 2>/dev/null; wait "$WATCH" 2>/dev/null
[ -f "$LOG/worktree-state.txt" ] && cat "$LOG/worktree-state.txt" >> "$LOG/provenance.txt"
# The runner's provenance block names no machine or toolchain pin on darwin (its gpu line is nvidia-smi's).
[ -f "$LOG/provenance.txt" ] && printf 'machine:  %s\ntoolchain: GOTOOLCHAIN=%s (go.mod)\nload:     %s at launch\nlauncher: rc=%s\n' "$machine" "$TC" "$load" "$rc" >> "$LOG/provenance.txt"
echo "launcher end $(date '+%F %T %Z') rc=$rc"
echo "$rc" > "$LOG/launcher.rc"
exit $rc
