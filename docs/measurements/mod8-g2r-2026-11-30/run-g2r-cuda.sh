#!/bin/bash
# G2-R, the registered real Gemma 2 gate, on CUDA (an RTX 2070 SUPER, 8 GB), as the device check for the move of the
# attention-softcap and .giw-f32 test seams onto the model load (MOD8 group D). TestG2R_cuda as registered: one process, the
# hook check, arm B, the dense control, Gemma 3 4B for the band, arm G (graded) and arm P (recorded), at int8int8 and int4.
# Checkpoints are read from ~/models on the local NVMe; the script refuses an archive path.
#   - G2R_FITCHECK=1 runs TestG2R_fitCheck only: the by-day fit check, under the shared timing lock
#     (`python3 scripts/timing_lock.py run --shared --label g2r-fit -- env REV=<rev> G2R_FITCHECK=1 bash <this>`).
#   - the night run starts with the same fit check; a load the card does not admit exits 75, so night.py re-queues the job
#     until its --retry-until. A fit check that fails any other way is VOID (exit 2). No guard is bypassed.
# REV need not contain this script: the queued job runs a copy taken from the commit that added it (`git show
# <commit>:<this path> > ~/goinfer-bench/mod8-g2r-2026-11/run-g2r-cuda.sh`), and the worktree is detached at REV under ~/goinfer-bench.
#
#   python3 scripts/night.py add mod8-g2r-cuda --est 30 --not-before 22:00 --retry-until 05:00 --by "<who>, MOD8 group D (G2-R CUDA)" \
#     --doc tasks/task-modularity-2026-11.md -- env REV=<rev> bash docs/measurements/mod8-g2r-2026-11-30/run-g2r-cuda.sh
#
# Exit: 0 PASS; 1 FAIL or PARKED; 2 VOID or SKIPPED (a skip is not a pass), a crash, or a setup failure; 75 a load the fit
# check refused. Estimate: a cold build, the fit check (5 loads), then the gate (about 14 CUDA loads beside their CPU sides):
# about 25 minutes; queue at 30.
set -uo pipefail
REV=${REV:?REV is required: the commit to test}
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
SRC=$HOME/mycode/goinfer
B=$HOME/goinfer-bench/mod8-g2r-2026-11
WT=$B/wt-g2r-cuda
OUT=$HOME/goinfer-logs/mod8-g2r-2026-11-30/cuda-$(date +%F-%H%M)
[ "$(uname -s)" = Linux ] || { echo "FATAL: the CUDA half's script"; exit 2; }
for f in "$HOME/models/gemma-2-2b-it-Q8_0.gguf" "$HOME/models/gemma-3-4b-it" "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"; do
  [ -e "$f" ] || { echo "FATAL: $f is missing"; exit 2; }
  case "$(readlink -f "$f")" in /srv/models/*|/Volumes/*) echo "FATAL: $f resolves to the archive"; exit 2 ;; esac
done
mkdir -p "$B" "$OUT" || exit 2
cd "$SRC" || exit 2
git rev-parse -q --verify "$REV^{commit}" >/dev/null || git fetch -q origin "$REV" || true
rev=$(git rev-parse --verify "$REV^{commit}") || { echo "FATAL: $REV is not a commit here"; exit 2; }
[ -d "$WT" ] && git worktree remove --force "$WT"
git worktree add -q --detach "$WT" "$rev" || { echo "FATAL: cannot check out $rev"; exit 2; }
(cd "$WT" && bash scripts/make_work.sh) || { echo "FATAL: make_work.sh"; exit 2; }
cleanup() { cd "$SRC" && git worktree remove --force "$WT" 2>/dev/null; }
{ echo "started: $(date '+%F %T %Z')"; echo "rev: $rev"; echo "mode: $([ -n "${G2R_FITCHECK:-}" ] && echo "fit check only" || echo "night run")"
  echo "load: $(uptime)"; echo "driver: $(nvidia-smi --query-gpu=driver_version,name --format=csv,noheader 2>&1)"
  echo "gpu processes: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 | tr '\n' ';')"
  echo "disk free: $(df -h "$HOME" | tail -1 | awk '{print $4}')"; } | tee "$OUT/provenance.txt"
run() { # <test> <log>
  (cd "$WT" && env GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 40m -tags 'cuda goinfer_testhooks' -run "^$1\$" -v ./backend/cuda/) 2>&1 | tee "$OUT/$2"
}
echo "== fit check: $(date '+%T')" | tee -a "$OUT/provenance.txt"
run TestG2R_fitCheck g2r-fit.log
if ! grep -q '^--- PASS: TestG2R_fitCheck' "$OUT/g2r-fit.log"; then
  cleanup
  if grep -qiE 'not admitted by the card|fit guard|does not fit|out of memory' "$OUT/g2r-fit.log"; then
    echo "finished: $(date '+%F %T %Z') fit check REFUSED a load (see g2r-fit.log) rc=75" | tee -a "$OUT/provenance.txt"; exit 75
  fi
  echo "finished: $(date '+%F %T %Z') VOID: the fit check did not pass (see g2r-fit.log) rc=2" | tee -a "$OUT/provenance.txt"; exit 2
fi
if [ -n "${G2R_FITCHECK:-}" ]; then
  cleanup; echo "finished: $(date '+%F %T %Z') fit check PASSED (every load admitted) rc=0" | tee -a "$OUT/provenance.txt"; exit 0
fi
echo "== G2-R: $(date '+%T')" | tee -a "$OUT/provenance.txt"
run TestG2R_cuda g2r.log
cleanup
# FAIL is G2-R's own rule only (arm G failing, or parked), read from the test's verdict lines. Anything else that ends the
# run (a declined resident, the control's void, a broken hook, a crash, a skip) measured nothing and is VOID.
if grep -q '^--- PASS: TestG2R_cuda' "$OUT/g2r.log" && grep -q 'VERDICT: G2-R (model-level) PASSES' "$OUT/g2r.log"; then rc=0; v=PASS
elif grep -q 'VERDICT: G2-R (model-level) FAILS' "$OUT/g2r.log"; then rc=1; v=FAIL
elif grep -q 'VERDICT: G2-R PARKED' "$OUT/g2r.log"; then rc=1; v="PARKED (band)"
else rc=2; v="VOID (a decline, the control, the hook, a crash, or a skip; see the log)"; fi
echo "finished: $(date '+%F %T %Z') verdict $v rc=$rc" | tee -a "$OUT/provenance.txt"
exit $rc
