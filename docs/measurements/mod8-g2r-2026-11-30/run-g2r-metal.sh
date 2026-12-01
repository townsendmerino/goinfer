#!/bin/bash
# G2-R, the registered real Gemma 2 gate, on Metal (MacBook, Apple silicon), as the device check for the move of the
# attention-softcap and .giw-f32 test seams onto the model load (MOD8 group D). A current copy of
# docs/measurements/op1-metal-2026-10-13/run-g2r-split-night.sh: the same two processes, bundles, arms, bars, voids and
# verdict rules, with the paths of the workspace layout (make_work.sh, ./backend/metal). Two additions:
#   - G2R_FITCHECK=1 builds the bundles and runs TestG2R_fitCheck only: the by-day fit check, run under the shared
#     timing lock (`python3 scripts/timing_lock.py run --shared --label g2r-fit -- env REV=<rev> G2R_FITCHECK=1 bash <this>`).
#   - the night run starts with the same fit check; a load it refuses exits 75, so night.py re-queues the job until its
#     --retry-until. A fit check that fails any other way is VOID (exit 2). No guard is bypassed.
#
#   python3 scripts/night.py add mod8-g2r-metal --est 45 --not-before 22:00 --retry-until 05:00 --by "<who>, MOD8 group D (G2-R Metal)" \
#     --doc tasks/task-modularity-2026-11.md -- env REV=<rev> bash docs/measurements/mod8-g2r-2026-11-30/run-g2r-metal.sh
#
# Exit: 0 PASS; 1 FAIL, PARKED or a registered stop; 2 VOID or SKIPPED (a skip is not a pass), no CPU reference, or a setup
# failure; 75 a load the fit check refused. Estimate: bundles on a first run (about 10 minutes), a cold build, the fit check
# (17 loads), the CPU process, the Metal process: about 45 minutes on a first run, 30 after. REV need not contain this
# script: the queued job runs a copy taken from the commit that added it, under ~/goinfer-bench/mod8-g2r-2026-11.
set -uo pipefail
REV=${REV:?REV is required: the commit to test}
SRC=$HOME/tmcode/goinfer
B=$HOME/goinfer-bench/mod8-g2r-2026-11
WT=$B/wt-g2r-metal
OUT=$HOME/goinfer-logs/mod8-g2r-2026-11-30/metal-$(date +%F-%H%M)
LINK=$HOME/models/gemma-3-4b-it-Q4_K_M.gguf
G3=$HOME/models/gemma-3-4b-it-gguf/gemma-3-4b-it-Q4_K_M.gguf
command -v go >/dev/null 2>&1 || export PATH=/usr/local/go/bin:/opt/homebrew/bin:$PATH
[ "$(uname -s)" = Darwin ] || { echo "FATAL: the Metal half's script"; exit 2; }
for f in "$HOME/models/gemma-2-2b-it-Q8_0.gguf" "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf" "$G3"; do
  [ -e "$f" ] || { echo "FATAL: $f is missing"; exit 2; }
done
mkdir -p "$B" "$OUT" || exit 2
cd "$SRC" || exit 2
git rev-parse -q --verify "$REV^{commit}" >/dev/null || git fetch -q origin "$REV" || true
rev=$(git rev-parse --verify "$REV^{commit}") || { echo "FATAL: $REV is not a commit here"; exit 2; }
[ -d "$WT" ] && git worktree remove --force "$WT"
git worktree add -q --detach "$WT" "$rev" || { echo "FATAL: cannot check out $rev"; exit 2; }
(cd "$WT" && bash scripts/make_work.sh) || { echo "FATAL: make_work.sh"; exit 2; }
# The Gemma 3 control reads the checkpoint at the top of ~/models; link it there for this session only (registered).
made_link=0
if [ ! -e "$LINK" ]; then ln -s "$G3" "$LINK" && made_link=1; fi
cleanup() { [ "$made_link" = 1 ] && rm -f "$LINK"; cd "$SRC" && git worktree remove --force "$WT" 2>/dev/null; }
{ echo "started: $(date '+%F %T %Z')"; echo "rev: $rev"; echo "mode: $([ -n "${G2R_FITCHECK:-}" ] && echo "fit check only" || echo "night run")"; echo "load: $(uptime)"; echo "disk free: $(df -h "$HOME" | tail -1 | awk '{print $4}')"; } | tee "$OUT/provenance.txt"
REF=$OUT/g2r-cpu-ref.gob
rm -f "$REF"
GIW=$B/giw
mkdir -p "$GIW"
G2=$HOME/models/gemma-2-2b-it-Q8_0.gguf
DENSE=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
SMALL=$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
[ -e "$SMALL" ] || { echo "FATAL: $SMALL is missing"; cleanup; exit 2; }
missing=()
for spec in "$G2:int8int8" "$G2:int4" "$LINK:int8int8" "$DENSE:int8int8" "$DENSE:int4"; do
  src=${spec%:*}; q=${spec##*:}; dst=$GIW/$(basename "${src%.gguf}").$q.cpu.giw
  [ -s "$dst" ] || missing+=("$src:$q:$dst")
done
if [ ${#missing[@]} -gt 0 ]; then
  free_kb=$(df -k "$HOME" | tail -1 | awk '{print $4}')
  if [ "$free_kb" -lt $((14 * 1024 * 1024)) ]; then
    echo "VOID: ${#missing[@]} CPU bundle(s) to build and only $((free_kb / 1024 / 1024)) GB free (14 needed)" | tee -a "$OUT/provenance.txt"
    cleanup; exit 2
  fi
  for m in "${missing[@]}"; do
    src=${m%%:*}; rest=${m#*:}; q=${rest%%:*}; dst=${rest#*:}
    echo "== building $(basename "$dst"): $(date '+%T')" | tee -a "$OUT/provenance.txt"
    (cd "$WT" && go run ./cmd/prequant -quant "$q" -o "$dst.tmp" "$src" && mv "$dst.tmp" "$dst" && { [ ! -e "$dst.tmp.verified" ] || mv "$dst.tmp.verified" "$dst.verified"; }) 2>&1 | tail -3 | tee -a "$OUT/provenance.txt"
    [ -s "$dst" ] || { echo "VOID: building $dst failed" | tee -a "$OUT/provenance.txt"; cleanup; exit 2; }
  done
fi
# Amendment 3's Metal bundles: int8int8 as hard links to the CPU bundles, int4 built for the Metal target.
metal_bundles() {
  local spec src q cpu dst
  for spec in "$G2:int8int8" "$LINK:int8int8" "$DENSE:int8int8" "$SMALL:int8int8" "$G2:int4" "$SMALL:int4"; do
    src=${spec%:*}; q=${spec##*:}; dst=$GIW/$(basename "${src%.gguf}").$q.metal.giw
    [ -s "$dst" ] && continue
    free_kb=$(df -k "$HOME" | tail -1 | awk '{print $4}')
    [ "$free_kb" -ge $((6 * 1024 * 1024)) ] || { echo "VOID: building $(basename "$dst") with only $((free_kb / 1024 / 1024)) GB free (6 needed)"; return 1; }
    if [ "$q" = int8int8 ]; then
      cpu=$GIW/$(basename "${src%.gguf}").$q.cpu.giw
      if [ ! -s "$cpu" ]; then
        echo "== building $(basename "$cpu"): $(date '+%T')"
        (cd "$WT" && go run ./cmd/prequant -quant "$q" -o "$cpu.tmp" "$src" && mv "$cpu.tmp" "$cpu" && { [ ! -e "$cpu.tmp.verified" ] || mv "$cpu.tmp.verified" "$cpu.verified"; }) 2>&1 | tail -3
      fi
      ln "$cpu" "$dst" || { echo "VOID: linking $(basename "$dst") failed"; return 1; }
    else
      echo "== building $(basename "$dst"): $(date '+%T')"
      (cd "$WT" && go run ./cmd/prequant -target metal -quant "$q" -o "$dst.tmp" "$src" && mv "$dst.tmp" "$dst" && { [ ! -e "$dst.tmp.verified" ] || mv "$dst.tmp.verified" "$dst.verified"; }) 2>&1 | tail -3
    fi
    [ -s "$dst" ] || { echo "VOID: $(basename "$dst") is missing after its build"; return 1; }
  done
}
if ! metal_bundles 2>&1 | tee -a "$OUT/provenance.txt" || grep -q '^VOID' "$OUT/provenance.txt"; then
  cleanup; exit 2
fi
run() { # <test> <log>
  (cd "$WT" && env GOINFER_HEAVY_TESTS=1 GOINFER_G2R_REF="$REF" GOINFER_G2R_COMMIT="$rev" GOINFER_G2R_GIW_DIR="$GIW" ${G2R_FIT:+GOINFER_G2R_FITCHECK=1} caffeinate -i \
    go test -tags goinfer_testhooks ./backend/metal -run "^$1\$" -count=1 -v -timeout 60m) 2>&1 | tee "$OUT/$2"
}
# The fit check: every load both processes make, one at a time. A refusal exits 75 (re-queued); any other failure is VOID.
echo "== fit check: $(date '+%T')" | tee -a "$OUT/provenance.txt"
G2R_FIT=1 run TestG2R_fitCheck g2r-fit.log
if ! grep -q '^--- PASS: TestG2R_fitCheck' "$OUT/g2r-fit.log"; then
  cleanup
  if grep -q 'REFUSED' "$OUT/g2r-fit.log"; then
    echo "finished: $(date '+%F %T %Z') fit check REFUSED a load (see g2r-fit.log) rc=75" | tee -a "$OUT/provenance.txt"; exit 75
  fi
  echo "finished: $(date '+%F %T %Z') VOID: the fit check did not pass (see g2r-fit.log) rc=2" | tee -a "$OUT/provenance.txt"; exit 2
fi
if [ -n "${G2R_FITCHECK:-}" ]; then
  cleanup; echo "finished: $(date '+%F %T %Z') fit check PASSED (every load admitted) rc=0" | tee -a "$OUT/provenance.txt"; exit 0
fi
echo "== process 1, the CPU reference: $(date '+%T')" | tee -a "$OUT/provenance.txt"
run TestG2R_cpuReference g2r-cpu.log
if grep -q '^--- PASS: TestG2R_cpuReference' "$OUT/g2r-cpu.log" && [ -s "$REF" ]; then
  echo "== process 2, the Metal arms: $(date '+%T')" | tee -a "$OUT/provenance.txt"
  run TestG2R_registered g2r.log
else
  echo "VOID: the CPU process did not write its reference (see g2r-cpu.log); the Metal arms did not run" | tee -a "$OUT/provenance.txt"
  : >"$OUT/g2r.log"
fi
cleanup
# Amendment 3: FAIL is G2-R's own rule only (arm G failing, or parked), read from the test's verdict lines. A registered
# stop is reported as STOPPED. Anything else that ends the run (a refused load, a precondition, a void rule, a crash, a
# skip) measured nothing and is VOID.
if grep -q '^--- PASS: TestG2R_registered' "$OUT/g2r.log"; then rc=0; v=PASS
elif grep -q 'VERDICT: VOID' "$OUT/g2r.log"; then rc=2; v="VOID as a softcap test (registered)"
elif grep -q 'VERDICT: G2-R FAILS' "$OUT/g2r.log"; then rc=1; v=FAIL
elif grep -q 'VERDICT: G2-R PARKED' "$OUT/g2r.log"; then rc=1; v="PARKED (band)"
elif grep -q 'STOP' "$OUT/g2r.log"; then rc=1; v="STOPPED (a registered stop; see the log)"
else rc=2; v="VOID (refused, a precondition, a void rule, a crash, or a skip; see the logs)"; fi
echo "finished: $(date '+%F %T %Z') verdict $v rc=$rc" | tee -a "$OUT/provenance.txt"
exit $rc
