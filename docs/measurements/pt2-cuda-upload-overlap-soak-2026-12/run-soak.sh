#!/bin/bash
# PT2: a soak of the CUDA expert-major prefill's upload overlap at v0.27.0 on Qwen3.6-35B-A3B. README.md beside this file is
# the registration. A count of bit-identical cells; nothing here is a timing.
#
#   run-soak.sh A    the verifier soak: v0.27.0 plus pt2-soak-instrument.patch (slot verifier, per-run hashes, stress loop)
#   run-soak.sh B    the shipped code, no patch: the tag's own -decomp.pairs=dma in a loop, then served requests
#   run-soak.sh C    the control of 2026-12-12: job B's gate cell with the overlap never on (by day, under the timing lock)
#   run-soak.sh D    the second control: C's loop with -decomp.off fold,depth,route
#   run-soak.sh E    the third control: the patched binary, overlap off, a drain and a residual hash after every run
#   run-soak.sh G    the fourth control: E with the slot check after every waited upload (pt2-soak-instrument-v2.patch)
#   run-soak.sh H    the fifth control: G plus the re-upload probe at a slot mismatch (pt2-soak-instrument-v3.patch)
#   run-soak.sh I    the sixth control: H, and a process with an event goes on to 480 cells (pt2-soak-instrument-v4.patch)
#   run-soak.sh J    the memory-speed test: E's loop and binary again, after the firmware's memory profile is turned off
#   run-soak.sh F    the v0.26.0 control: a test-only loop of waited cells on a v0.26.0 test binary
#
# Runs the pre-built binaries named below and refuses any other bytes. No prompts. A differing cell is kept and counted, the
# job goes on, and it ends with a FAIL line and a non-zero exit. Run it from the night queue, which holds the timing lock.
set -u
JOB=${1:?usage: run-soak.sh A|B|C|D|E|F|G|H|I|J}
S=${PT2_DIR:-$HOME/goinfer-bench/pt2-soak}
WT=${PT2_WT:-$HOME/goinfer-bench/pt2-soak-wt}            # v0.27.0's tree: the test binaries find their kernels from backend/cuda
MODEL=$HOME/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw
GGUF=$HOME/models/qwen3.6-35b-a3b-q4_k_m.gguf
PROMPTS=$S/prompts                                        # the four served prompts of the PF0 set, copied before the run
SHA_PT2=e4526bff6dd3616a885745640e575a39847050e2f41c70aaf4dfaa01f8d07ba4
SHA_TAG=13ff2154e14cfa7dcd6ca2b66b67617e43327bc15bb866e18d33d4d3684a2538
SHA_SERVE=27bb6396a3ca547350bef732accd03810e69acaecb7355fc17b8e2dc311682a4
# Sizes (the registration's fixed N). Job A: "<prompt tokens>:<cells>" a block, one process a block.
A_BLOCKS=${PT2_A_BLOCKS:-"2048:340 1024:120 2048:340 4096:60 2048:340"}
B_PAIR_RUNS=${PT2_B_PAIR_RUNS:-32}             # processes of the tag's ten interleaved pairs at cold 2,048
B_SERVED_CELLS=${PT2_B_SERVED_CELLS:-26}    # served cells with the overlap on, four requests each
B_BUDGET_S=${PT2_B_BUDGET_S:-9900}                # job B starts no new process past this many seconds

export TMPDIR=$S/tmp
OUT=$S/out/job$JOB-$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT" "$OUT/keep" "$TMPDIR"
T0=$(date +%s)
box() { echo "load $(cut -d' ' -f1-3 /proc/loadavg); avail $(awk '/MemAvailable/ {printf "%.1f GB", $2/1048576}' /proc/meminfo); swap used $(awk '/SwapTotal/ {t=$2} /SwapFree/ {f=$2} END {printf "%.0f MiB", (t-f)/1024}' /proc/meminfo); VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)"; }
say() { echo "$(date '+%F %T %Z') [pt2 $JOB] $*" | tee -a "$OUT/run.log"; }
REF_HASH=${PT2_REF_HASH:-19a448a385cf36a5}          # the 35B's waited-upload logits at cold 2,048, 1,024-row passes, 56 slots
# wrongref LOG: prints why the process's reference prefill is wrong, or nothing when it is right.
wrongref() {
  local two got
  two=$(grep -a -o 'stress: two waited-upload runs differ ([0-9a-f]*, [0-9a-f]*)' "$1" | head -1)
  [ -n "$two" ] && { echo "${two#stress: }"; return; }
  got=$(grep -a -o 'differ from the waited-upload logits ([0-9a-f]*)' "$1" | head -1 | sed 's/.*(\(.*\))/\1/')
  [ -n "$got" ] && [ "$got" != "$REF_HASH" ] && echo "reference logits $got, not $REF_HASH"
}
wait_vram() { for _ in $(seq 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 900 ] && break; sleep 1; done; }
check_sha() { # <file> <want>
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] || { say "FAIL: $1 is $got, the registration names $2"; exit 1; }
}
case "$MODEL$GGUF" in */srv/models/*|*/Volumes/*) say "FAIL: a model path is on the archive"; exit 1;; esac
[ -r "$MODEL" ] && [ -r "$GGUF" ] || { say "FAIL: a checkpoint is missing under ~/models"; exit 1; }
[ -d "$WT/backend/cuda" ] || { say "FAIL: no tree at $WT"; exit 1; }

STATE=$OUT/state; echo "starting" > "$STATE"
heartbeat() { # one line at least every 30 s: what is running, elapsed, differing so far, the box
  while sleep 30; do
    echo "$(date '+%F %T %Z') [pt2 $JOB] heartbeat: $(cat "$STATE" 2>/dev/null); elapsed $(( $(date +%s) - T0 )) s; $(box)" | tee -a "$OUT/run.log"
  done
}
heartbeat & HB=$!
trap 'kill $HB 2>/dev/null' EXIT

dec() { env GOINFER_HEAVY_TESTS=1 GOINFER_DECOMP_MODEL=$MODEL GOINFER_DECOMP_MOECACHE=1 GOINFER_DECOMP_RUNS=1 "$@"; }
banner() { grep -m1 -E 'C′ cache:' "$1" | cut -c1-200; grep -m1 -o 'passRows=[0-9]* .*cacheSlots=[0-9]*' "$1"; }

cells=0; differ=0; mism=0; compared=0; broken=0
if [ "$JOB" = A ]; then
  check_sha "$S/bin/cuda-test-pt2" "$SHA_PT2"
  cd "$WT/backend/cuda" || exit 1
  say "start; binary cuda-test-pt2 $SHA_PT2; blocks: $A_BLOCKS; $(box)"
  k=0
  for blk in $A_BLOCKS; do
    k=$((k+1)); N=${blk%%:*}; n=${blk##*:}; L=$OUT/A-block$k-N$N.log
    wait_vram
    say "block $k: $n cells of a cold $N-token prefill; $(box)"
    ( while sleep 20; do echo "block $k (N=$N, $n cells): $(grep -a '^\[stress\] N=' "$L" 2>/dev/null | tail -1 | cut -c10-); cells done before this block $cells, differing $differ, slot mismatches $mism" > "$STATE"; done ) & W=$!
    dec GOINFER_DECOMP_K=$N GOINFER_STRESS_KEEP=$OUT/keep "$S/bin/cuda-test-pt2" -test.run '^TestPrefillDecomp$' -test.v \
      -test.timeout 150m -decomp.ctx 32768 -decomp.stress "$n" -decomp.dmaverify -decomp.runhash > "$L" 2>&1
    rc=$?; kill $W 2>/dev/null; echo "rc=$rc" >> "$L"
    done_n=$(grep -a -c '^\[stress\] N=' "$L"); d=$(grep -a -c '^\[stress\] cell [0-9]* DIFFERS' "$L"); m=$(grep -a -c '^\[stress\] VERIFY' "$L")
    c=$(grep -a '^\[stress\] N=' "$L" | tail -1 | sed -n 's/.* \([0-9]*\) slots compared.*/\1/p'); c=${c:-0}
    cells=$((cells+done_n)); differ=$((differ+d)); mism=$((mism+m)); compared=$((compared+c))
    say "block $k done: rc=$rc; $done_n of $n cells ran, $d differ, $m slot mismatches, $c slots compared; $(banner "$L" | tr '\n' ' ')"
    if [ "$done_n" -ne "$n" ] || { [ "$rc" -ne 0 ] && [ "$d" -eq 0 ] && [ "$m" -eq 0 ]; }; then
      broken=$((broken+1)); say "block $k did not finish as a clean or a differing block (rc=$rc): $(grep -a -E 'panic|Fatal|stress: |runhash: |timed out' "$L" | tail -2 | cut -c1-300 | tr '\n' ' ')"
    fi
    [ "$d" -gt 0 ] || [ "$m" -gt 0 ] && { grep -a -E '^\[stress\] (cell [0-9]* DIFFERS|VERIFY)|^\[runhash\]' "$L" | head -40 | cut -c1-400 | sed 's/^/    kept: /' | tee -a "$OUT/run.log"; }
  done
  echo "finished" > "$STATE"
  say "RESULT job A: $cells cells ran with the overlap on, the verifier and the per-run hashes; $differ differ from the waited upload's logits; $mism slot mismatches over $compared slots compared; $broken blocks broken; logs and kept cells in $OUT"
  if [ "$differ" -gt 0 ] || [ "$mism" -gt 0 ] || [ "$broken" -gt 0 ] || [ "$compared" -eq 0 ]; then
    say "FAIL: job A is not clean ($differ differing cells, $mism slot mismatches, $broken broken blocks, $compared slots compared)"
    exit 1
  fi
  say "job A clean: $cells of $cells cells bit-identical"
  exit 0
fi

if [ "$JOB" = F ]; then
  # --- The v0.26.0 control (README.md): the test-only loop pt2_waited_loop_test.go.txt built into a v0.26.0 test binary. One
  # process: a reference prefill, then F_CELLS cold 2,048-token prefills held to its logits. The test stops at the first
  # differing cell. That tag's prefill has no upload overlap.
  F_CELLS=${PT2_F_CELLS:-500}
  SHA_V026=ab22af2e815ecb003f1596b3e65cde42eefff7e3190d8c07cf389bd79fd47a51
  check_sha "$S/bin/cuda-test-v026" "$SHA_V026"
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -le 400 ] || { say "STOP before any cell: $u MiB of the card is in use; not started"; exit 75; }
  L=$OUT/F-v026.log
  say "start; binary cuda-test-v026 $SHA_V026; one process of $F_CELLS waited cells of a cold 2048-token prefill; $(box)"
  ( while sleep 20; do echo "v0.26.0 loop: $(grep -a '^\[pt2loop\] cell' "$L" 2>/dev/null | tail -1 | cut -c11-)" > "$STATE"; done ) & W=$!
  env GOINFER_HEAVY_TESTS=1 PT2_MODEL=$(basename "$GGUF") PT2_CELLS=$F_CELLS GOINFER_MOE_DMA_OVERLAP=0 "$S/bin/cuda-test-v026" \
    -test.run '^TestPT2WaitedLoop$' -test.v -test.timeout 170m > "$L" 2>&1
  rc=$?; kill $W 2>/dev/null; echo "rc=$rc" >> "$L"; echo "finished" > "$STATE"
  same=$(grep -a -c '^\[pt2loop\] cell [0-9]* of [0-9]*: same' "$L"); d=$(grep -a -c '^\[pt2loop\] cell [0-9]* of [0-9]* DIFFERS' "$L")
  say "banner: $(grep -a -m1 '^\[pt2loop\] model=' "$L" | cut -c11-260); $(grep -a -m1 '^\[pt2loop\] reference' "$L" | cut -c11-)"
  say "RESULT v0.26.0 loop: rc=$rc; $same cells with the reference logits, $d differing; cells $(grep -a '^\[pt2loop\] cell' "$L" | sed -n 's/.*; \([0-9.]*\) s.*/\1/p' | sort -n | sed -n '1p;$p' | tr '\n' ' ')s; log $L"
  grep -a -q 'passRows=1024 cacheExperts=true cacheSlots=56 ' "$L" || { cp "$L" "$OUT/keep/"; say "FAIL: the plan is not 1,024-row passes and 56 slots; nothing is counted"; exit 1; }
  if [ "$d" -gt 0 ]; then cp "$L" "$OUT/keep/"; say "$(grep -a 'DIFFERS' "$L" | head -1 | cut -c1-200)"; say "FAIL: a cell differs on v0.26.0"; exit 1; fi
  if [ "$rc" -ne 0 ] || [ "$same" -ne "$F_CELLS" ]; then cp "$L" "$OUT/keep/"; say "FAIL: the loop broke (rc=$rc): $(grep -a -E 'panic|timed out|load:|prefill:' "$L" | tail -2 | cut -c1-300 | tr '\n' ' ')"; exit 1; fi
  say "v0.26.0 loop clean: $same cells identical"
  exit 0
fi

if [ "$JOB" = E ] || [ "$JOB" = G ] || [ "$JOB" = H ] || [ "$JOB" = I ] || [ "$JOB" = J ]; then
  # --- The third control (README.md): the patched binary with the overlap off and the per-run hashes on. Every cell takes the
  # waited upload, and each expert-major run still ends with a drain of the compute stream and a hash of its residual rows.
  # No -decomp.dmaverify: the slot check runs only with the overlap on. Blocks of 120 cells; it stops after the first block
  # that holds a differing cell, and starts no block after 6,300 s.
  E_BLOCKS=${PT2_E_BLOCKS:-8}; E_CELLS=${PT2_E_CELLS:-120}; E_BUDGET_S=${PT2_E_BUDGET_S:-6300}
  EBIN=cuda-test-pt2; ESHA=$SHA_PT2; EVER=""
  if [ "$JOB" = G ]; then
    # Job G (README.md, "Fourth control"): E with the slot check on. The binary is the tag plus pt2-soak-instrument-v2.patch,
    # which compares each slot with its source at the end of the run and again just before the slot is overwritten.
    EBIN=cuda-test-pt2v; ESHA=a693ee500f4af02101198b8c5b320f75e2a61df7ebbc1d61df819ba276cb5a9c; EVER="-decomp.dmaverify"
    E_BLOCKS=${PT2_E_BLOCKS:-16}; E_CELLS=${PT2_E_CELLS:-60}; E_BUDGET_S=${PT2_E_BUDGET_S:-9600}
  fi
  if [ "$JOB" = H ]; then
    # Job H (README.md, "Fifth control"): G on the tag plus pt2-soak-instrument-v3.patch, which at a slot mismatch uploads
    # the same expert again from its source, to another card place, and from copies elsewhere in host memory.
    EBIN=cuda-test-pt2p; ESHA=9bd8421d68261464bc70c8c4795d2d373264391e67e01a1871b23509850dd609; EVER="-decomp.dmaverify"
    E_BLOCKS=${PT2_E_BLOCKS:-16}; E_CELLS=${PT2_E_CELLS:-60}; E_BUDGET_S=${PT2_E_BUDGET_S:-9600}
  fi
  if [ "$JOB" = I ]; then
    # Job I (README.md, "Sixth control"): H on the tag plus pt2-soak-instrument-v4.patch; a process whose first 60 cells hold
    # an event goes on to 480 cells, and each event reports its host and device addresses.
    EBIN=cuda-test-pt2x; ESHA=3e1bd02ba3782c3bf7abfc9a57db8f3b7eeb113befdd07273dafa659eca35cb9; EVER="-decomp.dmaverify -decomp.stressmore 480"
    E_BLOCKS=${PT2_E_BLOCKS:-12}; E_CELLS=${PT2_E_CELLS:-60}; E_BUDGET_S=${PT2_E_BUDGET_S:-7200}
  fi
  if [ "$JOB" = J ]; then
    # Job J pins the slot count: with less of the card in use than on 2026-12-11/12 the loader takes 58 slots and
    # 512-row passes. -decomp.slots 56 gives the registered regime; the banner check below holds it to that.
    EVER="-decomp.slots 56"
  fi
  check_sha "$S/bin/$EBIN" "$ESHA"
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -le 400 ] || { say "STOP before any cell: $u MiB of the card is in use; not started"; exit 75; }
  cd "$WT/backend/cuda" || exit 1
  say "start; binary $EBIN $ESHA; up to $E_BLOCKS blocks of $E_CELLS waited cells with per-run hashes $EVER; $(box)"
  ecells=0; ediffer=0; ebroken=0; emism=0; ewrongref=0
  for k in $(seq "$E_BLOCKS"); do
    [ $(( $(date +%s) - T0 )) -lt "$E_BUDGET_S" ] || { say "budget reached after $((k-1)) blocks"; break; }
    L=$OUT/$JOB-block$k.log; wait_vram
    say "block $k: $E_CELLS waited cells of a cold 2048-token prefill; $(box)"
    ( while sleep 20; do echo "block $k of $E_BLOCKS: $(grep -a '^\[stress\] N=' "$L" 2>/dev/null | tail -1 | cut -c10-); cells done before this block $ecells, differing $ediffer" > "$STATE"; done ) & W=$!
    dec GOINFER_DECOMP_K=2048 GOINFER_STRESS_KEEP=$OUT/keep "$S/bin/$EBIN" -test.run '^TestPrefillDecomp$' -test.v \
      -test.timeout 120m -decomp.ctx 32768 -decomp.off dma -decomp.stress "$E_CELLS" -decomp.runhash $EVER > "$L" 2>&1
    rc=$?; kill $W 2>/dev/null; echo "rc=$rc" >> "$L"
    grep -a -q ' off="dma" ' "$L" && grep -a -q 'passRows=1024 ' "$L" && { [ "$JOB" != J ] || grep -a -q 'cacheSlots=56 ' "$L"; } || { say "STOP: block $k's banner does not show off=\"dma\" and 1,024-row passes ($(banner "$L" | tail -1)); nothing is counted"; ebroken=$((ebroken+1)); break; }
    fast=$(grep -a '^\[stress\] N=' "$L" | awk '{ for (i=1;i<=NF;i++) if ($i=="s;") { if ($(i-1)+0 < 5.5) c++ ; break } } END { print c+0 }')
    [ "$fast" -eq 0 ] || { say "STOP: block $k has $fast cells under 5.5 s, so the overlap was not off; nothing is counted"; ebroken=$((ebroken+1)); break; }
    # A wrong reference prefill is a wrong prefill: the process's two waited reference runs differ, or its reference is not
    # REF_HASH (the logits every clean process of this model and regime gives). It stops the loop like a differing cell.
    rref=$(wrongref "$L")
    if [ -n "$rref" ]; then
      ewrongref=$((ewrongref+1)); ecells=$((ecells+$(grep -a -c '^\[stress\] N=' "$L"))); cp "$L" "$OUT/keep/"
      say "block $k: a WRONG REFERENCE PREFILL ($rref) after $(grep -a -c '^\[stress\] N=' "$L") graded cells; a process with a wrong prefill, so no new process starts, as registered"
      break
    fi
    done_n=$(grep -a -c '^\[stress\] N=' "$L"); d=$(grep -a -c '^\[stress\] cell [0-9]* DIFFERS' "$L")
    v=$(grep -a -c '^\[stress\] VERIFY' "$L")
    ecells=$((ecells+done_n)); ediffer=$((ediffer+d)); emism=$((emism+v))
    say "block $k done: rc=$rc; $done_n of $E_CELLS cells ran, $d differ, $v slot mismatches, $(grep -a '^\[stress\] N=' "$L" | tail -1 | sed -n 's/.* \([0-9]* slots compared\).*/\1/p'); cells $(grep -a '^\[stress\] N=' "$L" | sed 's/.*: [a-zA-Z]*; \([0-9.]*\) s;.*/\1/' | sort -n | sed -n '1p;$p' | tr '\n' ' ')s; $(grep -a -o 'recorded [0-9]* runs' "$L" | head -1); $(banner "$L" | tail -1)"
    if [ "$d" -gt 0 ] || [ "$v" -gt 0 ]; then
      cp "$L" "$OUT/keep/"
      grep -a -E '^\[stress\] cell [0-9]* DIFFERS|^\[runhash\]|^\[stress\] VERIFY|^\[verify-detail\]|^\[verify-where\]|^\[verify-probe\]|^\[stress\] an event' "$L" | head -200 | cut -c1-420 | sed 's/^/    kept: /' | tee -a "$OUT/run.log"
      say "a waited cell differs or a slot does not hold its source; stopping after this block, as registered"
      break
    fi
    if [ "$done_n" -ne "$E_CELLS" ] || [ "$rc" -ne 0 ]; then ebroken=$((ebroken+1)); cp "$L" "$OUT/keep/"; say "block $k broke (rc=$rc): $(grep -a -E 'panic|stress: |runhash: |timed out' "$L" | tail -2 | cut -c1-300 | tr '\n' ' ')"; fi
  done
  echo "finished" > "$STATE"
  say "RESULT control E (tag plus the patch, overlap off, a drain and a residual hash after every run): $ecells waited cells ran, $ediffer differ, $ewrongref wrong reference prefills, $emism slot mismatches, $ebroken blocks broken; logs in $OUT"
  if [ "$ewrongref" -gt 0 ]; then say "FAIL: a reference prefill was wrong"; exit 1; fi
  if [ "$ediffer" -gt 0 ] || [ "$emism" -gt 0 ]; then say "FAIL: a waited cell differs or a slot does not hold its source"; exit 1; fi
  if [ "$ebroken" -gt 0 ]; then say "FAIL: the control broke; nothing is concluded"; exit 1; fi
  say "control E clean: $ecells waited cells identical"
  exit 0
fi

if [ "$JOB" = C ] || [ "$JOB" = D ]; then
  # --- The control (README.md, "Control, 2026-12-12"): job B's gate cell on the same unpatched binary, in processes where the
  # overlap is never on. GOINFER_MOE_DMA_OVERLAP=0 leaves the load without the overlap resources, so both arms of
  # -decomp.pairs=dma take the waited upload. It stops at the first differing cell: that answers the question.
  # Job D (README.md, "Second control") is the same loop with three more levers off in every cell: the folded attention
  # kernels, their use below attn_batched's bound, and the batched router. It starts no new process after 6,000 s.
  C_RUNS=${PT2_C_RUNS:-32}; OFFS=""; MINCELL=5.5; C_BUDGET_S=${PT2_C_BUDGET_S:-999999}
  if [ "$JOB" = D ]; then OFFS="fold,depth,route"; MINCELL=7.0; C_BUDGET_S=${PT2_C_BUDGET_S:-6000}; fi
  check_sha "$S/bin/cuda-test-tag" "$SHA_TAG"
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u" -le 400 ] || { say "STOP before any cell: $u MiB of the card is in use, the night ran at 382; not started"; exit 75; }
  cd "$WT/backend/cuda" || exit 1
  say "start; binary cuda-test-tag $SHA_TAG; up to $C_RUNS all-waited processes of 20 cells, levers off: \"$OFFS\"; $(box)"
  ok=0; cdiffer=0; cbroken=0; cruns=0
  for i in $(seq "$C_RUNS"); do
    [ $(( $(date +%s) - T0 )) -lt "$C_BUDGET_S" ] || { say "budget reached after $cruns processes"; break; }
    L=$OUT/$JOB-waited-$(printf %03d "$i").log; wait_vram
    echo "control process $i of $C_RUNS; so far $ok waited cells identical, $cdiffer processes with a differing cell" > "$STATE"
    echo "# start $(date '+%F %T %Z'); $(box)" > "$L"
    dec GOINFER_MOE_DMA_OVERLAP=0 GOINFER_DECOMP_K=2048 "$S/bin/cuda-test-tag" -test.run '^TestPrefillDecomp$' -test.v -test.timeout 30m -decomp.ctx 32768 -decomp.pairs=dma ${OFFS:+-decomp.off "$OFFS"} >> "$L" 2>&1
    rc=$?; echo "rc=$rc" >> "$L"; cruns=$((cruns+1))
    grep -a -q " off=\"$OFFS\" " "$L" || { say "STOP: process $i's banner does not show off=\"$OFFS\"; nothing is counted"; cbroken=$((cbroken+1)); break; }
    n=$(grep -a -c '^\[pairs\] dma pair [0-9]* off=' "$L")
    grep -a -q 'passRows=1024 ' "$L" || { say "STOP: process $i did not plan 1,024-row passes ($(banner "$L" | tail -1)); its $n cells are not counted"; cbroken=$((cbroken+1)); break; }
    # the arm the test calls "on" must have run the waited upload: at the night's times an overlap cell is 4.84 s, a waited one 6.07 s
    fast=$(grep -a '^\[pairs\] dma pair [0-9]* off=false' "$L" | awk -v m=$MINCELL '{ if ($6+0 < m) c++ } END { print c+0 }')
    [ "$fast" -eq 0 ] || { say "STOP: process $i has $fast cells under $MINCELL s, so a lever was not off; nothing is counted"; cbroken=$((cbroken+1)); break; }
    ok=$((ok+n))
    if grep -a -q -E 'logits [0-9a-f]*, want [0-9a-f]*|logits differ with the lever' "$L"; then
      cdiffer=$((cdiffer+1)); cp "$L" "$OUT/keep/"
      say "control process $i: A WAITED CELL DIFFERS in a process where the overlap was never on: $(grep -a -E 'logits [0-9a-f]*, want [0-9a-f]*|logits differ with the lever' "$L" | head -1 | cut -c1-300); whole log kept in $OUT/keep; stopping, as registered"
      break
    elif [ "$n" -ne 20 ]; then
      cbroken=$((cbroken+1)); cp "$L" "$OUT/keep/"; say "control process $i broke (rc=$rc) after $n cells: $(grep -a -E 'panic|prefill_decomp_test.go:[0-9]*: (pairs|load)|timed out' "$L" | tail -1 | cut -c1-300)"
    else
      say "control process $i: 20 waited cells identical ($(grep -a -o 'logits [0-9a-f]* in every cell' "$L" | head -1)); cells $(grep -a '^\[pairs\]' "$L" | awk '{print $6}' | sort -n | sed -n '1p;$p' | tr '\n' ' ')s; $(banner "$L" | tail -1)"
    fi
  done
  echo "finished" > "$STATE"
  say "RESULT control $JOB (shipped test binary, the overlap never on, levers off: \"$OFFS\"): $cruns processes, $ok waited cells with the reference logits, $cdiffer processes stopped at a differing cell, $cbroken broken; logs in $OUT"
  if [ "$cdiffer" -gt 0 ]; then say "FAIL: a waited cell differs with the overlap never on"; exit 1; fi
  if [ "$cbroken" -gt 0 ]; then say "FAIL: the control broke; nothing is concluded"; exit 1; fi
  say "control clean: $ok waited cells identical"
  exit 0
fi

[ "$JOB" = B ] || { say "FAIL: unknown job $JOB"; exit 1; }
check_sha "$S/bin/cuda-test-tag" "$SHA_TAG"
check_sha "$S/bin/serve-tag" "$SHA_SERVE"
for p in p16384 p24576 p26624; do [ -r "$PROMPTS/$p.txt" ] || { say "FAIL: no $PROMPTS/$p.txt"; exit 1; }; done
say "start; binaries cuda-test-tag $SHA_TAG, serve-tag $SHA_SERVE; $B_PAIR_RUNS pair processes, $B_SERVED_CELLS served cells; $(box)"
left() { [ $(( $(date +%s) - T0 )) -lt "$B_BUDGET_S" ]; }

# --- B1: the tag's own gate, -decomp.pairs=dma at cold 2,048: a process is 2 profiled cells, then 10 overlap and 10 waited
# cells, each one's logits hash held to the first. The test stops at the first differing cell; the loop keeps that process's
# whole log and starts the next process. A process that fails only its speed rule is counted as identical cells.
cd "$WT/backend/cuda" || exit 1
on=0; off=0; pdiffer=0; pbroken=0; pruns=0; slow=0
for i in $(seq "$B_PAIR_RUNS"); do
  left || { say "pairs: budget reached after $pruns processes"; break; }
  L=$OUT/B-pairs-$(printf %03d "$i").log; wait_vram
  echo "pairs process $i of $B_PAIR_RUNS; so far $on overlap cells and $off waited cells identical, $pdiffer processes with a differing cell" > "$STATE"
  echo "# start $(date '+%F %T %Z'); $(box)" > "$L"
  dec GOINFER_DECOMP_K=2048 "$S/bin/cuda-test-tag" -test.run '^TestPrefillDecomp$' -test.v -test.timeout 30m -decomp.ctx 32768 -decomp.pairs=dma >> "$L" 2>&1
  rc=$?; echo "rc=$rc" >> "$L"; pruns=$((pruns+1))
  a=$(grep -a -c '^\[pairs\] dma pair [0-9]* off=false' "$L"); b=$(grep -a -c '^\[pairs\] dma pair [0-9]* off=true' "$L")
  on=$((on+a)); off=$((off+b))
  if grep -a -q 'logits [0-9a-f]*, want [0-9a-f]*' "$L"; then
    pdiffer=$((pdiffer+1)); cp "$L" "$OUT/keep/"
    say "pairs process $i: A CELL DIFFERS: $(grep -a 'logits [0-9a-f]*, want [0-9a-f]*' "$L" | head -1 | cut -c1-300); whole log kept in $OUT/keep"
  elif [ "$rc" -ne 0 ] && [ "$a" -eq 10 ] && [ "$b" -eq 10 ]; then
    slow=$((slow+1)); say "pairs process $i: 20 cells identical; the test's speed or peak rule did not hold (not graded here): $(grep -a -E 'faster in|peak live scratch is higher' "$L" | tail -1 | cut -c1-200)"
  elif [ "$rc" -ne 0 ]; then
    pbroken=$((pbroken+1)); cp "$L" "$OUT/keep/"; say "pairs process $i broke (rc=$rc) after $a overlap and $b waited cells: $(grep -a -E 'panic|prefill_decomp_test.go:[0-9]*: (pairs|load)|timed out' "$L" | tail -1 | cut -c1-300)"
  else
    say "pairs process $i: 10 overlap and 10 waited cells identical ($(grep -a -o 'logits [0-9a-f]* in every cell' "$L" | head -1)); $(banner "$L" | tail -1)"
  fi
done

# --- B2: served. The four requests of the PF0 set against the shipped serve binary: one cell with the waited upload
# (GOINFER_MOE_DMA_OVERLAP=0) gives the four reference text hashes, then cells with the default (overlap on).
GURL=http://127.0.0.1:18087
served_cell() { # <name> <env assignment or ''>  -> prints the four text hashes on one line, or "broken"
  local c=$1 pid w out h hs=""
  wait_vram
  env $2 "$S/bin/serve-tag" -addr 127.0.0.1:18087 -ctx 32768 -backend cuda -moe-cache-experts -model "m=$GGUF" -log-requests > "$OUT/$c-server.log" 2>&1 &
  pid=$!
  for _ in $(seq 400); do
    kill -0 $pid 2>/dev/null || { echo broken; return; }
    grep -q '^loaded "' "$OUT/$c-server.log" && [ "$(curl -s -o /dev/null -w '%{http_code}' $GURL/v1/models)" = 200 ] && break
    sleep 1
  done
  echo "$(date '+%F %T %Z') cell $c env=\"$2\" loaded; $(box); $(grep -a -m1 -E '^fit:|fit:' "$OUT/$c-server.log" | cut -c1-200)" >> "$OUT/served.log"
  for r in "r1 p16384 1" "r2 p24576 1" "r3 p26624 1" "r4 p26624 64"; do
    set -- $r; out=$OUT/$c-$1.json
    jq -n --rawfile p "$PROMPTS/$2.txt" --argjson n "$3" '{model:"m", prompt:$p, max_tokens:$n, temperature:0}' > "$OUT/req.json"
    echo "$(date '+%F %T %Z') cell $c $1 start; $(box)" >> "$OUT/served.log"
    w=$(curl -s --max-time 1800 -o "$out" -w '%{time_total}' -X POST -H 'Content-Type: application/json' -d @"$OUT/req.json" $GURL/v1/completions)
    h=$(jq -j '.choices[0].text' "$out" 2>/dev/null | sha256sum | cut -c1-16)
    jq -e '.choices[0].text' "$out" >/dev/null 2>&1 || h=noreply
    echo "$(date '+%F %T %Z') cell $c $1 $2 out=$3: wall ${w}s; usage $(jq -c '.usage' "$out" 2>&1 | cut -c1-110); text-sha $h" >> "$OUT/served.log"
    hs="$hs $h"; sleep 2
  done
  rm -f "$OUT/req.json"
  kill $pid 2>/dev/null; for _ in $(seq 90); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null
  echo $hs
}
sreq=0; sdiffer=0; sbroken=0; scells=0; REF=""
if left; then
  echo "served: the waited-upload reference cell" > "$STATE"
  REF=$(served_cell S-waited GOINFER_MOE_DMA_OVERLAP=0)
  say "served reference (waited upload): $REF"
  case "$REF" in *broken*|*noreply*|"") sbroken=$((sbroken+1)); say "served: the reference cell broke; no served cell is compared"; REF="";; esac
fi
if [ -n "$REF" ]; then
  for i in $(seq "$B_SERVED_CELLS"); do
    left || { say "served: budget reached after $scells cells"; break; }
    c=S-on-$(printf %03d "$i")
    echo "served cell $i of $B_SERVED_CELLS; so far $sreq requests compared, $sdiffer differ" > "$STATE"
    H=$(served_cell "$c" PT2_NOOP=1); scells=$((scells+1))
    if [ "$H" = "$REF" ]; then
      sreq=$((sreq+4)); rm -f "$OUT/$c-r"?.json; say "served cell $i: four responses identical to the waited upload's"
    else
      case "$H" in *broken*|*noreply*) sbroken=$((sbroken+1)); say "served cell $i broke: $H (server log and responses kept)";;
      *) set -- $H; j=0; for want in $REF; do j=$((j+1)); eval got=\${$j}; sreq=$((sreq+1)); [ "$got" = "$want" ] || { sdiffer=$((sdiffer+1)); say "served cell $i request r$j DIFFERS: text $got, want $want (response and server log kept as $c-*)"; }; done;;
      esac
      cp "$OUT/$c-"* "$OUT/keep/" 2>/dev/null
    fi
  done
fi
echo "finished" > "$STATE"
say "RESULT job B (shipped binaries, no verifier): pairs: $pruns processes, $on overlap cells and $off waited cells with the reference logits, $pdiffer processes stopped at a differing cell, $pbroken broken, $slow with only the speed rule unmet; served: $scells cells, $sreq responses compared with the waited upload's, $sdiffer differ, $sbroken broken; logs in $OUT"
if [ "$pdiffer" -gt 0 ] || [ "$sdiffer" -gt 0 ] || [ "$pbroken" -gt 0 ] || [ "$sbroken" -gt 0 ] || [ "$on" -eq 0 ]; then
  say "FAIL: job B is not clean ($pdiffer pair processes and $sdiffer served responses differ; $pbroken + $sbroken broken)"
  exit 1
fi
say "job B clean: $on overlap cells and $sreq served responses identical"
exit 0
