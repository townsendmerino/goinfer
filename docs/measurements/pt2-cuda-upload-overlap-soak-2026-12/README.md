# PT2: a night soak of the CUDA upload overlap at v0.27.0

**Status: both jobs ran on the night of 2026-12-11. Job A is clean: 1,200 of 1,200 cells identical. Job B is not clean:
three wrong results on the shipped binaries, two of them in cells that took the waited upload. Nothing from job B is
quoted as clean. The control of 2026-12-12 answers its question: a cold 2,048-token prefill gave different logits in a
process where the overlap was never on. So the overlap is not needed for a wrong result, and the cause is not known.
The second control gave another one with the folded attention and the batched router off as well, so none of those is
needed either. The third control gave four with the compute stream drained after every expert-major run, and named
where they start: layer 9's MoE run, in rows routed to expert 22, twice with the same wrong logits. The fourth control
read the slot back: one bit of one byte of a 1 MiB expert stack on the card differs from its source after a waited
upload. No goinfer code path on the upload writes one bit, so the evidence now points away from goinfer's logic and at
the transfer or the memory at either end; that is not yet shown.** The registration
follows unchanged from "Question" to "Files"; the result and the control come after it.

## Question

v0.27.0 ships the CUDA expert-major prefill's upload overlap on by default. Its record
(`docs/measurements/pf5b-cuda-upload-overlap-2026-12-10/README.md`) says an earlier build gave two wrong results on
2026-12-09 (one gate cell with different logits, one served response with a different text) that 490 later cells did not
reproduce. Does a larger soak of the shipped code, on Qwen3.6-35B-A3B on an RTX 2070 SUPER (8 GB), produce a cell that
differs from the waited upload?

This is a count of bit-identical cells. Nothing is timed and no speed is graded.

## Two jobs, counted apart

| | job A: the verifier soak | job B: the shipped binaries |
|---|---|---|
| code | v0.27.0 (`3e61316ee`) plus `pt2-soak-instrument.patch` | v0.27.0, no patch |
| binary | `backend/cuda` test binary, sha256 `e4526bff6dd3…` | test binary `13ff2154e14c…`, serve `27bb6396a3ca…` |
| a cell | one cold prefill of N tokens with the overlap on, after a KV reset | (1) one cold 2,048-token prefill in the tag's `TestPrefillDecomp -decomp.pairs=dma`; (2) one served response |
| compared with | the logits hash of two waited-upload prefills in the same process (`prefillDMAOff`) | (1) the same process's first cell, overlap and waited cells alike; (2) the text hash of the same request from one cell of the same binary with `GOINFER_MOE_DMA_OVERLAP=0` |
| extra checks | the slot verifier and the per-run residual hashes, below | none: the shipped code runs unperturbed |
| fixed N | 1,200 cells: 1,020 at 2,048 tokens (three processes of 340), 120 at 1,024, 60 at 4,096 | 32 processes (320 overlap and 320 waited cells, plus 64 profiled ones), then 26 served cells (104 responses) |
| estimate | 172 min | 165 min |

Full sha256 values, and the patch's (`888d6fef33a1…`), are in `run-soak.sh` and the table at the end. `run-soak.sh`
refuses to run a binary with any other hash. Both binaries were built with Go 1.27.2 against aikit v1.82.0, and the
checkpoints are read from `~/models` on NVMe.

**Job A is the tag plus a debug patch, not the shipped package.** The patch is never merged. It adds three things to the
expert-major prefill: a record of each queued copy, a check at the end of every expert-major run, and a call after each run
for the test. The check drains both streams at the end of every run, and so does the per-run hash. So in job A a queued
copy never outlives its run, and run boundaries are not timed as shipped. Job B exists because of that.

**Job A holds 1,200 cells, not the 1,470 the task row asks for** (three times the 490). A verified cell takes 8.2 s at
2,048 tokens (`sample-N2048.log`), 4.06 s at 1,024 and 16.8 s at 4,096, against 5.4 s in the 2026-12-09 soak, and the
maintainer's limit is 180 minutes a job. Job B's 320 overlap cells are reported beside it, never added into it.

**The mix.** 2,048 tokens is the cell that went wrong on 2026-12-09, so it takes 85% of job A and all of job B's gate
cells. 1,024 and 4,096 tokens change the number of passes (2 and 8 of 512 rows) and how often a slot is refilled in a
run. Each process starts with an empty expert cache, so job A has five cold-cache cells and job B thirty-two. The served
cells are the four requests of the PF0 set (cold 16,375 tokens; 8,177 appended; 2,069 appended; the 26,623-token prompt
again with 64 tokens out), the kind of request that differed on 2026-12-09.

## The slot verifier, and what the earlier one checked

At the end of each expert-major run the verifier reads back every cache slot the run filled by a queued copy and still
holds, and compares its weight words and group scales with the host source, byte for byte. It counts the slots it
compared, and the job fails if that count is zero. A cell of 2,048 tokens compares 8,960 slots (160 runs of 56 slots).
About half of a run's copies are evicted again before the run ends and are not compared; a wrong one of those is seen
only by the logits and the per-run hashes.

Planted red (`plant-red.log`): ten of the first 20,000 queued copies were given the next expert's gate/up bytes. The
verifier named five of them, and the other five had been evicted before their run ended. The per-run hash named the run,
the rows and the expert. Two cells had different logits, the loop went on to three clean cells, and the test failed.
The plant was a separate commit, removed by reverting it, and the rebuilt binary has the pre-plant sha256.

**The verifier of the 2026-12-09 soak compared no slot on this model, by a read of its code.** That soak ran on debug
branch `pf5-overlap-race` (`4edb8c052`). Its check skipped every expert stack whose source is not a `.giw` mapping, and
the 35B's 80 expert stacks are pinned host copies (`probe-sources.log` in the PF5b record). So its "0 slot mismatches"
over 300 cells was not a check of slot contents. Its logits comparison is unaffected: the 490 cells remain 490 cells
with identical logits. This reading was not confirmed by re-running that build.

## Rule, registered before the run

- **A differing cell is kept and counted, and the job goes on.** Job A keeps the cell's logits, the verifier's lines
  (layer, slot, expert, first differing element), the per-run hash's report (the first run that differs, its rows, their
  common experts and those experts' admits) and the whole process log. Job B keeps the whole log of a process that
  stopped at a differing cell and starts the next process, and for a served response keeps the response and the server
  log. The inputs are reproducible from the logs: job A's and job B's gate rows are the test's seeded token ids for N,
  and the served prompts' sha256 are below. A job with any differing cell, slot mismatch or broken process ends with a
  `FAIL` line and a non-zero exit.
- **Clean** (every cell identical, no slot mismatch, more than zero slots compared, no broken process): job A's count is
  added to the 490 and may be quoted, as cells on the tag plus the patch; job B's count is quoted separately, as cells on
  the shipped binaries without a verifier.
- **Any differing cell or slot mismatch:** it is reported to the maintainer with its kept inputs, and nothing from that
  job is quoted as clean.
- **A broken process** (a crash, a timeout, a load that fails): the cells it finished are reported, the job is not clean,
  and nothing is concluded about the overlap from it.
- Fixed N, no early stop. Job B starts no new process after 9,900 s, and reports the cells it ran if that cuts it short.
- A process of job B that holds all 20 cells identical but misses the test's own speed or peak-scratch rule is counted
  as 20 identical cells and listed; speed is not graded here.

## Template lines (`docs/measurements/noise-registry.md` §8)

- Tier: night, case (b): two jobs of about 170 minutes each. Testing tier 2: the two wrong results appeared only on the
  real 35B under the full prefill, and the tiny-fixture identity test already holds the mechanism
  (`TestMoEExpertMajorCUDA_queuedCopiesEqualTheWaitedOnes`).
- Interleaving, noise, power, speed bar: not applicable; no timing is compared.
- Cell validity: no cell is voided for load, because no cell is timed. Job A records the 1-minute load average and
  available memory at every cell's start. Job B's gate cells record the load at each cell's start (the test prints it),
  and its served requests the load and available memory; a line every 30 seconds records load, available memory, swap in
  use and VRAM for both jobs.
- Fit check, 2026-12-11, with the jobs' own binaries and flags: every load was accepted. The test binary's banner at
  `-ctx 32768`: 56 cache slots a layer (64 would need 4.22 GiB against 4.18 GiB free), prefill passes of up to 512 rows.
  The desktop held 466 MiB of the card, with a compositor's CUDA context among it. The PF5b record's runs had 402 MiB in
  use and 1,024-row passes, so tonight's passes are half as wide unless the desktop frees memory; each process logs its
  own banner. The logits hash at cold 2,048 is the PF5b record's, `19a448a385cf36a5`. The serve binary's banner (`fit-serve.log`): the
  32,768-token cap needs 1.25 GiB of KV, weights 18.66 GiB, inside a 28.65 GiB budget; 56 slots, 512-row passes.
- Never-swap: not a gate here. The test prints its own `VmHWM` and `VmSwap` at load; system swap is context.
- Guard thresholds: none is set; the defaults stand.
- Cost: job A 172 min (1,200 cells at the sampled times, plus five loads), job B 165 min (178 s a pairs process, 175 s
  for the waited served cell and 142 s for each other one, from `dryrun.log`), 337 min in all, queued on the night queue to start at 22:00 PST with A first.

## Files

| file | what |
|---|---|
| `run-soak.sh` | both jobs; `run-soak.sh A`, `run-soak.sh B` |
| `pt2-soak-instrument.patch` | job A's debug patch against v0.27.0, sha256 `888d6fef33a1b11ddddc6f6e50977ad3d5639f58a7dd6fca7eb3fe737c119bdd` |
| `plant-red.log` | the planted red |
| `sample-N1024.log`, `sample-N2048.log`, `sample-N4096.log` | the measured cells the sizes come from (3, 5 and 3 cells, all identical) |
| `dryrun.log`, `fit-serve.log` | `run-soak.sh` run once at small sizes for both jobs, and the serve binary's load banner |

| binary or input | sha256 |
|---|---|
| job A test binary (tag plus patch) | `e4526bff6dd3616a885745640e575a39847050e2f41c70aaf4dfaa01f8d07ba4` |
| job B test binary (tag) | `13ff2154e14cfa7dcd6ca2b66b67617e43327bc15bb866e18d33d4d3684a2538` |
| job B serve binary (tag) | `27bb6396a3ca547350bef732accd03810e69acaecb7355fc17b8e2dc311682a4` |
| served prompt, 16,375 tokens | `32c4aabc9885d815649087911943b5dd7f8062731d90ddc5bebecd046f548eae` |
| served prompt, 24,553 tokens | `c948a0b75b62495a2835ce3683dc33c6352d1ead6b30537521b45f0297c044d7` |
| served prompt, 26,623 tokens | `b64f73b03f5a382392488f8349a26fd1ce2baabadad9920e90fc0dd016519629` |

Logs and kept cells go under `~/goinfer-bench/pt2-soak/out/job<A|B>-<start time>/` and, through the night queue, under
`~/goinfer-logs/night/runs/<date>/`.

## Result, night of 2026-12-11

**Regime.** Every process of both jobs planned 56 cache slots a layer and prefill passes of up to 1,024 rows, with 382 MiB
of the card in use at its start (each process's own banner; `night-2026-12-11/jobA-run.log`, `jobB-run.log`,
`jobB-served.log`). A desktop program was stopped before 22:00 PST, which freed the memory the fit check had found in
use. So the night ran in the 1,024-row regime of the two wrong results of 2026-12-09, not the 512 rows of the fit check.

**Job A (v0.27.0 plus the patch): clean.** 22:01 to 00:07 PST. 1,200 of 1,200 cells have the waited upload's logits;
0 slot mismatches over 5,376,000 slots compared; 0 broken blocks. By the rule, these are 1,200 identical cells on the
tag plus the patch, with both streams drained at the end of every run.

**Job B (the shipped binaries): not clean.** 00:08 to 02:20 PST. Three wrong results:

| # | where | arm of the differing cell | what differs | kept |
|---|---|---|---|---|
| 1 | gate process 1, pair 5, the 11th cell of the process (2 profiled, then 8 identical) | waited upload; the cell before it was also waited | logits `ebab3ea042a4d839`, want `19a448a385cf36a5` | `night-2026-12-11/B-pairs-001.log` |
| 2 | gate process 10, pair 4, the 10th cell of the process | waited upload; the cell before it was an overlap cell | logits `383112a9e1fff0e8` | `night-2026-12-11/B-pairs-010.log` |
| 3 | served cell 5 of 26, overlap on | request r4's text (64 tokens out) | text `453bf661b284f163`, want `911c867b688b927a` | `night-2026-12-11/S-on-005-*`, with the waited cell's `S-waited-*` |

- Gate cells: 32 processes; 308 overlap cells and 307 waited cells have the reference logits; 2 processes stopped at a
  differing cell, and both differing cells are waited cells. The inputs of a gate cell are the test's seeded token ids
  for 2,048 tokens, the same in every cell.
- Served: 104 responses compared, 1 differs. **The served cell went wrong in its first request, not in r4's decode.** r4
  restored the whole prompt from a checkpoint and prefilled nothing, but the server's expert-cache counts show the
  difference three requests earlier: cell 5's cold 16,375-token prefill (r1, overlap on, the first work after the load)
  read 33,608 hits and 115,460 misses, where the waited cell and the other 25 overlap cells all read 33,613 and 115,467
  (`night-2026-12-11/jobB-served-expert-counts.txt`). The sum differs too, so some row was routed to different experts:
  the residual was already different inside r1. r1, r2 and r3 return one token each, and their texts are equal to the
  reference; only r4's 64 tokens show it. So a one-token text hash is a weak detector, and the 103 equal responses do
  not show that their prefills were identical; the expert counts do, for those 25 cells.
- By the rule, nothing from job B is quoted as clean, and these three results go to the maintainer with their inputs.

**What the two jobs together do not show.** Job B has no process in which the overlap was never on, so it cannot say
whether the overlap is needed for a wrong result. Two of the three are in cells that took the waited upload. Job A's
clean count does not vouch for the shipped binaries either: job A drains both streams at the end of every run, and job B
does not.

## Control, 2026-12-12: is the overlap needed for a wrong result? (registered before its first cell)

- **Question.** With the overlap never on in the process, does the shipped test binary still produce a cold 2,048-token
  prefill whose logits differ?
- **Instrument.** Job B's gate cell on the same unpatched binary (`13ff2154e14c…`), with `GOINFER_MOE_DMA_OVERLAP=0` in
  the environment, the switch the served reference cell used. The load then has no overlap resources, so both arms of
  `-decomp.pairs=dma` take the waited upload: a process is 20 unprofiled waited cells (and 2 profiled ones), each held
  to the first cell's logits hash. No new code. `run-soak.sh C`. The run checks that the switch took: a process with a
  cell under 5.5 s in the arm the test calls "on" stops the control (an overlap cell takes 4.84 s, a waited one 6.07 s).
  Such a process fails the test's speed rule at its end, which is not graded.
- **Regime.** Started only if the card has at most 400 MiB in use; a process that does not plan 1,024-row passes stops
  the control and is not counted.
- **Count.** 32 processes, 640 waited cells, about 101 minutes by day under the exclusive timing lock.
- **Rule.** Stop at the first differing cell: one is enough. **A differing cell:** the overlap is not needed for a wrong
  result; the defect is in the v0.27.0 CUDA prefill of this model with or without the overlap, and switching the overlap
  off would not remove it. **640 clean cells:** consistent with the overlap being needed, and not proof of it. The night
  had 2 differing cells in 617 gate cells (0.32% a cell), both among its 309 waited cells (0.65%). If the control's
  cells went wrong at 0.32%, a clean control has a 13% chance; at 0.65%, 1.6%. **A broken process, or a stop for the
  regime or the switch:** nothing is concluded.
- Every process records load, available memory, swap and VRAM at its start, the test prints the load at each cell's
  start, and a line every 30 seconds records the box. No cell is voided for load: nothing is timed.

## Control result, 2026-12-12

05:16 to 06:04 PST, `run-soak.sh C`, by day under the exclusive timing lock; 382 MiB of the card in use at the start;
every process planned 1,024-row passes and 56 slots; every cell took 6.00 to 6.07 s, the waited upload's time, so the
switch took (`control-2026-12-12/control-run.log`).

**A waited cell differs with the overlap never on.** Processes 1 to 17 are clean (340 cells). Process 18 stopped at
pair 5's first cell, the 11th cell of the process, with logits `4422619bb63757b9` against `19a448a385cf36a5`
(`control-2026-12-12/C-waited-018.log`). 348 waited cells had the reference logits before it. The control stopped
there, as registered.

By the rule: the overlap is not needed for a wrong result. Switching it off would not remove the defect.

## What the four wrong results have in common, and what they rule out

Facts, from the logs:

- All four are on the unpatched v0.27.0 binaries, on Qwen3.6-35B-A3B (int4 bundle for the test binary, the GGUF for
  serve), `-ctx 32768`, 56 cache slots, 1,024-row passes, in a cold prefill that runs unprofiled.
- Gate cells: 3 differing cells in 966 that ran to a verdict (2 in 617 at night, 1 in 349 in the control), about 1 in
  320. All three are waited cells; 308 overlap cells are clean. One of the three is in a process that never had the
  overlap on.
- Each differing cell has its own logits hash, and the cells before it in the same process, with the same input, are
  identical. So this is not a second deterministic result.
- The three differing gate cells are the 11th, 10th and 11th cell of their process, 85 to 96 s after the process
  started. The served one is in the first request after the load.
- The served cell's first prefill had the overlap on and nothing before it in the process.
- Job A ran 1,200 cells in the same regime with none differing. It drains both streams twice in every expert-major run
  and reads memory back to the host.
- No GPU error report was found in the kernel log that could be read.

What this rules out:

- **The overlap as a necessary cause** (the control).
- **A decode-only cause for the served result**: the difference is already in r1's routing counts.
- **A cache slot left wrong by an earlier overlap cell, as the general cause**: the served cell has no earlier cell, and
  the control has no overlap cell at all. Inference, for gate process 1 as well: at 2,048 tokens every one of a layer's
  56 slots is refilled in every run (job A compares 56 slots a run), so a slot cannot survive a whole waited cell.

What it does not rule out, with the reading marked as inference:

- **Whether the overlap makes it more or less likely.** 0 of 308 overlap cells against 3 of 658 waited cells is what
  chance gives about one time in three if the rate is the same (inference from the counts).
- **A timing-dependent defect in the unprofiled prefill, outside the overlap.** Job A's clean 1,200 cells would be a
  1-in-40 event at the gate cells' rate, so its drains probably hide the defect, which fits a race and not a wrong
  kernel (inference). The clustering at the 10th and 11th cell is unexplained; it may be chance (about 1 in 100 by a
  rough count made after seeing it) or a process-age effect such as a collection cycle on the host.
- **The card or the driver.** Every run here is on one RTX 2070 SUPER with driver 620.70.06. Job A's count argues
  against errors that arrive at a steady rate regardless of the code, weakly.
- **Which change it came with.** The first wrong results are from 2026-12-09, the day the batched router, the folded
  attention at every depth and the four-row expert kernel merged. The task ledger says the two results of that day were
  on a build without the four-row kernel. Nothing here says whether a build before those changes, or v0.26, does it.
- **Other models and other pass widths.** Only this model in the 1,024-row regime has been soaked. The 21 cells run at
  512 rows on 2026-12-11 are too few to say anything.

What this record supports about v0.27.0 as shipped: on this model and card, a cold 2,048-token CUDA prefill gives a
wrong result about once in 320 times, and a cold 16,375-token served prefill did once in 27; the upload overlap is not
the cause, so its "known gap" is misattributed; and the 490 clean cells of the PF5b record, at this rate, would be
clean about one time in five. The tag's test binary can switch three more levers off in one process
(`-decomp.off fold,depth,route`), which is the cheapest next control; none was run here.

## Second control, 2026-12-12: are the folded attention or the batched router needed? (registered before its first cell)

- **Question.** With the overlap never on and three more levers off in every cell, does the shipped test binary still
  produce a cold 2,048-token prefill whose logits differ? The levers are the ones the tag's binary can switch off in one
  process: `-decomp.off fold,depth,route` (the query-head-folded attention kernels, their use below the single-launch
  bound, and the batched MoE router).
- **Instrument.** The first control's loop with that flag added: `run-soak.sh D`. No new code. Each cell is held to the
  process's first cell's logits hash; the three levers are bit-identical, so that hash is expected to be
  `19a448a385cf36a5`, and the result says so if it is not. The run checks that the flags took: each process's banner must
  print `off="fold,depth,route"`, and no cell may take under 7.0 s (a waited cell with the levers on takes 6.05 s; the
  per-row router alone added about 4 s when it was measured). Either check failing stops the control.
- **Regime.** As the first control: at most 400 MiB of the card in use at the start, 1,024-row passes.
- **Count.** Up to 32 processes of 20 graded cells, and no new process after 6,000 s, so the run is under 110 minutes by
  day under the exclusive timing lock. A cell with the levers off is slower, so the budget is expected to end it near
  21 processes (420 cells); the result gives the count that ran.
- **Rule.** Stop at the first differing cell. **A differing cell:** none of the three levers is needed; the defect is in
  what remains. **A clean run:** suggestive that one of the three is involved, not proof. At the gate cells' rate so far
  (3 in 966, 1 in 322), a clean run has a 27% chance at 420 cells and 14% at 640; if the defect arrives per second of
  prefill and not per cell, the slower cells make a clean run less likely than that. **A broken process or a failed
  check:** nothing is concluded.

**Correction to the cell ordinals above.** A gate process runs two unprofiled reference prefills, then two traced ones,
then its 20 graded cells. The differing cells of gate processes 1 and 10 and of the first control's process 18 are the
9th, 8th and 9th graded cell, which is the 13th, 12th and 13th prefill of the process, not the 11th, 10th and 11th.

## Second control result, 2026-12-12

06:50 to 08:07 PST, `run-soak.sh D`, by day under the exclusive timing lock; 382 MiB of the card in use at the start;
every process planned 1,024-row passes and 56 slots. The flags took: all 18 banners print `off="fold,depth,route"`,
every cell took 10.06 to 10.15 s against 6.05 s with the levers on, and the reference hash is `19a448a385cf36a5` in
every process, as expected (`control-2026-12-12/control-d-run.log`).

**A waited cell differs with the overlap never on and the three levers off.** Processes 1 to 17 are clean (340 cells).
Process 18 stopped at pair 7's first cell, its 13th graded cell, with logits `51350a38cc76aef9`
(`control-2026-12-12/D-waited-018.log`). 352 cells had the reference logits before it. The control stopped there.

By the rule: none of the folded attention kernels, their use below the bound, or the batched router is needed for a
wrong result. The defect is in what remains, or outside goinfer.

**Counts so far, gate cells on the unpatched v0.27.0 test binary:** 4 differing in 1,319 (2 in 617, 1 in 349, 1 in 353),
about 1 in 330, all four in cells that took the waited upload. The differing cells are the 9th, 8th, 9th and 13th
graded cell of their process, so the clustering noted above is weaker than it looked.

**What remains.** In a cell of the second control the prefill still runs: the expert-major MoE path with its grouped
expert kernels (the four-row kernel has no switch in the tag's test), the per-row router, the waited expert uploads, the
exact attention and the weight GEMVs, on one card and one driver. The tag reads one more switch from the environment,
`GOINFER_CUDA_MOE_EXPERT_MAJOR`, which was not used here.

**What a check on v0.26.0 would need.** That tag's `TestPrefillDecomp` has no loop and no logits hash: it runs one
unprofiled pass a depth and then profiled runs, whose stream drains may hide a timing defect. So there is no cell on
that tag that can be looped and hashed without new code. `PrefillLast`, `Reset`, the serve-like load and the seeded
embeddings are all there, so a loop is one new test file in a v0.26.0 tree and no product change. Its bundle format is
version 18 against the tag's 19, so the 35B has to load from its GGUF or a bundle built by that tag, and its plan (pass
width, slots) has to be read from its own banner before any count. A cold 2,048-token prefill took 12.46 s on the tree
of 2026-12-08 (the PF0 record), so about 990 cells, the count at which a clean run has a 5% chance at 1 in 330, is about
3.5 hours. Not run.

## Qualification, 2026-12-12: job A's clean count has two readings

The list above says job A's 1,200 clean cells would be a 1-in-40 event at the gate cells' rate, "so its drains probably
hide the defect". That used the pooled rate. Job A's graded cells are all overlap cells: the stress loop takes two waited
prefills as its reference and then runs every cell with the overlap on. On the unpatched binary, 0 of 308 overlap gate
cells differ, and all four differing gate cells are among 1,011 waited ones (1 in 250). So there are two readings of job
A, and the runs so far do not separate them:

- **The drains hide it.** Then the patch's stream drains are what kept 1,200 cells clean.
- **Overlap gate cells go wrong less often, drains or no drains.** Then job A is what the unpatched overlap cells
  already show. All four differing cells being waited ones is a 1-in-3 event if both arms share one rate (1,011 of
  1,319 cells are waited), and a 1-in-40 event if job A's 1,200 are counted as overlap cells too.

Against the second reading taken alone: the served cell's wrong cold 16,375-token prefill had the overlap on.

A run that would separate them, not made: the patched binary with the overlap off (`-decomp.off dma`) and
`-decomp.runhash`, so every cell is a waited one and each expert-major run still ends with a drain of the compute
stream. A differing cell there says the drains do not hide it, and the per-run hash names the first run and layer that
differ. About 760 clean cells there (a 5% chance at 1 in 250) would support a missing wait in the waited path.

## Third control, 2026-12-12: do the drains hide it? (registered before its first cell; run at the maintainer's word)

- **Question.** In waited cells, with the compute stream drained at the end of every expert-major run, does a cold
  2,048-token prefill still give different logits? This is the run the qualification above describes.
- **Instrument.** Job A's binary (the tag plus the patch, sha256 `e4526bff6dd3…`), `run-soak.sh E`:
  `-decomp.off dma -decomp.stress 120 -decomp.runhash`. Every graded cell takes the waited upload and is held to the
  logits of two reference prefills in the same process; after each run the patch drains the compute stream and hashes
  every residual row, so a differing cell names its first differing run and layer. The slot verifier is not used: it
  runs only with the overlap on. No new code. The run checks that the banner prints `off="dma"` and 1,024-row passes
  and that no cell takes under 5.5 s (an overlap cell takes 4.84 s); either failing stops it. Started only with at most
  400 MiB of the card in use.
- **Count.** Up to 8 processes of 120 cells, 960 cells, and no new process after 6,300 s: about 112 minutes by day under
  the exclusive timing lock, at an expected 6.6 s a cell.
- **Rule.** It stops after the first process that holds a differing cell. **A differing cell:** the drains do not hide
  the defect, so job A's clean count is about its overlap cells, and the per-run report is kept for whoever looks for
  the cause. **960 clean cells:** a 2% chance at the waited cells' rate (4 in 1,011) and 5% at the pooled one (4 in
  1,319), so it would support a wait that is missing in the waited path and that the drain supplies. **A broken process
  or a failed check:** nothing is concluded.

## Third control result, 2026-12-12

08:32 to 09:24 PST, `run-soak.sh E`, by day under the exclusive timing lock; 382 MiB of the card in use at the start;
1,024-row passes, 56 slots, banner `off="dma"`, reference logits `19a448a385cf36a5` in all four processes
(`control-2026-12-12/control-e-run.log`; the fourth process's log is `control-2026-12-12/E-block4.log.gz`).

**Four waited cells differ, with a drain at the end of every run.** Processes 1 to 3 are clean (360 cells). Process 4
has 4 differing cells in 120: cells 45 and 46, and cells 102 and 103. The control stopped after that process, as
registered: 480 cells, 4 differing, in two events of two consecutive cells.

By the rule: the drains do not hide the defect. Job A's 1,200 clean cells are about its overlap cells, not about its
drains, and the earlier inference that the defect is hidden by draining the streams is withdrawn.

What the per-run report shows (facts from the log):

- **Both events are the same event.** Cells 45 and 102 have the same wrong logits, `615e1f55378915e3`; cells 46 and 103
  have the same wrong logits, `ba3a957083d153bb`. The four differing gate cells of the unpatched binary each had a hash
  of their own, but their cells alternate two arms, so their cache state at the cell differs.
- **It starts in layer 9's expert-major run.** In cells 45 and 102 the first differing run is layer 9 in the second
  1,024-row pass: 4 rows differ (643, 657, 753, 892). In cells 46 and 103 it is layer 9 in the first pass: 3 rows
  differ (476, 753, 981). Every run before it has the reference hash in every row.
- **Expert 22 is in every differing row, in all four cells.** In cells 45 and 102 it was admitted in that run as a miss
  (admit 176 of 200), into a slot whose user before was expert 214, 56 admits earlier; it serves 20 rows there and 4
  differ. In the next cell the same expert is a hit in the same slot (slot 44, then slot 18) and its rows differ again;
  the cell after that is identical. No other expert is in every differing row.
- **The differing cells are the four fastest of the 480:** 6.056, 6.056, 6.090 and 6.092 s, against 6.117 to 6.168 s for
  all 476 identical cells.

What that supports (inference): the wrong result is a slot of layer 9's cache that holds something other than expert
22's stack after a waited upload, stays that way until the slot is reused, and is the same wrong content both times. A
flipped bit in the card's memory or a copy caught halfway would not give the same logits twice, so the card as a random
source is less likely than it was, and a copy that is skipped or addressed wrongly is more likely. The shorter cell
time fits a skipped copy, and it fits a cell that routes differently after its first wrong row; the log does not
separate those. Job A's verifier compared slots only in overlap cells, so it never looked at a slot after a waited
upload. Why only 4 of expert 22's 20 rows differ is not explained.

Totals for waited cells: 8 differing in 1,491 (4 in 1,011 on the unpatched binary, 4 in 480 here), in 6 events.

## The v0.26.0 control (registered before its first cell; not queued when this was written)

**Not run (2026-12-12 19:32 PST, the maintainer's decision).** Its two jobs were queued for the night of 2026-12-12
and removed from the queue before they started. On a box that still gives a wrong prefill at about the earlier rate
(see "Memory-speed test result"), a v0.26.0 result cannot tell v0.26.0 from v0.27.0. The registration below stands
and the preparation is kept (`v026-prep/`, the loop's source, `run-soak.sh F`) for when the box is trusted again.

- **Question.** Does v0.26.0 give a cold 2,048-token prefill whose logits differ, in the same regime? That says whether
  the defect is a regression between the two tags or older.
- **Instrument.** `run-soak.sh F`. v0.26.0's `TestPrefillDecomp` has no loop and no hash, so the cell is one new test
  file, `pt2_waited_loop_test.go.txt` here (sha256 `4364457c1a6a…`; copied into `backend/cuda` of a v0.26.0 tree as
  a `_test.go` file, never pushed), built with `go test -c -tags 'cuda goinfer_testhooks'` into a binary of sha256
  `ab22af2e815e…` (aikit v1.82.0). It loads the q4_k_m GGUF as serve does with `-moe-cache-experts -ctx 32768`, takes
  one reference prefill of `TestPrefillDecomp`'s seeded rows, and holds each following cold prefill to its logits hash.
  No product file is changed. That tag's prefill has no upload overlap, so every cell is a waited one.
- **Preparation, 2026-12-12 by day** (`v026-prep/`): the build loads the 35B in 31 s and plans the same regime, 1,024-row
  passes and 56 slots; its reference logits are `19a448a385cf36a5`, the same as v0.27.0's; 3 of 3 cells identical at
  12.35 s a cell (`sample-gguf.log`); a planted red, the last cell's rows built from another seed, fails as it should
  (`plant-red.log`: `a54d37238376af62`, rc=1).
- **Count.** Two jobs of 500 cells, about 105 minutes each at 12.4 s a cell. Each job is one process and stops at its
  first differing cell.
- **Rule.** **A differing cell:** v0.26.0 does it too, so it is not a regression of v0.27.0; the card and the driver stay
  possible. **1,000 clean cells:** at the waited cells' rate on v0.27.0 (8 in 1,491) that has a chance under 1%, so the
  defect came in between the tags. A v0.26.0 cell takes twice as long, so if the defect arrives per second and not per
  cell a clean run is stronger still. **A broken process, or a plan other than 1,024-row passes and 56 slots:** nothing
  is concluded.

## The expert-major-off control: sampled, and not registered

The proposal was the tag's waited loop with `GOINFER_CUDA_MOE_EXPERT_MAJOR=0`, 800 cells in 170 minutes at an assumed
12 s a cell. The switch takes, and a cell then takes **36.9 s** (`v026-prep/expert-major-off-sample.log`: 9 cells, all
identical, before the sample's 9-minute timeout). 800 cells would be 8.2 hours; 170 minutes holds about 270 cells, and
a clean 270 has a 23% chance at the waited cells' rate. The third control has also put the defect inside the
expert-major path's slot cache, so a clean run with that path off is the expected result. It is not registered here.

## Fourth control, 2026-12-12: is the slot wrong, and which bytes? (registered before its first cell; run at the maintainer's word)

- **Question.** When a waited cell differs, does a cache slot hold bytes other than its expert's source, and if so which
  bytes, whose, and do they stay?
- **Instrument.** `run-soak.sh G`: the third control's loop with `-decomp.dmaverify`, on the tag plus
  `pt2-soak-instrument-v2.patch` (replaced in this folder by `pt2-soak-instrument-v4.patch` (which contains v3), which contains it; sha256 `37c94aec9516…`; test hooks only, never pushed as code; binary sha256
  `a693ee500f4a…`). The patch adds two things to the first one. The slot check, which ran only after overlap uploads,
  now also runs after waited ones: at the end of each run for the slots still resident, and for every slot just before
  a waited upload overwrites it, so no upload escapes by being evicted. And a slot that differs is described: how many
  bytes, in which runs of bytes, whether the span equals another expert's source or occurs elsewhere in the stack, and
  whether a second readback still differs.
- **Planted red** (`plant-red-v2.log`): 64 bytes of one slot overwritten after its waited upload. The check names the
  layer, slot and expert and the 63 differing bytes, and the cell differs in 3 rows of that layer's run, the same shape
  as the differing cells of the third control. A first version of the check, at the run's end only, missed the same
  plant because the slot was evicted later in its run; that is why the overwrite-time check was added.
- **Count.** Up to 16 processes of 60 cells at about 10.0 s a cell, no new process after 9,600 s: at most about 2 h 45
  min by day under the exclusive timing lock. It stops after the first process with a differing cell or a slot mismatch.
- **Outcomes.** **A slot mismatch with a differing cell:** the upload path left wrong bytes; the detail says which.
  **A differing cell and no mismatch:** the slots hold their sources, so the wrong rows come from the kernels or their
  scratch, not from the cache. **Clean:** the check's readbacks may hide it; nothing is concluded beyond the count.

## Fourth control result, 2026-12-12

09:56 to 11:00 PST, `run-soak.sh G`, by day under the exclusive timing lock; 382 MiB in use at the start; 1,024-row
passes, 56 slots, `off="dma"`, reference logits `19a448a385cf36a5` in all six processes
(`control-2026-12-12/control-g-run.log`; the sixth process's log is `control-2026-12-12/G-block6.log.gz`).

**A differing cell, and a slot that does not hold its source.** Processes 1 to 5 are clean (300 cells, 886,620 slots
compared a process). In process 6, cell 20 differs (`4b93101331e135a8`); cells 19 and 21 are identical. The control
stopped after that process: 360 cells, 1 differing.

What the check reports for that cell (facts from the log):

- **One bit.** Layer 33, slot 12, expert 108, the gate-and-up weight stack: 1 byte of 1,048,576 differs from the source,
  at byte 212,568 of the slot: the card holds `9a`, the source holds `8a`. Every other byte of that stack, the scales,
  and the down stack are equal.
- **It is in the card's memory, not in the readback:** a second readback gives the same byte. The check found it twice,
  at the end of the run and again just before the slot was overwritten.
- **It was a fresh waited upload.** Expert 108 was a miss in that run (admit 172 of 188). The first differing run of the
  cell is that layer's run; 10 rows differ, and expert 108 is in all 10 (it serves 133 rows).
- Over the six processes about 5.3 million slot comparisons found no other difference.

What that supports (inference):

- The wrong results are single flipped weight bits in a cache slot. One int4 weight changes, so only the rows whose
  activation at that column survives quantization differ: 3 or 4 rows in the third control, 10 here, 3 for the 64
  planted bytes.
- goinfer's waited upload is a synchronous copy between two context synchronizations. A wrong address, a wrong length,
  a skipped copy or a copy caught halfway each leave a span of wrong bytes, not one bit. So the upload logic is an
  unlikely cause. A stray write from a kernel is not excluded by this, but none writes single bits.
- The third control's two events had the same wrong logits with the same expert in two different slots (44, then 18).
  If those were also one flipped bit, the flip followed the data or its place in host memory, not a place on the card:
  that fits a read of host memory, or a data-dependent error on the way, better than a bad cell of the card's memory.
  Neither machine memory nor the card's has error correction, and the kernel log shows no machine-check, bus or driver
  error report for today (PCIe replay count 0).
- v0.26.0 runs the same copies, so tonight's v0.26.0 jobs now also test this: a differing cell there fits hardware.

## A bare transfer test, 2026-12-12: clean, and what that does and does not clear

11:04 to 11:44 PST, under the exclusive timing lock (`bare-transfer-2026-12-12/xfer1.log`; the test is
`pt2_transfer_test.go` in `pt2-soak-instrument-v4.patch` (which contains v3)). No model logic: 1 MiB chunks of a 16 GiB page-locked host
buffer, filled with real bytes of the 35B's bundle (from 1 GiB into the file), are uploaded 32 at a time with the same
`UploadBatch` call to random places in a 3,584 MiB device buffer, read back, and compared.

**9,707 GiB (9.48 TiB) uploaded and compared in 2,400 s, 0 mismatches.** Each source chunk was uploaded about 590 times.

What it shows: over those 16 GiB of host pages and that device buffer, nothing flips a bit at 1 in 200 uploads or
more. What it does not show: the soaks moved about 6.3 TiB (fourth control) and 8.4 TiB (third) of expert bytes for 1
and 2 events, about one event in 5 TiB, so a clean 9.5 TiB has a chance near 15% even if the bare path flips bits at
the soaks' rate. And if the cause is a place in host memory, only a process whose pinned pages include that place can
see it: this test held 16 GiB pinned (the box had about 44 GB available; a soak process pins about 18 GiB and peaks
near 37 GiB resident), on whatever physical pages it was given. **A clean run at this footprint does not clear host
memory, the transfer or the card.** It also ran no kernels beside the copies, which a soak does.

## What the box and the earlier records say (read only)

- **No error reporting for memory on this box:** the kernel's EDAC core is loaded with no memory controller registered,
  `HardwareCorrupted` is 0 kB, and the kernel log since the boot of 2026-12-03 has no machine-check or EDAC error line.
  Board MSI X570-A PRO, firmware H.R4 (08/13/2026), 64 GB in four DIMM entries; their speed and voltage need root.
- **Two things changed nine and eight days before the first wrong result.** The CPU: a Ryzen 7 3700X until 2026-11-30,
  a Ryzen 9 5900XT since that evening's boot (`docs/benchmarks.md`, the rig table). The driver: 595.112.07 in the gate
  records of 2026-11-21 and 2026-11-28, 620.70.06 from the records of 2026-12-01 on.
- **Before 2026-11-30 no record holds a 35B CUDA prefill to a logits hash.** The hash in `TestPrefillDecomp` and
  `-decomp.pairs` were added on 2026-12-09. What exists before is decode-token and served-text identity on short
  prompts: about 150 to 170 comparisons, most of them `TestPagerDeterminism` passes (five 48-token greedy runs of a
  23-token prompt, twice, in two arms, by the test's code), all identical apart from a prefix-reuse bug of 2026-09-02
  that was fixed.
- **Between 2026-11-30 and the first wrong result:** about 30 served pairs (2026-12-08) and under 80 hashed prefill cells
  on 2026-12-09 itself, all identical.
- **What that does and does not show:** at 1 in 320 a clean 160 cells happens about 60% of the time, and a 48-token
  greedy text is a weaker detector than a logits hash, so the records neither show that the old CPU and driver were
  clean nor that the defect is new. 2026-12-09 is the first day enough hashed cells ran to see one.

## Fifth control, 2026-12-12: does the flip follow the host memory, the card, or neither? (registered before its first cell; run at the maintainer's word to find the cause)

- **Instrument.** `run-soak.sh H`: the fourth control on the tag plus `pt2-soak-instrument-v4.patch` (which contains v3) (sha256
  `774920d4f6ab…`; binary sha256 `9bd8421d6826…`). At a slot mismatch in the weights, in the process where it happened, the
  patch uploads the same expert again and reads it back, 1,000 times each: from its place in the pinned source to the
  same slot; to another place on the card; from a page-locked copy of its bytes elsewhere in host memory to the same
  slot; from a pageable copy to the same slot; and the first arm again.
- **Planted red** (`plant-red-v3.log`): the planted 64 bytes are named and the probe runs; every arm reads 0, as it
  should for a plant that is not a property of the memory.
- **Count.** As the fourth control: up to 16 processes of 60 cells, no new process after 9,600 s, by day under the
  exclusive timing lock; it stops after the first process with a mismatch.
- **Outcomes.** **Flips from the pinned source to either card place, none from the copies:** the place in host memory,
  as the card reads it. **Flips only into the same slot, from any source:** that place on the card. **Flips in every
  arm:** the data pattern or the transfer. **No flips in 5,000 uploads:** the event is not a standing property of that
  memory or that data at 1 in 1,000 or more; a transient remains. **No event in the run:** nothing is concluded.

## Fifth control result, 2026-12-12

11:47 to 12:30 PST, `run-soak.sh H`, by day under the exclusive timing lock; 382 MiB in use at the start; 1,024-row
passes, 56 slots (`control-2026-12-12/control-h-run.log`; the fourth process's log is
`control-2026-12-12/H-block4.log.gz`). Processes 1 to 3 are clean (180 cells). In process 4, cell 46 differs
(`4a1806e98888cdca`, one row of layer 4's run) and the slot check names one slot. 240 cells, 1 differing.

- **One bit again:** layer 4, slot 52, expert 215, the down weight stack: 1 byte of 524,288 differs, at byte 269,912 of
  the slot: the card holds `b4`, the source holds `a4`. A second readback agrees.
- **The same place in a page and the same bit as the fourth control's event.** There: byte 212,568, `8a` read as `9a`.
  Here: byte 269,912, `a4` read as `b4`. Both are bit 4 of a byte going from 0 to 1, and both bytes sit at offset 3,672
  of a 4 KiB page (212,568 = 51 x 4,096 + 3,672; 269,912 = 65 x 4,096 + 3,672), in the slot and in the source stack
  alike, because both are page-aligned. The two events are in different processes, layers, experts, stacks and slots.
  By chance two flips agree in page offset and bit once in about 33,000.
- **The probe: 0 wrong readbacks in 5,000 uploads** of that expert straight after the event: 2,000 from its place in
  the pinned source to the same slot, 1,000 to another place on the card, 1,000 from a page-locked copy and 1,000 from
  a pageable copy to the same slot.

What that supports (inference):

- The flips are not random: something with a 4 KiB page's alignment has one weak bit. Candidates are one physical page
  of host memory that the card reads through, or one physical page of the card's memory. A flip that goes with the
  data's content is excluded (different data both times), and so is goinfer's logic, which has nothing page-shaped at
  that offset.
- The third control's two events (the same expert, the same wrong logits, slots 44 and 18) favour the host page: the
  expert's source bytes stay on the same host pages for the life of the process, while the slot changed. A page of the
  card's memory would give the same slot twice.
- Against a host page as a standing fault: 2,000 more reads of the same source bytes gave no flip, where the third
  control's process had 2 in about 120 uploads of its expert. So if it is that page, the misread depends on conditions
  the probe does not reproduce (its uploads are back to back, with no kernels between).
- The counts fit one page: an event needs the weak page to be among the process's pinned expert pages (about 18 GiB of
  64) and to hold a 0 at that bit. 3 of the 14 long processes of the third, fourth and fifth controls had events (21%),
  and each of those had about one event per 60 cells.

Not shown: which memory. That needs either a process that keeps running after its first event, to see whether repeats
hit the same source byte in different slots (next), or a memory test of the machine, which is the maintainer's to run.

## Sixth control, 2026-12-12: do repeats in one process hit the same source byte? (registered before its first cell; run at the maintainer's word to find the cause)

- **Instrument.** `run-soak.sh I`: the fifth control on the tag plus `pt2-soak-instrument-v4.patch` (sha256
  `235ce4cc2f11…`; binary sha256 `3e1bd02ba378…`). Two additions: a process whose first 60 cells hold an event goes on in the
  same process to 480 cells, and every event prints the host address of the source byte and the device address of the
  slot byte. Planted red: `plant-red-v4.log` (the plant is named, the addresses print, the process goes on).
- **Count.** Up to 12 processes of 60 cells, no new process after 7,200 s; a process with an event runs to 480 cells
  (about 80 minutes). By day under the exclusive timing lock; latest finish about 3 h 25 min after the start.
- **Outcomes, for a process with two or more events.** **The same source byte (same host address) in different
  slots:** the page of host memory under that byte, as the card reads it. **The same device address with different
  experts:** that page of the card's memory. **Different host and device addresses, all at page offset 3,672 and bit
  4:** neither a fixed host page nor a fixed card page; something else with a page's alignment in the transfer. **One
  event only, or none:** nothing is added.

## Sixth control result, 2026-12-12: stopped for the reboot, no event

12:36 to 14:00 PST, `run-soak.sh I` (`control-2026-12-12/control-i-run.log`). Seven processes of 60 cells were clean and
the eighth had 45 clean cells when the run was stopped by hand, at the maintainer's word, so that he could reboot to
turn the memory profile off. **465 cells, no differing cell, no slot mismatch,** so no address was printed and the
question of repeats in one process is not answered. The count joins the rate below.

## The memory-speed test (registered before its first cell; to run after the maintainer turns the memory profile off)

- **What was learned first, by the maintainer with root (2026-12-12):** the firmware's memory profile (DOCP) is on. Four
  dual-rank 16 GiB sticks (F4-3600C19-16GVRB), two a channel, run at 3,600 MT/s. No memory, machine-check or bus error
  is reported, and the card's PCIe link is Gen3 x16 with clean error counters. The CPU, and with it the memory
  controller, changed on 2026-11-30.
- **Question.** With the profile off (2,133 MT/s) and nothing else changed, does the same loop still give a differing
  cell?
- **Instrument.** `run-soak.sh J`: the third control's loop and binary, unchanged (the tag plus the first patch, sha256
  `e4526bff6dd3…`; waited cells, a drain and a residual hash after every run; 6.1 s a cell). Same model file, same
  1,024-row regime, at most 400 MiB of the card in use at the start, exclusive timing lock.
- **Count.** 8 processes of 120 cells, 960 cells, about 105 minutes. It stops after the first process with a differing
  cell.
- **The rate it is held against.** At 3,600 MT/s the waited-cell loops of 2026-12-11 and 12 gave 8 events in 2,556
  cells (the unpatched binary 4 in 1,011; the third control 2 events in 480; the fourth 1 in 360; the fifth 1 in 240;
  the sixth none in 465), about 1 in 320.
- **Outcomes.** **960 clean cells:** a 5% chance if the rate were unchanged, so it supports the memory speed as the
  cause; it is not proof, and the step back up (2,933, then 3,200) is what would show where it breaks. **A differing
  cell:** turning the profile off is not enough; the sticks or the board are next (two sticks at a time).
  **The record of the run states the memory speed the box booted with, as the maintainer reports it,** because nothing
  readable without root shows it.

## Amendment to the memory-speed test, 2026-12-12 18:05 PST, before any cell

The test above was registered for "the profile off (2,133 MT/s) and nothing else changed". That is not the condition
on the box, so the test is amended before its first cell.

- **The condition, as the maintainer reports it** (nothing readable without root shows it): the box was rebooted twice
  (boots at 14:18 and 16:18 PST). The memory profile is still on and the memory still runs at 3,600 MT/s on all four
  sticks. What changed is the Infinity Fabric clock: it was on Auto and is now set by hand to 1,800 MHz, 1:1 with the
  memory. A memory check he ran after the change found no errors. Not known here, and not claimed: what Auto had
  chosen, which memory check ran and for how long, and whether any voltage or timing changed.
- **The test is otherwise unchanged:** `run-soak.sh J`, the third control's loop and binary, 960 cells in 8 processes
  of 120, stopping after the first process with a differing cell; the same model file and 1,024-row regime, at most
  400 MiB of the card in use at the start (the run refuses to start otherwise), exclusive timing lock. It is held
  against the same rate: 8 events in 2,556 waited cells at 3,600 MT/s with the fabric clock on Auto, about 1 in 320.
- **Outcomes under this condition.**
  - **960 clean cells:** a 5% chance if the rate were unchanged. It would support the fabric clock setting as what
    removed the flips. It would not prove it: the memory speed in use when the bits flipped is unchanged, only one
    setting differs, the reboots also gave the box fresh physical pages, and the events came in about one process in
    five, so 8 clean processes happen about one time in six by that count alone. A second clean count on another day,
    and tonight's 1,000 v0.26.0 cells under the same setting, are what would add to it.
  - **A differing cell:** the fabric clock setting did not remove the fault. The memory speed and the sticks
    themselves are then next (the profile off, then two sticks at a time), which are the maintainer's to change.
- **A clean memory check does not stand in for this loop.** The fault showed about once in 5 TiB of copies made by the
  card from page-locked memory, and 2,000 back-to-back re-reads of the same bytes straight after an event were clean;
  a tester that passes says little about that access pattern.

## Second amendment, 2026-12-12 18:22 PST, before any counted cell: the slot count is pinned

The loop was started at 18:18 PST with 353 MiB of the card in use (the desktop's on-screen keyboard, 84 MiB on this
boot, had been quit at the maintainer's word; on 2026-12-11 and 12 the card read 382 MiB). With that much more free,
the loader took 58 slots and planned 512-row passes, which is not the registered regime. The run was stopped by hand
before its first graded cell; nothing is counted from it.

`run-soak.sh J` now passes the test's own `-decomp.slots 56`, and its banner check requires 1,024-row passes and 56
slots. A three-cell check with that flag (`control-2026-12-12/regime-check-slots56.log`) planned
`passRows=1024 cacheSlots=56`, gave the reference logits `19a448a385cf36a5`, and ran 6.15 s a cell. Nothing else in
the amended test changes. The pin makes the slot count a request and not a cap found at load; the cells then run the
same passes over the same 56 slots as every control above.

## Memory-speed test result, 2026-12-12: a wrong prefill under the hand-set fabric clock

Run 18:20 to 19:13 PST under the exclusive timing lock; every process printed `passRows=1024 cacheSlots=56 off="dma"`;
353 MiB of the card in use at each start; load 1.8 to 3.4; 60 GB available; logs `control-2026-12-12/control-j.log`
and `control-j-block4.log`.

| process | result |
|---|---|
| 1, 2, 3 | 120 of 120 cells identical each |
| 4 | **stopped before its first graded cell: its two reference prefills differ** (`e9421d8b1b4875b8`, then the reference `19a448a385cf36a5`) |
| 5 | 120 of 120 cells identical |
| 6 | stopped by hand seconds after its start, no cell |

**Reading: the differing-cell outcome.** A cold 2,048-token prefill gave wrong logits with the memory at 3,600 MT/s and
the fabric clock set by hand to 1,800 MHz. Setting the fabric clock did not remove the fault.

- The wrong prefill was the first prefill of its process, one of the two reference runs each process makes before
  its graded cells. The second run of that process gave the reference logits every other process gave, so the first
  was the wrong one. Counting reference runs with cells, this run made 490 waited prefills and 1 was wrong; at the
  earlier rate (about 1 in 320) 1.5 were expected. The count does not show a rate change in either direction.
- This binary carries no slot check, so the byte and its page offset are not known for this event. Whether it is the
  same bit as the fifth control's two events (bit 4 at page offset 3,672) is not shown.
- The run script did not class a differing reference pair as a differing cell: it logged the process as broken and
  started the next. The loop was stopped by hand at 19:13 PST, when that was read, under the registered rule (stop
  after the first process with a wrong prefill). Process 5's 120 clean cells ran in between and are reported, not
  discarded.
- A memory check that found no errors and this result do not conflict: see the amendment above.

Next, and not this session's to change: the memory profile off (2,133 MT/s), which is the test first registered
above, then two sticks at a time. The two v0.26.0 jobs queued for this night were removed at the maintainer's
decision (see "The v0.26.0 control").

## The memory-speed test at 2,133 MT/s, 2026-12-12 19:47 PST, before any cell

- **The condition is now the test's first registration** ("The memory-speed test", above): the memory profile off.
  The maintainer turned it off at about 19:38 to 19:40 PST; the firmware's save dialog, as he showed it, read
  "A-XMP: [Profile 1]->[Disabled]", "DRAM Frequency: [DDR4-3600]->[Auto]", "FCLK Frequency: [1800MHz]->[Auto]", and
  nothing else. Read here at 19:43 PST from udev: all four sticks (F4-3600C19-16GVRB) report
  `MEMORY_DEVICE_n_CONFIGURED_SPEED_MTS=2133`. The fabric clock is on Auto, as the dialog says; its value is not
  readable here without root. The box booted at 19:39:58 PST.
- **The amendment for 3,600 MT/s with the fabric clock at 1,800 MHz** was run and is closed by its result
  ("Memory-speed test result", above).
- **The rate it is held against**, with that run added: 9 events in 3,036 graded waited cells (the 2,556 above, the
  480 graded cells of the last run, and its one wrong reference prefill counted as an event), about 1 in 337. The
  earlier counts did not count reference prefills, so a reference prefill counted now makes the rate slightly high,
  not low. 960 cells and the 16 reference prefills of 8 processes clean: about a 6% chance at that rate.
- **The stop rule, fixed before any cell.** In the last run the script logged a process whose two reference prefills
  differed as a broken process and started the next one. `run-soak.sh` now counts a process whose two reference runs
  differ, or whose reference is not `19a448a385cf36a5`, as a process with a wrong prefill: it reports it, starts no
  new process, and exits 1. Proved before the first cell (`control-2026-12-12/plant-wrongref.log`): the detector on
  the last run's own logs names process 4 and passes process 5, and a planted red (an expected hash no process gives)
  stopped the loop after its first process, with exit 1.
- **Outcomes, as first registered.** **960 clean cells** support the memory speed as the cause; they are not proof,
  and stepping back up (2,933, then 3,200) is what would show where it breaks. **A wrong prefill** (a differing cell
  or a wrong reference): the profile off is not enough, and the sticks or the board are next (two sticks at a time).
  Either way it is one run, on a box under suspicion.

## Memory-speed test result at 2,133 MT/s, 2026-12-12: 960 of 960 cells identical

Run 19:47 to 21:31 PST under the exclusive timing lock, the memory profile off (udev: 2133 configured on all four
sticks), the fabric clock on Auto. Every process printed `passRows=1024 cacheSlots=56 off="dma"` and gave the reference
logits `19a448a385cf36a5`; 353 MiB of the card in use at each start; load 1.4 to 3.0; 60 GB available; no swap. Log
`control-2026-12-12/control-j2133.log`.

| processes | graded cells | differing cells | wrong reference prefills |
|---|---|---|---|
| 8 | 960 | 0 | 0 of 16 |

**Reading: the clean outcome.** 976 waited prefills with none wrong, where the rate at 3,600 MT/s (9 in 3,036, about
1 in 337) gives a clean run of this length about 6% of the time. It supports the memory speed as the cause of the
wrong prefills. It does not prove it:

- It is one run, on a box under suspicion, after a reboot that also gave the process fresh physical pages.
- Under the per-process reading (events came in about one process in five), 8 clean processes happen about one time
  in six.
- Two settings changed together: the memory speed, and the fabric clock, which went from 1,800 MHz set by hand back to
  Auto (its value at 2,133 MT/s is not readable here).

Cells ran 6.17 to 6.23 s, against 6.13 to 6.16 s at 3,600 MT/s: about 1% slower, from host-side work in the cell.

Next, and the maintainer's to choose: a second clean count at 2,133 MT/s on another boot firms this up; stepping the
memory back up (2,933, then 3,200) with the same loop would show where it breaks. Until one of those, a CUDA result on
this box at 3,600 MT/s that hinges on bit identity is open to the same fault.

## Two repeats at 2,133 MT/s, 2026-12-12 21:36 PST, before their first cell

- **What and why:** two more runs of the registered memory-speed loop (`run-soak.sh J`, unchanged: 960 cells each,
  stop at the first wrong prefill, a differing cell or a wrong reference), at the maintainer's word, back to back
  under one exclusive hold of the timing lock. The second does not start after a wrong prefill in the first.
- **Settings:** as the first clean run: the profile off, 2,133 MT/s (udev, read again at 21:34 PST), the fabric clock
  on Auto, and **the same boot** (19:39:58 PST).
- **What they cannot answer:** three clean loops on one boot share one placement of the process's pages in physical
  memory only in part (each process gets its own pages, but from the same boot's free lists). They do not answer
  whether the first clean run owed something to where the pages landed after the reboot. A run on another boot stays
  the open recommendation for that.
- **Outcomes, with the combined count.** At the 3,600 MT/s rate (9 in 3,036, about 1 in 337), 2,880 cells and 48
  reference prefills all clean happen about 0.02% of the time (1 in 6,000; one of the two repeats clean, with the first
  run, 1,952 prefills, about 0.3%). **All three clean:** strong evidence that the memory speed is the cause on this
  boot; the step back up (2,933, then 3,200) is what would show where it breaks. **A wrong prefill in either
  repeat:** 2,133 MT/s is not enough; the sticks or the board are next (two sticks at a time), and the first clean run
  was luck at about the 1-in-18 level it was quoted at.

## Two repeats at 2,133 MT/s, result, 2026-12-13: both clean

Run back to back under one exclusive hold of the timing lock, on the boot of 2026-12-12 19:39:58 PST, the profile
off (udev: 2133 configured on all four sticks), the fabric clock on Auto. Every process printed
`passRows=1024 cacheSlots=56 off="dma"` and gave the reference logits `19a448a385cf36a5`; 353 MiB of the card in use at
each start. Log `control-2026-12-12/control-repeat2.log`.

| run (PST) | processes | graded cells | differing cells | wrong reference prefills | cell time |
|---|---|---|---|---|---|
| first, 19:47 to 21:31 | 8 | 960 | 0 | 0 of 16 | 6.17 to 6.23 s |
| repeat 1, 21:35 to 23:19 | 8 | 960 | 0 | 0 of 16 | 6.17 to 6.22 s |
| repeat 2, 23:19 to 01:03 | 8 | 960 | 0 | 0 of 16 | 6.17 to 6.22 s |
| **at 2,133 MT/s** | **24** | **2,880** | **0** | **0 of 48** | |

**Reading: all three clean.** 2,928 waited prefills with none wrong, where the 3,600 MT/s rate (9 in 3,036, about 1 in
337) gives a clean count this long about 0.02% of the time (1 in 6,000); under the per-process reading (an event in
about one process in five), 24 clean processes about 0.5% of the time. On this boot, the wrong prefills stopped when
the memory speed came down from 3,600 to 2,133 MT/s. That is strong evidence that the memory speed is the cause.

What it does not show:

- **Whether another boot holds.** All three runs share the boot of 19:39:58, so they do not rule out that the clean
  count owes something to how that boot's free memory was laid out. A run on another boot is still the open check.
- **Which setting.** The profile change took the memory speed and the fabric clock together (1,800 MHz set by hand to
  Auto); the run at 3,600 MT/s with the fabric clock at 1,800 MHz set by hand gave a wrong prefill, so the fabric clock
  alone at 3,600 did not fix it.
- **Where it breaks.** Nothing between 2,133 and 3,600 MT/s was run; 2,933 and 3,200 are the steps that would show it.
- **Which part.** Memory speed is a property of the sticks, the CPU's memory controller and the board together; this
  does not separate them.

## The maintainer's decision, 2026-12-13 04:44 PST: the box stays at 2,133 MT/s

Asked how to run the box after the three clean runs (keep 2,133 MT/s and test another boot then 2,933 MT/s; step up
now; or stay at 2,133 MT/s and stop testing), the maintainer chose the last. The memory profile stays off, the memory at
2,133 MT/s with the fabric clock on Auto, and no further memory-speed loop is planned. The open points listed in the
result above (another boot, the speed where it breaks, which part) stay open and are not being pursued.

What follows from it:

- **Timings on this box from before 2026-12-12 19:40 PST were taken at 3,600 MT/s.** A timing comparison across that
  boundary is not like for like, the same as a driver change: a peer or goinfer timing row needs re-measuring at
  2,133 MT/s before it is compared with a new one. Prefill cells in this record ran about 1% slower; CPU-bound work
  will lose more.
- **Bit-identity results at 3,600 MT/s are open to this fault.** A wrong cell measured on this box between the CPU
  change (2026-11-30) and the profile change is not by itself evidence of a goinfer defect.
- **PT2's own question** (does the v0.27.0 upload overlap give wrong prefills?) is answered by the third control and its
  successors: the wrong prefills came with the overlap off and were traced to the host side. The v0.26.0 control stays
  not run.
