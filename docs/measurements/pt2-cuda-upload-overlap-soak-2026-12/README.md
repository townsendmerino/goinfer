# PT2: a night soak of the CUDA upload overlap at v0.27.0

**Status: registered 2026-12-11, before either job started. No result yet.**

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
`~/goinfer-logs/night/runs/<date>/`. The result is added to this record after the run.
