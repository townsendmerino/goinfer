# PT8: Inkling 2's native low-bit experts against re-packed int4, CPU decode (nobara, 2026-12-16)

> **RESULTS OF THE FIRST RUN ARE VOID (2026-12-16 07:45 PST).** The harness ran inside the `decoder` test binary, whose
> `TestMain` sets a soft 8 GiB `GOMEMLIMIT` and forces `debug.FreeOSMemory()` every 3 s (`decoder/suite_main_test.go`:
> `boundSuiteMemory`, `startMemReclaimer`). With a re-packed model's ~14.5 GB of live heap in the process (every cell of
> this run, since both models were loaded in one process) the collector ran without pause, so every figure below,
> both arms at both code points, timed the garbage collector, not the decoder. No CLI has those settings. Found by PT20
> (`docs/measurements/pt20-repacked-int4-cpu-regression-2026-12-16`). Do not quote 2.43, 1.000, 1,866.5, 763.8, 815.2 or
> 813.0 ms/token; the re-measure is registered at the end of this file and its results follow it.

**Registered 2026-12-16 06:18 PST, before the first timed cell.** Results are appended below this registration, which is not
edited after the run starts. Approved by Francis 2026-12-14 about 20:20 PST ("Run it on the CUDA box"); row PT8 in the
notes repo's v0.27.0 follow-up task list; goinfer #1583.

## Question

The v0.27.0 notes ("Known gaps") say an Inkling 2 GGUF with low-bit experts runs on the CPU "about three times slower per
position" with `--native-experts` on than re-packed (`--native-experts=false`), from one unrecorded run. aikit v2.2.4 (PT15,
`docs/measurements/pt15-inkling2-lowbit-cpu-2026-12-15`) has since vectorized those formats. What is the per-token CPU decode
ratio, native ÷ re-packed, at the release and at the tree carrying aikit v2.2.4?

## Code points

- **T0:** tag `v0.27.0` (`3e61316ee`), aikit v2.2.1 (scalar native kernels), built from source.
- **T1:** goinfer #1800's head `0b913769d` (aikit v2.2.4; #1800 was still open at registration, all checks green), i.e.
  `origin/main` `412854613` plus the pin bump.
  **Note added 06:20 PST, before the first timed cell:** #1800 merged as `da08b3bd7` while this registration was being
  pushed; `git diff 0b913769d da08b3bd7` is empty, so T1 is `main` at `da08b3bd7` and the binary built from `0b913769d` is it.

## Instrument

`pt8_bench_test.go.txt` (this folder): an in-process harness dropped into `decoder/` at each code point and built with
`GOWORK=off go test -c -tags pt8` (go.mod's aikit pin, not a local checkout). One process per code point loads the model
twice and holds both: **A** = `NativeExperts: true`, **B** = `NativeExperts: false` (experts re-packed to int4). Both arms
otherwise `Options{Quant: "int4", DirectLoad: true, Backend: "cpu", KVQuant: "auto"}`. `GOMAXPROCS=32` (the machine default
on this 16-core / 32-thread Ryzen 9 5900XT; PT15 used the same). Run by `run.sh` under the exclusive timing lock, Immich's
two containers paused for the run and resumed on exit.

- **Model:** `~/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf` (9,138,716,608 bytes, local NVMe; not `/srv/models`).
- **Prompt:** fixed, `"Once upon a time, there was"` encoded by the GGUF's own tokenizer with BOS, fed one token at a time.
- **Decode:** 16 greedy (argmax) tokens after the prompt, each `forward` call timed; fresh KV cache per cell.
- **Metric:** ms per token = mean of the 16 decode-step times in a cell (prefill reported, not graded).
- **Fit check (done, untimed, 06:14 PST):** both arms load at both code points; the process with both models resident
  peaked at 19.3 GiB `VmHWM`, 0 swap, `MemAvailable` 42 GiB after both loads.

## Order and stopping rule

Per code point: one warmup cell per arm (not graded), then **4 blocks of A B B A**, fixed; no early stop. T0's process runs
first, then T1's. Per block, ratio = mean(A1, A2) ÷ mean(B1, B2); a block is one pair. The reading per code point is the
**median of the 4 block ratios**, with how many blocks have A slower. Before each cell the harness waits (up to 10 min)
for the 1-minute load average to fall to 7.0, since the previous cell's own 32 threads raise it.

## Void rule

A cell is void if, at its start, the 1-minute load average is above **8.0** (half of 16 cores), or `MemAvailable` is below
**2.5 GiB** (the cell loads nothing new: both models are resident, and its KV and scratch are under 0.5 GiB; plus the 2 GB
margin). A void cell is re-run in place in the same order, listed in the record, never averaged.

## Outcomes, for each code point's median ratio R (native ÷ re-packed)

| R | reading for the notes' "about three times slower" |
|---|---|
| 2.5 ≤ R ≤ 3.5, and 4/4 blocks native slower | holds: "about three times" now has a record |
| 2.3 ≤ R < 2.5 or 3.5 < R ≤ 3.7 | ambiguous, parked: report the number, no verdict on the wording |
| R < 2.3 or R > 3.7 | differs: the number goes to Francis |
| 0.95 ≤ R ≤ 1.05 | no measurable per-token cost (a sub-case of "differs") |
| R < 0.95 with 4/4 blocks native faster | native is faster (a sub-case of "differs") |

T0 grades the release's sentence. T1 says whether aikit v2.2.4 changes it: T1 "changes the picture" when its reading falls
in a different row from T0's. Either way the wording of CHANGELOG or release text is Francis's, not this record's.
Also reported, not graded: T1 native ÷ T0 native (two processes in one session, not interleaved), peak `VmHWM`, and
whether each arm's final-logits hash is the same in every cell of its process.

---

# Results (run 2026-12-16 06:18–06:39 PST) — VOID, see the banner at the top

Appended after the run; the registration above is unchanged apart from the T1 note, which was pushed (`518ab1b51`) at
06:18 PST, before the first timed cell at 06:18:11, although its text says 06:20.

## Summary

| code point | native ms/token (median, 8 cells) | re-packed ms/token (median, 8 cells) | native ÷ re-packed, median of 4 blocks | blocks native slower | reading |
|---|---:|---:|---:|---:|---|
| **T0** v0.27.0 (aikit v2.2.1) | **1,866.5** (0.536 tok/s) | **763.8** (1.309 tok/s) | **2.432** (2.406–2.502) | 4/4 | **ambiguous, parked** (2.3 ≤ R < 2.5) |
| **T1** main `da08b3bd7` (aikit v2.2.4) | **815.2** (1.227 tok/s) | **813.0** (1.230 tok/s) | **1.000** (0.989–1.025) | 2/4 | **differs: no measurable per-token cost** |

- **T0 against the notes.** At the release, native experts decode about **2.4 times** slower per token than re-packed int4, not
  "about three times": 2.41–2.50 in every block, with 0.05 of spread between blocks, so the reading sits below the "holds" band
  and in the registered ambiguous band. Per the registration that is a number for Francis, not a verdict on the wording.
  Context, not graded: the 7-token prompt, fed one token at a time, took 2.63× as long native as re-packed at T0 (13.6 s
  against 5.2 s), which is nearer three; the notes say "per position", which a prompt pass also measures.
- **T1 changes the picture.** With aikit v2.2.4 the native experts cost nothing measurable per token on this CPU: 1.000,
  blocks either side of 1 (0.989–1.025). The prompt pass is also level (0.99×). The notes' "Inkling 2's low-bit experts are
  slow on the CPU" gap no longer holds on `main` for this file on this machine; the next release's text is Francis's call.
- **Not graded, two processes in one session (not interleaved):** T1's native arm is 2.29× as fast as T0's (1,866.5 →
  815.2 ms/token), against PT15's 3.17× for the scalar-to-AVX2 change alone (whole-token, in-process, one tree, 8 tokens after a 4-token prompt); this
  run's T0-to-T1 span also carries every other change between the release and `main`. **T1's re-packed arm is 6.4% slower than
  T0's** (763.8 → 813.0 ms/token, every T1 re-packed cell above every T0 one). That is larger than the cross-session drift
  recorded on this box (about 0.7% RMS for peers; 3.6% for goinfer in one sampled cell), but it is a cross-process comparison this run was not designed to settle, so it is an open
  question, not a finding: a goinfer-vs-goinfer A B B A of v0.27.0 against `main` on the re-packed load would answer it.
- Each arm's final logits had the same hash in every cell of its process, warmups included (T0 native `4bd87b80871af9fb`,
  re-packed `e721f4e2bff77708`; T1 native `2eaaa8fd851dd33f`, re-packed `159ec09461acd0ca`). Both arms' hashes changed between
  T0 and T1, so something between the release and `main` changed this model's CPU numerics in both loads; PT15 found the SIMD
  native kernels bit-identical to the scalar ones, so that change is elsewhere. Not investigated here.
- Memory: the re-packed load's own peak was 16.0 GiB `VmHWM` at T0 and 16.1 GiB at T1 (the notes say 16.1 GiB); with both
  models resident the process peaked at 19.2 GiB. No swap in the process at any point.

## Conditions

- 0 void cells. 1-minute load average at cell starts 3.58–7.00 (void above 8.0); gate waits 0–40 s. `MemAvailable` 42.9–43.1
  GiB at every cell start (void below 2.5 GiB). System swap in use 4.1 GiB from before the run, unchanged; process `VmSwap` 0.
- Immich's server and machine-learning containers were paused for the whole run (06:18:11) and resumed by `run.sh`'s exit
  trap (06:38:58); no `immich-go` upload was running.
- This session's processes run at nice 10 (scheduling priority 30); both code points ran under it alike on an otherwise idle
  box. RAM at 2,133 MT/s (DOCP off since 2026-12-12), as for PT15.
- Prompt: 7 tokens `[30774 152102 149878 150038 11 150102 149933]`. Binaries: `GOWORK=off go test -c -tags pt8`, Go 1.27.5,
  `GOAMD64=v1`; T0 links aikit v2.2.1, T1 aikit v2.2.4 (`go version -m`).

## Per block

### T0 (v0.27.0)

- load arm B (NativeExperts=False): 7.1 s, VmHWM after 16021 MiB
- load arm A (NativeExperts=True): 2.7 s, VmHWM after 16021 MiB

| block | A1 native | B1 re-packed | B2 re-packed | A2 native | A mean | B mean | A/B | load1 at cell starts |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1889.2 | 767.6 | 767.7 | 1875.9 | 1882.5 | 767.7 | **2.452** | 6.74 6.91 5.82 6.96 |
| 2 | 1918.6 | 763.8 | 758.9 | 1891.1 | 1904.8 | 761.4 | **2.502** | 7.00 6.76 5.71 6.62 |
| 3 | 1847.9 | 768.5 | 759.1 | 1837.7 | 1842.8 | 763.8 | **2.413** | 6.62 6.74 6.68 6.37 |
| 4 | 1814.8 | 763.8 | 762.6 | 1857.2 | 1836.0 | 763.2 | **2.406** | 6.94 6.87 6.70 6.74 |

- median block ratio native ÷ re-packed: **2.432** (4/4 blocks native slower; range 2.406–2.502) → **ambiguous, parked**
- median ms/token over cells: native **1866.5** (0.536 tok/s, 8 cells), re-packed **763.8** (1.309 tok/s, 8 cells)
- arm A: final-logits hash the same in every cell: `4bd87b80871af9fb`; greedy ids identical across cells
- arm B: final-logits hash the same in every cell: `e721f4e2bff77708`; greedy ids identical across cells
- native and re-packed greedy ids differ (expected to differ: different expert weights)
- void cells: 0
- gate waits before cells: median 13 s, max 40 s; MemAvailable at cell starts 42.9–43.1 GiB; process VmSwap at cell ends max 0 MiB

### T1 (main da08b3bd7)

- load arm B (NativeExperts=False): 7.1 s, VmHWM after 16101 MiB
- load arm A (NativeExperts=True): 2.6 s, VmHWM after 16101 MiB

| block | A1 native | B1 re-packed | B2 re-packed | A2 native | A mean | B mean | A/B | load1 at cell starts |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 821.0 | 808.4 | 816.7 | 804.4 | 812.7 | 812.5 | **1.000** | 6.65 5.33 5.10 5.09 |
| 2 | 814.7 | 789.5 | 802.2 | 817.4 | 816.0 | 795.9 | **1.025** | 4.21 3.58 5.40 4.29 |
| 3 | 816.8 | 820.8 | 816.5 | 802.0 | 809.4 | 818.6 | **0.989** | 5.16 4.46 5.12 6.28 |
| 4 | 809.4 | 811.8 | 814.1 | 815.8 | 812.6 | 813.0 | **1.000** | 6.87 6.26 6.55 6.63 |

- median block ratio native ÷ re-packed: **1.000** (2/4 blocks native slower; range 0.989–1.025) → **differs: no measurable per-token cost**
- median ms/token over cells: native **815.2** (1.227 tok/s, 8 cells), re-packed **813.0** (1.230 tok/s, 8 cells)
- arm A: final-logits hash the same in every cell: `2eaaa8fd851dd33f`; greedy ids identical across cells
- arm B: final-logits hash the same in every cell: `159ec09461acd0ca`; greedy ids identical across cells
- native and re-packed greedy ids differ (expected to differ: different expert weights)
- void cells: 0
- gate waits before cells: median 0 s, max 15 s; MemAvailable at cell starts 43.1–43.1 GiB; process VmSwap at cell ends max 0 MiB

- not graded: T1 (main da08b3bd7) native ÷ T0 (v0.27.0) native median ms/token = 0.437 (2.29× as fast); T1 (main da08b3bd7) re-packed ÷ T0 (v0.27.0) re-packed = 1.064

## Files

- `pt8_bench_test.go.txt`: the harness; `run.sh`: the timed run; `analyze.py`: produces the per-block section above
  (`python3 analyze.py "T0 (v0.27.0)" raw/cells-t0.jsonl "T1 (main da08b3bd7)" raw/cells-t1.jsonl`).
- `raw/cells-t0.jsonl`, `raw/cells-t1.jsonl`: one line per cell (per-step decode times, load average, memory, hashes, ids).
- `raw/run.log`: the run's log, Immich pause and resume included; `raw/fit-*.log` and `raw/fit-*.jsonl`: the untimed fit check.

---

# Re-measure, registered 2026-12-16 07:45 PST before its first cell

The question, model, prompt, 16-token decode, metric, `GOMAXPROCS=32`, void rule and outcome bands of the registration
above are unchanged. What changes:

- **`GOINFER_TEST_MEMLIMIT=off`** on every cell, which turns off the test binary's 8 GiB soft limit and its 3 s reclaimer.
  Every process logs the runtime's GOGC and memory limit after its load.
- **One model per process**, as a CLI holds: each cell is its own process (load, one warmup cell, one timed cell), driven by
  PT20's `pairs.sh`, with PT20's binaries (`docs/measurements/pt20-repacked-int4-cpu-regression-2026-12-16`).
- **T1 is `main` at `cdba13507`** (aikit v2.2.4, #1800 merged), the code point PT20 measures; the first run's `da08b3bd7`
  is not rebuilt. T0 is `v0.27.0` as before.
- Order: at each code point, 4 blocks of A B B A (A native, B re-packed) in one session, run straight after PT20 in the same
  hold of the exclusive timing lock, T0 first. A block is one pair, as before: ratio = mean(A1, A2) ÷ mean(B1, B2).

# Re-measure results (run 2026-12-16 07:57–08:38 PST)

Appended after the run, in the same hold of the timing lock as PT20, straight after it. The re-measure's registration was
pushed at 07:44 PST (`925dd3f3c`), before its first cell, although its text says 07:45. Every process logged
`GOGC 100, memory limit 9223372036854775807` (no limit) after its load; 0 void cells.

## Summary

| code point | native ms/token (median, 8 cells) | re-packed ms/token (median, 8 cells) | native ÷ re-packed, median of 4 blocks | blocks native slower | reading |
|---|---:|---:|---:|---:|---|
| **T0** v0.27.0 (aikit v2.2.1) | **1,634.4** (0.612 tok/s) | **209.4** (4.78 tok/s) | **7.810** (7.751–8.116) | 4/4 | **differs** (R > 3.7) |
| **T1** main `cdba13507` (aikit v2.2.4) | **220.2** (4.54 tok/s) | **209.6** (4.77 tok/s) | **1.051** (1.050–1.054) | 4/4 | **differs** (R < 2.3; just outside the 0.95–1.05 "no measurable cost" sub-band) |

- **T0 against the notes.** At the release, on this CPU, an Inkling 2 GGUF with low-bit experts decodes about **7.8 times**
  slower per token with `--native-experts` on (the default) than re-packed, not "about three times". The per-token cost of
  the default was understated by more than half. The figure goes to Francis; this record does not change any public text.
- **T1 changes the picture.** On `main`, with aikit v2.2.4, native experts decode **7.4× as fast** as at the release
  (1,634.4 → 220.2 ms/token, two processes, not interleaved), and are about **5% slower** than re-packed, the same in all
  four blocks. The re-packed arm did not move between the two code points (209.4 and 209.6 here; PT20, interleaved: 0.998).
- Each arm's final-logits hash matches the first run's for the same binary (T0 `4bd87b80871af9fb` / `e721f4e2bff77708`;
  T1 `2eaaa8fd851dd33f` / `159ec09461acd0ca`, the same as `da08b3bd7`'s): the void first run computed the same numbers, slowly.
- Memory, one model per process (`VmHWM`): native 1.4 GiB right after its load and 4.9–5.3 GiB by the end of a cell (its
  experts are mapped from the file, and the pages a decode touches count once touched); re-packed 15.4–15.6 GiB after its
  load and up to 15.9 GiB by the end of a cell, near the notes' 16.1 GiB.

## Per block

### T0 (v0.27.0): A native, B re-packed

| block | A1 | B1 | B2 | A2 | load1 at cell starts |
|---:|---:|---:|---:|---:|---|
| 1 | 1745.0 | 209.9 | 209.6 | 1543.0 | 6.74 6.65 6.66 6.84 |
| 2 | 1674.0 | 209.3 | 210.4 | 1579.2 | 6.82 6.97 6.27 6.79 |
| 3 | 1658.0 | 207.7 | 209.9 | 1591.4 | 6.90 6.41 6.58 6.84 |
| 4 | 1610.8 | 208.7 | 208.7 | 1776.7 | 7.00 6.83 6.19 6.63 |

- median ms/token: native **1634.4** (8 cells), repacked **209.4** (8 cells)
- block ratios native ÷ repacked: 7.839 7.751 7.781 8.116
- **median 7.810**, 4/4 blocks native slower, range 7.751–8.116
- native: final-logits hash `4bd87b80871af9fb` in every cell
- repacked: final-logits hash `e721f4e2bff77708` in every cell
- void cells: 0
- load1 at timed-cell starts 6.19–7.00; MemAvailable 44.1–57.1 GiB; process VmSwap max 0 MiB; gate waits max 55 s

### T1 (main cdba13507): A native, B re-packed

| block | A1 | B1 | B2 | A2 | load1 at cell starts |
|---:|---:|---:|---:|---:|---|
| 1 | 219.8 | 209.6 | 210.2 | 220.9 | 6.81 6.40 6.35 6.65 |
| 2 | 220.1 | 209.9 | 209.1 | 220.3 | 6.85 6.83 6.66 6.69 |
| 3 | 219.9 | 208.2 | 209.6 | 220.4 | 6.92 6.92 6.67 6.75 |
| 4 | 220.8 | 210.1 | 209.3 | 219.9 | 6.54 6.21 6.18 6.67 |

- median ms/token: native **220.2** (8 cells), repacked **209.6** (8 cells)
- block ratios native ÷ repacked: 1.050 1.051 1.054 1.051
- **median 1.051**, 4/4 blocks native slower, range 1.050–1.054
- native: final-logits hash `2eaaa8fd851dd33f` in every cell
- repacked: final-logits hash `159ec09461acd0ca` in every cell
- void cells: 0
- load1 at timed-cell starts 6.18–6.92; MemAvailable 44.1–57.1 GiB; process VmSwap max 0 MiB; gate waits max 40 s

## Files (re-measure)

- `raw-remeasure/t0/`, `raw-remeasure/t1/`: one `cell-<block>-<slot>-<label>.jsonl` per cell and `cells.log`. The harness,
  binaries' build, `pairs.sh`, `run20.sh` and `analyze2.py` are in PT20's folder
  (`python3 analyze2.py blocks <this folder>/raw-remeasure/t0 native repacked`).

## The v0.27.0 release notes, corrected 2026-12-16 08:42 PST

At Francis's word ("yeah correct it", 2026-12-16), the v0.27.0 GitHub Release body now says, under "Known gaps", that an
Inkling 2 file with low-bit experts decodes about 7.8 times slower per token on the CPU with `--native-experts` on than
re-quantized (1,634 against 209 ms a token, four interleaved pairs, 7.75 to 8.12), linking this record, in place of "about
three times slower per position in our one reading". A dated "Corrected 2026-12-16" note heads the body, as the 2026-12-13
correction's does. No CHANGELOG entry carried the figure. The body before and after the edit is in `release-body/`.
