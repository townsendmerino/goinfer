# PT20: did re-packed int4 CPU decode regress between v0.27.0 and main? (nobara, 2026-12-16)

**Registered 2026-12-16 07:45 PST, before the first timed cell.** Approved by Francis about 07:35 PST ("Run PT20 now"),
relayed by the coordinator. Results are appended below; this registration is not edited after the run starts.

## Question

PT8's record (`docs/measurements/pt8-inkling2-native-experts-cpu-2026-12-16`) read main's re-packed arm 6.4% slower than
v0.27.0's, from two processes, not interleaved. Is re-packed int4 CPU decode of Inkling 2 slower on main than at v0.27.0?

**Instrument correction found before this run.** PT8's harness ran inside the `decoder` test binary, whose `TestMain`
(`decoder/suite_main_test.go`: `boundSuiteMemory`, `startMemReclaimer`) sets a soft 8 GiB `GOMEMLIMIT` and forces
`debug.FreeOSMemory()` every 3 s. A re-packed `DirectLoad` holds about 14.5 GB of live Go heap, so the collector ran
without pause: one untimed re-packed process logged 15,082 GC cycles in 90 s (`GODEBUG=gctrace=1`, every goal equal to
the live heap). No CLI has either setting. With `GOINFER_TEST_MEMLIMIT=off` (both off) the same process ran 23 cycles and
decoded at 219 ms/token against about 1,800 with them on, with identical logits. PT8's figures are void for this reason
(see its record). This run uses `GOINFER_TEST_MEMLIMIT=off`, and one model per process, as the CLIs have.

## Arms

- **A:** tag `v0.27.0` (`3e61316ee`, aikit v2.2.1). **B:** `main` at `cdba13507` (aikit v2.2.4).
- Both re-packed int4 (`NativeExperts: false`), `Options{Quant: "int4", DirectLoad: true, Backend: "cpu", KVQuant: "auto"}`.
- PT8's harness (`pt8_bench_test.go.txt` here; it adds a single-arm mode, `PT8_ONLY`, and logs the runtime's GOGC and
  memory limit), PT8's model (`~/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf`, local NVMe), PT8's prompt (7 tokens),
  16 greedy decode tokens, `GOMAXPROCS=32`, built with `GOWORK=off go test -c -tags pt8` at each sha.
- Each cell is its own process: load, one warmup cell (not graded), then one timed cell. `pairs.sh` and `run20.sh` here.

## Order, metric, stopping rule

5 blocks of A B B A in one session under the exclusive timing lock, Immich's two containers paused. Each block gives two
pairs, (A1, B1) and (B2, A2): **10 pairs**. Metric: per cell, the mean of the 16 decode-step times (ms/token); per pair,
B ÷ A (main ÷ v0.27.0). Reading: the **median of the 10 pair ratios**, with the count of pairs where main is slower. Fixed
N, no early stop.

## Void rule (PT8's)

A cell is void if, at its timed cell's start, the 1-minute load average is above 8.0 or `MemAvailable` is below 2.5 GiB; it
is re-run in place and listed. The harness waits up to 10 min for the load average to fall to 7.0 before each cell.

## Outcomes

| median main ÷ v0.27.0 | reading |
|---|---|
| below 1.02 | no regression: close the row |
| 1.02 to 1.04 | ambiguous: parked, reported |
| above 1.04, with at least 9 of 10 pairs slower | regression: bisect `v0.27.0..main` with the same harness, a few pairs a step, stop at the first bad commit, change no code |
| above 1.04 with fewer than 9 of 10 pairs slower | ambiguous: parked, reported |

Right after PT20, in the same lock hold, the PT8 re-measure runs, registered in PT8's record.

---

# Results (run 2026-12-16 07:44–07:57 PST)

Appended after the run. The registration was pushed at 07:44 PST (`925dd3f3c`), before the first cell at 07:44:12,
although its text says 07:45.

**Reading: no regression. Close the row.** main ÷ v0.27.0, median of 10 pairs **0.998** (main slower in 4 of 10, range
0.984–1.013), under the registered 1.02. Medians: v0.27.0 **210.6 ms/token** (4.75 tok/s, 10 cells), main **211.3 ms/token**
(4.73 tok/s, 10 cells). No bisect.

PT8's 6.4% was not a property of the code. It came from the test binary's 8 GiB memory limit, which made the collector run
continuously over a re-packed model's heap (registration, "Instrument correction"), in two separate processes.

| block | A1 | B1 | B2 | A2 | load1 at cell starts |
|---:|---:|---:|---:|---:|---|
| 1 | 217.6 | 214.2 | 216.3 | 214.5 | 6.97 6.46 6.95 6.36 |
| 2 | 213.4 | 213.1 | 213.3 | 210.5 | 6.46 6.98 6.11 6.51 |
| 3 | 210.9 | 211.2 | 209.7 | 210.5 | 6.38 6.97 6.93 6.98 |
| 4 | 209.9 | 211.3 | 209.4 | 210.7 | 6.49 6.30 6.19 6.28 |
| 5 | 209.8 | 208.6 | 208.9 | 210.0 | 6.46 6.48 6.50 6.49 |

- median ms/token: t0 **210.6** (10 cells), main **211.3** (10 cells)
- pair ratios main ÷ t0: 0.984 1.008 0.999 1.013 1.001 0.997 1.007 0.994 0.994 0.994
- **median 0.998**, 4/10 pairs main slower, range 0.984–1.013
- t0: final-logits hash `e721f4e2bff77708` in every cell
- main: final-logits hash `159ec09461acd0ca` in every cell
- void cells: 0
- load1 at timed-cell starts 6.11–6.98; MemAvailable 43.8–44.3 GiB; process VmSwap max 0 MiB; gate waits max 15 s

- Every process logged `GOGC 100, memory limit 9223372036854775807` after its load (no limit).
- The logits hashes differ between the two code points (as in PT8's first run), and each is the same in every cell of its
  code point. So main computes this model slightly differently from v0.27.0, at the same speed. Not investigated here.
- Immich's server and machine-learning containers were paused from 07:44:12 until `run20.sh` exited at 08:38:43,
  after the PT8 re-measure; no `immich-go` upload was running. This session runs at nice 10, both arms alike. RAM at
  2,133 MT/s. Binaries: Go 1.27.5, `GOAMD64=v1`; v0.27.0 links aikit v2.2.1, main aikit v2.2.4.

## Files

- `pt8_bench_test.go.txt` (the harness), `build.sh`, `pairs.sh`, `run20.sh`; `analyze2.py` (prints the section above:
  `python3 analyze2.py pairs raw/run t0 main`).
- `raw/run/cell-<block>-<slot>-<label>.jsonl` (one per cell) and `raw/run/cells.log`; `raw/run20.log` (the whole lock hold,
  PT8's re-measure included); `raw/diag/`: the untimed runs that found the memory limit (`fit-*`, `diag*`: limit on;
  `fix-*`: limit off, `diag2.log.gz` carries the 15,082-line `gctrace`).
