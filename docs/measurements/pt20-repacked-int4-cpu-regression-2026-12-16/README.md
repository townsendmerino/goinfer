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
