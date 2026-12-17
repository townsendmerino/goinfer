# KS9: are the 1.5B's prefill FFN workers busy at one-thread IPC at width 12 and 32? (2026-12-16)

## Registration (written before any cell)

**Question.** On current main, in the Qwen2.5-Coder-1.5B's prefill matrix products at 512 tokens, do the workers at matmul width 12 and 32 run at
the instruction rate one worker reaches alone (the row closes: the width costs nothing per worker), or are they stalled (lower IPC) or idle (not running)?

**Instrument.** `decoder/ks0_attribution_test.go:TestKS0_attribution`, built from main with KS9's test-only width switch
(`docs/measurements/ks9-x86-default-width-2026-12-03/ks0-width.patch`, applied locally, not committed), one process a cell,
`KS0_MODELS=1.5B` (Q4_K_M GGUF at `int4`, local NVMe), `KS0_DEPTHS=512`, `KS0_REPS=3`, `KS0_DECODE=1`, `GOMAXPROCS` at its default (32).
Widths 1, 12 and 32. Each width runs three processes:

- **trace**: Go execution trace and 100 Hz CPU profile, read by KS11's `analyse.py` (its operation map unchanged) inside the prefill windows.
  Busy fraction B(w) = the CPU time of the operation "matmul: int4 / int8 weights" ÷ (its wall × w).
- **perf**: `perf record -e cycles:u,instructions:u` at a fixed period, timestamps on the monotonic clock. IPC(w) = instructions ÷ cycles over the
  samples, inside the prefill windows, whose leaf symbol is one of aikit's W4A8 kernels; reported overall and per thread (threads holding at
  least 1% of those cycles).
- **plain**: neither, the control for both instruments' own cost.

The matrix products include q, k, v and o as well as the FFN; at the 1.5B's shapes the FFN (gate, up, down) is 88% of the int4 multiply-adds, so the
reading is taken as the FFN's.

**Reading rule, per width (12 and 32 read separately).**

- **Busy at one-thread IPC (closes the row at that width):** IPC(w) ≥ 0.90 × IPC(1) and B(w) ≥ 0.90.
- **Stalled:** IPC(w) < 0.80 × IPC(1). **Idle:** B(w) < 0.80. Either can hold with the other.
- **Ambiguous, parked:** any figure between 0.80 and 0.90 that does not fall under the two lines above.

**Amendment (2026-12-16 21:14 PST, while the cells ran and before any trace or counter was read; only first-token times had been seen).**
The KS9 registration of 2026-12-02 (the CPU-kernel task doc, § "KS9", in the private notes) has its own kill arm, found after the
rule above was written. It is the primary rule here; the rule above is reported beside it:

- **Closes into KS3:** at width 32, at least 24 of 32 threads busy (B(32) ≥ 0.75) and the W4A8 IPC within 20% of one thread's
  (IPC(32) ≥ 0.80 × IPC(1)). The 2026-12-02 arm named `GOMAXPROCS=1`; here the one-thread arm is matmul width 1 at `GOMAXPROCS` 32, which
  runs the same kernel on one worker.
- **Otherwise it stays open.** Width 12 is read the same way, as context.

**Validity.** A cell starting at a 1-minute load above 8.0 or with less than 4 GB available is void and re-run. The traced and perf cells' median time to
the first token must sit within 10% of the plain cell's at the same width, or that instrument's reading at that width is flagged as perturbed.
CPU boost is left as found and recorded; the clock is reported from cycles ÷ CPU time. IPC is per cycle, so it is read across clocks; the busy fraction
is not.

**Budget.** About 15 minutes: the width-1 cells are the long ones (about 15 s a pass).

## Result (cells 21:09–21:16 PST, read 21:21)

**Answer.** At 32 workers the row stays open: the workers are running, not idle (95% busy), but each runs the int4 tile at
**0.16× the instruction rate one worker reaches alone** (IPC 0.66 against 4.12), with user cycles at about 0.74 GHz a running thread
against 4.7 GHz alone. They run the same instructions as one worker (619 G against 616 G in the kernels): nothing spins, the work
just takes 6× the cycles at a sixth of the clock. At 12 workers they run at 0.875× the one-worker IPC and 89% busy: by the
2026-12-02 rule's thresholds that would close, and by the stricter rule written first it is ambiguous (both figures between 0.80
and 0.90).

| matmul width | first token, plain (median of 3) | prefill FFN, ms a token (counter) | busy fraction B(w) | W4A8 IPC (÷ one worker) | user GHz a running thread |
|---:|---:|---:|---:|---:|---:|
| 1 | 10,778 ms | 18.3 | 1.00 | 4.121 (1.000) | 4.74 |
| 12 | 1,500 ms | 2.34 | 0.887 | 3.604 (0.875) | 3.98 |
| 32 (the default) | 14,120 ms | 24.1 | 0.953 | 0.659 (0.160) | 0.74 |

- **By the primary rule (2026-12-02):** width 32 has B ≥ 0.75 but IPC far under 0.80 × one worker's: **the row stays open**; the gap
  is not the kernel's.
- **By the rule written first:** width 32 is **stalled** (IPC under 0.80×) and not idle; width 12 is **ambiguous, parked**.
- **Per thread:** the stall is uniform. At width 32 the 34 threads holding the W4A8 kernels' cycles read IPC 0.652 to 0.670; at width
  12, 3.54 to 3.75; at width 1, 4.10 to 4.13 (threads, not workers: goroutines move between them). One tile,
  `dotW4A8Tile8RowW16AVX2`, is 81–89% of the window's user cycles at every width.
- **The clock.** User cycles ÷ the matrix products' CPU time read 0.74 GHz a running thread at width 32: the boost-on clock collapse
  recorded on this machine on 2026-12-03 (`docs/measurements/ks9-x86-default-width-2026-12-03`, "Boost on"; the bare tile fell to
  0.76 GHz on 32 threads there). This counts user-mode cycles only (`perf_event_paranoid` 2), so time a thread spent in the kernel is
  not in it. **What the IPC adds:** a slower clock alone should raise IPC, since memory costs fewer cycles. It fell 6×, so whatever
  holds the clock down also stalls the core per cycle. Which limit does that (current, power, firmware) is still not known.

To the first token, width 32 takes 1.31× the time of a single worker, and width 12 is 9.4× faster than width 32 and 7.2× faster than one worker.

## Validity

- Every cell started at a 1-minute load of 7.9 or less with 59 GB available, and no process swapped (`window.log`). No cell was void.
- Instrument cost: traced ÷ plain first-token medians 1.010, 0.996, 0.998 (widths 32, 12, 1); perf ÷ plain 1.004, 1.024, 1.032.
  All are inside the registered 10%.
- The trace's CPU and the profile's samples agree (sample scale 1.001 to 1.052, `analysis.txt`). The matrix products are 88–97% of
  the window's wall at every width.
- CPU boost was **on** (1) at both ends of every process. Governor `powersave`, EPP `balance_performance`, `amd-pstate-epp`, power
  profile `balanced`. Someone was logged in to the desktop; the photo server's containers were running. Nothing was changed.
- KV is the test's library default (f32), as on 2026-12-03; the prefill FFN does not read it.

## Setup and files

- AMD Ryzen 9 5900XT (16 cores, 32 threads), 64 GB at 2,133 MT/s (the memory profile has been off since 2026-12-12; the 2026-12-03 KS9 records
  ran at 3,600), Linux 7.3.4; Qwen2.5-Coder-1.5B-Instruct Q4_K_M at `int4` from local NVMe.
  goinfer `origin/main` `1a29efdd6`, aikit v2.2.4, Go 1.27.2, `GOMAXPROCS` 32. Exclusive timing lock for the cells.
- `window.sh` ran the cells through `cell.py`. `analysis.txt` is KS11's `analyse.py`
  (`docs/measurements/ks11-x86-prefill-idle-2026-12-03`, unchanged) over the traced cells, and `ipc.txt` is `ipc.py` over the perf cells.
  `raw.tar.gz` has every cell's stamped output and the per-cell JSON. The traces and perf data (about 200 MB) stay on the machine.
