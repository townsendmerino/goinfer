# KS5(b): the width-default ship rule's cells, width 12 against the default (2026-12-17)

## What is run, and the rule (registered before any cell, not changed here)

KS5(b)(1), the matmul fan-out width, registered 2026-12-01 and its arm on 2026-12-02 (the CPU-kernel task doc, § "KS5: x86 decode",
in the private notes), with the steady-clock condition KS9 amendment 10 added on 2026-12-03:

- **Cells:** decode at depth 128 and 3,900 (forward ms a token, 24 greedy tokens after a fresh prefill) and prefill at K = 512
  (time to the first token, three passes an arm, median kept), on Qwen2.5-Coder-0.5B and 1.5B (Q4_K_M GGUF at `int4`) and
  Phi-3-mini-4k (`q4k`).
- **Ships** (as the x86 default) if width 12 is at least **1.03×** on the prefill cells or the decode-3,900 cells of **two of the
  three models**, and **no cell is slower than 0.99×**. **It can ship a default only on a steady clock:** every process of the
  two arms compared at a median busy clock of 3.5 GHz or more. Otherwise the result is listed for Francis as this box's reading,
  not shipped for all x86.

The 2026-12-16 re-read (`docs/measurements/ks5-x86-decode-reread-2026-12-16`) took only the decode-128 cells. This run takes
every cell the rule names on all three models, on one build.

**Arms:** width 12 (`linalg.SetParallelWidth(12)`, ON) against width 0 = `GOMAXPROCS` = 32 (OFF, today's default: the do-nothing
arm). In-process A B B A, 5 pairs a cell, one model a process, `GOINFER_TEST_MEMLIMIT=off`, library default options (CPU KV f32).
The local test (`local-test-only.patch`, not committed) extends the 2026-12-16 harness (`cpuDecodeAB`, from
`docs/measurements/ks2-decode-ab-2026-12-16/local-test-only.patch`) with the prefill cell and an in-process clock sampler
(`/proc/cpuinfo` MHz weighted by each CPU's busy share, ticks with more than 4 CPUs busy, every 0.5 s, per arm and cell). It
also reads how many CPUs other processes kept busy (the box's busy CPUs minus this process's own). Production code is
main's, unpatched. The harness fails a pair whose arms emit different greedy tokens (decode) or a different first token
(prefill); none did.

## Result: the speed rule is met; the steady-clock condition is not

| model | prefill @512, W12 ÷ W32 (paired median, min–max) | decode @128 | decode @3,900 | lowest pair |
|---|---|---:|---:|---:|
| 0.5B | **8.53×** (8.14–8.59); 500 against 4,228 ms | 1.084× | **1.040×** (1.036–1.056) | 1.016 |
| 1.5B | **9.43×** (8.99–9.71); 1,520 against 14,221 ms | 1.056× | **1.047×** (1.046–1.065) | 1.046 |
| phi3-mini | **8.60×** (8.46–8.66); 4,260 against 36,550 ms | 1.035× | 1.014× (0.998–1.030) | 0.998 |

Every pair of every cell has W12 faster except one phi3-mini decode-3,900 pair (0.998×). Decode ms a token (mean, W12 against
W32): 0.5B 14.82 / 15.90 at 128 and 21.62 / 22.55 at 3,900; 1.5B 37.73 / 39.88 and 49.34 / 51.88; phi3-mini 93.06 / 96.19 and
217.76 / 220.26.

- **Speed half: met.** Prefill clears 1.03× on all three models, and decode at 3,900 on two (0.5B and 1.5B; phi3-mini reads
  1.014×). No cell's paired median is under 0.99× (lowest 1.014×).
- **Steady-clock half: not met.** Median busy clock, W12 against W32, per cell:

  | cell | 0.5B | 1.5B | phi3-mini |
  |---|---|---|---|
  | prefill @512 | 3.65 / 0.75 GHz | 3.63 / 0.72 | 3.47 / 0.72 |
  | decode @128 | 3.57 / 0.75 | 3.66 / 0.81 | 3.95 / 0.76 |
  | decode @3,900 (each generation includes its 3,900-token prefill) | 3.63 / 0.73 | 3.45 / 0.72 | 3.35 / 0.72 |

  The width-32 arm ran at 0.72–0.81 GHz in every cell. This is the clock collapse KS9 found with CPU boost on
  (`docs/measurements/ks9-x86-default-width-2026-12-03`: 0 of 10 runs collapse with boost off, 10 of 10 with it on). With boost off,
  that record read 32 workers as the fastest width on every first-token cell, with width 12 at 0.78–0.82×.

**Reading, by the registered rule: listed for Francis as this box's reading, not shipped for all x86.** On this box as it runs (boost
on), width 12 is 8.5–9.4× faster to the first token at 512 and 1.01–1.08× faster at decode. The size of the prefill gap is set by the
collapse, not by the width's own cost, and the one steady-clock reading there is (2026-12-03) goes the other way. The default is unchanged.

## Validity and machine state

- AMD Ryzen 9 5900XT (16 cores, 32 threads), 64 GB at 2,133 MT/s, Linux 7.3.4-202, `amd-pstate-epp`, governor `powersave`, EPP
  `balance_performance`, power profile `balanced`, **CPU boost on** (left as found). goinfer `origin/main` `7c5f60928`, aikit v2.2.4,
  Go 1.27.2. Checkpoints from local NVMe (`~/models`).
- Exclusive timing lock for the whole chain, 06:50–08:06 PST. Each process started at a 1-minute load under 1.0 (0.99, 0.96, 0.92;
  `chain.log`) with 59 GB available and 2,800 MiB of system swap already in use (context only; nothing in this run swapped). Inside a
  process the cells follow each other, and the process's own load (1-minute load 7–31 while it ran) is not gated, as on 2026-12-16.
  Other processes kept a median of 0.0 CPUs busy during W12 cells and 0.1–1.2 during W32 cells (max 4.5), under the void rule's 8.0
  in every cell. No cell was void. MemAvailable stayed at 47.5 GB or more.
- A desktop session was logged in. The photo server's two compute containers were paused for the run and resumed at its end.
- Memory: the width sets how many workers share a matmul, and this run did not read memory per arm (both arms share one process).
  Width 12 runs fewer workers than 32, so any per-worker scratch is smaller, not larger.

## Files

`run-ks5b.sh` (the chain; the caller held the lock), `chain.log`, `ks5b-0.5B.log`, `ks5b-1.5B.log`, `ks5b-phi3-mini.log`,
`local-test-only.patch` (the test, `TestKS5b_shipRule`, under `-tags goinfer_testhooks`).
