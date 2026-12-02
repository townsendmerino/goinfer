# OP6-MP: Phi-3's default Metal load through the f16 MMA prefill (record, read 2026-11-20)

**Status: ADOPT, by the registered rule.** Fidelity PASS at K = 512 and 2,048; speed median 6.041x at P = 512 and 4.727x at
P = 3,900, 10 of 10 pairs above 1. The code merged as goinfer #1162 (`20b35b454`, 2026-11-20 19:30 PST), after both readings.
Measured 2026-11-20 on the Mac; written up 2026-12-01 from the logs the runs left in `~/goinfer-logs/op6mp-2026-11-20/`
(committed here); nothing was re-run.

**Registration:** goinfer-notes `tasks/task-forward-and-memory-2026-11.md`, "OP6-MP: registration (2026-11-20, before any
tier-1 or timed run)" (perf finding 8).

**Question.** Does Phi-3 mini's default Metal load (`--quant q4k`, the q4k lane) prefill faster on the f16 MMA pass than on
the route main took, the decode rows kernels 8 rows at a time (`backend/metal/batch.go:metalResident.prefillByStep`), and no
less faithfully? Arm A is the step (main's route, bit-identical to the sequential path); arm B is `PrefillLast`, which runs the
pass. Phi-3 at `--quant int4` is not resident on Metal (the activation hazard sends it to the CPU), so there is no int4 arm.

**Box and build.** MacBookPro18,3 (Apple M1 Pro), 16 GB, PST, on AC. One test binary for every run, `metal.test`, built
09:19 PST from branch `perf8-metal-q4k-prefill` at `fb054e66a`. The branch's last commit before the merge, `db1279fba`,
adds only `run-fidelity.sh`, so the merged product code is the code measured. Model: `Phi-3-mini-4k-instruct-q4.gguf` from
`~/models`, one load per test.

## Fidelity gate (`backend/metal/q4k_phi3_real_test.go:TestOP6MP_q4kPassFidelity`, shared lock): PASS

B (the pass) and A (the step) each scored against the CPU at q4k on the same load, prose prompt set A, the seed position and
32 positions teacher-forced on the CPU's greedy tokens; `fidelity.NonInferior`, AgreeMarginPts 1, KLMargin 0.10, alpha 0.05.

| cell | agreement, pass / step | mean KL, pass / step | hard flips |
|---|---|---|---|
| K = 512 (10 prompts, 320 positions) | 97.50% / 97.50% | 0.001158 / 0.001158 | 0 / 0 |
| K = 2,048 (10 prompts, 320 positions) | 98.44% / 98.44% | 0.001114 / 0.001115 | 0 / 0 |
| **registered, pooled** (20 prompts, 640 positions) | diff +0.00 pts (LCB +0.00) | KL ratio 0.999 (UCB 1.006) | 0 vs 0 |

The gate's verdict line reads `pass true []`: no failing cell. Run 16:06 to 18:31 PST (`fidelity-full.log`; per-position rows in
`fidelity-full-positions.jsonl.gz`). A K = 512-only run before it (15:31 to 16:04, `fidelity-k512.log`) filled the CPU
reference cache and read the same K = 512 cell; it is PARTIAL by design and not the verdict.

**Two earlier attempts, instrument failures, no reading:** 08:18 the test panicked on a knob set after the load
(`GOINFER_CPU_FAST_ATTENTION`; fixed in `626d64873`, `fidelity-attempt1-knob-panic.log`); 09:14 the CPU reference hit the
test's 60-minute deadline at K = 2,048 prompt 1 (`fidelity-attempt2-deadline.log`; `fb054e66a` made the instrument resume and
report per cell). Neither produced a verdict, so the stopping rule (one run decides) applies to the 16:06 run.

## Speed (`backend/metal/q4k_phi3_real_test.go:TestOP6MP_q4kPassSpeed`, exclusive lock): ADOPT

P from position 0; per P one untimed call of each arm, then 5 pairs alternating step-first / pass-first, each arm bracketed
by the void rule. Metric: median of the per-pair step ÷ pass. Run 18:42 to 18:57 PST (`speed.log`, `run-speed.sh`).

| P | step | pass | median step ÷ pass | pairs above 1 | void |
|---|---|---|---|---|---|
| 512 | 10.79 s | 1.78 s | **6.041** (6.039 to 6.055) | 5 of 5 | 0 |
| 3,900 | 111.88 s | 23.67 s | **4.727** (4.723 to 4.728) | 5 of 5 | 0 |

Thresholds: ADOPT at a median of at least 2.0 at 3,900 and 1.5 at 512 with at least 9 of the 10 pairs above 1; KILL under
1.2 at 3,900. Both P clear ADOPT by more than double, 10 of 10 pairs. Busy cores 0.18 to 0.37 and reclaimable memory 4.4 to
5.7 GiB throughout; no void.

**Fit and scratch, as the registration asks.** The load's fit verdict, from the speed run: "fit is tight", 7.89 GiB needed
(2.64 GiB resident at q4k + 3.00 GiB KV + 2.23 GiB of the mapped checkpoint + 0.03 GiB heap) against a 9.40 GiB budget (70%
of 13.43 GiB available), 84% of budget. The pass's device scratch at its largest block (`resident.prefillScratchBytes`) was
not logged by either run and is not stated here.

## What it means and what it does not

- Phi-3 mini's default Metal load reads a 3,900-token prompt in about 24 s instead of 112 s, with output agreement against
  the CPU unchanged. The lane takes the pass from the step's bound (32 tokens), as merged.
- Read at `fb054e66a`. Main carries changes to shared Metal prefill kernels that the measured branch did not have (for example
  `1f701f144`, the int8 GEMM tiles' K bound in `gemm_swiglu` and `gemm_w4f16_tile`, and SZ5's move of the shader text into
  embedded `.metal` files, byte-identical); none of that is re-read here.
- K = 3,900 is not in the fidelity gate (the CPU reference's f32 KV there does not fit beside the owner's apps), as
  registered.
