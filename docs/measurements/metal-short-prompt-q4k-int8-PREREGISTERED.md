# Metal short prompts on the q4k and int8 lanes: fidelity check, registered 2026-12-23

<!-- citations-at: 454403a73 -->

**Not edited after any graded result.** Results go in a section of their own at the end.

**Question.** May the batched prefill pass take whole prompts of 16 to 31 tokens on the `q4k` and `int8int8` lanes? Today they run on
the batched step, which computes the token-by-token loop's bits (`backend/metal/backend.go:metalStepPrefillCeilingW8Q4K`, 32). The pass
is 1.9x to 4.5x faster there (`docs/code-notes/metal.md`, `metalStepPrefillCeiling`) and is not bit-identical. The int4 lane passed
this check from 16 tokens (`docs/completed/task-metal-audit-2026-10.md`, A-P02).

| | |
|---|---|
| Machine | Apple M1 Pro, 16 GB; checkpoints on the internal SSD |
| Instrument | `TestShortPromptFidelity`: per prompt, the step (as served) and the pass, each continued for 64 positions on the reference's own tokens, scored against a CPU reference with f32 activations |
| Models | Qwen2.5-Coder 0.5B and 1.5B, each loaded at `q4k` and at `int8int8` |
| Prompts | sets A and B, 20 files, the first K tokens of each, K = 16, 20, 24 and 28: 80 prompts per model and lane. Prompts of one file at two K share a prefix, so the 80 are not fully independent |
| Reference | f32 weights for the 0.5B. The 1.5B's f32 load is refused on this machine, so its reference has per-row int8 weights and f32 activations, the form the 7B's gate uses. The 0.5B is also scored against that form, reported only |
| Metric | `fidelity.NonInferior`, agreement margin 1 point, KL margin 0.10, one-sided alpha 0.05, hard flips within the exact arm's Poisson bound |
| Pools | P(F) = every cell with K ≥ F, for F = 16 and F = 24, per model and lane |
| Validity | every reference verified by its prompt hash; the shipped route is the step and equals the sequential loop on two prompts per cell; a declined pass is a failure; a run starts at a 1-minute load of 4 or less |

**Meaning of each outcome, per lane.** The verdict needs both models.
- **P(16) passes on both models:** the check passes for the whole range.
- **Only P(24) passes on both:** it passes from 24 tokens.
- **Neither passes, but the pooled KL ratio is at most 1.10 and the agreement difference is within 1 point on both models:** not
  resolved at this sample size; it is parked.
- **Anything else:** the lane keeps 32.

Nothing changes on a pass by itself: the bound is the maintainer's call. A-P02's three original criteria are printed beside the
verdict and do not decide; its KL criterion has no margin, so two equal arms fail it about half the time.

**Sample size.** The int4 lane on the 0.5B runs first as a pilot and is reported, not graded. `repotool power fidelity` reads the
prompts needed from it. If that is more than 80, the registered margins stay as they are, and a lane that fails on a bound alone
falls in the "not resolved" outcome.

**Stopping rule.** One run per model and lane. The readings are deterministic, so a rerun needs a stated mechanism.

## Results, 2026-12-23

Apple M1 Pro, 16 GB; checkpoints on the internal SSD; test built from the registering commit (`a53377c2b`); every run started at a
1-minute load between 2.1 and 3.6. 80 prompts and 5,120 positions per row, prompt set hash `a424f88d60f82e81`, no void prompt and no
declined pass. The shipped route was the step in every cell, and the step equalled the sequential loop wherever it was compared.

Pool P(16), K = 16, 20, 24 and 28:

| lane, model | KL, step | KL, pass | ratio (upper bound) | agreement, pass − step (lower bound) | hard flips, step / pass | verdict |
|---|---|---|---|---|---|---|
| int8int8, 0.5B | 0.0133 | 0.0043 | 0.327 (0.404) | +0.88 (+0.60) | 17 / 2 | **PASS** |
| int8int8, 1.5B | 0.0083 | 0.0047 | 0.565 (0.601) | +1.29 (+0.83) | 5 / 0 | **PASS** |
| q4k, 0.5B | 0.0020 | 0.0027 | 1.321 (1.563) | +0.00 (−0.05) | 2 / 3 | **FAIL**, KL |
| q4k, 1.5B | 0.0014 | 0.0014 | 1.002 (1.006) | +0.02 (−0.04) | 0 / 0 | **PASS** |
| int4 pilot, 0.5B (not graded) | 0.1535 | 0.1536 | 1.000 (1.002) | −0.02 (−0.08) | 196 / 197 | passes |

P(24): int8int8 passes on both models (ratios 0.348 and 0.591). q4k passes on the 1.5B (1.002) and fails on the 0.5B (1.485, bound 2.187,
hard flips 0 / 1).

**Verdict by the registered rule.**
- **int8int8 passes for the whole range, 16 to 31 tokens.** The pass is closer to the reference than the step on 77 of 80 prompts
  on the 0.5B and on all 80 on the 1.5B. The step quantizes activations to int8 and the pass keeps them in f16.
- **q4k keeps 32.** The 0.5B's pooled ratio is over 1.10, so it is not the "not resolved" outcome.

**What the q4k miss is made of** (read after the verdict, and it does not change it). This lane decodes on f32 activations, so the pass is
the coarser arm, but both errors are small: about a sixtieth of the int4 lane's. Three of the 80 prompts carry 89% of the excess, and
without them the ratio is 1.087. On the median prompt it is 1.029, and the pass is the worse arm on 68 of 80. Sizing from these positions
says 80 prompts cannot resolve a 10% margin on this lane and model (over 400 would be needed), so a rerun of this design would not settle it.

**Reference cross-check** (0.5B, reported only). Against the int8-weight reference, int8int8 passes again (0.268, bound 0.450) and q4k reads
0.865 (bound 1.086), a pass. The int8 result does not depend on the reference. The q4k one does, which fits a ratio of two very small errors.

**Not covered:** int4mix, any model other than Qwen2.5-Coder, and prompts under 16 tokens.

**How to repeat it.** `TestShortPromptFidelity` (`backend/metal/prefill_gate_ref_test.go`) reads references that
`TestPrefillGateReference` (`decoder/prefill_ref_gen_test.go`) writes for prompt sets a and b at `GOINFER_CPU_REF_KS=16,20,24,28`: model `Q05` for
the 0.5B, and model `D7` with `GOINFER_CPU_MODEL_D7` naming the 1.5B for the int8-weight form, under a separate `HOME` so they are never read
as the 7B's.

**Decision, 2026-12-23: native int8 takes the pass from 16 tokens, and q4k and int4mix keep 32,** because int8 passed on both models and
q4k did not.
