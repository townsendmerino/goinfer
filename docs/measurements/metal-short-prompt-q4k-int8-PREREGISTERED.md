# Metal short prompts on the q4k and int8 lanes: fidelity check, registered 2026-12-23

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
