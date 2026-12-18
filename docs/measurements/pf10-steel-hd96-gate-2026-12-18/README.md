# Metal prefill attention at head dim 96 (PF10 fix A): fidelity gate, registered 2026-12-18 before any reading

**Status: REGISTERED, not run.**

**Question.** May Phi-3-mini (head dim 96) run its batched prompt pass on `attention_prefill_steel_hd96` in place of
`attention_prefill_fused` by default on Metal? The speed case is measured already
([diagnosis](../pf10-metal-phi3-prompt-2026-12-18/README.md): 22.65 to 11.98 s at 3,900 tokens, in process). This gate is about output only.

**Decision on a pass** (maintainer, 2026-12-18): on by default for head dim 96 if this gate passes. No other head dim, default or guard.

**Gate.** Set A's pooled gate, `TestPrefillGateVsReference` (`backend/metal/prefill_gate_ref_test.go`), the one that admitted head dim 128
([record](../metal-prefill-attn-2026-09-27.md)) and 64 ([record](../ks-night-2026-10/README.md), D2-G3). Ten set A prompts at K = 256, 512 and
1,024, 64 teacher-forced positions each, 1,920 positions pooled. Each arm is scored against the CPU backend's own f32 forward
(`TestPrefillGateReference`, exact attention): *exact* is Metal's one-token-at-a-time path, *fast* is the batched pass.

**Bars, unchanged (`poolCells`).** All three, on the steel arm:
- (a) hard flips: fast ≤ exact + 2√exact;
- (b) top-1 agreement: fast ≥ exact − 2√d / N, where d is the positions on which exactly one arm matches the reference;
- (c) mean KL: pooled fast ≤ pooled exact, and fast no higher on at least half of the 30 prompt cells, and no cell's fast mean KL above 1.1 × its exact.

**Arms.** Steel first, then today's kernel on the same references (`GOINFER_METAL_R19_BASELINE=1`), as for head dim 64. The second arm does not decide.

**Outcomes.**
- **PASS:** (a), (b) and (c) all hold for steel. The kernel is admitted at 96.
- **FAIL:** any of them is false for steel. No product change.
- **AMBIGUOUS, stays off:** a void cell (a reference that does not match its prompt, a missing reference, or a layer that did not run the
  arm's kernel), or steel fails only criteria that today's kernel fails too. The gate then cannot tell the kernel from the rest of the pass, and the
  choice goes to the maintainer. No re-run with another bar.

**Stopping rule.** Fixed N, one pass per arm, no early stop. An interrupted arm is re-run whole.

**Differences from the 128 and 64 gates, and why.**
1. **Quantization `q4k`, not `int4`.** int4 Phi-3 does not run on Metal (its activations overflow there). This changes what (c) compares: at int4 the exact
   path rounds activations to int8 and the batched pass keeps f16, so the pass had room to be closer to the reference. At `q4k` the exact path keeps f32
   activations and the pass rounds to f16, so the pass has no such room, whichever attention kernel it runs. That makes the gate harder here, not easier. The
   bars stay; the second arm shows how much of any miss is the kernel.
2. **The confirmation cell at 3,900 uses set B, not set A.** Set B's references exist (2026-11-22, checked there against this checkpoint); set A's would take about
   an hour to build. It never gated and does not here. It runs on the steel arm only.
3. **References are built on an amd64 Linux box with 62 GB,** as Phi-3's existing ones were: f32 weights are 15 GB and do not fit the 16 GB Mac.
   The 1.5B's and 0.5B's were built on the Mac. Same test, same f32 weights and activations.
4. **The harness gains** a `P3M` cell, `q4k` as a value of `GOINFER_METAL_GATE_QUANT`, and a check that every layer ran the arm's kernel. Scoring is untouched.

**Run.** Apple M1 Pro, 16 GB; the checkpoint (`Phi-3-mini-4k-instruct-q4`, `q4k`) on its internal SSD; resident context 4,096; under the exclusive timing lock. It is not timed,
so load does not void it. The binary is the candidate branch with head dim 96 admitted. Estimate: references 15 minutes; steel arm 11 minutes plus 26 for the
confirmation cell; second arm 11. Under 2 hours.

**After a pass, read only, no bar:** time to first token through the served binary, before and after, at 512 and 3,900 tokens, in the order A B B A in one
session; decode after a long prompt; peak memory of both builds.
