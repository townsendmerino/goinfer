# Metal prefill attention at head dim 96 (PF10 fix A): fidelity gate, registered 2026-12-18 before any reading

**Status: AMBIGUOUS by the registered rule, 2026-12-18. The kernel stays off at head dim 96; no product code changed.** The fast kernel passed (a) and (b) and
failed (c), and today's kernel fails (c) on the same references. The choice goes to the maintainer (§ "Result"). Everything down to "Result" is the registration, as
committed in `e305e266c` before any reading.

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

## Result, 2026-12-18

Phi-3-mini 4k, `q4k`, Apple M1 Pro, 16 GB, macOS 26.7.3, AC power, desktop apps open, exclusive timing lock. Each arm against the CPU f32 references, set A, 1,920 positions:

| | one token at a time (exact) | fast kernel, head dim 96 | today's kernel |
|--|--|--|--|
| (a) hard flips | 0 | 0, **true** | 0, true |
| (b) top-1 agreement | 99.06% | 99.06%, **true** (d = 2) | 99.06%, true (d = 0) |
| (c) pooled mean KL | 0.00076429 | 0.00077026 (1.0078x), **false** | 0.00077493 (1.0139x), false |
| (c) prompt cells no higher than exact, at least 15 of 30 | | 15, holds | 12, does not |
| (c) worst cell, at most 1.1x | | 1.016x (512), holds | 1.031x (512), holds |
| **printed verdict** | | **DOES NOT SHIP** | DOES NOT SHIP |

Per cell, mean KL as a multiple of exact's, and agreement:

| K | exact KL | fast kernel | today's kernel | agreement: exact / fast / today's |
|--|--|--|--|--|
| 256 | 0.00078838 | 1.004x | 1.006x | 99.1 / 99.1 / 99.1% |
| 512 | 0.00080007 | 1.016x | 1.031x | 99.1 / 98.9 / 99.1% |
| 1,024 | 0.00070443 | 1.003x | 1.004x | 99.1 / 99.2 / 99.1% |
| 3,900, set B, not deciding | 0.0050 | 0.0052 | not run | 97.3 / 97.3 / not run |

- **Why ambiguous and not fail:** the registration calls it ambiguous when steel fails only criteria today's kernel fails too. It fails (c) alone, and so does today's.
- **The two kernels differ by less than the test can see.** Fast minus today's mean KL is −4.7e-6, with a standard error of 3.7e-6 over the 30 prompt cells; the fast kernel is lower in 15 of 30.
  Fast minus exact is +6.0e-6, standard error 4.6e-6. Both batched arms sit about 1% above exact.
- **Why (c) has no room here, as the registration warned:** exact keeps f32 activations at `q4k` and the batched pass rounds to f16, so "no higher than exact" asks the pass to beat an arm that
  rounds less. At `int4`, where heads 128 and 64 passed it, the exact path rounds activations to int8.
- **At 3,900 (not deciding):** no hard flips, the same agreement, KL about 4% above exact, lower on 3 of 10 prompts. Today's kernel was not run there.

**Validity.** No void cell: all 40 references match their prompts, and every batched pass ran the arm's own kernel on all 32 layers. Loads at the two starts were 3.39 and 0.96. Swap in use rose 52 MB over the run.

**Runs (PST).** References 10:14 to 10:39 on the Linux box, 25 minutes against an estimate of 15. Steel 10:40 to 11:19, today's kernel 11:19 to 11:31. The harness printed KL to four decimals,
which hides a 1% difference, so both arms' decision cells were repeated from 11:32 to 11:54 with eight printed. That repeat changes no score and no bar; its verdicts are the same, and the KL figures for
K up to 1,024 above are its.

**Not run, because the gate did not pass:** the served before and after, decode after a long prompt, and peak memory. The row-major `gemm_kq` change was to follow this one's pull request, so it was not started.

**Choices for the maintainer:**
1. **Admit head dim 96 on this reading.** For it: no hard flips, the same agreement, and KL no worse than the kernel it replaces, with about 10.7 s off a 3,900-token prompt in process. Against: it sets aside a registered
   criterion after the fact.
2. **Register a new gate that asks the question this one could not:** fast kernel against today's, non-inferiority on the same references. The `q4k` batched pass itself was admitted that way
   ([record](../op6mp-2026-11/README.md): agreement margin 1 point, KL margin 0.10), at K = 512 and 2,048. It would need fresh prompts (set B at the shorter depths), since these readings are known.
3. **Leave it off.**

## Files

`candidate.patch` (the admission, its test and the harness changes; applies to `e305e266c`), `run-gate.sh`, `p3m-seta-refs.sha256` (the references themselves are about 240 MB and stay out of the repository),
`raw/refs.log`, `raw/gate.log`, `raw/digits.log` (the repeat).
