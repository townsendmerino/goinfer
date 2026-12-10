# PF4 probe: the tensor-core GEMM on Qwen3.6-35B-A3B's batched prefill (registered and read, 2026-12-09)

**Status: read on 2026-12-09. Both arms FAIL by the registered rule, so PF4 is recorded negative for this family at this
GEMM and no fidelity gate is built.** The result is the last section; everything above it is the registration as written.

Registered 2026-12-09 13:51 PST, before the probe's first run. Tier 1, by day, on an RTX 2070 SUPER, 8 GB.

## Question

How far does the tensor-core GEMM (`gemm_w4a8_mma`) move this model's prefill logits from the exact kernels', on real text, to
24,576 tokens, and what does it save? The model runs the exact kernels at every length today for two standing reasons: it is
recurrent (`backend/cuda/prefill.go:cudaResident.choosePassKernels`: the projection error feeds the Gated-DeltaNet state and
compounds), and a prompt past the row-batched attention's bound runs exact by the owner's decision of 2026-10-14
(`docs/measurements/kv3-tiled-exact-2026-10-13.md` §11). The probe decides only whether a full fidelity gate is worth building;
it changes no default, and either exclusion is lifted only on the owner's word.

## Prior evidence, read first

- Gemma-3-4B, a dense non-recurrent model, reads cosine 0.990 to 0.997 against the per-token path with the same GEMM below the
  bound, with one FAIL and two AMBIGUOUS cells on 2026-10-21 and one AMBIGUOUS on 2026-11-24
  (`docs/measurements/g46-gemma3-gemm-fidelity-2026-11-24.md`).
- Past the bound the GEMM missed 0.99 on Gemma-3 at 12,400 tokens, and its whole-prefill gain there was 31.9 s to 23.2 s
  (`kv3-tiled-exact-2026-10-13.md` §10 and §11).
- On this model the batched projections are 0.66 ms of a 3.6 ms token (cold 14,336 tokens, the folded attention at every
  depth), so the most the GEMM can save is under a fifth of a prefill.

## Instrument

`TestPF4_fastGemmProbe` in `prefill_decomp_test.go` on branch `pf4-gemm-probe` (`PF4_REAL=1`), one load of
`qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` as `serve` loads it (`-moe-cache-experts -ctx 32768`), from `~/models` on NVMe.

- **Prompts:** two, each 24,576 tokens of this repository's own Go sources through the model's tokenizer
  (`kv0TextTokens`), offsets 4242 and 9001.
- **Cells:** the last row's logits at 2,048, 8,192, 16,384 and 24,576 tokens, each prompt prefilled once per arm in four
  appended pieces ending at those lengths. Eight cells an arm.
- **Arms**, by the test seam `cudaResident.fastGemmProbe`, in this order per prompt:
  - `exact`: the served default, the reference. It must launch no tensor-core GEMM.
  - `all`: every batched projection takes the GEMM where its shape allows (the attention layers' q, k, v and o, the
    DeltaNet input projections and `dnOut`).
  - `scoped`: as `all`, with the four DeltaNet input projections kept exact, so nothing inexact enters the recurrence directly.
  - The routed experts and the shared expert stay exact in every arm.
- Each arm must launch the GEMM at least once or the run is void.

## Rule (per arm, G46's bar)

- **Cell:** PASS at cosine 0.992 or more with the same argmax; FAIL under 0.99 or a different argmax; AMBIGUOUS between.
- **Arm PASS** (all eight cells pass): its saving is reported to the owner with the cells, and a full gate
  (`internal/fidelity`, N from `scripts/power.py fidelity`, with decode continued from the fast prefill's state) is
  registered before anything is proposed as a default.
- **Arm FAIL** (any cell fails): the arm is closed for this model at this GEMM. If both arms fail, PF4 is recorded negative for
  this family and no gate is built.
- **Arm AMBIGUOUS** (no FAIL, at least one AMBIGUOUS cell): parked; the cells go to the owner with the saving, and nothing is built
  without his word.
- **Speed is read, not graded:** each piece's wall per arm. A saving under 5% of the exact arm's 24,576-token total is
  reported as not worth a gate whatever the cells read.

## Cost

One load (about 1 min) and six prefills of 24,576 tokens at roughly 100 to 130 s each: about 13 min, under the exclusive timing
lock. Stops at the first void arm.

## Result (read 2026-12-09, 20:43 to 20:55 PST)

`probe.log`; driver 620.70.06, under the exclusive timing lock; the load average was not recorded, and the cells
are graded on cosine, not time. The binary is branch `pf4-gemm-probe` at
`3bc6f7352`, which carries the registration (`c653e7421`) and the instrument. The instrument is not merged: its seam
(`cudaResident.fastGemmProbe`) lifts the two exclusions inside `choosePassKernels`, and a closed question does not
earn a bypass at that guard.

Cosine of the last row's logits against the exact arm's; the argmax is equal in all 16 cells:

| prompt | arm | 2,048 | 8,192 | 16,384 | 24,576 | arm |
|---|---|---|---|---|---|---|
| 4242 | `all` | 0.8857 FAIL | 0.9882 FAIL | 0.8645 FAIL | 0.9895 FAIL | |
| 9001 | `all` | 0.9928 | 0.9931 | 0.9832 FAIL | 0.9938 | **FAIL** (5 of 8 cells) |
| 4242 | `scoped` | 0.8175 FAIL | 0.9874 FAIL | 0.9683 FAIL | 0.9913 AMBIGUOUS | |
| 9001 | `scoped` | 0.9936 | 0.9934 | 0.9915 AMBIGUOUS | 0.9939 | **FAIL** (3 of 8 cells) |

- **Both arms fail**, so by the rule PF4 is negative for this family and no gate is built. Every one of the 248,320 logits
  differs from the exact arm's in 15 of the 16 cells, and all but one in the other.
- **Keeping the DeltaNet input projections exact does not rescue it.** The `scoped` arm's worst cell (0.8175) is lower
  than the `all` arm's worst (0.8645), on the same prompt, and at the shallowest depth. The error is not confined to what
  enters the recurrence directly.
- **It depends on the prompt more than on the depth.** Prompt 4242 fails at every depth in `all`; prompt 9001 passes at
  three of four. Neither arm's cosine falls with depth.
- **Speed, read and not graded** (the whole 24,576 tokens, seconds, prompts 4242 / 9001): exact 108.3 / 108.0; `all`
  99.5 / 99.6, a saving of 8.1% and 7.8%; `scoped` 103.8 / 103.9, a saving of 4.1% and 3.8%, under the 5% below which
  the registration calls a gate not worth building whatever the cells read.

**What this closes and what it does not.** It closes `gemm_w4a8_mma` on the batched projections of this recurrent
family. It is not a verdict on a tensor-core attention kernel at head dim 256, whose error enters elsewhere; but the
condition set for building that one (this model tolerating a non-exact kernel at depth) is not met here.
