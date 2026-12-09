# PF4 probe: the tensor-core GEMM on Qwen3.6-35B-A3B's batched prefill (registration, 2026-12-09)

Registered 2026-12-09 13:52 PST, before the probe's first run. Tier 1, by day, on an RTX 2070 SUPER, 8 GB.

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

`backend/cuda/prefill_decomp_test.go:TestPF4_fastGemmProbe` (`PF4_REAL=1`), one load of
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
