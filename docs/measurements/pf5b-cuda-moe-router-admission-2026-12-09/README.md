# PF5b: a batched router and resident-first admission in the CUDA expert-major prefill

<!-- citations-at: 5b5c21e63 -->

**Status: graded on 2026-12-09. The conditions of the bit-identical speed rule hold, so the change ships under it.**
The rule is the repository's standing one (`CLAUDE.md`, "Measurement discipline"); the design was fixed in `run-gate.sh`
before the run.

**Answer.** On Qwen3.6-35B-A3B (int4 bundle, expert staging, `-ctx 32768`) on an RTX 2070 SUPER (8 GB), a cold
2,048-token prefill goes from 11.48 s to 7.45 s (median of ten interleaved pairs, 1.54×, ten of ten faster) and a cold
16,384-token one from 145.4 s to 113.3 s. Attention is now the largest part of a deep prefill: 60.4 s of the 113.3 s.

## What changed

In `backend/cuda/moe_expert_major.go:cudaResident.prefillMoEExpertMajorRun`:

- **The router.** The router projection and the top-k ran one launch each a row. `gemv_f32_a8_rows` and `moe_route_rows`
  (`backend/cuda/moe_rows.cu`) run them over every row of a pass in one launch each, with the per-row kernels' arithmetic
  in the per-row order.
- **The admission order.** A pass admitted its experts in ascending id, which evicted the residents the previous pass
  left before reaching them, so the cache took no hits in a prefill. `moecache.AdmissionOrder` puts the residents first
  and the rest by ascending row count. The fold reads its pairs in rank order, so the order of admission does not reach
  the residual.

## The rule and the readings

| condition | reading |
|---|---|
| same bits | `TestMoERows_routerEqualsPerRow`: the batched router's 16,428 logits and 3,219 routed (expert, weight) pairs equal the per-row kernels' over softmax, sigmoid, bias, norm, scale and group configurations. `TestMoEExpertMajorCUDA_residualIdentical` passes on the four tiny fixtures that run. The last-row logits of the cold 2,048 cell hash the same with the batched router on and off (`19a448a385cf36a5`, `pairs.log` and `admit-only.log`). On the real checkpoint (`identity-real.log`) expert-major equals the per-row path on all 4,300,800 residual elements of 2,100 rows over three passes, with 3,203 cache hits in the expert-major arm, and `TestPrefillMoE_real26B` passes on Gemma 4 26B |
| memory not higher | peak device bytes live in a pass: 305.15 MiB in both arms in all 20 cells. The router's logits are one more buffer of rows × experts floats a layer-pass (1 MiB here), released before the experts run |
| faster on at least 9 of 10 timed pairs | 10 of 10; ratios 1.538 to 1.550, median 1.54 (`pairs.log`) |
| replaces code | the per-row router launches and the ascending-id order are gone from this path; the per-row kernels stay for a model the batched ones do not load for, and for decode |

Pairs: one fresh process a cell, order old new / new old alternating, the timed number is `TestPrefillDecomp`'s
unprofiled wall at cold 2,048; old arm is main with `PF5a`, new arm is this change. The 1-minute load average at each
cell's start was under 3.1 against a void bar of 8.

**The two parts apart** (cold 2,048, one cell each): with the batched router switched off in the new binary the wall is
10.68 s, so the admission order alone takes 11.48 s to 10.68 s (cache hits 0 to 4,435 of 14,732 admissions; uploads
2.77 s to 1.90 s) and the router takes the rest (route 3.63 s to 0.35 s).

## Decomposition after the change (`decomp-new.log`), seconds

| cell | wall before | wall after | route | admit | expert | shared | attn | dense |
|---|---|---|---|---|---|---|---|---|
| cold 2,048 | 11.60 | 7.52 | 0.35 | 1.96 | 2.03 | 0.73 | 0.90 | 1.36 |
| cold 8,192 | 59.14 | 42.85 | 1.41 | 7.73 | 8.17 | 2.93 | 16.51 | 5.47 |
| 2,048 at depth 6,144 | 18.62 | 14.56 | 0.35 | 1.92 | 2.04 | 0.73 | 7.99 | 1.37 |
| cold 16,384 | 145.36 | 113.29 | 2.82 | 15.40 | 16.34 | 5.86 | 60.42 | 10.94 |
| 2,048 at depth 14,336 | 23.44 | 19.38 | 0.35 | 1.93 | 2.04 | 0.73 | 12.77 | 1.37 |

"Wall before" is the `PF5a` record's reading (`docs/measurements/pf5a-cuda-moe-prefill-2026-12-09/README.md`), one run;
the pairs above are the comparison.

## What is left, by part (cold 16,384)

- Attention, 60.4 s: the exact kernels read a KV head's keys and values again for each of the 8 query heads that share it.
- Expert launches, 16.3 s: about 1e12 integer multiply-adds a second, so the time is the kernels', not the launch count's.
- Uploads, 15.4 s, at about 9 GiB/s: 70% of admissions still miss with 56 slots a layer against about 185 distinct
  experts a 1,024-row pass. They run one after the other with the expert kernels.
- Dense projections 10.9 s, the shared expert 5.9 s.
