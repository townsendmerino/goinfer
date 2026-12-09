# PF5a: fewer launches and no per-expert slot upload in the CUDA expert-major prefill

<!-- citations-at: 868aeca4a -->

**Status: graded on 2026-12-09. All four conditions of the bit-identical speed rule hold, so the change ships under
it.** The rule is the repository's standing one (`CLAUDE.md`, "Measurement discipline"); the design below was fixed in
`run-pairs.sh` before the run.

The change merged as pull request 1679 (`e41b89472`) on 2026-12-09 while this gate was running. This record is its
reading on Qwen3.6-35B-A3B, taken on that commit with the split harness beside it.

**Answer.** On Qwen3.6-35B-A3B (int4 bundle, expert staging, `-ctx 32768`) on an RTX 2070 SUPER (8 GB), a cold
2,048-token prefill goes from 12.39 s to 11.49 s (median of ten interleaved pairs, 1.077×, ten of ten faster) and a
cold 16,384-token one from 152.7 s to 145.4 s. The residual of every row is the per-row path's, bit for bit. It is a
small gain: launches fall from 702,075 to 292,875 at cold 2,048, but the router still runs two launches a row.

## What changed

In `backend/cuda/moe_expert_major.go:cudaResident.prefillMoEExpertMajorRun`:

- the slot index a routed-expert launch reads comes from a table uploaded once a layer-pass, in place of a 4-byte
  synchronous upload for every admitted expert;
- the route phase's norm runs once over the pass's rows;
- the shared expert runs as batched GEMVs and one activation launch over the pass's rows, in place of a call a row;
- the grouped expert scratch is sized to the largest group of pairs, not to the pass, and the routed scratch is
  released before the shared expert's is taken.

## The rule and the readings

| condition | reading |
|---|---|
| same bits | `TestMoEExpertMajorCUDA_residualIdenticalReal`: expert-major equals the per-row path on all 2,252,800 residual elements of 1,100 rows of the 35B; `TestMoEExpertMajorCUDA_residualIdentical` passes on the four tiny fixtures that run (`identity.log`) |
| memory not higher | peak device bytes live in a pass: 305.15 MiB in both arms at cold 2,048 (every one of the 20 cells). Bytes allocated over the pass rise, 6,276 to 7,383 MiB in 1,018 and 1,498 allocations: more, shorter-lived buffers |
| faster on at least 9 of 10 timed pairs | 10 of 10; ratios 1.066 to 1.083, median 1.077 (`pairs.log`) |
| replaces code | the per-expert slot upload, the per-row norm and the per-row shared expert are gone from this path; the per-row shared expert remains only for a layer the batched form does not serve |

Pairs: one fresh process a cell, order old new / new old alternating, the timed number is
`TestPrefillDecomp`'s unprofiled wall at cold 2,048; old arm is main at `bb3ad4ea3` with the split harness, new arm is
this change on the same tree. The 1-minute load average at each cell's start was 1.5 to 2.5 against a void bar of 8.

## Decomposition after the change (`decomp-new.log`), seconds

| cell | wall before | wall after | route | admit | expert | shared | fold | attn |
|---|---|---|---|---|---|---|---|---|
| cold 2,048 | 12.46 | 11.60 | 3.62 | 2.77 | 2.06 | 0.73 | 0.04 | 0.90 |
| cold 8,192 | 62.71 | 59.14 | 14.50 | 10.96 | 8.24 | 2.91 | 0.17 | 16.45 |
| 2,048 at depth 6,144 | 19.49 | 18.62 | 3.63 | 2.72 | 2.06 | 0.73 | 0.04 | 7.94 |
| cold 16,384 | 152.70 | 145.36 | 29.02 | 21.82 | 16.46 | 5.83 | 0.35 | 60.24 |
| 2,048 at depth 14,336 | 24.37 | 23.44 | 3.65 | 2.73 | 2.07 | 0.73 | 0.04 | 12.70 |

"Wall before" is the `PF0` record's reading (`docs/measurements/pf0-cuda-prefill-price-2026-12-09/README.md`), one
run on another build of the same expert-layer code; the pairs above are the comparison, this column is context.
Before the change the same split at cold 2,048 read route 3.88, admit 2.93, expert 2.03, shared 1.06, fold 0.04.

## Limits and what is left

- The real-checkpoint identity ran 1,100 rows in one pass (the plan at `-ctx 8192` takes 2,048-row passes). The test
  now defaults to 2,100 rows at `-ctx 32768`, three passes, and fails if its rows fit one.
- Two tiny Gemma 4 MoE fixtures skip in `TestMoEExpertMajorCUDA_residualIdentical` on this checkout (not present), so
  the slot table's use in `prefillGemma4ExpertMajorRun` has no device reading here.
- The route phase is still the largest part of the expert layers: the router GEMV and the top-k run a row at a time.
  The expert cache takes no hits in prefill (`moeHits=0` in every cell).
