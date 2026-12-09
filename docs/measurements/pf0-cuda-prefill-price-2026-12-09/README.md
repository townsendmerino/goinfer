# PF0: where CUDA prefill time goes on Qwen3.6-35B-A3B (an RTX 2070 SUPER, 8 GB)

<!-- citations-at: e635cb487 -->

**Status: read on 2026-12-09. A pricing run, not a gate: it decides which prefill levers are worth building, and no
rule was registered for it.**

**Answer.** A cold 16,384-token prefill of Qwen3.6-35B-A3B (int4 bundle, expert staging, `-ctx 32768`) takes 152.7 s,
107 tok/s. Attention is 39% of it and is the only part that grows with depth; the routed-expert layers are 53%, flat at
about 4.9 ms a token, and two thirds of that is not weight uploads. The dense projections are 7% and the recurrence 1%.
Every pass ran the exact kernels: no tensor-core GEMM, no fused attention, no asynchronous upload, and the expert cache
never hit.

## What was run

- Machine: an RTX 2070 SUPER (8 GB), a Ryzen 9 5900XT, the box otherwise idle, under the exclusive timing lock,
  2026-12-09.
- Model: `qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` from local NVMe. 40 layers, 256 experts of width 512 with 8 routed
  a token, a shared expert of width 512, 16 query heads over 2 KV heads at head dim 256.
- Instrument: `backend/cuda/prefill_decomp_test.go:TestPrefillDecomp` at `e635cb487`, `GOINFER_DECOMP_MOECACHE=1`,
  `-decomp.ctx 32768 -decomp.append 2048`, one profiled run a cell. Its rows are random token ids. The categories are
  bounded by stream syncs, so their sum runs slightly above the unprofiled wall.
- The plan: passes of 1,024 rows, 56 expert-cache slots a layer.

## Cells (`decomp-k16.log`), seconds

| cell | wall | gemv | attn | rec | glue | moeFFN | launches | synchronous uploads | expert misses |
|---|---|---|---|---|---|---|---|---|---|
| cold 2,048 | 12.46 | 1.35 | 0.90 | 0.14 | 0.02 | 10.03 | 702,075 | 25,471 MiB in 75,442 | 15,044 |
| cold 8,192 | 62.71 | 5.44 | 16.44 | 0.57 | 0.08 | 40.21 | 2,806,419 | 100,641 MiB in 298,468 | 59,552 |
| 2,048 at depth 6,144 | 19.49 | 1.36 | 7.95 | 0.14 | 0.02 | 10.06 | 701,358 | 25,004 MiB in 74,187 | 14,805 |
| cold 16,384 | 152.70 | 10.87 | 60.13 | 1.14 | 0.15 | 80.49 | 5,614,171 | 200,750 MiB in 595,486 | 118,826 |
| 2,048 at depth 14,336 | 24.37 | 1.37 | 12.72 | 0.14 | 0.02 | 10.11 | 702,478 | 25,106 MiB in 74,487 | 14,865 |

In every cell the tensor-core GEMM, fused attention and asynchronous upload counts are 0 and the expert cache has 0
hits. `choosePassKernels` forces the exact kernels for a recurrent model, and `attnFusedFor` serves head dims 64 and 128
only.

## Pass width (`sweep-chunk*.log`): cold 4,096 tokens, `-decomp.ctx 8192` (64 cache slots)

`GOINFER_PREFILL_CHUNK` forces the pass width.

| rows a pass | wall | tok/s | moeFFN | expert misses | uploads | launches |
|---|---|---|---|---|---|---|
| 256 | 39.96 s | 102.5 | 33.44 s | 93,204 | 157,387 MiB | 1,602,975 |
| 512 | 31.63 s | 129.5 | 25.04 s | 53,954 | 91,152 MiB | 1,478,905 |
| 1,024 | 26.73 s | 153.3 | 20.18 s | 30,109 | 50,914 MiB | 1,404,210 |
| 2,048 | 23.86 s | 171.7 | 17.15 s | 16,328 | 27,658 MiB | 1,361,287 |
| 4,096 | out of device memory for the 4,096-row scratch (a 268 MiB allocation) | | | | | |

gemv, attn and rec do not move with the width. Across the four widths moeFFN fits `13.7 s + 0.212 ms × misses`: an
admitted expert (1.69 MiB of weights) costs 0.21 ms, and 3.34 ms a token is not admissions.

## The routed-expert layers, split (`split-cold2048.log`)

The harness was then given a split of moeFFN for a layer on `prefillMoEExpertMajorRun` (sync-bounded like the
categories) and a count of split-KV attention row groups. Cold 2,048 tokens on main at `bb3ad4ea3` plus that harness,
same model and flags:

| part | seconds | share of moeFFN |
|---|---|---|
| route (norm, router GEMV and top-k a row, id readback, bucketing) | 3.88 | 38% |
| admit (expert weight uploads and the slot-index upload) | 2.93 | 29% |
| expert (the admitted experts' three launches each) | 2.03 | 20% |
| shared expert, a row at a time | 1.06 | 10% |
| fold | 0.04 | 0.4% |
| all of moeFFN | 10.09 | |

**The attention kernel past 12,160 keys.** A pass whose rows attend more keys than `attn_batched`'s shared memory
holds takes the row-batched exact kernels (`prefillSplitKVAttn`: scores, softmax and value sum, three launches a group of
rows), which no counter named. With the count added, a cold 16,384-token prefill makes 110 `attn_batched` launches and
740 row groups, and 2,048 tokens appended at 14,336 make 0 and 320 (read on the same harness with the `PF5a` change,
which does not touch attention). So the 0 in the `exactAttn` column of the deep append is the row kernels, at 64 rows
a group.

The largest part is the router, at two launches a row a layer, not the uploads. The upload part agrees with the width
sweep's fit: 14,732 misses × 0.212 ms is 3.1 s.

## What it says about the levers

Cold 16,384 tokens, 152.7 s:

| part | seconds | share | grows with depth |
|---|---|---|---|
| attention | 60.1 | 39% (52% of a 2,048-token append at 14,336) | yes |
| routed-expert layers, not uploads | 55.3 | 36% | no |
| expert uploads (misses × 0.212 ms) | 25.2 | 17% | no |
| dense projections | 10.9 | 7% | no |
| recurrence and glue | 1.3 | 1% | no |

- The routed-expert layers' flat cost is launch count: batch the router, the norm and the shared expert over a pass's
  rows (`PF5a`).
- Uploads can be made fewer or overlapped, not faster: wider passes where the device has room, then an asynchronous
  stream (`PF5b`).
- Attention is the whole depth cost: head dim 256 has no fused kernel, and a recurrent model is held to the exact
  kernels (`PF3`, `PF4`).
- The recurrence is 1%, under the 15% bar that would open a chunked recurrence (`PF6`).

## Limits

- One profiled run a cell, random token ids. A served 16,375-token real prompt on the same build took 158 s against
  this harness's 152.7 s at 16,384, so the totals carry to real text; the split was not measured on real text.
- The split of moeFFN was read at cold 2,048 only. Its parts are flat in depth by construction (none reads the KV).
