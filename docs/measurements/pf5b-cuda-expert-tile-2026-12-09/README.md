# PF5b: the grouped expert GEMV carries four weight rows a warp in the CUDA expert-major prefill

<!-- citations-at: 75e1baefaf967f1e62504975a848c3e19d674764 -->

**Status: graded on 2026-12-09. The conditions of the bit-identical speed rule hold, so the change ships under it.**
The rule is the repository's standing one (`CLAUDE.md`, "Measurement discipline").

**Answer.** On Qwen3.6-35B-A3B (int4 bundle, expert staging, `-ctx 32768`) on an RTX 2070 SUPER (8 GB), a cold
2,048-token prefill goes from 6.67 s to 6.06 s (medians of ten interleaved pairs, ratio 1.100, ten of ten faster) and a cold
16,384-token one from 61.2 s to 56.1 s. The routed experts' kernels go from 16.3 s to 11.5 s of that prefill, and their
uploads (15.3 s) are now its largest part.

## What changed

`gemv_w4a8_moe_rows` (`backend/cuda/moe_rows.cu`) is the GEMV the expert-major prefill runs for each routed expert, twice:
the gate‖up projection and the down projection, over every (row, rank) pair routed to that expert. One warp carried one
weight row for a tile of eight pairs, so each weight word was read once for eight activation rows. A warp now carries
four weight rows for the same tile, so each activation word is also read once for four weight rows. The launch grid
follows (`backend/cuda/moe_expert_major.go:moeRowsGrid`).

Every (weight row, pair) keeps its own accumulator per lane across the whole of K, the per-word rounding, the operand
order and the shuffle tree of `gemv_w4a8_moe`, so each output is the float the one-row body wrote. A weight row past the
last reads the tile's first row and is not written.

## The rule and the readings

| condition | reading |
|---|---|
| same bits | On a gate tree that holds both bodies behind a test seam, `TestMoERows_tileEqualsRows` and the 16 shapes of `TestMoERows_timeTile` compare them float for float: 0 differ, with and without the scattered output index (`kernel-time.log`). On this tree `TestMoERows_kernelsEqualPerPair` holds the kernel to `gemv_w4a8_moe` pair by pair, and `TestMoERows_residualIdenticalToPerPair`, `TestMoEExpertMajorCUDA_residualIdentical`, `TestMoEExpertMajorCUDA_residualIdenticalReal`, `TestPrefillMoE_bitIdentical`, `TestPrefillMoE_real26B` and `TestMoERows_realMellumIdentityAndAB` hold the prefill's residual and logits: 11 tests pass (`identity.log`). One subtest skips by design: the resident path declines `gemma4-moe-kv-tiny`'s shape (its expert width is not a multiple of 32), so it runs no CUDA kernel. The 35B's logits hash is the same in all 20 cells of the pairs, and the four served responses hash as before |
| memory not higher | peak device bytes live in a pass: 369.20 MiB in both arms. The kernel takes no new buffer, and `TestKernelLocalMemoryCensus` passes with its pinned table unchanged: the kernel reserves no per-thread local memory |
| faster on at least 9 of 10 timed pairs | 10 of 10; ratios 1.098 to 1.102, median 1.100 (`pairs-tile.log`) |
| replaces code | the one-row body is deleted; the seam exists on the gate tree only |

Pairs: ten interleaved pairs in one process on the gate tree (branch `pf5-tile-gate` at `1505ac475`, this tree's
production code with the one-row body kept behind the seam), order old new / new old alternating, the timed number is
`TestPrefillDecomp`'s unprofiled wall at cold 2,048. The 1-minute load average at each cell's start was under 2.2
against a void bar of 8.

## The kernel alone

The gate tree's `TestMoERows_timeTile`, one launch over one expert's pairs, microseconds (`kernel-time.log`):

| weight rows × K words | pairs | one row a warp | four rows a warp | ratio |
|---|---|---|---|---|
| 1,024 × 2,048 | 8 | 29.0 | 20.1 | 1.44 |
| 1,024 × 2,048 | 38 | 60.3 | 41.8 | 1.44 |
| 1,024 × 2,048 | 64 | 96.0 | 63.7 | 1.51 |
| 1,024 × 2,048 | 500 | 725.7 | 419.2 | 1.73 |
| 2,048 × 512 | 8 | 27.6 | 22.0 | 1.26 |
| 2,048 × 512 | 38 | 51.0 | 38.2 | 1.34 |
| 2,048 × 512 | 64 | 75.0 | 58.1 | 1.29 |
| 2,048 × 512 | 500 | 538.8 | 398.7 | 1.35 |

These are the rows without the scattered output index; the eight with it read 1.13 to 1.64. A kernel-only figure gives
direction, not the size of the model-level effect: the pairs above are the measure.

## The prefill by part

`TestPrefillDecomp` on this tree against the tree before it (the folded-attention record's `decomp-depth.log`), one run
a cell, seconds; logits identical:

| cell | wall before | wall after | expert kernels before | after | expert uploads after |
|---|---|---|---|---|---|
| cold 2,048 | 6.73 | 6.09 | 2.04 | 1.44 | 1.94 |
| cold 16,384 | 61.22 | 56.07 | 16.34 | 11.45 | 15.27 |
| 2,048 appended at 14,336 | 8.73 | 8.07 | 2.04 | 1.43 | 1.91 |

What a cold 16,384-token prefill is made of now (`decomp-final.log`, 56.1 s): expert uploads 15.3 s, expert kernels
11.5 s, dense projections 10.9 s, attention 8.4 s, the shared expert 5.8 s, the router 2.8 s, recurrence, fold and glue
1.6 s.

## Served: the four requests of the PF0 record

One cell (`served-f1.txt`; wall seconds; the response text hash of each request equals the PF0 baseline's):

| request | PF0 baseline | the folded attention at every depth | this tree | llama.cpp |
|---|---|---|---|---|
| r1: cold 16,375 tokens | 158.1 | 66.9 | 62.3 | 45.4 |
| r2: 8,177 tokens appended at 16,376 | 118.1 | 42.2 | 40.0 | 23.4 |
| r3: 2,069 tokens appended at 24,554 | 35.0 | 12.2 | 11.6 | 6.0 |
| r4: the 26,623-token prompt again, 64 tokens out | 313.4 | 122.5 | 115.2 | 1.5 |

## The device suite

The whole CUDA device suite on this tree's code head (`811db6e0f`, before the merge of main that brought the launch
golden's refresh), on an RTX 2070 SUPER with driver 620.70.06:

- **Full run** (`suite-full.txt`): 1,395 pass, 3 fail. Two fail on main without this change, on the LFM2, LFM3 and Spark
  tiny fixtures: `TestCUDAStep_tableEqualsTheFlagList` and `TestWalk_equalsLegacy`. The third,
  `TestPrefillLaunch_sequencesHoldTheGolden`, was red on main until the golden's refresh merged; it is re-read below.
- **The run placed no generated fixtures** (its `fixtures:` line reads 0 copied), so 55 tests skipped with "no fixture"
  that a run on another branch the same evening passed: the Gemma 4 tiny families, KV4b, the CUDA graph tests. They were
  run again by name on the same head with the fixtures placed (`suite-by-name.txt`, the names in
  `suite-by-name-tests.txt`): 187 pass, the launch golden fails as above, and one subtest skips by design
  (`gemma4-moe-kv-tiny`, above).

After merging main, which carries the golden's refresh, `TestPrefillLaunch_sequencesHoldTheGolden` passes on this tree
(`75e1baefa`), and a re-record leaves the golden unchanged: none of its fixtures launches the expert-major path, so the
kernel's new grid moves no line (`golden.log`).

## Files

| file | what |
|---|---|
| `identity.log` | the identity tests on this tree, tiny families and real checkpoints |
| `kernel-time.log` | the gate tree's float-for-float comparison and kernel timing |
| `pairs-tile.log` | the ten interleaved pairs on the gate tree |
| `decomp-final.log` | the decomposition on this tree: cold 2,048, cold 16,384, 2,048 appended at 14,336 |
| `served-f1.txt` | the four served requests: wall, token usage, a hash of each response |
| `suite-full.txt` | the device suite's verdict on the code head, with its provenance |
| `suite-by-name.txt`, `suite-by-name-tests.txt` | the re-run of the tests that skipped for want of fixtures, and their names |
| `golden.log` | the launch golden on the merged tree: re-recorded, then read without the flag |
