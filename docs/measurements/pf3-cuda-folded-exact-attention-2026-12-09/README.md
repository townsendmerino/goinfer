# PF3: exact prefill attention that reads a KV head once for its query heads, at every depth

<!-- citations-at: 62e07ac72dc42c3f69c802359d3a6d71e1afe95d -->

**Status: graded on 2026-12-09.** The kernels write the bits of the ones they replace. Where they replace the
row-batched kernels they meet the repository's bit-identical speed rule (`CLAUDE.md`, "Measurement discipline").
Where they replace `attn_batched` below its bound they raise a pass's peak scratch by up to 64 MiB, so that part does
not ship under the rule. It ships on a maintainer decision of 2026-12-09: the prefill gain is taken at that price, for
every model with a layer these kernels serve, with the score scratch counted in the load margin and the per-prompt
bound so the plan sees it.

**Answer.** On Qwen3.6-35B-A3B (int4 bundle, expert staging, `-ctx 32768`) on an RTX 2070 SUPER (8 GB), a cold
16,384-token prefill goes from 89.3 s to 61.2 s with the kernels at every depth, and from 113.3 s before them
(`docs/measurements/pf5b-cuda-moe-router-admission-2026-12-09/README.md`). Attention falls from 60.4 s of that prefill
to 8.4 s. The logits are the same bits in every arm.

## What changed

`backend/cuda/prefill_splitkv.cu` gains `splitkv_scores_fold` and `splitkv_vsum_fold`. The row-batched exact kernels
read a KV head's keys, and then its values, once for each query head that shares it (8 here); the folded ones read
them once and feed every sharing head's accumulators from that read. Each (row, head, key) score and each
(row, head, dim) output keeps its own accumulator and operand order, so every float is the unfolded kernels'.

- **Past the bound** (a row attending more than 12,160 keys), `backend/cuda/prefill_splitkv.go:cudaResident.prefillSplitKVAttn`
  launches the folded kernels for a causal layer with no sliding window and no image blocks whose query heads share KV
  heads (`splitKVFoldServes`). Other layers keep the unfolded kernels.
- **At every depth** (`cudaResident.foldEveryDepth`), the same layers take the folded kernels below the bound too, in
  place of `attn_batched`, on a model the fused attention cannot serve: a head dim other than 64 or 128, or a model
  class `choosePassKernels` keeps exact. A model the fused attention may serve keeps its routes and its prices.
- **The price.** The score store is rows × heads × keys floats, capped at 64 MiB by the rows a launch group takes
  (`prefillSplitKVPlan`). `PrefillSpanScratchBytes` and the load margin now price it at every context for a model with
  an every-depth layer; before, only a context past the bound priced it.

## The rule, where the folded kernels replace the row-batched ones

| condition | reading |
|---|---|
| same bits | `backend/cuda/kernels/prefill_splitkv_test.go:TestPrefillSplitKV_rowsEqualAttnBatched`: every folded instance equals `attn_batched` on each case without a window, at f32 and f16 KV (`kernels.log`). `TestPrefillSplitKV_timeAtDepth`: 0 of 262,144 floats differ from the unfolded kernels at 13,376 keys, every instance. On the real 35B the logits hash is equal with the kernels off and on in every cell below |
| memory not higher | peak device bytes live in a pass: 369.20 MiB in both arms (the folded kernels use the unfolded ones' score store) |
| faster on at least 9 of 10 timed pairs | 10 of 10 at cold 2,048 with every exact span routed to the row kernels (`-decomp.splitkv`), the fold toggled by a test seam: median 1.102 (7.35 s to 6.66 s; ratios 1.101 to 1.104), `pairs-fold.log` |
| replaces code | the unfolded kernels no longer run for a layer the folded ones serve; they stay for sliding-window layers, image blocks and a head grouping with no folded instance |

Kernel timing, 64 rows at 13,376 keys, 16 query heads over 2 KV heads, head dim 256 (`kernels.log`, the instance the
model takes: 4 rows a scores block, one row a value-sum thread):

| KV | unfolded: scores + softmax + value sum | folded | ratio |
|---|---|---|---|
| f32 | 24.22 + 0.50 + 8.87 = 33.58 ms | 2.82 + 0.50 + 2.38 = 5.70 ms | 5.9× |
| f16 | 24.45 + 0.50 + 9.52 = 34.47 ms | 2.69 + 0.50 + 2.64 = 5.83 ms | 5.9× |

f16 KV does not make these kernels faster: they are bound by the multiply-adds, not by the bytes read.

An earlier build of the value-sum kernel, one instance a kernel where this one dispatches over three, read 1.75 ms for
the same launch (5.06 ms in all, 6.6×). The difference was not investigated; it is about a tenth of the attention time
at this depth.

## Every depth: readings

One process an arm, one binary, the every-depth route held to the bound in the "bound" arm (`decomp-bound.log`,
`decomp-depth.log`); seconds, one unprofiled run and one profiled run a cell. The logits hash is equal across the two
arms in every cell. These two logs, `decomp8k-depth.log` and the served cell below were read at branch commit
`2b199afc7`; the commits between it and the pinned one are a scope that keeps a fused-attention model's routes
(nothing for a recurrent model), test changes and merges of main. This tree's other timed logs were read at `42d1fe17e`,
and the "before" arms on binaries of main from before the folded kernels. The commits from `42d1fe17e` to the pinned one
change tests, goldens, the softcap guard below (no model timed here has a softcap) and three integer expressions in
`prefill_splitkv.cu` whose three PTX files rebuild byte-identical.

| cell | wall, bound only | wall, every depth | attention, bound only | attention, every depth |
|---|---|---|---|---|
| cold 2,048 | 7.46 | 6.73 | 0.90 | 0.11 |
| cold 8,192 | 42.86 | 28.22 | 16.52 | 1.91 |
| 2,048 at depth 6,144 | 14.55 | 7.42 | 7.98 | 0.83 |
| cold 16,384 | 89.33 | 61.22 | 36.71 | 8.45 |
| 2,048 at depth 14,336 | 8.70 | 8.73 | 2.12 | 2.12 |

The last row is past the bound in both arms, where both run the folded kernels.

**Ten interleaved pairs** at cold 2,048 in one process, the route toggled by a test seam, order off on / on off
alternating (`pairs-depth.log`): the every-depth route is faster in 10 of 10, median 1.118 (7.46 s to 6.68 s; ratios
1.114 to 1.119); the logits hash is equal in all 22 cells; the 1-minute load average at a cell's start was 1.7 to 3.1
against a void bar of 8. The harness is `backend/cuda/prefill_decomp_test.go:runDecompPairs`.

**Memory.** Peak device bytes live in a pass at cold 2,048: 369.20 MiB with the route against 305.15 MiB without, the
score store a prompt under the bound did not allocate before. At `-ctx 8192`, where a pass takes 2,048 rows, 674.32
MiB against 610.29 MiB. The load plan at `-ctx 8192` prices 529 MiB of pass scratch where it priced 465 MiB, and
keeps what it had: 2,048-row passes, 64 expert-cache slots a layer, 809 MiB free beyond the reserve
(`plan-old-ctx8192.log`, `decomp8k-depth.log`). At `-ctx 32768` the margin already priced the store, and the plan is
unchanged: 1,024-row passes, 56 slots.

**The real-model margin gate** (`KSH6C_MARGIN=1`; `margin.log`, `margin-big.log`): `TestKSH6C_marginPriced`,
`TestKSH6C_marginPriced7B8B` and `TestKSH6C_marginPriced26B` (`backend/cuda/ksh6c_margin_test.go`) pass on this tree. The
planned margin equals the built resident's on each of eight real checkpoints: Qwen2.5-Coder 0.5B and 1.5B, Qwen2.5-7B,
Qwen3-8B, Qwen2.5-VL-3B, Gemma-3-4B and Gemma-4-E2B at context 16,384, and Gemma-4-26B at context 4,096. Only the last
is a context under the bound, where the price is new.

**Gemma-4-26B's plan at context 4,096**, before and after (`margin26-base.log`, `margin-big.log`): 32 expert-cache
slots a layer in both. The margin goes from 244.8 MiB to 308.8 MiB and the pass scratch the width plan prices from
144 MiB to 208 MiB: the score store's 64 MiB. A load whose slack is under 64 MiB would give up a cache slot (about
98 MiB a slot across the 26B's layers); this one does not.

Its prefill with the route held and free writes the same logits at cold 2,048 and at cold 3,900, at a peak pass
scratch of 123.45 MiB and 187.48 MiB (`decomp26-bound.log`, `decomp26-depth.log`). The walls in those two logs are
VOID as a timed reading and are not quoted as a result: the held arm started at a 1-minute load average of 8.5, over
the void bar, from the checkpoint load just before it (19.69 s and 41.64 s held, 18.56 s and 36.91 s free).

## Which models change

A layer takes the route when the folded kernels serve it and the fused attention cannot serve its model
(`cudaResident.fusedMayServe`): the fused lever off, a head dim other than 64 or 128, or a recurrent model, an E-model
or a per-32 activation load. A model the fused attention serves keeps `attn_batched` below the bound and its present
prices; `backend/cuda/kv3_tiled_test.go:TestKV3Tiled_spanScratchMatchesThePass` holds the priced bytes to the bytes a
pass allocates in both classes.

**A model with an attention softcap (Gemma 2) takes none of the row-batched kernels, at any span**
(`cudaResident.prefillSplitKVReady`). `prefill_splitkv.cu` has no capped build: its scores are the scaled dot product
alone. The first form of this change routed a capped model's layers to the folded kernels below the bound, and the
device suite caught it: `backend/cuda/gemma2_softcap_test.go:TestGemma2Softcap_prefillBitIdentical` failed on both tiny
Gemma 2 fixtures (`suite-first-head.txt`). The same test now also asserts that no layer of a capped model routes there.
Before this change a capped pass past the bound took the uncapped row kernels as well; it now declines to the
sequential path, which applies the cap. Gemma 2's trained context is 8,192, under the bound, so no reading here
changes.

**A second family: Gemma-3-4B** (`gemma-3-4b-it-Q4_K_M.gguf`, head dim 256, `-ctx 12000`, 512-row passes; three
unprofiled runs a cell). Its sliding-window layers keep `attn_batched`; its global layers take the route. The logits
hash is equal in all three arms at both depths.

| cell | main before the folded kernels | this tree, route held to the bound | this tree | attention, held | attention, this tree |
|---|---|---|---|---|---|
| cold 2,048 | 2.249 s | 2.244 s | 1.977 s | 1.44 s | 1.17 s |
| cold 8,192 | 14.817 s | 14.816 s | 9.784 s | 11.61 s | 6.56 s |

Peak device bytes live in a pass: 70.51 MiB before and with the route held, 102.52 MiB at cold 2,048 and 134.52 MiB at
cold 8,192 with it: the score store, 32 MiB for a 512-row group at 2,048 keys and the 64 MiB cap from there
(`gemma3-old.log`, `gemma3-bound.log`, `gemma3-depth.log`).

## Tests on the device

Identity and accounting tests on the tiny families and the real 35B, chosen by name (`identity.log`, at `42d1fe17e`):
49 pass, 12 skip (an absent asset or an opt-in), 1 fails. The failure is
`backend/cuda/kv3_longprefill_test.go:TestKV3_gluQuantWritesInPlace`, whose equality held a pass's allocations to
`PrefillScratchBytes` alone; a pass on that fixture now allocates the score store, which `prefillSpanScratchPass` prices,
and the test adds it as `TestKV3Tiled_spanScratchMatchesThePass` does.

**The whole device suite** (`docs/measurements/cuda-device-suite-2026-10-18/run-cuda-device-suite.sh`), which the tests
chosen by name did not stand in for. Its first run, on the head before the pinned one (`suite-first-head.txt`): 1,474
pass, 10 fail. Five were this change's and are fixed at the pinned commit:

| test | what it caught | fix |
|---|---|---|
| `TestGemma2Softcap_prefillBitIdentical` (three lines) | a capped model routed to kernels with no cap | the softcap guard above |
| `kernels.TestKernelFMALint` | three integer expressions the lint read as float multiply-adds | an array subscript and a key macro; PTX byte-identical |
| `kernels.TestAttnKernelDigests_tableCoversTheSource` | the two folded kernels were not in the attention digest table | 88 cases added; the 2,400 digests already recorded are unchanged |
| `TestBackendMemoryCensus_cuda` | the planned margin of the tiny fixtures rose | the golden is refreshed: see below |

Five were on main already, and the suite's runner confirmed each by name on main's head `f293650d9`
(`suite-main-head.txt`): `TestKernelLocalMemoryCensus` (pull request 1681's batched router was not pinned; pull request
1684 pins it and measures its pool, and is merged into this branch), `TestPrefillLaunch_sequencesHoldTheGolden`
(below), and `TestCUDAStep_tableEqualsTheFlagList` and `TestWalk_equalsLegacy`, both on the LFM2, LFM3 and Spark tiny
fixtures and unrelated to this change.

**The memory census golden** (`backend/cuda/testdata/sb2_cuda_mem_census.amd64.txt.gz`): 922 of 1,181 lines change, in
the margin field alone, by 16, 32 or 64 MiB (4, 794 and 124 lines). No line's context, KV slots, expert-cache slots or
prefill width changes. 60 fixtures move; the 13 that do not include the three Gemma 2 fixtures and the sliding-window
one.

**The suite on the pinned commit** (`suite-pinned-head.txt`): 1,482 pass, 3 fail, 301 skip for a reason other than the
device. The three are main's own: `TestPrefillLaunch_sequencesHoldTheGolden`, `TestCUDAStep_tableEqualsTheFlagList` and
`TestWalk_equalsLegacy`.

`backend/cuda/prefill_tails_identity_test.go:TestPrefillLaunch_sequencesHoldTheGolden` is red on this tree and was red
on main before it (the golden holds 4,667 lines and the test produces 7,042 on both; `golden-base.log.gz`,
`golden-this-tree.log.gz`; the device job has reported it red on main since 2026-12-04, issue 1556). This change alters launch sequences
on purpose wherever a layer takes the route. The golden's refresh, with each cause named, is a pull request of its own.

## Served: the four requests of the PF0 record

One cell with the batched router and admission order of pull request 1681 (`served-d1.txt`; wall seconds;
the response text hash of each request equals the PF0 baseline's):

| request | PF0 baseline | pull request 1681 and the folded kernels past the bound | this tree | llama.cpp |
|---|---|---|---|---|
| r1: cold 16,375 tokens | 158.1 | 94.6 | 66.9 | 45.4 |
| r2: 8,177 tokens appended at 16,376 | 118.1 | 40.5 | 42.2 | 23.4 |
| r3: 2,069 tokens appended at 24,554 | 35.0 | 11.4 | 12.2 | 6.0 |
| r4: the 26,623-token prompt cold, 64 tokens out | 313.4 | 147.9 | 122.5 | 1.5 (reuses its cache) |

r2 and r3 are past the bound, where the middle column already ran the folded kernels; their difference from it is one
cell's against another's, not an effect.

## What is left, by part (cold 16,384, 61.2 s)

Expert kernels 16.3 s, expert uploads 15.4 s, dense projections 10.9 s, attention 8.4 s, the shared expert 5.9 s, the
router 2.8 s, the recurrence 1.1 s. Attention at 24,000 keys is about 1.5 ms a token; what would lower it further is
a tensor-core kernel for head dim 256, which is not bit-identical and needs a fidelity gate.

## Files

| file | what |
|---|---|
| `kernels.log` | kernel equality against `attn_batched` and the timing at 13,376 keys |
| `identity.log` | identity and accounting tests, tiny families and the real 35B |
| `pairs-fold.log`, `pairs-depth.log` | ten interleaved pairs each: folded against unfolded, and the every-depth route against the bound |
| `decomp-bound.log`, `decomp-depth.log`, `decomp8k-depth.log`, `plan-old-ctx8192.log` | the price by part at `-ctx 32768`, and the plan and a cold 4,096 at `-ctx 8192` |
| `gemma3-old.log`, `gemma3-bound.log`, `gemma3-depth.log` | Gemma-3-4B, three arms |
| `margin.log`, `margin-big.log`, `margin26-base.log` | the real-model margin gate, and the 26B's plan on main before this change |
| `decomp26-bound.log`, `decomp26-depth.log` | Gemma-4-26B with the route held and free (walls void, see above) |
| `golden-base.log.gz`, `golden-this-tree.log.gz` | the launch-sequence golden, red on both |
| `served-d1.txt` | the four served requests: wall, token usage, a hash of each response |
| `suite-first-head.txt`, `suite-main-head.txt`, `suite-pinned-head.txt` | the device suite's verdict on the head before the pinned one, on main's head (the failing tests by name), and on the pinned commit |
