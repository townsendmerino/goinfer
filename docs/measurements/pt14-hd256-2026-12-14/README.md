# PT14: an hd = 256 fused prefill attention on CUDA, timed on Qwen3.6-35B-A3B's appends (an RTX 2070 SUPER, 8 GB)

**Status: registered 2026-12-14 13:28 PST, before the first timed cell, at the kernel commit `75690bb7a`. The result is the
last section.**

## Why

`docs/measurements/pt14-r3-direct-2026-12-14/README.md` measured the 35B's `r3` append (2,048 tokens onto 24,576 held keys,
written `2,048@24,576`) directly: attention is the largest part of its wall, 4.428 s of 9.280 s, against the MoE FFN's
3.314 s. On `r2` (`8,192@16,384`) the MoE FFN leads by 0.157 s. The model has 16 query heads over 2 KV heads at head dim 256,
and its attention runs the exact folded split-KV kernels today, because the fused tensor-core attention (`attn_fused`) has no
hd 256 entry and a recurrent model's passes run the exact kernels.

## What is built

- **Kernel** `attn_fused_hd256` in `backend/cuda/attn_fused_bm.cu`: `attn_fused_impl<256, 64, 32>`, the same arithmetic as
  every other `attn_fused` entry (f16 K/V tiles, `mma.sync` m16n8k8 with f32 accumulation, online softmax in f32), on a
  64-row query tile and a **32-key** tile.
  - Shared memory: a 64-key tile needs `Ksh[64][264] + Vtsh[256][72]` halves, 70,656 B, over sm_75's 64 KiB a block. A 32-key
    tile needs 37,376 B, under the 48 KiB default, so no opt-in attribute. The query tile stays at 64 rows: Q and O live in
    registers (64 + 128 a thread), so rows cost registers, not shared memory.
  - Registers: 254 (f32 and f16 cache builds) and 255 (int8), 0 B spilled, 0 B local memory (ptxas 12.6, sm_75). The K/V
    staging batch is halved at hd 256 (four 16-byte loads in flight a thread for K, two pairs for V) to get there: at the
    other head dims' batch the f16 and int8 builds spilled 348 B. Every other entry's PTX is byte-identical.
  - The `_kv16` and `_kv8` twins are built from the same source. **This PR serves f16 and f32 caches only**: an int8 cache
    (`--kv i8`) keeps the exact attention, because no fidelity reading covers the `_kv8` build.
- **Opt-in** `GOINFER_CUDA_FAST_PREFILL=hd256`, a new value of an existing knob (no new environment read). It selects the
  default levers plus the hd 256 fused attention. Unlike the other levers it also serves a recurrent (Gated-DeltaNet) model's
  attention layers; that model's GEMMs stay exact. A prompt past the row-batched attention's bound may take it too (that
  bound keeps the GEMM exact, not the attention). Every other class that keeps the fast levers off keeps this one off:
  a tail that needs decode-identical numerics (speculative verify, `HiddenLast`, a batched step), Gemma 4 E-models,
  DeepStack image rows, an unopted per-32 model, `--exact-prefill`, an attention softcap, under 32 rows, under the
  512-token floor. **The default does not change.** Making it the default for hd 256 is the maintainer's call.

## Question

With the opt-in on, is the 35B's append faster than on the served path, by enough to keep, with a fidelity cost inside the
bar this model's tensor-core prefill levers have been graded by?

## Instruments

**Kernel correctness (pass/fail, before anything timed).** `TestAttnFused_vsExact` gains hd 256 cases against
`attn_batched`: M in {1, 7, 64, 65, 512}, startPos in {0, 5, 1024}, seams mha, gqa at 16:2 (the 35B's 8:1), window, sinks,
window+sinks+gqa. Its bars are the int4 `attn_fused` gate's kernel bars, unchanged: max delta 1e-3 of max |V|, per-row cosine
0.9999 on rows conditioned enough to carry a direction. It fails (does not skip) when the hd 256 entry did not load; its first
run is on the base tree's PTX, which has no such entry, to show it red.

**Fidelity, end to end.** `TestPT14_hd256Fidelity` in `backend/cuda/prefill_decomp_test.go` (`PT14_REAL=1`), one load of
`qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` as `serve` loads it (`-moe-cache-experts -ctx 32768`), from `~/models` on NVMe.
Two prompts of 24,576 tokens of this repository's Go sources through the model's tokenizer (offsets 4242 and 9001), each
prefilled once per arm in four appended pieces ending at 2,048, 8,192, 16,384 and 24,576 tokens, so each piece continues
the arm's own KV and recurrent state (the split-chunk continuity a hybrid needs; each piece also runs as 1,024-row passes).
Arms: the served path (the reference) and the opt-in. Eight cells. After the last piece each arm decodes 16 greedy tokens;
their agreement is reported, not graded. The served arm must launch no fused attention; the opt-in arm must launch it and no
tensor-core GEMM. Either check failing voids the run.

The int4 `attn_fused` gate's end-to-end form (`docs/measurements/prefill-l2l3-phase3-2026-09-05.md`) scores against an f32
weight and f32 activation reference; for a 35B that reference needs about 140 GB of weights against this box's 64 GB, so it
cannot be built here. The end-to-end bar below is the one this model's tensor-core GEMM probe used
(`docs/measurements/pf4-cuda-35b-gemm-probe-2026-12-09/README.md`) and G46 before it on Gemma 3.

**Speed.** `TestPrefillDecomp -decomp.ab hd256` (`runDecompAB`), one process per cell, the same load:
- `r3` (primary): `GOINFER_DECOMP_K=26624 -decomp.ctx 32768 -decomp.append 2048 -decomp.nocold`.
- `r2` (secondary): `GOINFER_DECOMP_K=24576 -decomp.ctx 32768 -decomp.append 8192 -decomp.nocold`, after `r3`.
- `GOINFER_DECOMP_MOECACHE=1`, the PT14-r3 record's cells exactly (its prompts are pseudo-random token ids).
- One untimed pass of each arm, one traced pass of each (launch counts, peak live scratch), then **ten pairs, A B then B A
  alternately**: A is the served path (the do-nothing arm), B the opt-in. Every pass prefills the prefix from `Reset` on the
  served path (untimed), so both arms enter the timed append with the same KV, recurrent state and expert-cache contents.
  Only the append is timed. Each arm's last-row logits must hash alike in every pass.
- Metric: per pair, `A wall / B wall` of the append.

## Rule

**Fidelity, per cell:** PASS at cosine 0.992 or more with the same argmax; FAIL under 0.99 or with a different argmax;
AMBIGUOUS between. The arm passes when all eight cells pass.

**Speed, per cell:** *faster* when B is faster in at least 9 of 10 pairs and the median `A/B` is at least 1.05; *slower* when
the median is under 1.00; *ambiguous* otherwise.

**Outcomes** (decided on `r3`; `r2` read by the same rule and reported beside it):
- Fidelity PASS and `r3` faster: the opt-in merges, default unchanged, and the numbers go to the maintainer with the default
  question.
- Fidelity PASS and `r3` ambiguous: parked; the numbers go to the maintainer, nothing merges without his word.
- Fidelity PASS and `r3` slower: the kernel does not merge; recorded negative.
- Fidelity FAIL: the opt-in does not merge and the timed cells are not run (they could not change the outcome); recorded
  negative. Fidelity AMBIGUOUS: the timed cells run, and the result is parked for the maintainer whatever they read.

**Void and stopping.** A pass started with the 1-minute load average above 8.0 (16 cores) or under 2 GiB `MemAvailable` is
void: printed `VOID`, re-run in place up to three times, listed in the result, never averaged. A logits-hash mismatch within
an arm, or a launch check failing, fails the run. Fixed N, no early stop.

## Cost and order

All under the exclusive timing lock (`repotool timing-lock run`), the photo server's two containers paused for the timed
cells. The fidelity run's load is the timed cells' load with the same flags, so it is their fit check, read before they
start. Expected wall: kernel tests about 3 min; fidelity one load (about 1 min) and four prefills of 24,576 tokens at about
50 to 100 s each, about 8 min; `r3` 22 passes of about 79 s of prefix plus the append, about 35 min; `r2` about 30 min.
About 80 min in all, by day.

## Before registration (disclosed)

One smoke pair on `r3`, 13:18-13:28 PST under the exclusive lock (label `pt14-hd256-check`), with the kernel tests: A 9.285 s,
B 5.885 s. A's last-row logits hash `e3433bfb39dd9c27`, the PT14-r3 record's for this cell. The traced passes: A 530 folded
split-KV groups and no fused launch; B 20 fused launches (two passes of 1,024 rows, ten attention layers), no row-batched
group, no tensor-core GEMM; peak live scratch 368.52 MiB in both. B's logits against A's on that cell's last row (random token
ids, not graded): cosine 0.993260, argmax equal. Nothing in the rule or the kernel changed after it.
