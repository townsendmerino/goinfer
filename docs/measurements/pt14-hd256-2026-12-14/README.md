# PT14: an hd = 256 fused prefill attention on CUDA, timed on Qwen3.6-35B-A3B's appends (an RTX 2070 SUPER, 8 GB)

**Status: read 2026-12-14 13:34 PST. Fidelity FAIL by the registered rule (five of eight cells under cosine 0.99, argmax equal in
all eight), so the opt-in does not merge and the timed cells were not run. Registered 13:28 PST, before the first timed cell, at
the kernel commit `75690bb7a`. The result is the
second-to-last section; an addendum after it (not part of the registered rule) separates the kernel's error from the model's
amplification: the kernel has no defect, and relative noise of 1e-7 on the exact path's attention already fails this bar.**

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

## Result (read 2026-12-14 13:34 PST)

**Fidelity FAIL by the registered rule: five of eight cells are under cosine 0.99. So the opt-in does not merge, and the timed
cells were not run (the registered stopping rule).** The argmax is equal in all eight cells, and all 16 greedy decode tokens
after the last piece agree on both prompts. Speed and the default question were never reached; the one smoke pair (above,
1.58x on `r3`) is the only speed reading and is not graded.

| prompt | depth | cosine vs the served path | worst logit difference | argmax equal | cell |
|---|---:|---:|---:|---|---|
| 4242 | 2,048 | 0.779864 | 7.86 | yes | FAIL |
| 4242 | 8,192 | 0.983502 | 2.70 | yes | FAIL |
| 4242 | 16,384 | 0.919144 | 5.29 | yes | FAIL |
| 4242 | 24,576 | 0.976191 | 2.87 | yes | FAIL |
| 9001 | 2,048 | 0.992547 | 1.59 | yes | PASS |
| 9001 | 8,192 | 0.992685 | 1.67 | yes | PASS |
| 9001 | 16,384 | 0.982846 | 2.26 | yes | FAIL |
| 9001 | 24,576 | 0.992994 | 1.30 | yes | PASS |

Greedy decode after 24,576 tokens: 16 of 16 agree (4242), 16 of 16 (9001). The opt-in arm launched the fused attention 240
times per prompt (24 passes of 1,024 rows, ten attention layers) and no tensor-core GEMM; the served arm launched no fused
attention.

Prefill wall per piece, reported (not the registered speed instrument: one run per arm, cold expert cache at each `Reset`):

| piece | served | opt-in | served / opt-in |
|---|---:|---:|---:|
| `[0, 2,048)` | 5.49 / 5.19 s | 5.12 / 5.12 s | 1.07 / 1.01 |
| `[2,048, 8,192)` | 17.00 / 17.03 s | 15.84 / 15.82 s | 1.07 / 1.08 |
| `[8,192, 16,384)` | 26.83 / 26.66 s | 22.22 / 22.07 s | 1.21 / 1.21 |
| `[16,384, 24,576)` | 33.32 / 33.42 s | 23.47 / 23.63 s | 1.42 / 1.41 |

(prompt 4242 / prompt 9001.)

**What the failure is, and what it is not.**
- The kernel's own error on synthetic inputs is the other head dims' (`vsexact.log`): worst delta 5.37e-4 of max |V| at
  hd 256 against 4.86e-4 at hd 128, worst well-conditioned row cosine 0.99992859 against 0.99992928.
- The failing cells do not grow with depth (0.78 at 2,048, 0.98 at 8,192, 0.92 at 16,384 on one prompt), the argmax holds
  in every cell, and decode agrees token for token. A kernel reading the wrong keys or rows would not leave the argmax and
  the continuation intact.
- This model moved as far under a smaller perturbation before: the tensor-core GEMM probe, whose unit error is about 1e-6,
  read cosine 0.8175 to 0.8645 in its failing cells (`docs/measurements/pf4-cuda-35b-gemm-probe-2026-12-09/README.md`).
  The likeliest amplifier is MoE top-k routing flips downstream of the attention output.
- The per-layer reading on real activations that this section first listed as not taken was taken after the read; see the
  addendum. The registered verdict does not depend on it.

**What would change the outcome.** Only a different gate, registered before its run. The bar used here, the cosine of the last
row's logits against the served path, grades a path's distance from one exact sample. On this hybrid MoE it fails a
perturbation the size of a tensor-core GEMM's rounding. A gate that scores both paths against a reference, as the int4
`attn_fused` gate did (teacher-forced agreement, `internal/fidelity` non-inferiority with decode continued from the fast
prefill's state), would ask whether the opt-in is further from the truth than the served path, not whether it differs. That
choice is the maintainer's; this record makes no claim that such a gate would pass.

## Addendum: the kernel against the model's own sensitivity (read 2026-12-14 14:08 to 14:18 PST, after the result)

Not registered and not graded: diagnostics taken after the read, to answer whether the failure is the kernel's. The FAIL
above stands.

**Per layer, on the inputs the fused pass itself produced** (`layerdiff.log`, `TestPT14_hd256LayerDiff` at `30d7c588e`). On
the worst cell (prompt 4242, 2,048 tokens, 4 passes of 512 rows), a test hook ran `attn_batched` on the query and KV cache
each `attn_fused_hd256` launch had just read and compared the two contexts. Over all 10 attention layers and 4 passes, the
worst per-(row, head) cosine was 0.999992, no (row, head) of 327,680 was under 0.9999, the largest relative error was 9.3e-3
of the head's max |ctx|, and neither half of the head nor any 64-row tile stood out. The kernel reads the right keys and
rows and is as accurate on this model's activations as on the synthetic test's.

**The model's sensitivity to attention alone** (`sensitivity.log`, `TestPT14_sensitivity` at `985e42628`, on the unmerged
branch `pt14-hd256-gemini`). At 2,048 tokens the served exact path is `attn_batched` bit for bit: swapping it in for each
fused launch reproduces the served logits exactly (0 of 248,320 differ), and so does a repeat of the served arm. Each arm
below replaces every attention layer's output and is compared with the served arm:

| arm | prompt 4242 cosine | prompt 9001 cosine |
|---|---:|---:|
| exact, times (1 + 1e-7 g), g standard normal per element | 0.845821 | 0.994462 |
| exact, times (1 + 1e-6 g) | 0.782569 | 0.991475 |
| exact, times (1 + 1e-5 g) | 0.897221 | 0.986227 |
| `attn_fused_hd256` | 0.779864 | 0.992547 |
| `attn_fused_hd256_x` (below) | 0.770240 | 0.994301 |

The argmax was equal in every arm. Noise of one part in ten million, about f32's own rounding, fails the registered bar on
prompt 4242, and the response is not monotone in the noise's size. On this model the bar cannot separate a fused kernel
from any change that is not bit-identical; both kernels sit inside the band the exact path spans under noise.

**A higher-precision variant.** A Gemini agent reviewed the kernel from a brief and wrote `attn_fused_hd256_x` (commit
`8a93e78e1`): Q and P each split into high and low f16 halves (two MMAs each), 8 warps a block (4 query strips x 2 halves of
the head), 232 registers, no spill, 37,376 B of shared memory, every existing entry's PTX unchanged. Its review found no
addressing, paging, staging, mask or partial-tile defect. All 380 subtests of `TestAttnFused_vsExact` pass
(`gemini-vsexact.log.gz`, `gemini-check.log`). On synthetic outlier channels (30 to 100 times the rest) with sharp
attention and an f16 cache, `attn_fused_hd256` reads worst cosine 0.814 and `attn_fused_hd256_x` 0.99999997; on the 35B's
real activations its worst per-layer cosine is 0.99999802 against the current kernel's 0.999992, and end to end (table
above) the two cannot be told apart. Not wired to any selector, and its digest cases are not in the digest table.

## Provenance

- **Machine:** an RTX 2070 SUPER, 8 GB (driver `620.70.06`), an AMD Ryzen 9 5900XT (16 cores), 64 GB DDR4 at 2,133 MT/s,
  Linux `7.3.4`. 844 MiB in use on the card before the load (the desktop compositor's context included). GPU 51 °C at the
  start, 63 °C at the end.
- **Tree:** the kernel at `75690bb7a`, the registration at `2b471c6da` (`main` `df5826978` plus this work), Go 1.27.2. The kernel,
  its opt-in, tests and instruments stay on the unmerged branch `pt14-hd256-attn`; only this record merges. The test
  binary was built once at `2b471c6da` and ran `run.sh`, beside this file.
- **Checkpoint:** `/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` on local NVMe, loaded as `serve` loads it
  (`-moe-cache-experts -ctx 32768`), f16 KV.
- **Lock and load:** the exclusive timing lock (label `pt14-hd256`) from 13:28:57 to 13:34:16 PST; the kernel checks and the
  smoke pair under label `pt14-hd256-check`, 13:17:51 to 13:27:50 PST. 1-minute load average 1.04 to 2.24 at every stage start.
  The photo server was not paused: no timed cell ran. The addendum's runs held the exclusive lock under labels
  `pt14-hd256-diff` (14:07:54 to 14:08:27 PST), `pt14-hd256-check2` (14:10:03 to 14:14:53) and `pt14-hd256-sens`
  (14:16:00 to 14:18:23); 1-minute load average 0.42 to 0.94 at their starts. None of them is timed.
- **Disclosure:** before the check job, while another session's fidelity run held the exclusive lock (12:38 to 13:17 PST),
  this session ran `go vet` and CPU-only unit tests of a few seconds each without taking the shared lock.
- **Raw:** `fidelity.log`, `run.log`, `check.log` (red and green kernel test, census, lint, digests, smoke), `smoke.log`,
  `vsexact.log`.
