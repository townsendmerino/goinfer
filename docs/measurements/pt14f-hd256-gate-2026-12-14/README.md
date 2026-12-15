# PT14-F: the hd = 256 fused prefill attention on Qwen3.6-35B-A3B, graded against the text's own next tokens (an RTX 2070 SUPER, 8 GB)

**Status: registered 2026-12-14 14:57 PST (commit `6be3e1bbb`), before the gate's first prompt. Read 17:01 PST: fidelity
AMBIGUOUS by the registered rule, speed faster on both cells (r3 1.464x, r2 1.341x, 10 of 10 pairs each). By the registered
outcomes the result is parked for the maintainer: nothing merges without his word. The result is the second-to-last
section.**

## Why

PT14 (`docs/measurements/pt14-hd256-2026-12-14/README.md`) failed its registered bar, the cosine of the last row's logits
against the served path. Its addendum showed why that bar cannot grade this model: relative noise of 1e-7 on the exact path's
attention output alone reads cosine 0.846 on the failing prompt, and the fused kernel matches the exact kernel to per-layer
cosine 0.999992 on the same inputs. The maintainer chose (2026-12-14) to grade the lever instead by a gate that scores both
paths against a reference, which asks whether the opt-in is further from the truth than the served path, not whether it
differs from one exact sample.

An f32 or int8-weight reference of this model does not fit this box: a CPU reference (the bf16 checkpoint loaded weight-only
int8, f32 activations, exact attention) prefilled 5.8 tokens/s and peaked at 58.9 GB resident with 6.8 GB of the process in
swap, so one 24,576-token prompt would take over an hour (`cpu-reference-probe.log`, 14:23 to 14:32 PST, `TestPT14_refProbe` at
`1013292b1`, under the exclusive lock; the 1-minute load was 9.2 at its start, so the rate is a cost estimate only). The reference used here is the text itself: the next tokens of a
real document.

## What is graded

The candidate is `GOINFER_CUDA_FAST_PREFILL=hd256`: Qwen3.6-35B-A3B's full-attention layers in a prefill pass run
`attn_fused_hd256` (`backend/cuda/attn_fused_bm.cu`), and every other kernel stays the served one. The kernel is the
split-f16 form: Q and P each carried as two f16 halves through their MMAs, 8 warps a block, 32-key tile, 37,376 B of shared
memory, 223 to 254 registers and no spill across the f32, f16 and int8 builds (commit `1013292b1`). The single-f16 kernel that
PT14 read is gone from this branch. The exact arm is the served path. The default does not change either way.

Kernel checks at `1013292b1`, already run: `TestAttnFused_vsExact` 303 subtests pass (worst hd 256 delta and cosine within
the other head dims'); on the outlier and sharp-attention case with an f16 cache the kernel reads worst per-row cosine
0.99999997 where PT14's kernel read 0.814. Every other entry's PTX is byte-identical to `main`; only `attn_fused_hd256`'s 60
digests moved.

## Instrument

`TestPT14_gate` (`backend/cuda/prefill_decomp_test.go`), `PT14_GATE=gate`.

- **Load:** `qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` from `~/models` (local NVMe), as `serve` loads it
  (`-moe-cache-experts -ctx 32768`), f16 KV. One load for the whole run.
- **Prompts:** windows of two token streams, the repository's non-test Go source and its `docs/` Markdown, each its files in
  path order at the registered commit, tokenized by the model's own tokenizer (`pt14Corpora`). Prompt `i` of a cell takes
  the next unused window of corpus `i mod 2`, so each cell is half code and half prose, and no two prompts share a token.
  Gate windows run from each corpus's start; the pilot's ran from its end, so the gate shares no text with the pilot. The
  run prints `fidelity.PromptSetHash`, which goes in the record.
- **Cells:** K = 8,192 and K = 24,576 prompt tokens (the second is the depth PT14's speed cells append at).
- **One prompt, one arm:** `Reset`, prefill the K tokens (`PrefillLast`), then teacher-force the next 32 tokens of the
  window by decode from the arm's own KV and recurrent state. Each of the 32 positions records whether the arm's argmax is
  the true next token (`fidelity.Position.Agree`) and the true token's negative log-likelihood (in the `KL` slot: the KL
  divergence from a one-hot reference is exactly that). Hard flips need a reference distribution's near-tie band and have
  none here: both arms record 0, and the flip criterion is not applicable.
- **Arms:** both on every prompt, the order alternating by prompt. The exact arm must launch no fused attention and the
  candidate must launch it; either failing stops the run.
- **N: 12 prompts a cell (24 pooled), 32 positions a prompt.** The pilot below asked for 24 pooled at the NLL margin and 17
  at the agreement margin; 12 a cell is also KS-O4's N.

## Rule

`fidelity.NonInferior`, pooled over both cells: `AgreeMarginPts = 1`, `KLMargin = 0.02`, one-sided alpha 0.05.

The NLL margin is 2% of the exact arm's mean NLL (about 0.02 nats a token at this text's mean of about 1.1). That is tighter
in absolute terms than KS-O4's 10% of a reference KL, and wide enough for 24 prompts to resolve; a 1% margin needed 92
prompts (about 3 hours). Per-cell values are reported beside the pooled verdict, never as a veto.

| verdict | when | then |
|---|---|---|
| **PASS** | the agreement difference's lower bound is above −1 point and the NLL ratio's upper bound is at most 1.02 | the speed cells run |
| **AMBIGUOUS** | not PASS, but the agreement lower bound is above −2 points and the NLL ratio's upper bound at most 1.04 | the speed cells run; the result is parked for the maintainer whatever they read |
| **FAIL** | anything else | the opt-in does not merge and the speed cells do not run; recorded negative |

**Speed** (unchanged from PT14's registration): `TestPrefillDecomp -decomp.ab hd256`, one process per cell, the same load
and flags; `r3` (`GOINFER_DECOMP_K=26624 -decomp.append 2048`, primary) then `r2` (`GOINFER_DECOMP_K=24576 -decomp.append
8192`), both `-decomp.ctx 32768 -decomp.nocold` with `GOINFER_DECOMP_MOECACHE=1`; one untimed and one traced pass of each arm,
then ten pairs, A B then B A alternately, A the served path; every pass prefills the prefix on the served path untimed, and
only the append is timed. Per cell: *faster* when B wins at least 9 of 10 pairs and the median `A/B` is at least 1.05;
*slower* when the median is under 1.00; *ambiguous* otherwise.

**Outcomes** (speed decided on `r3`, `r2` reported beside it):
- Fidelity PASS and `r3` faster: the opt-in merges with the default unchanged, and the numbers go to the maintainer with the
  default question.
- Fidelity PASS and `r3` ambiguous: parked for the maintainer.
- Fidelity PASS and `r3` slower: does not merge; recorded negative.

**Void and stopping.** Fixed N, no early stop. The fidelity run is not timed. A speed pass started with the 1-minute load
average above 8.0 or under 2 GiB `MemAvailable` is void: printed `VOID`, re-run in place up to three times, listed, never
averaged. A logits-hash mismatch within a speed arm or a launch check failing fails the run.

## Pilot (before registration, disclosed)

`pilot.log`, `pilot-positions.jsonl`: 2 prompts a cell, windows from each corpus's end (prompt-set hash `2d40f588…`), 14:47
to 14:56 PST, built from the tree committed as `1013292b1`. Read for its spreads only:

- Agreement sd 1.56 points a prompt, NLL residual cv 0.038 (`repotool power fidelity`; each from 4 prompts, so itself
  uncertain).
- Per-prompt mean NLL, exact against candidate: 0.300 / 0.287, 2.212 / 2.198 (K 8,192); 0.0149 / 0.0130, 1.810 / 1.889
  (K 24,576). The arms' argmax agreed at 124 of 128 positions.
- The pilot's pooled NLL ratio was 1.012 with upper bound 1.043 at 4 prompts, which the 2% margin would read AMBIGUOUS; that
  is the reason N is set by the power analysis and not by the pilot's reading.
- A prompt took about 57 s (K 8,192) and 180 s (K 24,576) for both arms.

## Cost and order

All under the exclusive timing lock. The fidelity gate: one load (about 1 min) and 12 × (57 + 180) s, about 50 min. Then, on
PASS or AMBIGUOUS, the photo server's two containers paused, `r3` about 35 min and `r2` about 30 min. About 2 hours in all,
by day in two lock sessions (`run.sh`). The binary is built once at the registration's commit, and the run reads its corpus
from a detached worktree at that commit, so an edit elsewhere cannot move a prompt. Fit: the gate's load is the pilot's, which planned and ran; the speed cells' load is
PT14's, which ran.

## Result (read 2026-12-14 17:01 PST)

**Fidelity: AMBIGUOUS** (`gate.log`, `gate-positions.jsonl`; prompt-set hash
`8d80ebdd7760f9bad9109a5b823ccba5d926223197b939b149167a7a9c34e282`; 14:58 to 15:47 PST).

| | prompts | top-1 agreement, candidate / exact | difference (lower bound) | mean NLL, candidate / exact | ratio (upper bound) |
|---|---:|---:|---:|---:|---:|
| K 8,192 | 12 | 69.27% / 70.31% | −1.04 (−1.77) | 1.31917 / 1.31845 | 1.00055 (1.02128) |
| K 24,576 | 12 | 62.50% / 63.02% | −0.52 (−1.91) | 1.72060 / 1.70187 | 1.01101 (1.03061) |
| **pooled** | **24** | | **−0.781 (−1.555)** | | **1.00644 (1.02055)** |

- Graded by the registered rule: the agreement lower bound −1.555 misses PASS (above −1) and is inside the AMBIGUOUS band
  (above −2); the NLL ratio's upper bound 1.02055 misses PASS (at most 1.02) by 0.0006 and is inside the band (at most 1.04).
  Hard flips: not applicable, 0 and 0.
- **The binary's own `VERDICT FAIL` line is not the verdict.** `TestPT14_gate` at the registered commit hard-codes
  `KLMargin: 0.01`, where this registration says 0.02, so it graded the NLL criterion at half the registered margin and its
  AMBIGUOUS test at 1.02 in place of 1.04. The pooled bounds it prints do not depend on the margin; the grade above applies the
  registered margins to them. The instrument's constant is a defect of the test, fixed after the read.
- The arms' argmax differed at 52 of 768 positions; at 22 of them exactly one arm matched the true token (`discordant
  positions`). Per-prompt mean NLL moved both ways, from −0.071 to +0.165 nats; the largest moves were on prompts where both arms
  were already confident (0.0127 → 0.0595) or uncertain (3.68 → 3.84).
- The estimate leans slightly against the candidate (agreement −0.78 points, NLL +0.64%) and does not resolve at N = 24. This
  gate has no exact-path-under-noise arm, so it cannot say how much of that lean the path's own sensitivity would produce.

**Speed: faster on both cells** (`r3.log`, `r2.log`, `speed-run.log`; photo server paused 15:47:16 to 17:01:30 PST).

| cell | pairs B faster | median A/B (min, max) | A (served) | B (opt-in) |
|---|---:|---:|---:|---:|
| `r3`: append 2,048 at 24,576 | 10 of 10 | **1.464** (1.463, 1.466) | 10.14 s | 6.93 s |
| `r2`: append 8,192 onto 16,384 | 10 of 10 | **1.341** (1.341, 1.341) | 35.81 s | 26.71 s |

- No pass was void (1-minute load at most 1.88 at a pass start; `MemAvailable` 40.2 GiB at every pass). Each arm's last-row
  logits hashed alike in every pass (`r3`: A `e3433bfb39dd9c27`, which matches PT14's served arm, B `5d548ace4a34b678`).
- Traced passes: the served arm ran 530 folded split-KV groups and no fused attention; the opt-in ran 40 fused launches and
  no split-KV group; neither ran a tensor-core GEMM; peak live scratch 216.32 MiB in both.
- PT14's single-f16 kernel read 5.885 s on `r3`'s append in its one smoke pair; this kernel's extra MMAs cost about 1 s of that
  win, and it keeps 1.46x.

**Outcome by the registration:** fidelity AMBIGUOUS, so the result is parked for the maintainer whatever the speed cells read.
The opt-in does not merge without his word; the default does not change.

## Provenance

- **Machine:** an RTX 2070 SUPER, 8 GB (driver `620.70.06`), an AMD Ryzen 9 5900XT (16 cores), 64 GB DDR4 at 2,133 MT/s,
  Linux `7.3.4`. The desktop compositor held a CUDA context (125 MiB) throughout; 680 MiB in use on the card before each
  load. GPU 50.5 °C at the gate's start, 64.6 °C at the end of `r2`.
- **Tree and binary:** the registration commit `6be3e1bbb` (branch `pt14-hd256-gemini`), checked out detached and built once
  there (`run.sh`), Go 1.27.2. The gate's corpus was read from that detached tree.
- **Checkpoint:** `/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` on local NVMe, loaded as `serve` loads it
  (`-moe-cache-experts -ctx 32768`), f16 KV; the expert cache planned 52 slots a layer.
- **Lock and load:** the exclusive timing lock, label `pt14f-gate` 14:58:18 to 15:46:53 PST (1-minute load 1.03 at the start)
  and label `pt14f-speed` 15:47:16 to 17:01:29 PST (0.79 at the start, at most 1.88 at any pass).
