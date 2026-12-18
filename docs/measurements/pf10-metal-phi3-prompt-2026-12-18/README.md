<!-- citations-at: acaabe24e -->

# Why Phi-3-mini reads a long prompt slowly on Metal (PF10, 2026-12-18)

**Result: at 3,900 tokens, 52% of the prompt pass is one attention kernel running at a tenth of the speed of the one beside it.**
Phi-3 has a head dim of 96. The fast prefill attention kernel, `attention_prefill_steel`, is admitted at head dims 64 and 128 only,
so Phi-3 runs the older `attention_prefill_fused`. The fast kernel is already built at 96 and passes its tier-0 check; it was never
admitted because its fidelity gate has not run. Run on it behind a test switch, the 3,900-token pass went from 22.65 s to 11.98 s
(1.89x). Its logits are close but not bit-identical. Diagnosis only: no product code or default changed.

## The question

In one peer session (Apple M1 Pro, 16 GB, 2026-12-18 07:38 to 07:53 PST, Phi-3-mini 4-bit), time to first token was:

| prompt | goinfer | Ollama | llama.cpp |
|--|--|--|--|
| 512 | 1,866 ms | 1,307 ms | 1,330 ms |
| 3,900 | 24,726 ms | 11,341 ms | 11,667 ms |

## Conditions

Apple M1 Pro, 16 GB, 8 CPU cores, on AC power, the maintainer's desktop apps open. Code: `acaabe24e` plus `instrument.patch`
(test hooks, a cut-up pass and one prototype kernel; not for merge). Checkpoints on the internal SSD:
`Phi-3-mini-4k-instruct-q4.gguf` loaded as `q4k`; Qwen2.5-Coder 0.5B and 1.5B `q4_k_m` GGUFs loaded as `int4`. Context 4,096, 2 KV
slots, f16 KV. In-process prompt pass on real text, no server. Two repeats per arm in mirrored order (A B C D D C B A) under the
exclusive timing lock. Apps were open, so read ratios and shares, not absolute times.

- **Run B**, 09:43:54 to 09:50:21 PST (`run-b.sh`): all the tables below, except as noted.
- **Run C**, 09:51:26 to 09:53:02 PST (`run-c.sh`), 1-minute load 1.5 to 1.9: the 3,900 cut-up passes.

**Not used:**

- **Run A**, 09:37:30 to 09:43:02 PST, all cells. Other work on the machine (repository-wide searches, a lint, two compiles) ran
  while the run held the exclusive lock. No cell started above load 4.0, so the load rule alone would have kept it. It was dropped
  whole because its overlap cannot be placed cell by cell. Its medians agree with run B's within 1% at 3,900 and within 5%
  everywhere. Logs: `raw/run-a-not-used/`.
- **Run B, the cut-up base pass at 3,900.** It started at load 4.13, above the void line of 4.0. Run C repeated it: attention
  11,408 ms in the void cell, 11,423 ms in the repeat.
- Run B's other cells are kept: each started below 4.0 (highest 3.29, the last uncut base pass at 3,900, during which the load
  rose past 4). That pass read 22,647 ms against 22,659 ms for its pair and 22,536 ms in run C.

## 1. The path taken

| | 512 | 3,900 | how known |
|--|--|--|--|
| path | batched f16 pass | the same | printed by the run (`PrefillPath`) |
| rows in one pass | 512 | 3,900, all in one pass (block limit 6,208) | printed by the run |
| command buffers | 1 | 1 | counted |
| attention kernel | `attention_prefill_fused`, 32 launches | the same, 32 launches | counted per launch |
| residual and KV | f16 | f16 | printed by the run |
| linear kernel | `gemm_kq` tiles, one launch per projection segment | the same | read in code; timed in section 2 |

Phi-3 declines two faster paths:

- **The fast attention kernel**, at `backend/metal/prefill.go:steelHeadDim`, which returns true for 128 and 64 only. The comment there
  says a head dim is admitted only after a model at it passes the fidelity gate. The record that built the 96 version
  ([ks-night-2026-10](../ks-night-2026-10/README.md)) names "Phi-3 at int4" for that gate. int4 Phi-3 does not run on the Metal
  path (its activations overflow there), so the gate cannot run as written; it has to be a `q4k` cell.
- **The fused SwiGLU pair**, which the `q4k` lane does not use. Small: the SwiGLU step is 46 ms of the pass.

The row-major matrix kernels added for int4 in v0.27.0 also do not cover `q4k` (read in code).

## 2. Where the time goes

GPU time from command-buffer timestamps, with the pass cut into 289 buffers, one per step. The cut passes total 97 to 101% of the
uncut GPU time, and their logits are bit-identical to the uncut passes.

| GPU ms | 512 | 1,024 | 2,048 | 3,900 (run C) | share at 3,900 |
|--|--|--|--|--|--|
| **attention** | 234 | 844 | 3,188 | **11,423** | **52.2%** |
| MLP gate/up | 649 | | | 4,820 | 22.0% |
| q, k, v projections | 329 | | | 2,382 | 10.9% |
| MLP down | 310 | | | 2,253 | 10.3% |
| attention output projection | 126 | | | 907 | 4.1% |
| norms, RoPE + KV store, SwiGLU, head | 18 | | | 118 | 0.5% |
| total | 1,665 | 3,634 | 8,712 | 21,903 | |

(Blank cells are in `raw/phi3.log`.)

- **Attention grows with the square of the prompt:** 49x from 512 to 3,900 (7.6x the tokens). It runs at 0.22 to 0.26 TFLOPS.
- **Linear work is flat per token**, about 2.7 ms, at 2.6 to 3.0 TFLOPS.
- **Waiting is not a factor.** The uncut pass is one command buffer. Wall time minus GPU time was 5 ms at 512 and 28 to 91 ms at
  3,900 (0.4% at most).

Uncut passes, wall ms, median of 2 (run B):

| tokens | today | fast attention | fast attention + row-major `gemm_kq` | no attention at all |
|--|--|--|--|--|
| 512 | 1,693 | 1,476 | 1,334 | 1,439 |
| 1,024 | 3,709 | 2,905 | 2,656 | 2,808 |
| 2,048 | 8,974 | 5,964 | 5,466 | 5,657 |
| 3,900 | 22,653 | 11,982 | 11,051 | 10,626 |

Run C's single pass at 3,900 read 22,536, 11,896 and 10,968 ms for the first three. On the fast kernel, attention at 3,900 is
1,243 ms at 2.41 TFLOPS.

## 3. The fall-off belongs to the kernel, so to Phi-3

Wall ms per token, and the growth from 512 to 3,900 (1.00 is no fall-off):

| model (head dim) | kernel | 512 | 3,900 | growth |
|--|--|--|--|--|
| Phi-3-mini (96) | older, as today | 3.31 | 5.81 | 1.76x |
| Phi-3-mini (96) | fast, test switch | 2.88 | 3.07 | 1.07x |
| Qwen 0.5B (64) | fast, as today | 0.248 | 0.286 | 1.15x |
| Qwen 0.5B (64) | older, test switch | 0.357 | 0.968 | 2.71x |
| Qwen 1.5B (128) | fast, as today | 0.837 | 0.943 | 1.13x |
| Qwen 1.5B (128) | older, test switch | 1.043 | 2.073 | 1.99x |

Put on the older kernel, the Qwen models fall off too; put on the fast one, Phi-3 does not. Any model with a head dim that
`steelHeadDim` does not list and the older kernel accepts (a multiple of 8, up to 128) has the same problem; only these three
models were run.

## 4. Memory is not the cause

- Paging: 0 to 35 pages swapped in per pass at 3,900. The pass with the most file page-ins (24,043) was as fast as its pair (1,134).
- Scratch: 42 MiB at 512, 320 MiB at 3,900, the same on either attention kernel. Process footprint 3.5 GB.
- The served peak of about 7.6 GB is accounted for as two KV slots (3.0 GiB), weights (2.6 GiB), a host copy of the prompt's KV
  (1.4 GiB) and scratch (0.3 GiB). It is size, not a delay.
- **The prompt snapshot is inside the first-token time** (read in code: `decoder/model.go:genRun.prefillResident` takes it before
  the first token). The peer session's server log timed the copy at 62 to 629 ms, 0.3 to 2.6% of the 3,900 figure, and it varies from
  run to run, so it explains part of the 2 to 7% spread, not the gap.

## 5. Candidate fixes

| fix | saves at 3,900 | saves at 512 | output | memory | size | what would kill it |
|--|--|--|--|--|--|--|
| **A. Admit head dim 96 to the fast kernel** | 10.7 s of 22.65 measured (ceiling, attention free: 12.0 s) | 0.22 s | not bit-identical | none | one condition, its pipeline and name, one gate cell | failing the fidelity gate |
| B. Row-major `gemm_kq` | 0.93 s measured on top of A | 0.14 s | bit-identical at all four depths | none | one kernel and a tile choice; a working prototype is in `instrument.patch` | a slower tile on another GPU, or a mismatch on a remainder tile |
| C. Take the snapshot after the first token | 0.06 to 0.63 s (ceiling, from the server log) | not measured | bit-identical expected | none expected | moderate: the copy must finish before decode changes the cache | recurrent state or a cancelled request making the order unsafe |
| D. Fewer slots, smaller snapshot | nothing shown | nothing shown | same | saves up to 1.5 GiB a slot | setting | already no speed case |
| E. Overlap command buffers | under 0.1 s | 5 ms | same | | | dead: one buffer already |

Fidelity of A against today's kernel, last-position logits: same top token at all four depths, relative L2 5.9e-4 to 1.7e-3, KL at
most 6.6e-6. That is one prompt and one position per depth. It is encouraging, and it is not the gate.

**Recommendation: A.** It removes about nine tenths of the attention time for almost no code. Register the pooled fidelity gate at head
dim 96 on `q4k`, against CPU f32 references, with the bars heads 128 and 64 met. B is worth doing next: bit-identical, smaller, and
the larger remaining item at 512.

**A alone probably does not catch the peers.** If the served time falls by the same 10.7 s, 24.7 s becomes about 14.0 s, and
about 13.1 s with B, against 11.3 and 11.7 s. At 512 both together would give about 1.5 s against 1.3 s. These are subtractions, not
measurements.

## 6. Not settled

- **About 1 to 2 s of the served 3,900 time.** The server took 24.7 s and the in-process pass 22.65 s. The served prompt was 37 tokens
  longer (about 0.3 s by the measured growth) and the snapshot adds 0.06 to 0.63 s. The rest is unexplained. A served comparison
  was attempted in run B and failed on a fault in its client script before reaching 3,900 tokens, so it has no result.
- Whether A passes the fidelity gate. References for Phi-3 exist at 3,900 only; the shorter depths must be generated.
- B on its own, without A: not timed. The two touch different steps, so its saving should carry over.
- Any GPU other than the M1 Pro, and sustained or hot running.
- Run B did not record free memory at each cell start. Reclaimable memory read 10.1 GB just before run C.

## Files

`instrument.patch` (applies to `acaabe24e`), `run-b.sh`, `run-c.sh`, `raw/phi3.log`, `raw/qwen05.log`, `raw/qwen15.log`,
`raw/phi3-3900-rerun.log`, `raw/load-contention.log` and `raw/load-contention-c.log` (load every 3 s, process names removed),
`raw/run-a-not-used/`.
