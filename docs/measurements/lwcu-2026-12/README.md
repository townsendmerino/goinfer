# CUDA's layer walk against its parent commit: decode on an RTX 2070 SUPER, 2026-12-01 and 2026-12-02 (LW-cu)

<!-- citations-at: 90e4d44f8 -->

Commit 90e4d44f8 made CUDA's decode segments and `backend/cuda/prefill.go:cudaResident.prefillCore` read a decoded layer walk in place of the
family flags. `docs/measurements/lwcu-2026-11/read-2026-11-13/README.md` read decode and TTFT with graphs off on Qwen 1.5B, Qwen 7B and gemma3-1b.
This read covers what that one left out: CUDA graphs on (`captureGraphs` chooses its layers differently), a Gemma 4 E-model (the PLE and
layer-scale launches left the unfused branch) and Phi-3.

**Result: decode PASS in all 8 cells, new/old median 1.000 in each. No decode loss on any path read.**

## Setup

- **Arms:** old = 0df3294dc (90e4d44f8's parent), new = 90e4d44f8, so one commit separates them. Built once with go1.27.2,
  `CGO_ENABLED=0 go build -trimpath -tags cuda ./cmd/serve` in `backend/cuda`; sha256 in each read's `binaries.sha256`, checked by the script.
- **Machine:** RTX 2070 SUPER 8 GB, driver 620.70.06, Default compute mode, Linux amd64. Checkpoints on local NVMe. The harness recorded no GPU
  temperature on this driver (`temp_c` is null in every cell), so there is no thermal note.
- **Instrument:** `scripts/bench_peer.py` at 5b7596995, two goinfer arms, A B B A, five quads (10 paired blocks a cell), depths 128 and 2,048,
  context 4,096, greedy, seed 1, under the exclusive timing lock.
- **Bands, registered before the first timed cell:** median new/old 0.98 or better PASS, 0.97 to 0.98 AMBIGUOUS, below 0.97 FAIL.

## Decode

| model | quant | graphs | depth | old tok/s | new tok/s | new/old median | range over 10 blocks | verdict |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 E2B (q4_0 GGUF) | int4 | off | 128 | 143.5 | 143.5 | 1.000 | 0.997 to 1.001 | PASS |
| Gemma 4 E2B | int4 | off | 2,048 | 89.7 | 89.6 | 1.000 | 0.995 to 1.002 | PASS |
| Phi-3 mini 4k (q4 GGUF) | q4k | off | 128 | 115.2 | 115.2 | 1.000 | 1.000 to 1.001 | PASS |
| Phi-3 mini 4k | q4k | off | 2,048 | 78.3 | 78.3 | 1.000 | 0.997 to 1.001 | PASS |
| Qwen2.5-Coder 1.5B (Q4_K_M) | int4 | on, MPS | 128 | 279.2 | 279.2 | 1.000 | 0.999 to 1.001 | PASS |
| Qwen2.5-Coder 1.5B | int4 | on, MPS | 2,048 | 251.5 | 251.6 | 1.000 | 0.999 to 1.002 | PASS |
| Qwen2.5 7B (Q4_K_M) | int4 | on, MPS | 128 | 86.2 | 86.2 | 1.000 | 0.999 to 1.001 | PASS |
| Qwen2.5 7B | int4 | on, MPS | 2,048 | 79.4 | 79.4 | 1.000 | 0.999 to 1.001 | PASS |

E2B is in `read-2026-12-01/`, the rest in `read-2026-12-02/` (`score.txt` in each). In these 8 cells the highest start load was 1.0, swap did not grow and every
cell decoded on the GPU.

**Graphs were on.** All 80 graphs-on loads printed the enable line and none declined (`read-2026-12-02/graphs-check.txt`). That a lone request replays the captured segments
is read from the code (`backend/cuda/resident.go:cudaResident.launchToken`), not counted at run time. The rates are close to graphs-off ones, as
`docs/cuda-graphs-investigation.md` found (about 1.01x on the real 1.5B).

**Never-swap.** No server swapped. On 2026-12-02 the scorer read PASS (60 pairs, peak resident memory -55.2 to +33.9 MB, bar 64). On 2026-12-01 it read **FAIL** (27 pairs, -998.9
to +1,607.4 MB): it pairs the k-th old with the k-th new server of the whole run, and that run began with Phi-3 loads that were refused. Pairing the 40 E2B servers with
their neighbors (`e2b_memory_pairs.py`, written after that FAIL was seen) gives 20 pairs, -36.4 to +62.3 MB, inside the bar.

## Voids, and what departed from the first registration

- **Qwen graphs on, 2026-12-01: VOID.** The script started MPS without setting `GOINFER_CUDA_GRAPHS`, so graphs were off. The 1.5B was stopped after 7 cells at depth 128. The 7B was
  refused by the harness, which counted the leftover MPS server as a second tenant. Re-run on 2026-12-02.
- **Phi-3, 2026-12-01: did not load.** `-require-backend` also refuses a sequential prefill, which q4k's is on CUDA. Five cells failed and the invocation was stopped by hand. An amendment,
  registered before the re-run, dropped that flag for Phi-3; the decode-path check stayed. Its prefill is not read here.
- **Three launches stopped before any timed cell:** `go` was not on PATH, a pid file was left by the earlier MPS daemon, and a graphs check expected one enable line per load where a load prints one per
  resident build. Their output is in the `attempt*.txt` files.
- The last of those fixes changed only the script's checks, and the 2026-12-02 read ran from that commit before its review had merged.

## Identity: the 14 families left NOT RUN on 2026-11-12

`gate identity -backend cuda`, 0df3294dc against main 5b7596995, 14 families: **none ran, all 14 are still NOT RUN** (`identity-2026-12-01/identity.txt`). This says nothing about them.

- **Both builds decline CUDA (10):** bailing_hybrid, gpt2, granitemoehybrid, laguna, lfm2, llama4_text, phi3 (int4 and int8int8), qwen2_moe, qwen3_vl_moe, spark2_5.
- **No fixture the gate takes (4):** mellum (a 4.2 GB slice), deepseek_v2 (no tiny fixture), qwen3_asr and voxtral (goldens are `golden.zip`).

## Not read

TTFT on these models, several clients at once, speculative verify, and graphs on a MoE model, where launches take more of the token.

## Files

`run-lwcu2.sh` is the 2026-12-01 script and `run-lwcu2b.sh` the 2026-12-02 one. Logs are gzipped; serve logs are in each read's `serve-logs.tar.gz`.
