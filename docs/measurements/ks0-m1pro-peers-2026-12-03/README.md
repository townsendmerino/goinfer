# CPU decode and prefill against llama.cpp and Ollama, Apple M1 Pro (2026-12-03)

**Question:** where goinfer's CPU path stands on this machine after the arm64 `q4k` dots (aikit v1.84.0), the SwiGLU kernel (v1.85.0) and
the softmax kernel (v1.86.0). It replaces the 2026-12-01 rows in
[`ks0-m1pro-2026-12-01`](../ks0-m1pro-2026-12-01/README.md).

**Provenance.** Apple M1 Pro (6 performance + 2 efficiency cores), 16 GB, macOS (Darwin 25.6.0), AC power, no thermal warning at any cell.
2026-12-03, 16:26 to 17:41 PST, under the machine's exclusive timing lock. goinfer `0b4f121c5` (`cmd/serve`, CPU, aikit v1.86.0,
Go 1.27.4); llama.cpp `a37cc46` built with `GGML_METAL=OFF`, served `-ngl 0`; Ollama 0.32.5, `num_gpu 0`. Default threads: goinfer 8
(attention at most 6), llama.cpp 6, Ollama 6. Models from `~/models` on the internal SSD: qwen2.5-coder 0.5B and 1.5B instruct and
Phi-3-mini-4k-instruct; goinfer at `int4` (phi3-mini `q4k`), the peers at Q4_K_M. Greedy, seed 1, context 4096.

**Method, registered before the run.** Decode: `scripts/bench_peer.py`, `BENCH_ABBA=1 BENCH_RUNS=2`: each cell runs goinfer, llama.cpp,
Ollama and then the reverse, servers restarted, 4 runs an engine of 8 completions of 64 tokens. Prefill: `scripts/bench_peer_prefill.py`,
6 requests a cell, Ollama only (the harness has no llama.cpp arm). Each cell started at or under 10% busy over 3 s. Labels from pairs of runs:
ahead, all above 1.03; behind, all below 0.97; level between; ambiguous if the pairs straddle 0.97 or an engine's runs spread over 5%.

## Result

| CPU decode, tok/s | goinfer | llama.cpp | Ollama | goinfer / llama.cpp | goinfer / Ollama |
|---|---:|---:|---:|---|---|
| 0.5B @128 | 134.8 | 171.1 | 111.2 | 0.79 behind | **1.21 ahead** |
| 1.5B @128 | 60.4 | 87.5 | 73.7 | 0.69 behind | 0.82 behind |
| phi3-mini @128 | 15.0 | 40.1 | 32.2 | 0.37 ambiguous\* | 0.47 ambiguous\* |
| 0.5B @3,900 | 62.5 | 114.0 | 90.3 | 0.55 behind | 0.69 behind |
| 1.5B @3,900 | 34.5 | 60.4 | 39.4 | 0.57 ambiguous\* | 0.88 behind |
| phi3-mini @3,900 | 5.5 | 12.1 | 9.9 | 0.46 behind | 0.56 behind |

| CPU prefill, time to first token | goinfer | Ollama | goinfer's speed / Ollama's |
|---|---:|---:|---|
| 0.5B K = 512 | 0.731 s | 0.795 s | 1.09 ambiguous\* |
| 0.5B K = 3,900 | 13.04 s | 14.64 s | **1.12 ahead** |
| 1.5B K = 512 | 1.967 s | 2.541 s | 1.29 ambiguous\* |
| 1.5B K = 3,900 | 22.17 s | 34.26 s | **1.55 ahead** |

\* The registered 5% spread cap: one engine's runs spread 5.5 to 7.4% (decode: the peer's) or 7.3 and 15.3% (prefill: goinfer's). Every
pair still points the same way: the starred decode cells are all behind, the starred prefill cells all ahead.

**Derived, not registered and not graded: the first request at depth 3,900.** The decode harness times its warm-up request, which reads
the whole prompt and generates 64 tokens. Taking off 64 tokens at the cell's own rate gives a prompt time for all three engines. It
agrees with the prefill harness where both exist: goinfer within 3%, Ollama within 6%. It includes whatever the first request pays to
page the weights in, so it is an indication, not a row.

| prompt of 3,930 tokens, s | goinfer | llama.cpp | Ollama | goinfer's speed / llama.cpp's | / Ollama's |
|---|---:|---:|---:|---|---|
| 0.5B | 12.8 | 6.0 | 15.5 | 0.47 | 1.21 |
| 1.5B | 21.7 | 14.2 | 35.3 | 0.65 | 1.62 |
| phi3-mini | 219.3 | 39.9 | 91.6 | 0.18 | 0.42 |

**Reading.** llama.cpp is ahead in every decode cell. Against Ollama, goinfer decodes faster only on the 0.5B at 128 and reads the Qwens'
prompts faster. phi3-mini is furthest behind, most of all in reading its prompt. Ollama's decode rate changed between 2026-12-01 and this
session with the same version and threads (0.5B 148.1 to 111.2 tok/s, 1.5B 48.7 to 73.7), while staying steady inside each session, so a
ratio against it holds for its own session only.

**Files.** `d2window.sh` ran the window, `gate.py` is the busy gate, `d2_grade.py <dir>` prints the grades (`grade.txt`), `window.log.gz` is the
log, and the JSON files are the harnesses' output with the home directory shortened to `~`.
