# Release check: main against v0.27.0, two figures (2026-12-21/22)

<!-- citations-at: 9887e06f2 -->

An ordinary before-and-after check for the next release's notes, not a registered gate. It supplies two figures the
changelog compares with v0.27.0. Above 1 means the newer build is faster. Greedy, fixed prompts, a fresh server per cell.

## Phi-3-mini on an Apple M1 Pro CPU

M1 Pro, 16 GB, macOS, `-backend cpu`, default threads, `Phi-3-mini-4k-instruct-q4.gguf` at its default `q4k`, `-ctx 4096`,
model on the internal SSD, go1.27.2. First token is the median of 3 uncached prompts of about 524 tokens per cell; decode is
the median of 3 runs of 128 tokens. Each arm ran 4 cells, except `G`, which ran 2, in the order `O N F G G F N O O N F F N O`.

| arm | build | first token | against v0.27.0 | decode | against v0.27.0 |
|---|---|---|---|---|---|
| `O` | v0.27.0, aikit v2.2.1 | 3,796 ms | 1.000 | 20.9 tok/s | 1.000 |
| `N` | `45aa4229c`, aikit v2.3.1 | 4,945 ms | 0.768 | 19.9 tok/s | 0.954 |
| `F` | `c5634cd8f`, aikit v2.3.2 | 4,709 ms | **0.806** | 21.5 tok/s | **1.031** |
| `G` | `N` with `--kv f32` | 4,263 ms | 0.891 | 22.7 tok/s | 1.086 |

The one-minute load was 1.5 when the first cell started and 4.6 to 7.3 at the later ones, most of it the benchmark's own
threads. No temperature or clock was logged. Raw: `m1pro-phi3-ab.tsv`.

A second, shorter run timed first token on older commits (2 cells each, mirrored, load 4.9 to 10.9 at cell start;
`m1pro-phi3-first-token-history.tsv`, arms in table order `O A B C D F`):

| build | first token |
|---|---|
| v0.27.0 | 3.7 s |
| `c785ff1ae`, before the Phi-3 window | 15.4 s |
| `e6dd2e1dd`, with the Phi-3 window | 15.6 s |
| `2ad035bc8`, before the arm64 `Q5_K`/`Q6_K` kernels | 15.4 s |
| `ca1c1e522`, with them | 4.7 s |
| `c5634cd8f` | 4.8 s |

So the 15 s first token existed only between releases, and the 2,047-token window did not move it. The load banner prices the
weights at 2.62 GiB on v0.27.0 and 2.29 GiB on `c5634cd8f`, and the newer build's sidecar carries the `Q5_K` and `Q6_K`
blocks natively (`internal/runtime/wbuild/gguf.go:q4kNative56`) where v0.27.0's widened them to int8. That is the likely
cause of the slower first token; the change was not timed on its own. **Decision, 2026-12-22:** ship it, because the native
blocks take less memory and decode is no slower.

## Qwen2.5-Coder-1.5B on CUDA with default flags

Ryzen 9 5900XT, RTX 2070 SUPER 8 GB, `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` on the local NVMe drive, go1.27.5, CPU clock
boost on, v0.27.0 against `ca1c1e522`, 4 pairs in the order A B B A A B B A. No temperature was recorded. Cells: `cuda-cells.md`.

| flags | first token at about 512 | decode at depth 128 |
|---|---|---|
| none (v0.27.0 loads int4, `ca1c1e522` loads `q4k`) | 1.026 | **0.858** (265.8 to 228.1 tok/s) |
| `--quant int4` on both | 0.994 | 1.000 |

The direct load's own record, `docs/measurements/gap-cuda-gguf-vs-giw-2026-12-18/README.md`, measured 0.884 between the two
load paths of one build. That figure stands for its own condition; 0.858 is what a v0.27.0 user sees on upgrading.
