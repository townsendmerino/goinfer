# Results: peer refresh after v0.27.0 (2026-12-23)

**goinfer built from `4169173a6`, after v0.27.0 and not a release,** against Ollama v0.40.25, llama.cpp v1.2.0 (`7b923e6`) and mlx-lm 0.32.2 (mlx 0.32.5).
Rules, pins and amendments are in [`registration.md`](registration.md), with [`run.sh`](run.sh) as the command of every part. The outcome column is the
grader's (`repotool bench-peer-grade`), by the bands registered there. No ratio here is taken against an earlier session.

**In short:**

- **CUDA, defaults (`q4k`):** decode after 128 tokens is ahead of both peers on all five dense models (1.04 to 1.13×). After 3,900 it is ahead only on the 1.5B.
  The first token is behind or has no claim everywhere, and goinfer uses more graphics memory than either peer.
- **CUDA, `--quant int4`:** decode after 128 tokens is ahead of both peers on all four models run (1.04 to 1.40×), and the first token after 3,900 tokens is
  ahead of both on the 1.5B, 7B and Gemma 3 1B (1.08 to 1.29×).
- **CUDA, larger than the card:** the 26B decodes 1.57× as fast as Ollama and starts its reply later (0.70×). On the 35B's long conversation goinfer is ahead of
  llama.cpp on the first three requests and behind on the fourth.
- **Apple M1 Pro, Metal, Qwen models:** decode on the 1.5B and 7B is ahead of Ollama (1.27 to 1.54×) and of llama.cpp (1.48 to 1.57×, with no claim on the 1.5B's
  long prompt), and the first token after 3,900 tokens is ahead of both on all three models (1.14 to 1.28×). The 0.5B's greedy decode has no claim, because
  goinfer's runs were uneven. goinfer is ahead of mlx-lm only on the 1.5B's decode after a short prompt and the 0.5B's sampled decode; mlx-lm is ahead on the
  7B's decode after a long prompt, and on the first token after 3,900 tokens on the 1.5B and 7B.
- **Apple M1 Pro, Phi-3 mini:** behind, or with no claim, in every row on Metal and on the CPU. On the CPU goinfer uses less memory than both peers.
- **x86 CPU:** no row. The rows of 2026-12-19 stand.

## How to read the tables

- **Ratio:** goinfer over the peer for decode, the peer over goinfer for the first token, so above 1 is goinfer faster. It is the median pair.
- **"No claim (spread)":** one arm's own runs differ by more than 5%, so the row is AMBIGUOUS whatever its ratio.
- **Memory:** LOWER and HIGHER are goinfer's against the peer; LEVEL means the gap did not hold in every run, not that the two are equal.
- **Models:** `0.5B` and `1.5B` are Qwen2.5-Coder, `7B` is Qwen2.5 7B Instruct, `M26` is Gemma 4 26B-A4B. Every engine read the same Q4_K_M file, with two
  exceptions: goinfer read an int4 `.giw` of the 26B, and mlx-lm ran each model's 4-bit MLX checkpoint.
- **Sampled** is temperature 0.8, top-k 40, top-p 0.9, sent to every engine.

## RTX 2070 SUPER (8 GB), CUDA

Ryzen 9 5900XT, 62 GiB at 2,133 MT/s, Linux 7.3.4, driver 620.70.06, processor clock boost on. 20:19 to 20:41 PST under the exclusive timing lock, the photo server
paused, every checkpoint on local NVMe. **No cell was void.** Host memory is `VmHWM` summed over the server's processes, device memory the peak of its `nvidia-smi` figure.

### Default: no `--quant`, which loads these files at `q4k`

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (lowest to highest pair) | outcome | host MiB, goinfer / peer | device MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|---|
| 0.5B | 128 | greedy | Ollama | 429.4 | 402.4 | 1.07 (1.063 to 1.072) | **AHEAD** | 1,896 / 1,323 (HIGHER) | 974 / 592 (HIGHER) |
| 0.5B | 128 | greedy | llama.cpp | 429.4 | 384.3 | 1.12 (1.115 to 1.118) | **AHEAD** | 1,896 / 1,086 (HIGHER) | 974 / 594 (HIGHER) |
| 0.5B | 128 | sampled | Ollama | 420.6 | 402.6 | 1.04 (1.044 to 1.045) | **AHEAD** | 1,896 / 1,323 (HIGHER) | 974 / 592 (HIGHER) |
| 0.5B | 128 | sampled | llama.cpp | 420.6 | 385.0 | 1.09 (1.091 to 1.094) | **AHEAD** | 1,896 / 1,086 (HIGHER) | 974 / 594 (HIGHER) |
| 0.5B | 3,900 | greedy | Ollama | 352.7 | 380.7 | 0.93 (0.925 to 0.930) | **BEHIND** | 1,896 / 1,323 (HIGHER) | 974 / 592 (HIGHER) |
| 0.5B | 3,900 | greedy | llama.cpp | 352.7 | 362.5 | 0.97 (0.973 to 0.975) | **LEVEL** | 1,896 / 1,086 (HIGHER) | 974 / 594 (HIGHER) |
| 1.5B | 128 | greedy | Ollama | 268.1 | 238.1 | 1.13 (1.125 to 1.147) | **AHEAD** | 2,204 / 1,568 (HIGHER) | 1,838 / 1,246 (HIGHER) |
| 1.5B | 128 | greedy | llama.cpp | 268.1 | 237.6 | 1.13 (1.127 to 1.132) | **AHEAD** | 2,204 / 1,495 (HIGHER) | 1,838 / 1,256 (HIGHER) |
| 1.5B | 3,900 | greedy | Ollama | 227.9 | 221.0 | 1.03 (1.031 to 1.033) | **AHEAD** | 2,204 / 1,568 (HIGHER) | 1,838 / 1,246 (HIGHER) |
| 1.5B | 3,900 | greedy | llama.cpp | 227.9 | 218.7 | 1.04 (1.042 to 1.043) | **AHEAD** | 2,204 / 1,495 (HIGHER) | 1,838 / 1,256 (HIGHER) |
| 7B | 128 | greedy | Ollama | 82.1 | 79.3 | 1.04 (1.034 to 1.045) | **AHEAD** | 6,481 / 4,948 (HIGHER) | 5,784 / 4,668 (HIGHER) |
| 7B | 128 | greedy | llama.cpp | 82.1 | 79.0 | 1.04 (1.039 to 1.039) | **AHEAD** | 6,481 / 4,895 (HIGHER) | 5,784 / 4,680 (HIGHER) |
| 7B | 3,900 | greedy | Ollama | 72.6 | 75.6 | 0.96 (0.959 to 0.960) | **BEHIND** | 6,481 / 4,948 (HIGHER) | 5,784 / 4,668 (HIGHER) |
| 7B | 3,900 | greedy | llama.cpp | 72.6 | 75.2 | 0.97 (0.965 to 0.967) | **BEHIND** | 6,481 / 4,895 (HIGHER) | 5,784 / 4,680 (HIGHER) |
| gemma3-1b | 128 | greedy | Ollama | 244.3 | 230.1 | 1.06 (1.060 to 1.063) | **AHEAD** | 2,988 / 1,530 (HIGHER) | 1,548 / 988 (HIGHER) |
| gemma3-1b | 128 | greedy | llama.cpp | 244.3 | 224.0 | 1.09 (1.083 to 1.095) | **AHEAD** | 2,988 / 1,458 (HIGHER) | 1,548 / 1,020 (HIGHER) |
| gemma3-1b | 3,900 | greedy | Ollama | 198.2 | 225.9 | 0.88 (0.876 to 0.878) | **BEHIND** | 2,988 / 1,530 (HIGHER) | 1,548 / 988 (HIGHER) |
| gemma3-1b | 3,900 | greedy | llama.cpp | 198.2 | 221.6 | 0.89 (0.893 to 0.897) | **BEHIND** | 2,988 / 1,458 (HIGHER) | 1,548 / 1,020 (HIGHER) |
| phi3-mini | 128 | greedy | Ollama | 137.6 | 131.2 | 1.05 (1.049 to 1.049) | **AHEAD** | 3,981 / 5,474 (LEVEL) | 6,402 / 3,972 (HIGHER) |
| phi3-mini | 128 | greedy | llama.cpp | 137.6 | 131.5 | 1.05 (1.046 to 1.048) | **AHEAD** | 3,981 / 5,194 (LEVEL) | 6,402 / 3,978 (HIGHER) |
| phi3-mini | 128 | sampled | Ollama | 136.8 | 130.8 | 1.04 (1.045 to 1.045) | **AHEAD** | 3,981 / 5,474 (LEVEL) | 6,402 / 3,972 (HIGHER) |
| phi3-mini | 128 | sampled | llama.cpp | 136.8 | 131.3 | 1.04 (1.040 to 1.041) | **AHEAD** | 3,981 / 5,194 (LEVEL) | 6,402 / 3,978 (HIGHER) |
| phi3-mini | 1,024 | greedy | Ollama | 109.3 | 108.9 | 1.00 (1.002 to 1.005) | **LEVEL** | 3,981 / 5,474 (LEVEL) | 6,402 / 3,972 (HIGHER) |
| phi3-mini | 1,024 | greedy | llama.cpp | 109.3 | 109.4 | 1.00 (0.997 to 0.999) | **LEVEL** | 3,981 / 5,194 (LEVEL) | 6,402 / 3,978 (HIGHER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (lowest to highest pair) | outcome | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|
| 0.5B | 128 | Ollama | 20.6 | 14.9 | 0.73 (0.693 to 0.825) | AMBIGUOUS-LOW, no claim (spread) | 7.8% / 15.2% |
| 0.5B | 128 | llama.cpp | 20.6 | 14.0 | 0.69 (0.651 to 0.786) | AMBIGUOUS-LOW, no claim (spread) | 7.8% / 18.9% |
| 0.5B | 512 | Ollama | 50.2 | 34.2 | 0.68 (0.648 to 0.729) | AMBIGUOUS-LOW, no claim (spread) | 1.2% / 11.4% |
| 0.5B | 512 | llama.cpp | 50.2 | 37.2 | 0.74 (0.687 to 0.820) | AMBIGUOUS-LOW, no claim (spread) | 1.2% / 17.8% |
| 0.5B | 3,900 | Ollama | 421.8 | 239.9 | 0.57 (0.558 to 0.570) | **BEHIND** | 0.7% / 2.5% |
| 0.5B | 3,900 | llama.cpp | 421.8 | 237.0 | 0.56 (0.547 to 0.566) | **BEHIND** | 0.7% / 3.3% |
| 1.5B | 128 | Ollama | 52.0 | 26.4 | 0.52 (0.484 to 0.546) | AMBIGUOUS-LOW, no claim (spread) | 12.4% / 7.5% |
| 1.5B | 128 | llama.cpp | 52.0 | 27.4 | 0.52 (0.498 to 0.583) | AMBIGUOUS-LOW, no claim (spread) | 12.4% / 20.9% |
| 1.5B | 512 | Ollama | 80.3 | 68.4 | 0.85 (0.847 to 0.897) | AMBIGUOUS-LOW, no claim (spread) | 1% / 6.4% |
| 1.5B | 512 | llama.cpp | 80.3 | 72.8 | 0.91 (0.893 to 0.963) | AMBIGUOUS-LOW, no claim (spread) | 1% / 7.4% |
| 1.5B | 3,900 | Ollama | 590.0 | 562.2 | 0.95 (0.931 to 0.956) | **BEHIND** | 0.4% / 2.5% |
| 1.5B | 3,900 | llama.cpp | 590.0 | 545.8 | 0.93 (0.901 to 0.931) | **BEHIND** | 0.4% / 3.2% |
| 7B | 128 | Ollama | 193.2 | 73.8 | 0.40 (0.372 to 0.442) | AMBIGUOUS-LOW, no claim (spread) | 18.4% / 15.4% |
| 7B | 128 | llama.cpp | 193.2 | 71.9 | 0.40 (0.358 to 0.433) | AMBIGUOUS-LOW, no claim (spread) | 18.4% / 15.6% |
| 7B | 512 | Ollama | 321.5 | 249.8 | 0.78 (0.766 to 0.798) | **BEHIND** | 1.6% / 3.1% |
| 7B | 512 | llama.cpp | 321.5 | 268.0 | 0.83 (0.821 to 0.842) | **BEHIND** | 1.6% / 2.1% |
| 7B | 3,900 | Ollama | 2,352 | 2,024 | 0.86 (0.826 to 0.867) | **BEHIND** | 3.2% / 1.9% |
| 7B | 3,900 | llama.cpp | 2,352 | 1,983 | 0.84 (0.809 to 0.846) | **BEHIND** | 3.2% / 1.4% |
| gemma3-1b | 128 | Ollama | 37.9 | 28.3 | 0.82 (0.732 to 0.888) | AMBIGUOUS-LOW, no claim (spread) | 19.6% / 15.2% |
| gemma3-1b | 128 | llama.cpp | 37.9 | 31.7 | 0.86 (0.834 to 0.981) | AMBIGUOUS-LOW, no claim (spread) | 19.6% / 9.2% |
| gemma3-1b | 512 | Ollama | 93.3 | 61.5 | 0.66 (0.647 to 0.686) | **BEHIND** | 1.6% / 4.4% |
| gemma3-1b | 512 | llama.cpp | 93.3 | 63.0 | 0.68 (0.667 to 0.704) | **BEHIND** | 1.6% / 4% |
| gemma3-1b | 3,900 | Ollama | 658.0 | 368.9 | 0.56 (0.558 to 0.563) | **BEHIND** | 1.2% / 0.9% |
| gemma3-1b | 3,900 | llama.cpp | 658.0 | 363.5 | 0.55 (0.549 to 0.554) | **BEHIND** | 1.2% / 1.3% |
| phi3-mini | 128 | Ollama | 117.9 | 60.8 | 0.52 (0.513 to 0.530) | **BEHIND** | 0.8% / 3.6% |
| phi3-mini | 128 | llama.cpp | 117.9 | 59.2 | 0.50 (0.497 to 0.513) | **BEHIND** | 0.8% / 2.7% |
| phi3-mini | 512 | Ollama | 213.5 | 195.2 | 0.92 (0.826 to 0.922) | AMBIGUOUS-LOW, no claim (spread) | 0.9% / 10.1% |
| phi3-mini | 512 | llama.cpp | 213.5 | 197.1 | 0.92 (0.831 to 0.940) | AMBIGUOUS-LOW, no claim (spread) | 0.9% / 11.3% |
| phi3-mini | 1,024 | Ollama | 427.3 | 385.8 | 0.90 (0.844 to 1.051) | AMBIGUOUS-LOW, no claim (spread) | 0.4% / 22.6% |
| phi3-mini | 1,024 | llama.cpp | 427.3 | 380.1 | 0.89 (0.831 to 1.009) | AMBIGUOUS-LOW, no claim (spread) | 0.4% / 20.3% |

### Second arm: `--quant int4`, against the same peer runs

Phi-3 mini has no int4 arm, because int4 degrades its output.

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (lowest to highest pair) | outcome | host MiB, goinfer / peer | device MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|---|
| 0.5B | 128 | greedy | Ollama | 536.7 | 402.4 | 1.33 (1.332 to 1.334) | **AHEAD** | 934 / 1,323 (LOWER) | 706 / 592 (HIGHER) |
| 0.5B | 128 | greedy | llama.cpp | 536.7 | 384.3 | 1.40 (1.390 to 1.396) | **AHEAD** | 934 / 1,086 (LOWER) | 706 / 594 (HIGHER) |
| 0.5B | 128 | sampled | Ollama | 523.7 | 402.6 | 1.30 (1.299 to 1.302) | **AHEAD** | 934 / 1,323 (LOWER) | 706 / 592 (HIGHER) |
| 0.5B | 128 | sampled | llama.cpp | 523.7 | 385.0 | 1.36 (1.358 to 1.361) | **AHEAD** | 934 / 1,086 (LOWER) | 706 / 594 (HIGHER) |
| 0.5B | 3,900 | greedy | Ollama | 422.7 | 380.7 | 1.11 (1.109 to 1.110) | **AHEAD** | 934 / 1,323 (LOWER) | 706 / 592 (HIGHER) |
| 0.5B | 3,900 | greedy | llama.cpp | 422.7 | 362.5 | 1.17 (1.162 to 1.167) | **AHEAD** | 934 / 1,086 (LOWER) | 706 / 594 (HIGHER) |
| 1.5B | 128 | greedy | Ollama | 264.8 | 238.1 | 1.11 (1.109 to 1.113) | **AHEAD** | 2,023 / 1,568 (LEVEL) | 1,812 / 1,246 (HIGHER) |
| 1.5B | 128 | greedy | llama.cpp | 264.8 | 237.6 | 1.11 (1.094 to 1.115) | **AHEAD** | 2,023 / 1,495 (LEVEL) | 1,812 / 1,256 (HIGHER) |
| 1.5B | 3,900 | greedy | Ollama | 225.2 | 221.0 | 1.02 (1.019 to 1.019) | **LEVEL** | 2,023 / 1,568 (LEVEL) | 1,812 / 1,246 (HIGHER) |
| 1.5B | 3,900 | greedy | llama.cpp | 225.2 | 218.7 | 1.03 (1.029 to 1.031) | AMBIGUOUS-HIGH, no claim | 2,023 / 1,495 (LEVEL) | 1,812 / 1,256 (HIGHER) |
| 7B | 128 | greedy | Ollama | 82.7 | 79.3 | 1.04 (1.039 to 1.044) | **AHEAD** | 5,929 / 4,948 (LEVEL) | 5,620 / 4,668 (HIGHER) |
| 7B | 128 | greedy | llama.cpp | 82.7 | 79.0 | 1.05 (1.033 to 1.047) | **AHEAD** | 5,929 / 4,895 (LEVEL) | 5,620 / 4,680 (HIGHER) |
| 7B | 3,900 | greedy | Ollama | 73.1 | 75.6 | 0.97 (0.967 to 0.967) | **BEHIND** | 5,929 / 4,948 (LEVEL) | 5,620 / 4,668 (HIGHER) |
| 7B | 3,900 | greedy | llama.cpp | 73.1 | 75.2 | 0.97 (0.972 to 0.974) | **LEVEL** | 5,929 / 4,895 (LEVEL) | 5,620 / 4,680 (HIGHER) |
| gemma3-1b | 128 | greedy | Ollama | 294.6 | 230.1 | 1.28 (1.280 to 1.281) | **AHEAD** | 1,538 / 1,530 (LEVEL) | 1,190 / 988 (HIGHER) |
| gemma3-1b | 128 | greedy | llama.cpp | 294.6 | 224.0 | 1.31 (1.309 to 1.321) | **AHEAD** | 1,538 / 1,458 (LEVEL) | 1,190 / 1,020 (HIGHER) |
| gemma3-1b | 3,900 | greedy | Ollama | 230.0 | 225.9 | 1.02 (1.018 to 1.019) | **LEVEL** | 1,538 / 1,530 (LEVEL) | 1,190 / 988 (HIGHER) |
| gemma3-1b | 3,900 | greedy | llama.cpp | 230.0 | 221.6 | 1.04 (1.038 to 1.041) | **AHEAD** | 1,538 / 1,458 (LEVEL) | 1,190 / 1,020 (HIGHER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (lowest to highest pair) | outcome | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|
| 0.5B | 128 | Ollama | 15.3 | 14.9 | 0.97 (0.961 to 1.069) | AMBIGUOUS-LOW, no claim (spread) | 7.9% / 15.2% |
| 0.5B | 128 | llama.cpp | 15.3 | 14.0 | 0.93 (0.882 to 1.019) | AMBIGUOUS-LOW, no claim (spread) | 7.9% / 18.9% |
| 0.5B | 512 | Ollama | 23.9 | 34.2 | 1.44 (1.363 to 1.517) | AMBIGUOUS-HIGH, no claim (spread) | 10% / 11.4% |
| 0.5B | 512 | llama.cpp | 23.9 | 37.2 | 1.57 (1.446 to 1.784) | AMBIGUOUS-HIGH, no claim (spread) | 10% / 17.8% |
| 0.5B | 3,900 | Ollama | 231.9 | 239.9 | 1.03 (1.016 to 1.037) | AMBIGUOUS-HIGH, no claim | 0.7% / 2.5% |
| 0.5B | 3,900 | llama.cpp | 231.9 | 237.0 | 1.02 (0.997 to 1.030) | **LEVEL** | 0.7% / 3.3% |
| 1.5B | 128 | Ollama | 36.7 | 26.4 | 0.73 (0.574 to 0.795) | AMBIGUOUS-LOW, no claim (spread) | 33.3% / 7.5% |
| 1.5B | 128 | llama.cpp | 36.7 | 27.4 | 0.73 (0.591 to 0.831) | AMBIGUOUS-LOW, no claim (spread) | 33.3% / 20.9% |
| 1.5B | 512 | Ollama | 55.6 | 68.4 | 1.24 (1.217 to 1.278) | AMBIGUOUS-HIGH, no claim (spread) | 4% / 6.4% |
| 1.5B | 512 | llama.cpp | 55.6 | 72.8 | 1.31 (1.282 to 1.424) | AMBIGUOUS-HIGH, no claim (spread) | 4% / 7.4% |
| 1.5B | 3,900 | Ollama | 433.2 | 562.2 | 1.29 (1.266 to 1.301) | **AHEAD** | 1.4% / 2.5% |
| 1.5B | 3,900 | llama.cpp | 433.2 | 545.8 | 1.26 (1.226 to 1.269) | **AHEAD** | 1.4% / 3.2% |
| 7B | 128 | Ollama | 139.2 | 73.8 | 0.55 (0.487 to 0.581) | AMBIGUOUS-LOW, no claim (spread) | 18.8% / 15.4% |
| 7B | 128 | llama.cpp | 139.2 | 71.9 | 0.54 (0.469 to 0.566) | AMBIGUOUS-LOW, no claim (spread) | 18.8% / 15.6% |
| 7B | 512 | Ollama | 244.0 | 249.8 | 1.03 (1.020 to 1.054) | AMBIGUOUS-HIGH, no claim | 0.9% / 3.1% |
| 7B | 512 | llama.cpp | 244.0 | 268.0 | 1.10 (1.083 to 1.108) | **AHEAD** | 0.9% / 2.1% |
| 7B | 3,900 | Ollama | 1,843 | 2,024 | 1.10 (1.084 to 1.106) | **AHEAD** | 0.2% / 1.9% |
| 7B | 3,900 | llama.cpp | 1,843 | 1,983 | 1.08 (1.061 to 1.078) | **AHEAD** | 0.2% / 1.4% |
| gemma3-1b | 128 | Ollama | 25.6 | 28.3 | 1.14 (1.049 to 1.261) | AMBIGUOUS-HIGH, no claim (spread) | 17% / 15.2% |
| gemma3-1b | 128 | llama.cpp | 25.6 | 31.7 | 1.25 (1.165 to 1.336) | AMBIGUOUS-HIGH, no claim (spread) | 17% / 9.2% |
| gemma3-1b | 512 | Ollama | 47.6 | 61.5 | 1.28 (1.268 to 1.420) | AMBIGUOUS-HIGH, no claim (spread) | 8.1% / 4.4% |
| gemma3-1b | 512 | llama.cpp | 47.6 | 63.0 | 1.32 (1.306 to 1.456) | AMBIGUOUS-HIGH, no claim (spread) | 8.1% / 4% |
| gemma3-1b | 3,900 | Ollama | 316.8 | 368.9 | 1.16 (1.158 to 1.168) | **AHEAD** | 0.8% / 0.9% |
| gemma3-1b | 3,900 | llama.cpp | 316.8 | 363.5 | 1.15 (1.136 to 1.150) | **AHEAD** | 0.8% / 1.3% |

### Gemma 4 26B-A4B, larger than the card, 2,048-token context, int4

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (lowest to highest pair) | outcome | host MiB, goinfer / peer | device MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|---|
| M26 | 128 | greedy | Ollama | 48.1 | 30.5 | 1.57 (1.537 to 1.581) | **AHEAD** | 26,726 / 19,538 (HIGHER) | 6,906 / 6,106 (HIGHER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (lowest to highest pair) | outcome | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|
| M26 | 512 | Ollama | 1,749 | 1,226 | 0.70 (0.687 to 0.715) | **BEHIND** | 0.8% / 3.3% |

An architecture comparison: the two engines ran different 4-bit files, and Ollama runs part of the model on the CPU. The CPU's clock did not hold it back
([the check](registration.md)). llama.cpp was not run on this model.

### Qwen3.6-35B-A3B, a four-request conversation, 32,768-token context, int4

Seconds for the whole request, passes A1 B1 B2 A2, 20:52 to 21:01 PST. Both of goinfer's and both of llama.cpp's passes are shown.

| request | goinfer s | llama.cpp s | llama.cpp ÷ goinfer | outcome |
|---|---|---|---|---|
| r1: 16,375-token prompt, nothing saved, 1 token | 44.95, 44.89 | 52.67, 52.59 | 1.172, 1.172 | **AHEAD** |
| r2: 8,178 tokens added, 1 token | 24.54, 24.47 | 27.42, 27.38 | 1.117, 1.119 | **AHEAD** |
| r3: 2,070 tokens added, 1 token | 6.61, 6.59 | 7.11, 7.09 | 1.076, 1.076 | **AHEAD** |
| r4: the same prompt again, 64 tokens | 2.57, 2.56 | 1.80, 1.79 | 0.701, 0.701 | **BEHIND** |

- llama.cpp ended its r4 reply at 60 tokens, so its seconds cover four tokens fewer than goinfer's 64.
- goinfer's r4 text is the same in both passes and differs from the saved reference; r1 to r3 match it. The cause is not known.
- Peak memory, goinfer and llama.cpp: 28,567 and 21,177 MiB of host memory, 6,994 and 6,266 MiB of device memory. Not graded.
- An earlier try stopped on system-wide swap; the registration says why these passes stand.

### Against v0.27.0, not graded

The 1.5B with no `--quant`, each build at its own default (`q4k` now, int4 in v0.27.0), 20:39 to 20:41 PST: decode after 128 tokens 268.8 against 265.6 tokens a second
(four pairs, 1.011 to 1.019×), and first token after 512 tokens 80.5 against 89.3 ms (six requests each, 1.09 to 1.13×).

## Apple M1 Pro (16 GB), Metal

macOS 26.7.3, on mains power, the maintainer's desktop apps open, checkpoints on the internal SSD. 20:05 to 20:58 PST under the exclusive timing lock. **No cell was void.** The
peers' saved prompt caches were limited to 1,638 MiB (mlx-lm 3,174 MiB). Memory is the peak physical footprint of the server's processes. goinfer ran at its defaults: int4 on the Qwen models, `q4k` on Phi-3 mini.

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (lowest to highest pair) | outcome | host MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|
| 0.5B | 128 | greedy | Ollama | 275.8 | 156.6 | 1.76 (1.589 to 1.785) | AMBIGUOUS-HIGH, no claim (spread) | 892 / 569 (LEVEL) |
| 0.5B | 128 | greedy | llama.cpp | 275.8 | 149.8 | 1.85 (1.673 to 1.858) | AMBIGUOUS-HIGH, no claim (spread) | 892 / 551 (LEVEL) |
| 0.5B | 128 | greedy | mlx-lm | 275.8 | 174.4 | 1.54 (1.440 to 1.756) | AMBIGUOUS-HIGH, no claim (spread) | 892 / 1,810 (LOWER) |
| 0.5B | 128 | sampled | Ollama | 216.3 | 150.4 | 1.45 (1.350 to 1.456) | **AHEAD** | 892 / 569 (LEVEL) |
| 0.5B | 128 | sampled | llama.cpp | 216.3 | 146.0 | 1.45 (1.428 to 1.482) | **AHEAD** | 892 / 551 (LEVEL) |
| 0.5B | 128 | sampled | mlx-lm | 216.3 | 151.9 | 1.42 (1.357 to 1.484) | **AHEAD** | 892 / 1,810 (LOWER) |
| 0.5B | 3,900 | greedy | Ollama | 164.5 | 140.3 | 1.17 (1.146 to 1.194) | AMBIGUOUS-HIGH, no claim (spread) | 892 / 569 (LEVEL) |
| 0.5B | 3,900 | greedy | llama.cpp | 164.5 | 125.4 | 1.30 (1.279 to 1.355) | AMBIGUOUS-HIGH, no claim (spread) | 892 / 551 (LEVEL) |
| 0.5B | 3,900 | greedy | mlx-lm | 164.5 | 151.5 | 1.09 (1.056 to 1.131) | AMBIGUOUS-HIGH, no claim (spread) | 892 / 1,810 (LOWER) |
| 1.5B | 128 | greedy | Ollama | 131.3 | 85.3 | 1.54 (1.487 to 1.540) | **AHEAD** | 1,614 / 1,001 (HIGHER) |
| 1.5B | 128 | greedy | llama.cpp | 131.3 | 83.5 | 1.57 (1.563 to 1.573) | **AHEAD** | 1,614 / 987 (HIGHER) |
| 1.5B | 128 | greedy | mlx-lm | 131.3 | 113.3 | 1.16 (1.148 to 1.165) | **AHEAD** | 1,614 / 2,801 (LOWER) |
| 1.5B | 3,900 | greedy | Ollama | 100.1 | 78.9 | 1.27 (1.232 to 1.287) | **AHEAD** | 1,614 / 1,001 (HIGHER) |
| 1.5B | 3,900 | greedy | llama.cpp | 100.1 | 64.0 | 1.58 (1.535 to 1.667) | AMBIGUOUS-HIGH, no claim (spread) | 1,614 / 987 (HIGHER) |
| 1.5B | 3,900 | greedy | mlx-lm | 100.1 | 96.9 | 1.03 (1.004 to 1.045) | AMBIGUOUS-HIGH, no claim | 1,614 / 2,801 (LOWER) |
| 7B | 128 | greedy | Ollama | 36.9 | 25.0 | 1.48 (1.450 to 1.498) | **AHEAD** | 3,126 / 2,022 (LEVEL) |
| 7B | 128 | greedy | llama.cpp | 36.9 | 24.9 | 1.48 (1.476 to 1.491) | **AHEAD** | 3,126 / 2,006 (LEVEL) |
| 7B | 128 | greedy | mlx-lm | 36.9 | 38.0 | 0.97 (0.966 to 0.981) | AMBIGUOUS-LOW, no claim | 3,126 / 6,946 (LOWER) |
| 7B | 128 | sampled | Ollama | 35.7 | 25.2 | 1.42 (1.406 to 1.462) | **AHEAD** | 3,126 / 2,022 (LEVEL) |
| 7B | 128 | sampled | llama.cpp | 35.7 | 25.1 | 1.42 (1.422 to 1.472) | **AHEAD** | 3,126 / 2,006 (LEVEL) |
| 7B | 128 | sampled | mlx-lm | 35.7 | 37.1 | 0.97 (0.963 to 0.989) | AMBIGUOUS-LOW, no claim | 3,126 / 6,946 (LOWER) |
| 7B | 3,900 | greedy | Ollama | 31.6 | 23.6 | 1.34 (1.259 to 1.352) | **AHEAD** | 3,126 / 2,022 (LEVEL) |
| 7B | 3,900 | greedy | llama.cpp | 31.6 | 21.3 | 1.48 (1.412 to 1.491) | **AHEAD** | 3,126 / 2,006 (LEVEL) |
| 7B | 3,900 | greedy | mlx-lm | 31.6 | 34.9 | 0.89 (0.861 to 0.907) | **BEHIND** | 3,126 / 6,946 (LOWER) |
| phi3-mini | 128 | greedy | Ollama | 40.7 | 41.0 | 0.99 (0.965 to 1.001) | AMBIGUOUS-LOW, no claim | 3,206 / 3,269 (LEVEL) |
| phi3-mini | 128 | greedy | llama.cpp | 40.7 | 42.2 | 0.97 (0.951 to 0.969) | **BEHIND** | 3,206 / 3,257 (LEVEL) |
| phi3-mini | 128 | greedy | mlx-lm | 40.7 | 64.1 | 0.63 (0.626 to 0.650) | **BEHIND** | 3,206 / 7,602 (LEVEL) |
| phi3-mini | 128 | sampled | Ollama | 39.7 | 41.8 | 0.95 (0.951 to 0.959) | **BEHIND** | 3,206 / 3,269 (LEVEL) |
| phi3-mini | 128 | sampled | llama.cpp | 39.7 | 42.1 | 0.94 (0.942 to 0.944) | **BEHIND** | 3,206 / 3,257 (LEVEL) |
| phi3-mini | 128 | sampled | mlx-lm | 39.7 | 61.7 | 0.65 (0.644 to 0.652) | **BEHIND** | 3,206 / 7,602 (LEVEL) |
| phi3-mini | 1,024 | greedy | Ollama | 33.7 | 38.7 | 0.87 (0.873 to 0.873) | **BEHIND** | 3,206 / 3,269 (LEVEL) |
| phi3-mini | 1,024 | greedy | llama.cpp | 33.7 | 38.5 | 0.88 (0.870 to 0.879) | **BEHIND** | 3,206 / 3,257 (LEVEL) |
| phi3-mini | 1,024 | greedy | mlx-lm | 33.7 | 53.7 | 0.63 (0.625 to 0.628) | **BEHIND** | 3,206 / 7,602 (LEVEL) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (lowest to highest pair) | outcome | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|
| 0.5B | 512 | Ollama | 126.2 | 149.1 | 1.18 (1.046 to 1.196) | AMBIGUOUS-HIGH, no claim (spread) | 12.4% / 5% |
| 0.5B | 512 | llama.cpp | 126.2 | 165.2 | 1.31 (1.159 to 1.316) | AMBIGUOUS-HIGH, no claim (spread) | 12.4% / 1.2% |
| 0.5B | 512 | mlx-lm | 126.2 | 138.9 | 1.10 (0.970 to 1.110) | AMBIGUOUS-HIGH, no claim (spread) | 12.4% / 4.4% |
| 0.5B | 3,900 | Ollama | 1,114 | 1,418 | 1.27 (1.268 to 1.280) | **AHEAD** | 0.8% / 0.8% |
| 0.5B | 3,900 | llama.cpp | 1,114 | 1,433 | 1.28 (1.277 to 1.297) | **AHEAD** | 0.8% / 1.4% |
| 0.5B | 3,900 | mlx-lm | 1,114 | 1,089 | 0.97 (0.962 to 1.016) | AMBIGUOUS-LOW, no claim (spread) | 0.8% / 5.7% |
| 1.5B | 512 | Ollama | 425.4 | 469.5 | 1.10 (0.993 to 1.121) | AMBIGUOUS-HIGH, no claim (spread) | 11.4% / 4% |
| 1.5B | 512 | llama.cpp | 425.4 | 503.0 | 1.18 (1.069 to 1.289) | AMBIGUOUS-HIGH, no claim (spread) | 11.4% / 8.6% |
| 1.5B | 512 | mlx-lm | 425.4 | 435.3 | 1.02 (0.920 to 1.034) | AMBIGUOUS-LOW, no claim (spread) | 11.4% / 5.2% |
| 1.5B | 3,900 | Ollama | 3,610 | 4,152 | 1.15 (1.145 to 1.158) | **AHEAD** | 0.6% / 0.8% |
| 1.5B | 3,900 | llama.cpp | 3,610 | 4,144 | 1.15 (1.145 to 1.167) | **AHEAD** | 0.6% / 1.6% |
| 1.5B | 3,900 | mlx-lm | 3,610 | 3,427 | 0.95 (0.940 to 0.956) | **BEHIND** | 0.6% / 1.5% |
| 7B | 512 | Ollama | 1,957 | 2,280 | 1.16 (1.015 to 1.184) | AMBIGUOUS-HIGH, no claim (spread) | 12.9% / 2.9% |
| 7B | 512 | llama.cpp | 1,957 | 2,395 | 1.22 (1.076 to 1.233) | AMBIGUOUS-HIGH, no claim (spread) | 12.9% / 1% |
| 7B | 512 | mlx-lm | 1,957 | 2,022 | 1.03 (0.911 to 1.033) | AMBIGUOUS-LOW, no claim (spread) | 12.9% / 2.1% |
| 7B | 3,900 | Ollama | 16,453 | 18,711 | 1.14 (1.129 to 1.161) | **AHEAD** | 1.4% / 2.4% |
| 7B | 3,900 | llama.cpp | 16,453 | 18,690 | 1.14 (1.127 to 1.146) | **AHEAD** | 1.4% / 0.8% |
| 7B | 3,900 | mlx-lm | 16,453 | 15,359 | 0.94 (0.929 to 0.946) | **BEHIND** | 1.4% / 2.2% |
| phi3-mini | 128 | Ollama | 541.6 | 415.5 | 0.77 (0.748 to 0.769) | **BEHIND** | 2.3% / 1.2% |
| phi3-mini | 128 | llama.cpp | 541.6 | 414.0 | 0.76 (0.741 to 0.819) | AMBIGUOUS-LOW, no claim (spread) | 2.3% / 7.8% |
| phi3-mini | 128 | mlx-lm | 541.6 | 323.1 | 0.59 (0.584 to 0.708) | AMBIGUOUS-LOW, no claim (spread) | 2.3% / 21.5% |
| phi3-mini | 512 | Ollama | 1,531 | 1,332 | 0.87 (0.856 to 0.884) | **BEHIND** | 1.8% / 1.8% |
| phi3-mini | 512 | llama.cpp | 1,531 | 1,355 | 0.88 (0.869 to 0.901) | **BEHIND** | 1.8% / 2.2% |
| phi3-mini | 512 | mlx-lm | 1,531 | 1,149 | 0.75 (0.739 to 0.800) | AMBIGUOUS-LOW, no claim (spread) | 1.8% / 7.7% |
| phi3-mini | 1,024 | Ollama | 3,144 | 2,675 | 0.85 (0.821 to 0.859) | **BEHIND** | 4.3% / 1.6% |
| phi3-mini | 1,024 | llama.cpp | 3,144 | 2,749 | 0.88 (0.840 to 0.923) | AMBIGUOUS-LOW, no claim (spread) | 4.3% / 5.5% |
| phi3-mini | 1,024 | mlx-lm | 3,144 | 2,330 | 0.74 (0.691 to 0.800) | AMBIGUOUS-LOW, no claim (spread) | 4.3% / 12.8% |

- **mlx-lm ended some of its greedy Phi-3 mini replies early** (684 of 768 tokens at depth 128), so that rate covers fewer tokens.
- **goinfer's first two 512-token requests were about 12% slower than its other four** on all three Qwen models. That spread is why no 512-token row claims anything.
- **The 7B comes from a second run of all four engines.** The first stopped after goinfer's turn, because the harness could not find Ollama's tag.

## Apple M1 Pro, CPU only: Phi-3 mini at `q4k`

20:26 to 20:39 PST, in the same session. The peers were kept off the GPU.

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (lowest to highest pair) | outcome | host MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|
| phi3-mini | 128 | greedy | Ollama | 22.6 | 39.3 | 0.57 (0.546 to 0.576) | AMBIGUOUS-LOW, no claim (spread) | 3,055 / 5,604 (LOWER) |
| phi3-mini | 128 | greedy | llama.cpp | 22.6 | 39.3 | 0.57 (0.540 to 0.577) | AMBIGUOUS-LOW, no claim (spread) | 3,055 / 5,540 (LOWER) |
| phi3-mini | 128 | sampled | Ollama | 22.7 | 38.7 | 0.59 (0.583 to 0.596) | **BEHIND** | 3,055 / 5,604 (LOWER) |
| phi3-mini | 128 | sampled | llama.cpp | 22.7 | 38.9 | 0.58 (0.578 to 0.604) | **BEHIND** | 3,055 / 5,540 (LOWER) |
| phi3-mini | 1,024 | greedy | Ollama | 16.6 | 25.7 | 0.63 (0.562 to 0.674) | AMBIGUOUS-LOW, no claim (spread) | 3,055 / 5,604 (LOWER) |
| phi3-mini | 1,024 | greedy | llama.cpp | 16.6 | 23.0 | 0.72 (0.621 to 0.729) | AMBIGUOUS-LOW, no claim (spread) | 3,055 / 5,540 (LOWER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (lowest to highest pair) | outcome | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|
| phi3-mini | 128 | Ollama | 1,382 | 1,005 | 0.73 (0.719 to 0.758) | AMBIGUOUS-LOW, no claim (spread) | 2.7% / 5.9% |
| phi3-mini | 128 | llama.cpp | 1,382 | 1,032 | 0.75 (0.732 to 0.785) | **BEHIND** | 2.7% / 4.5% |
| phi3-mini | 512 | Ollama | 5,022 | 4,116 | 0.82 (0.795 to 0.851) | **BEHIND** | 4.7% / 3.5% |
| phi3-mini | 512 | llama.cpp | 5,022 | 4,185 | 0.82 (0.811 to 0.862) | **BEHIND** | 4.7% / 3.8% |
| phi3-mini | 1,024 | Ollama | 10,028 | 8,601 | 0.86 (0.846 to 0.869) | **BEHIND** | 2.1% / 1% |
| phi3-mini | 1,024 | llama.cpp | 10,028 | 8,738 | 0.87 (0.854 to 0.880) | **BEHIND** | 2.1% / 1.5% |

The 0.5B and 1.5B on this CPU are in [the record of 2026-12-21](../arm64-cpu-peer-2026-12-21/README.md).

## x86 CPU: stopped, no row

The Ryzen 9 5900XT's clock fell to about 0.7 GHz whenever a model read a prompt on 16 or more threads, so the run was stopped after one of nine sessions. The registration has
what was measured about the fault. The published x86 rows stay those of [2026-12-19](../peer-refresh-v0.27.0-2026-12/README.md), with boost off.

## Raw data

[`results-cuda-2026-12-23/`](results-cuda-2026-12-23/) and [`results-mac-2026-12-23/`](results-mac-2026-12-23/) hold every part's records, the grader's output, run logs and
provenance (versions and hashes); the servers' own logs are in each folder's `serve-logs.tar.gz`. Home folders, machine names and the photo server's container names were replaced
in these copies, and the graders were run on them again with identical output. To grade a part again: `go run ./cmd/repotool bench-peer-grade <part>`, after `split_arms.py dense dense-int4`
for the second arm, and `grade_lc.py` of the v0.27.0 refresh on `long-kept`. `long` and `x86` are kept and not used.
