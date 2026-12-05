# x86 CPU against llama.cpp and Ollama again, with the quantizer fix and the 16-worker cap in (2026-12-04)

**Answer.** The two fixes closed part of the prompt-reading gap on every model, most at 3,900 tokens: goinfer's first token went from 0.24× to 0.50× of llama.cpp's speed on the 0.5B, from 0.39× to 0.54× on the 1.5B and from 0.19× to 0.36× on phi3-mini. goinfer is still behind llama.cpp on 21 of 23 graded
rows (the other two are ambiguous only by their spread) and behind Ollama on 19 of 22 (ahead on one). Decode moved only on phi3-mini. **The largest gap left is phi3-mini's first token: 0.24× of llama.cpp at 512 tokens, 8.7 s behind.**

Reported, not a release gate. Two passes a row. The rules and the grader were written before the run. The earlier reading is [`ks10-x86-peers-2026-12-03`](../ks10-x86-peers-2026-12-03/README.md).

## Setup

Same as there: AMD Ryzen 9 5900XT (16 cores, 32 threads), **CPU boost off** (3.3 GHz ceiling), GPU hidden from every engine, the same GGUF files, llama.cpp `a37cc46`, Ollama 0.32.5, every engine at its default width (goinfer 32, the peers 16), one request giving the first-token time and
the decode rate, a new prefix on every request, greedy, context 4096. Exclusive lock, 16:23 to 17:09 PST. Checkpoints on local NVMe.

- **New:** goinfer `b70b4a67d` with aikit v1.86.1, against `2fe047e5d` with v1.86.0. What changed for these models is the activation quantizer ([record](../ks12-x86-quantizer-stall-2026-12-03/README.md)) and the prefill attention cap, 6 to 16 ([record](../ks12-x86-prefill-attn-cap-2026-12-04/README.md)).
- **Dropped:** the width sweep. It found no better width for any engine the day before, and goinfer's was not swept again with the new cap.
- **All 30 cells valid.** A cell is void on its own server's swap, as the earlier run registered. The peers are the same binaries in both sessions and no peer row moved more than 2%, so old and new can be read side by side.

## Results

r is goinfer's speed ÷ the peer's in the same pass; above 1, goinfer is faster. BEHIND, AHEAD and AMBIGUOUS are the same bands as before (0.97, 1.03, and a 5% spread between an engine's two passes).

**Time to the first token**

| model | prompt | goinfer | llama.cpp | Ollama | r, llama.cpp: old → new | r, Ollama: old → new |
|---|---:|---:|---:|---:|---|---|
| 0.5B | 128 | 223 ms | 136 ms | 324 ms | 0.53 → 0.61 behind | 1.29 → **1.45 ahead** |
| 0.5B | 512 | 768 ms | 548 ms | 722 ms | 0.56 → 0.71 behind | 0.73 → 0.94 behind |
| 0.5B | 3,900 | 10.1 s | 5.0 s | 5.7 s | 0.24 → 0.50 behind | 0.27 → 0.56 behind |
| 1.5B | 128 | 574 ms | 286 ms | 478 ms | 0.47 → 0.50 behind | 0.78 → 0.83 behind |
| 1.5B | 512 | 1.86 s | 1.17 s | 1.33 s | 0.59 → 0.63 ambiguous | 0.68 → 0.72 ambiguous |
| 1.5B | 3,900 | 19.4 s | 10.4 s | 11.6 s | 0.39 → 0.54 behind | 0.43 → 0.60 behind |
| phi3-mini | 128 | 2.19 s | 0.77 s | 0.97 s | 0.18 → 0.35 ambiguous | 0.22 → 0.44 ambiguous |
| phi3-mini | 512 | 11.5 s | 2.8 s | 3.8 s | 0.17 → **0.24** behind | 0.23 → 0.33 behind |
| phi3-mini | 3,900 | 68.0 s | 24.5 s | 33.3 s | 0.19 → 0.36 behind | 0.27 → 0.49 behind |
| 7B | 128 | 2.23 s | 1.22 s | 1.47 s | 0.52 → 0.55 behind | 0.63 → 0.66 behind |
| 7B | 512 | 7.84 s | 5.17 s | 5.35 s | 0.62 → 0.66 behind | 0.64 → 0.68 behind |
| gpt-oss 20B | 128 | 2.04 s | 0.86 s | 1.24 s | 0.40 → 0.42, not graded | 0.58 → 0.60, not graded |

**Decode, tokens a second**

| model | depth | goinfer | llama.cpp | Ollama | r, llama.cpp: old → new | r, Ollama: old → new |
|---|---:|---:|---:|---:|---|---|
| 0.5B | 128 | 83.9 | 114.4 | 93.5 | 0.72 → 0.73 behind | 0.89 → 0.90 behind |
| 0.5B | 512 | 77.2 | 110.3 | 88.8 | 0.70 → 0.70 behind | 0.86 → 0.87 behind |
| 0.5B | 3,900 | 51.4 | 80.2 | 68.9 | 0.64 → 0.64 behind | 0.74 → 0.75 behind |
| 1.5B | 128 | 34.7 | 46.6 | 42.1 | 0.74 → 0.74 behind | 0.82 → 0.82 behind |
| 1.5B | 512 | 32.7 | 43.6 | 39.8 | 0.75 → 0.75 behind | 0.82 → 0.82 behind |
| 1.5B | 3,900 | 23.0 | 36.0 | 33.4 | 0.63 → 0.64 behind | 0.69 → 0.69 behind |
| phi3-mini | 128 | 15.2 | 20.1 | 19.5 | 0.70 → 0.76 behind | 0.73 → 0.78 behind |
| phi3-mini | 512 | 13.5 | 18.4 | 18.1 | 0.68 → 0.73 behind | – → 0.75 behind |
| phi3-mini | 3,900 | 7.1 | 11.5 | no token count | 0.60 → 0.62 behind | |
| 7B | 128 | 9.9 | 11.0 | 10.8 | 0.90 → 0.90 behind | 0.92 → 0.92 behind |
| 7B | 512 | 9.6 | 10.8 | 10.6 | 0.89 → 0.89 behind | 0.91 → 0.91 behind |
| gpt-oss 20B | 128 | 16.4 | 19.2 | 18.3 | 0.86 → 0.85 behind | 0.90 → 0.89 behind |

goinfer's highest peak memory on a model, new (old), MiB: 0.5B 759 (726), 1.5B 1,845 (1,764), phi3-mini 8,652 (8,619), 7B 4,668 (4,609), gpt-oss 10,313 (10,314).

## Where the rest of the time goes

The same profile as [`ks11-x86-prefill-idle-2026-12-03`](../ks11-x86-prefill-idle-2026-12-03/README.md), on today's code, right after the comparison: 12 cells, all valid, traced within 0.4% of untraced (`profile-analysis.txt`, `profile-grade.txt`).

**CPU-seconds to the first token.** llama.cpp's column is 16 busy CPUs × its time, everything it does. The products are goinfer's int4 or Q4_K / Q5_K / Q6_K matrix products alone.

| model | prompt | goinfer, all | goinfer, products | llama.cpp, all | goinfer ÷ llama.cpp |
|---|---:|---:|---:|---:|---:|
| 0.5B | 512 | 12.1 | 9.1 | 8.8 | 1.4× |
| 0.5B | 3,900 | 158 | 70 | 80 | 2.0× |
| 1.5B | 512 | 36.7 | 32.2 | 18.7 | 2.0× |
| 1.5B | 3,900 | 356 | 248 | 166 | 2.1× |
| phi3-mini | 512 | 215 | 199 | 44.5 | 4.8× |
| phi3-mini | 3,900 | 1,416 | 1,114 | 393 | 3.6× |

goinfer's figures are somewhat inflated: above 16 workers two of them share a core.

**Idle CPUs.** The registered measure is the upper limit of evening out one operation: its wall time less its own CPU time spread over 16 cores. On phi3-mini the largest is rounding the activations to int8, which still runs on one goroutine: **22% of the pass at 512 (2.7 s) and 13% at 3,900 (9.7 s)**.
On the Qwens no operation is above 10% except the activation function on the 0.5B at 512 (12%), which is still limited to 6 workers.

**What that measure cannot see.** It prices idle CPUs only. With every one of them filled, phi3-mini at 512 would take 7.6 s against llama.cpp's 2.8 s. The rest is the products themselves: 93% of goinfer's CPU time there, spent in kernels that read one prompt row at a time
(`dotQ4KAVX2` 46%, `dotQ5KAVX2` 30%, `dotQ6KAVX2` 9% of the samples), so every row unpacks the same weights again. The int4 path already has a kernel that reads several rows at once.

## What it does not say

One machine, two passes, 3.3 GHz. Decode, the 7B and gpt-oss were not profiled. The peers were not profiled; their CPU-seconds are busy CPUs × time. gpt-oss's first token is reported only, because each server hides its header tokens differently.

**Files.** `window.sh` ran `peer.py` (the comparison) and `run1.py` (the profile); `grade.py` made `grade.txt` from `cells.jsonl.gz` and the earlier run's cells; `analyse.py` read the traces into `profile-ops/`. `window.log` has every cell. `smoke-boost-on.log` is an ungraded check with boost on, where every engine's clock collapsed.
