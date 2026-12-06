# x86 CPU against llama.cpp, with the quantizer split and the Q4_K/Q5_K prompt tiles in (2026-12-05)

**Answer.** phi3-mini's first token went from 0.24× to **0.63×** of llama.cpp's speed at 512 tokens, from 0.36× to 0.50× at 3,900 and from 0.35× to 0.65× at 128. Its 512-token prompt
now takes 4.4 s against 11.5 s in KS13. Every other row moved less than 3%, as registered: those models do not reach the two changes. goinfer is still behind llama.cpp on 22 of 23 graded
rows; the other one (the 7B at 512) is ambiguous only by its spread. **The largest gap by ratio is the 1.5B's first token at 128 tokens, 0.499×, which is 0.29 s behind. The largest by time
is phi3-mini at 3,900, 0.504×, which is 24.1 s behind.**

Reported, not a release gate. Two passes a row, with the rules and the grader written before the run. The earlier reading is [`ks13-x86-peers-2026-12-04`](../ks13-x86-peers-2026-12-04/README.md),
which also ran Ollama. At the owner's word, this one runs llama.cpp only.

## Setup

The same as KS13: AMD Ryzen 9 5900XT (16 cores, 32 threads), **CPU boost off** (3.3 GHz ceiling), the GPU hidden from both engines, the same GGUF files, llama.cpp `a37cc46` (the same
binary), each engine at its default width (goinfer 32, llama.cpp 16), one request giving both the first-token time and the decode rate, a new prefix on every request, greedy decoding, context 4096. Exclusive lock,
17:24 to 17:56 PST. Checkpoints on local NVMe.

- **goinfer:** `8afb553bc` with aikit **v1.88.0**, against KS13's `b70b4a67d` with v1.86.1. What changed for these models is the activation quantizer split over the workers
  ([record](../ks14-x86-quantizer-rows-2026-12-05/README.md)) and the four-row Q4_K and Q5_K prompt tiles ([record](../ks15-x86-kq-prompt-tiles-2026-12-05/README.md)). Only phi3-mini at `q4k` reaches either.
  **The Q6_K tile is not in:** it is merged in aikit but in no release yet.
- **All 20 comparison cells and all 12 profile cells are valid.** llama.cpp moved at most 4% from KS13 on any row, so old and new can be read side by side.

## Results

r is goinfer's speed ÷ llama.cpp's in the same pass; above 1, goinfer is faster. BEHIND, AHEAD and AMBIGUOUS use KS13's bands (0.97 and 1.03, and a 5% spread between an engine's two passes).

**Time to the first token**

| model | prompt | goinfer | llama.cpp | r: KS13 → now | goinfer now ÷ KS13, speed |
|---|---:|---:|---:|---|---:|
| 0.5B | 128 | 228 ms | 135 ms | 0.61 → 0.59 behind | 0.98× |
| 0.5B | 512 | 773 ms | 553 ms | 0.71 → 0.72 behind | 0.99× |
| 0.5B | 3,900 | 9.98 s | 5.10 s | 0.50 → 0.51 behind | 1.02× |
| 1.5B | 128 | 575 ms | 287 ms | 0.50 → **0.50** behind | 1.00× |
| 1.5B | 512 | 1.91 s | 1.17 s | 0.63 → 0.61 behind | 0.97× |
| 1.5B | 3,900 | 19.5 s | 10.4 s | 0.54 → 0.54 behind | 1.00× |
| phi3-mini | 128 | 1.19 s | 0.78 s | 0.35 → **0.65** behind | **1.85×** |
| phi3-mini | 512 | 4.44 s | 2.79 s | 0.24 → **0.63** behind | **2.60×** |
| phi3-mini | 3,900 | 48.7 s | 24.5 s | 0.36 → **0.50** behind | **1.40×** |
| 7B | 128 | 2.23 s | 1.23 s | 0.55 → 0.55 behind | 1.00× |
| 7B | 512 | 7.59 s | 5.18 s | 0.66 → 0.68 ambiguous | 1.03× |
| gpt-oss 20B | 128 | 2.04 s | 0.90 s | 0.42 → 0.44, not graded | 1.00× |

**Decode, tokens a second:** every row is within 0.02 of KS13's r. 0.5B 0.65 to 0.73×, 1.5B 0.63 to 0.75×, phi3-mini 0.60 to 0.75×, 7B 0.89 to 0.90×, gpt-oss 0.86×. The full table is in `grade.txt`.

**Peak memory**, goinfer (llama.cpp), MiB: 0.5B 748 (875), 1.5B 1,849 (2,182), phi3-mini **8,657 (5,870)**, 7B 4,626 (8,140), gpt-oss 10,391 (21,685). Within 80 MiB of KS13 on every model.

## Where the rest of the time goes

KS13's profile, run on today's code straight after the comparison: 12 cells, all valid, traced within 5% of untraced (`profile-grade.txt`, `profile-analysis.txt`).

**Wall time to the first token, a pass, by part** (the traced cells; goinfer's parts are the operations' wall time in `profile-analysis.txt`, and llama.cpp was not profiled):

| model | prompt | goinfer | products | attention | the rest | llama.cpp, all |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 512 | 0.75 s | 0.35 | 0.17 | 0.23 | 0.55 s |
| 0.5B | 3,900 | 9.7 s | 2.4 | **5.7** | 1.6 | 5.1 s |
| 1.5B | 512 | 1.80 s | **1.12** | 0.24 | 0.44 | 1.17 s |
| 1.5B | 3,900 | 19.3 s | 8.2 | **7.8** | 3.3 | 10.4 s |
| phi3-mini | 512 | 4.56 s | **3.18** | 0.57 | 0.81 | 2.79 s |
| phi3-mini | 3,900 | 48.2 s | 23.6 | **17.8** | 6.8 | 24.5 s |

**Correction (2026-12-05 19:00 PST): CPU-seconds do not compare across the two engines.** An earlier version of this record set goinfer's CPU-seconds against llama.cpp's (16 × its time),
and from that said the 1.5B's int4 products take "31.7 CPU-s against llama.cpp's 18.7 for its whole pass" (1.7×). goinfer runs 32 workers on 16 cores, so its profile counts the time of two
hardware threads on one core twice; llama.cpp runs 16 threads. In core-seconds (wall × the cores busy) the 1.5B's products at 512 are **18.0**, about llama.cpp's whole pass (18.7), not 1.7× it.
The table above replaces the CPU-second one. Every figure in it is wall time, which both engines share.

**Idle CPUs** (the registered measure: an operation's wall time less its CPU time spread over 16 cores). On the 1.5B, the largest-gap model, attention leaves the most at 3,900: **2.15 s a pass (11%)**.
Its fan-out is one query head a worker, and the 1.5B has 12 heads, so 12 workers run (the 0.5B runs 14). Next is the activation function, still capped at 6 workers: 0.18 s (10%) at 512 and
1.33 s (7%) at 3,900. With every idle CPU filled, the 1.5B would reach only 0.85× of llama.cpp at 512 and 0.71× at 3,900. phi3-mini's quantizer stretch, 22% of its pass in KS13, is now 1%.

**What that measure cannot see.** The rest of the gap is work, not idle CPUs, and where it lies depends on the prompt length. At 3,900 tokens it is **prefill attention**: 5.7 s of the 0.5B's
9.7 s pass (llama.cpp's whole pass is 5.1 s) and 7.8 s of the 1.5B's 19.3 s. Of the 0.5B's attention CPU at 3,900, 45% is the softmax's exponential (34.6 of 77.7 CPU-s a pass; an earlier version said 69, which was two passes). At 512 tokens on the 1.5B, the
int4 products are 1.12 s of 1.80, near llama.cpp's whole pass (1.17 s), and everything else is 0.68 s.

## What I would build next (a proposal; nothing here is built)

1. **By the registered rule** (the largest idle bound on the largest gap's model): split the 1.5B's prefill attention past one head a worker, so all 16 cores run. Up to 2.15 s of 19.5 at 3,900
   (0.54× → about 0.61×). The activation cap of 6 (up to 10% at 512) is the cheaper sibling.
2. **The int4 prefill products** (the owner asked for their pricing): at 512 they are 1.12 s of the 1.5B's 1.80 s, at about 37 GMAC/s a core. The tile widens both operands to int16 and
   multiplies with `VPMADDWD` (16 products an instruction). The Q4_K tile shipped in v1.88.0 multiplies bytes with `VPMADDUBSW` (32). How much a byte path would buy is priced in the task doc before anything is built.
3. **Long prompts, the larger lever at 3,900:** prefill attention, 40 to 59% of the Qwens' pass. Its exponential is the one the decode work (G) vectorised, and its fan-out is one head a worker (item 1).
4. **phi3-mini:** release the Q6_K tile (1.045× at 512, already measured). phi3-mini also holds 2.8 GB more peak memory than llama.cpp, unchanged since KS13 and not examined here.

## What it does not say

One machine, two passes, 3.3 GHz. Decode, the 7B and gpt-oss were not profiled. llama.cpp was not profiled; its CPU-seconds are busy CPUs × time. The phi3-mini row at 128 had no registered
expectation; its move is reported, not graded.

**Files.** `window.sh` ran `peer.py` (the comparison) and `run1.py` (the profile). `grade.py` made `grade.txt` from `cells.jsonl.gz` (read it from `window/cells.jsonl`, ungzipped) and KS13's cells.
`analyse.py` turned the traces into `profile-ops/` and `profile-analysis.txt`, and `pgrade.py` made `profile-grade.txt`. `window.log` has every cell. `smoke-boost-on.log` is an ungraded check with boost on.
