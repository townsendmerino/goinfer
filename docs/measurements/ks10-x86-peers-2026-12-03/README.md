# x86 CPU against llama.cpp and Ollama, with the clock held steady (2026-12-03)

**Answer.** On this machine goinfer's CPU path is behind llama.cpp on all 23 graded rows but one, and that one is ambiguous only by its spread (0.18×). Against Ollama it is ahead on one row,
behind on 19 and ambiguous on one. The gap is largest on phi3-mini's first token (0.17 to 0.27×) and on a 3,900-token prompt (0.19 to 0.43×), and smallest on 7B and gpt-oss decode (0.86 to 0.92×).

Reported, not a release gate. Two passes a row. The rules were written before the run.

## Setup

- AMD Ryzen 9 5900XT (16 cores, 32 threads), 64 GB DDR4-3600, Linux 7.3.4, checkpoints on local NVMe. **CPU boost off**: the clock's ceiling is 3.3 GHz and no engine collapsed. Both peers read prompts at 3.2 to 3.3 GHz
  in nearly every row. goinfer held 3.3 at 128 and 512 tokens on the Qwens and gpt-oss (3.1 to 3.3 on the 7B), and read 2.7 to 3.0 at 3,900 and 1.9 to 2.9 on phi3-mini, where few of its CPUs are busy at a time.
- **Why boost off.** With boost on this machine's clock collapses to 0.7 to 0.8 GHz while any of the three engines reads a prompt (`smoke-boost-on.log`, every engine at its defaults), except
  goinfer on phi3-mini (1.79). Absolute rates here are lower than a healthy machine's.
- goinfer main `2fe047e5d` with aikit v1.86.0, `cmd/serve -backend cpu` (`int4` on the Qwens; its own choice at load on phi3-mini, `q4k`, and gpt-oss 20B); llama.cpp `a37cc46`, `llama-server -ngl 0`;
  Ollama 0.32.5, `num_gpu` 0. The same GGUF weights on every side.
- **The GPU was hidden from every engine** (`CUDA_VISIBLE_DEVICES=-1`). This llama.cpp build has CUDA in it, and `-ngl 0` alone can still send prompt batches to the card.
- **Threads:** each engine's default, goinfer 32 (`GOMAXPROCS`) and both peers 16. A sweep of 32, 16 and 12 on the 1.5B at 512 tokens found no engine faster at another width (score = decode rate ÷ first-token
  time, against the default: goinfer 0.88 at 16 and 0.74 at 12; llama.cpp 0.92 at 32 and 0.81 at 12; Ollama 0.51 and 0.84).
- `peer.py` imports `scripts/bench_peer.py` for commands, payloads, prompts and the stream parser. One request gives both numbers: the time to the first streamed token, then the rate over the rest of 64 tokens. Every request has a new prefix, so no prompt cache serves it. Greedy, context 4096.

## Results

goinfer's speed ÷ the peer's (above 1: goinfer is faster). Both passes outside 0.97 to 1.03 on the same side is AHEAD or BEHIND; AMBIGUOUS if an engine's passes differ by more than 5%.

**Time to the first token**

| model | prompt | goinfer | llama.cpp | Ollama | ÷ llama.cpp | ÷ Ollama |
|---|---:|---:|---:|---:|---|---|
| 0.5B | 128 | 252 ms | 134 ms | 326 ms | 0.53× behind | **1.29× ahead** |
| 0.5B | 512 | 985 ms | 547 ms | 721 ms | 0.56× behind | 0.73× behind |
| 0.5B | 3,900 | 20.8 s | 5.0 s | 5.7 s | 0.24× behind | 0.27× behind |
| 1.5B | 128 | 606 ms | 284 ms | 475 ms | 0.47× behind | 0.78× behind |
| 1.5B | 512 | 1.97 s | 1.17 s | 1.33 s | 0.59× behind | 0.68× behind |
| 1.5B | 3,900 | 26.7 s | 10.4 s | 11.6 s | 0.39× behind | 0.43× behind |
| phi3-mini | 128 | 4.36 s | 0.77 s | 0.97 s | 0.18× ambiguous (goinfer's passes differ by 8%) | 0.22× ambiguous |
| phi3-mini | 512 | 16.3 s | 2.8 s | 3.8 s | 0.17× behind | 0.23× behind |
| phi3-mini | 3,900 | 125.8 s | 24.5 s | 33.4 s | 0.19× behind | 0.27× behind |
| 7B | 128 | 2.33 s | 1.22 s | 1.47 s | 0.52× behind | 0.63× behind |
| 7B | 512 | 8.31 s | 5.15 s | 5.35 s | 0.62× behind | 0.64× behind |
| gpt-oss 20B | 128 | 2.12 s | 0.86 s | 1.24 s | 0.40×, not graded | 0.58×, not graded |

**Decode, tokens a second**

| model | depth | goinfer | llama.cpp | Ollama | ÷ llama.cpp | ÷ Ollama |
|---|---:|---:|---:|---:|---|---|
| 0.5B | 128 | 83.2 | 116.1 | 93.8 | 0.72× behind | 0.89× behind |
| 0.5B | 512 | 77.0 | 110.6 | 89.6 | 0.70× behind | 0.86× behind |
| 0.5B | 3,900 | 51.2 | 80.2 | 69.3 | 0.64× behind | 0.74× behind |
| 1.5B | 128 | 34.6 | 46.5 | 42.3 | 0.74× behind | 0.82× behind |
| 1.5B | 512 | 32.6 | 43.6 | 39.9 | 0.75× behind | 0.82× behind |
| 1.5B | 3,900 | 22.9 | 36.3 | 33.2 | 0.63× behind | 0.69× behind |
| phi3-mini | 128 | 14.2 | 20.1 | 19.5 | 0.70× behind | 0.73× behind |
| phi3-mini | 512 | 12.6 | 18.4 | dropped | 0.68× behind | |
| phi3-mini | 3,900 | 6.8 | 11.4 | dropped | 0.60× behind | |
| 7B | 128 | 9.9 | 11.0 | 10.8 | 0.90× behind | 0.92× behind |
| 7B | 512 | 9.6 | 10.8 | 10.6 | 0.89× behind | 0.91× behind |
| gpt-oss 20B | 128 | 16.4 | 19.1 | 18.4 | 0.86× behind | 0.90× behind |

Busy CPUs while reading a prompt (sampled every 0.25 s): both peers 16 in nearly every row; goinfer 8 to 11 on the 0.5B, 13 to 18 on the 1.5B, 10 to 12 on phi3-mini, 22 to 23 on the 7B. So goinfer does not keep its 32 workers busy.

### The rows goinfer.dev cites, per pass

Measured 2026-12-03; added 2026-12-13 from `cells.jsonl.gz` by `grade-own.py`'s own arithmetic, and no figure changed. Each pass's figure is the
median of its three requests; the row's figure is the mean of the two passes, and its ratio the mean of the two passes' ratios (goinfer's speed ÷
Ollama's, so above 1 goinfer is faster). Spread is how far an engine's two passes differ, over their mean.

| row | goinfer passes | goinfer | Ollama passes | Ollama | ratio passes | ratio | spreads (goinfer / Ollama) | grade |
|---|---|---:|---|---:|---|---:|---|---|
| 0.5B first token, 128, ms | 253.6 / 251.2 | 252.4 | 323.6 / 327.5 | 325.6 | 1.276 / 1.304 | 1.290 | 1.0% / 1.2% | AHEAD |
| 0.5B first token, 512, ms | 969.2 / 1000.7 | 985.0 | 719.8 / 722.3 | 721.0 | 0.743 / 0.722 | 0.732 | 3.2% / 0.3% | BEHIND |
| 0.5B first token, 3,900, ms | 20785.2 / 20754.4 | 20769.8 | 5636.2 / 5667.3 | 5651.8 | 0.271 / 0.273 | 0.272 | 0.1% / 0.6% | BEHIND |
| 1.5B first token, 128, ms | 603.5 / 608.4 | 606.0 | 474.5 / 474.6 | 474.6 | 0.786 / 0.780 | 0.783 | 0.8% / 0.0% | BEHIND |
| 1.5B first token, 512, ms | 1974.2 / 1970.4 | 1972.3 | 1336.9 / 1331.7 | 1334.3 | 0.677 / 0.676 | 0.677 | 0.2% / 0.4% | BEHIND |
| 1.5B first token, 3,900, ms | 26763.8 / 26700.7 | 26732.2 | 11591.0 / 11595.3 | 11593.1 | 0.433 / 0.434 | 0.434 | 0.2% / 0.0% | BEHIND |
| phi3-mini first token, 128, ms | 4188.0 / 4526.0 | 4357.0 | 974.2 / 974.7 | 974.5 | 0.233 / 0.215 | 0.224 | 7.8% / 0.1% | AMBIGUOUS (spread) |
| phi3-mini first token, 512, ms | 16299.2 / 16335.9 | 16317.5 | 3820.6 / 3814.7 | 3817.6 | 0.234 / 0.234 | 0.234 | 0.2% / 0.2% | BEHIND |
| phi3-mini first token, 3,900, ms | 127126.2 / 124428.6 | 125777.4 | 33469.7 / 33409.4 | 33439.6 | 0.263 / 0.269 | 0.266 | 2.1% / 0.2% | BEHIND |
| 0.5B decode, 128, tok/s | 83.1 / 83.2 | 83.2 | 92.9 / 94.7 | 93.8 | 0.894 / 0.879 | 0.886 | 0.2% / 1.9% | BEHIND |
| 1.5B decode, 128, tok/s | 34.5 / 34.6 | 34.6 | 42.4 / 42.3 | 42.3 | 0.814 / 0.819 | 0.817 | 0.2% / 0.3% | BEHIND |
| phi3-mini decode, 128, tok/s | 14.1 / 14.2 | 14.2 | 19.5 / 19.5 | 19.5 | 0.727 / 0.727 | 0.727 | 0.1% / 0.0% | BEHIND |
| gpt-oss 20B decode, 128, tok/s | 16.4 / 16.4 | 16.4 | 18.4 / 18.3 | 18.4 | 0.894 / 0.897 | 0.895 | 0.1% / 0.2% | BEHIND |

## Validity, and one change made after the run

- `cells.jsonl.gz` has all 63 cells. Every server's own swap (`VmSwap`) is 0, none touched the GPU, and no cell's median clock was under the 2.8 GHz bar.
- **The tables use `grade-own.py`, written after the run.** The rule registered beforehand voids a cell "if it swapped". The script also applied the harness's stricter check, any growth of system-wide swap, and voided 18 cells in which the
  system moved up to 152 MB of other programs' idle memory to compressed RAM. `grade-own.py` reads the server's own swap, uses first runs only, and drops a short or uncounted reply's decode row instead of its whole cell.
- **The strict reading is `grade-strict.txt`.** It has no phi3-mini rows and no Ollama row on gpt-oss. The rows it does have agree with the tables to within 0.02×, and no verdict changes except the 1.5B at 512 tokens, AMBIGUOUS there (its spread is just over 5%).
- **The strict script also chose the wrong "best" widths** (16, 12 and 12), because the sweep's default cells were among the voided ones. Those extra arms ran; they are in the raw data and in `grade-strict.txt`, and every engine was slower to the first token there than at its default.
- Ollama returned 27 tokens in one phi3-mini reply at 512, and reported no token count at 3,900 (it did so on earlier dates too). Those two decode rows are dropped.

## What it does not say

One machine, two passes, 3.3 GHz. With boost working, rows limited by compute would rise more than rows limited by memory, for all three engines. gpt-oss's first token is reported only: each server hides its header tokens differently.
