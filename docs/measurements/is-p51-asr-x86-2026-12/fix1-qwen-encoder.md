<!-- citations-at: de5b7ab22 -->
# IS-P51, fix 1: Qwen3-ASR's encoder uses every core

Exploratory, 2026-12-18, 15:03 to 15:37 PST, Ryzen 9 5900XT, boost on. The bar was set before the run: the same text on 73 of 73 clips, a median of 1.05x or better, at least
9 of 10 pairs faster, and at most about 20 MiB more host memory. **It passes on all four.**

**The change.** Four steps of the CPU encoder ran on one core: the GELU after each convolution and in the feed-forward layers and projector, the windowed attention, and the copying of the
convolution's patches. They now run over all the cores, each in separate blocks of rows. No arithmetic changed, so the output is the same to the bit;
`TestQwenASREncoder_coresKeepTheBits` holds each step to a one-core copy of it, and four planted errors each made it fail.

Served, `/v1/chat/completions`, `--backend cpu`, the first 15 clips (145.2 s of audio), a fresh server each pass, A B B A. Before is `de5b7ab22`, after the same commit with the fix (`0ae4b6404`).

| threads | before, median | after, median | before ÷ after, median of pairs | pairs faster | host peak, after − before, median |
|---|---:|---:|---:|---:|---:|
| 32, the default | 57.0 s | 37.7 s | **1.518x** (1.383 to 1.589) | 10 of 10 | −5.4 MiB (−67.9 to +10.6) |
| 12 | 36.0 s | 20.2 s | **1.758x** (1.747 to 1.811) | 5 of 5 | −15.9 MiB (−18.1 to +60.5) |

- **Text:** equal on 73 of 73 clips at both widths, with the same token counts, and on every timed pass.
- **The gain is larger where this box holds its clock** (12 threads; see [`README.md`](README.md)).
- **Conditions:** exclusive lock, photo server paused, 1-minute load at most 7.98 at every pass's start, no void pass. [`served_ab.py`](served_ab.py) is the harness;
  the passes are in [`raw/qwen-w32.jsonl`](raw/qwen-w32.jsonl), [`raw/qwen-w12.jsonl`](raw/qwen-w12.jsonl) and [`raw/fix1-served.txt`](raw/fix1-served.txt).
- **Not measured:** any other CPU, arm64, and the peer in the same session, so this gives no new peer ratio.
