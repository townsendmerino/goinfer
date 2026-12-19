<!-- citations-at: 7f6315eac -->
# IS-P51, fix 2: the Whisper encoder's light steps use every core

Exploratory, 2026-12-18 17:36 PST to 2026-12-19 01:20 PST, Ryzen 9 5900XT, boost on. The bar, set before the run: the same text on 73 of 73 clips, a median of 1.05x or better, at
least 9 of 10 pairs faster, and at most about 20 MiB more host memory. **Neither model clears the whole bar.** Whisper large-v3-turbo is 1.521x faster and its peak is 47 MiB higher, on 7.9 GB.
Whisper small is 1.034x faster and its peak is 16 MiB higher, on 1.24 GB. Both give the same text.

**This is the build in use, by the maintainer's decision of 2026-12-19.** A later build that also reused the encoder's other buffers merged first and was reversed the same day: it is slower on this box at
its default threads, and the turbo memory saving it was partly chosen for is not there over 73 clips ([`fix2-reuse.md`](fix2-reuse.md)).

**The peaks here were read after the timed clips:** 3 on turbo, 15 on small and 3 on Qwen3-ASR, not after 73. An untimed trace over all 73 read 7,994 MiB on turbo and 1,241 on small for this encoder, against 7,969 and 1,239 for the
code before fix 2 and 7,920 and 1,231 for the buffer-reuse build, one server each ([`fix2-reuse.md`](fix2-reuse.md)).

**The change.** In the encoder that Whisper and Voxtral share, the layer norms, the attention's copies of each head, the bias added after each product and the residual sums ran on one
core. They now run over all the cores, in separate blocks of rows. The attention allocates its score, value and result blocks once a call instead of once a head, and each call of
Qwen3-ASR's encoder, which shares the norm and the projection, reuses one buffer for its projections. No arithmetic changed.

**Tests.** `TestWhisperWalkBlock_coresKeepTheBits` holds a whole layer to the same bits on 1, 2, 3, 7 and 32 cores. `TestWhisperWalkBlock_concurrentCallsShareNothing` and
`TestQwenASRWalkBlock_concurrentCallsShareNothing` run one layer for eight requests at once, as `--speech-concurrent` does. Seven planted errors, among them a buffer shared between
calls on each encoder, each made one of them fail.

## Served

`/v1/audio/transcriptions`, `--backend cpu`, a fresh server each pass, A B B A. Before is `89ecd2d6e`, after the same tree with the change (`7f6315eac`).

| model | threads | clips timed | before, median | after, median | before ÷ after, median of pairs | pairs faster | host peak, after − before, median | pairs higher |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| large-v3-turbo | 32, the default | 3 (28.2 s) | 31.8 s | 20.9 s | **1.521x** (1.488 to 1.536) | 10 of 10 | +47.0 MiB (−19.8 to +93.6) | 8 of 10 |
| small | 32, the default | 15 (145.2 s) | 53.1 s | 51.7 s | **1.034x** (0.992 to 1.051) | 9 of 10 | +16.4 MiB (−1.0 to +39.0) | 9 of 10 |
| Qwen3-ASR 0.6B | 12 | 3 (28.2 s) | 3.29 s | 3.24 s | 1.020x (0.993 to 1.044) | 19 of 20 | −82.1 MiB (−108.1 to +43.0) | 3 of 20 |

- **Text:** equal on 73 of 73 clips on all three models, with the same tokens, times and log-probabilities.
- **Qwen3-ASR** was run for its memory, with the rule set first: higher if 15 or more of 20 pairs are. It is not.
- **Voxtral Mini** shares the encoder: its output is the same to the bit on 73 of 73 clips ([`raw/fix2-voxtral-encoder-sha256.txt`](raw/fix2-voxtral-encoder-sha256.txt)), and its
  decoder is untouched. It was not graded on speed.

**A first build** (`2afa78ead`), which still allocated the attention's blocks for every head, read 1.529x on turbo at −32.1 MiB and 1.021x on small at +2.4 MiB, each faster in 10 of 10 pairs. It
allocated 0.09% and 0.08% more than the code it replaced. The final build allocates less and peaks higher. Why was not established.

## The four conditions

`CLAUDE.md` § "Measurement discipline" lets a bit-identical speed change ship under its registered bar when all four hold.

1. **Bit-identical outputs:** holds, by the tests, the texts and Voxtral's encoder output above.
2. **Scratch and allocated memory not higher:** allocated bytes are lower. At 32 threads one 30 s window allocates 827.4 MB against 928.2 on small (−11%) and 3,357.7 against 3,822.8 on
   turbo (−12%); 10 s of audio on Qwen3-ASR allocates 272.5 against 346.0 (−21%) ([`raw/fix2-final-alloc.txt`](raw/fix2-final-alloc.txt)). **The served peak is higher**, as the table shows,
   and on turbo it is over the 20 MiB this work set itself.
3. **At least 9 of 10 timed pairs faster:** 10 of 10 and 9 of 10.
4. **It replaces code:** the one-core loops are gone; there is no switch and no second path.

## Why small gains so little at 32 threads

In process, on the first build, three clips, means of the passes ([`raw/fix2-phases-cap.txt`](raw/fix2-phases-cap.txt)), in ms:

| | small, 32 threads | | small, 12 threads | |
|---|---:|---:|---:|---:|
| | before | after | before | after |
| norms, copies, biases, sums | 1,910 | 458 | 1,271 | 303 |
| projections' products | 1,812 | 2,984 | 1,525 | 1,246 |
| everything else | 6,398 | 6,085 | 5,767 | 5,639 |
| **total** | **10,120** | **9,527** | **8,563** | **7,188** (1.19x) |

At 32 threads the steps that were changed got four times faster, and the products beside them slowed by almost as much. At 12 threads, where this box holds its clock, the products did not slow. That
fits the clock collapse in [`README.md`](README.md): the one-core stretches were rest for the other cores. The clock itself was not read in these passes, so it is the likely cause and not a shown one.

**Fewer cores for the light steps did not help.** With at most 4 or 8 of them, small's means were 9,357 and 9,567 ms, inside the spread of single passes (8,700 to 10,268), and turbo
lost: 23,900 and 22,155 ms against 21,038 with no limit. So there is no limit.

**The checks on the tree it came back in** (2026-12-19, `701d92370` against main at `6c28808c9`, untimed): the text was the same on 73 of 73 clips on large-v3-turbo, small and Qwen3-ASR, and Voxtral's
encoder output the same to the bit on 73 of 73 ([`raw/memory-trace.txt`](raw/memory-trace.txt)). The concurrency tests pass under the race detector. The speed was not timed again.

**Allocating almost nothing made it slower at 32 threads and faster at 12:** [`fix2-reuse.md`](fix2-reuse.md).

## Conditions

Exclusive lock, photo server paused, 1-minute load at most 8.0 at every pass's start, no void pass, no swap, at least 59 GB available. Harness: [`served_ab.py`](served_ab.py); phases:
[`fix2-phases.sh`](fix2-phases.sh), [`fix2-phases.py`](fix2-phases.py), with the phase clock and the limit in [`fix2-instrument.patch`](fix2-instrument.patch). The final build's passes are
`raw/fix2-final-*`, the first build's the other `raw/fix2-*`. Not measured: any other CPU, arm64, and the peer in the same session.
