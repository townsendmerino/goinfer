<!-- citations-at: de5b7ab22 -->
# IS-P51: where CPU speech recognition's time goes on x86

Exploratory profile, 2026-12-18, 12:17 to 12:27 PST, not registered: it ranks causes and publishes no peer ratio. Ryzen 9 5900XT (16 cores,
32 threads), boost on, power profile "balanced". goinfer is `34fdbbc0e` with the log-mel fix of #1910 and a phase clock
([`instrument.patch`](instrument.patch)), in process. It follows [IS-B6](../is-b6-audio-peers-2026-12/RESULTS.md), whose CPU rows were
0.62 (Whisper small), 0.92 (large-v3-turbo) and 0.64 (Qwen3-ASR 0.6B) of the peer's speed. The fixes are in [`fix1-qwen-encoder.md`](fix1-qwen-encoder.md) and
[`fix2-whisper-encoder.md`](fix2-whisper-encoder.md), with a build that was reversed in [`fix2-reuse.md`](fix2-reuse.md).

**Answer.** Three causes, in this order:

1. **This box's clock.** With 32 busy threads each core does its own work up to six times slower than with 4, so most of what extra threads
   should gain is lost. goinfer is faster here at 4 to 8 threads than at its default of 32 on every model tried. This is a property of the
   box (below), so the default stays.
2. **Steps that run on one core.** About 38% of Qwen3-ASR's time at the default was encoder work on a single core (GELU, attention, copying the
   convolution's patches). In Whisper's encoder the layer norms, the attention's copies and the biases are about 19% (small) and 30% (turbo): the table below counts the
   biases with the projections, and a later profile split them out ([`fix2-whisper-encoder.md`](fix2-whisper-encoder.md)). The slow clock hits exactly these steps hardest.
3. **Qwen3-ASR's prompt pass**, 35% at 32 threads against 10% at 8. It is the clock again.

## The split, at each engine's default threads

15 clips, 145.2 s of audio (turbo: 3 clips, 28.2 s). Milliseconds and share of the total.

| | Whisper small | | turbo | | | Qwen3-ASR 0.6B | |
|---|---:|---:|---:|---:|---|---:|---:|
| log-mel features | 64 | 0.1% | 14 | 0.0% | log-mel features | 57 | 0.1% |
| encoder: projections and feed-forward | 12,778 | 24.6% | 14,169 | 44.0% | encoder: convolution GELU, one core | 9,584 | 14.8% |
| encoder: attention products | 6,772 | 13.0% | 5,557 | 17.3% | encoder: convolution products | 4,889 | 7.6% |
| encoder: layer norms, one core | 5,350 | 10.3% | 5,201 | 16.2% | encoder: convolution patches, one core | 1,638 | 2.5% |
| encoder: softmax | 1,967 | 3.8% | 1,660 | 5.2% | encoder: attention, one core | 10,172 | 15.7% |
| encoder: attention copies, one core | 1,729 | 3.3% | 1,141 | 3.5% | encoder: feed-forward GELU, one core | 3,081 | 4.8% |
| encoder: convolutions and GELU | 1,018 | 2.0% | 842 | 2.6% | encoder: projections | 2,399 | 3.7% |
| decoder: cross-attention keys and values | 4,853 | 9.3% | 589 | 1.8% | encoder: norms and projector | 296 | 0.5% |
| decoder: prompt | 1,643 | 3.2% | 190 | 0.6% | decoder: prompt | 22,549 | 34.8% |
| decoder: steps | 15,026 | 28.9% | 2,581 | 8.0% | decoder: steps | 9,401 | 14.5% |
| logit rules | 666 | 1.3% | 123 | 0.4% | | | |
| **total** | **52,017** | | **32,169** | | | **64,722** | |
| the peer, same clips | 31,607 (whisper.cpp, 4 threads) | | 31,238 | | | 42,106 (llama.cpp, 16 threads) | |

The rest of each total is time between the marks. One pass a cell, the engines one after the other and not interleaved, so this table ranks
causes and gives no ratio. goinfer's figures are in process: the server's own share was not timed apart, but IS-B6's served passes took
53.9 s and 54.2 s for the same 15 clips, so it is not a cause. Language detection costs about 0.2 to 0.5 s and does not run when the language is given.

## Threads

Seconds for the same three clips (28.2 s of audio), goinfer / peer:

| threads | Whisper small | Qwen3-ASR 0.6B |
|---:|---:|---:|
| 32 (goinfer's default) | 9.5 / – | 12.4 / – |
| 16 | 8.5 / 3.0 | 7.9 / 7.1 |
| 8 | 7.9 / 4.2 | 7.1 / 5.7 |
| 4 | 8.7 / 6.4 | 6.3 / 6.3 |
| 1 | 19.2 / 20.8 | 12.6 / 13.6 |

On one core goinfer is level or ahead on both models. The gap is in what more cores add. The two 32-thread cells are the three clips' share of the 15-clip pass.

At 12 threads (18:21 to 18:23 PST, the same build) the whole sets took 44.7 s on Whisper small, 37.3 s on Qwen3-ASR and 26.1 s on turbo, against 52.0, 64.7 and 32.2 s at 32.

**Why more threads do not help.** A fixed integer loop of two million steps on one goroutine, run beside each encoder norm (72 times a pass, 14:37 to 14:38 PST):

| threads | the loop | user time in it | kernel time | the encoder's norms, one core |
|---:|---:|---:|---:|---:|
| 4 | 140 ms | 141 ms | 0 | 166 ms |
| 16 | 526 ms | 520 ms | 0 | 625 ms |
| 32 | 828 and 853 ms | 808 and 829 ms | 3 and 2 ms | 957 and 1,033 ms |

The loop touches no memory, so nothing but the core's speed can slow it, and it is on the CPU throughout. This box has shown the same collapse
on text models with boost on, in goinfer and in both peers ([KS10](../ks10-x86-peers-2026-12-03/README.md), "Why boost off"). With boost off its clock held and 32 threads was the
fastest setting for goinfer ([KS9](../ks9-x86-default-width-2026-12-03/README.md)), so a narrower default would slow a CPU that holds its clock. On a box like this one `GOMAXPROCS=12` in the environment is the remedy, with no code change.

## Is it the same work?

Nearly. Every pass is greedy at temperature 0, with no fallback and no repeated window. The peers hold f16 or BF16 weights where goinfer's encoders are
float32; Qwen3-ASR's decoder is int4 in goinfer. The slow Whisper clip (8.1 s against about 3) is the one 29.4 s clip: goinfer opens a second 30 s window for it and whisper.cpp does not.

## What was priced and dropped

**Whisper's decoder weights held as 16-bit floats.** Every weight of small and turbo fits one exactly, so the text could not change. One step's products fell
from 19.3 to 14.1 ms on small and 23.4 to 15.4 ms on turbo (80 of 80 pairs each). Over a whole clip that is about 5% and 2% of the time, at or under the 1.05x bar
for a change, so it was not built.
It would also keep turbo's decoder at about half its memory, since that checkpoint is stored in 16 bits and widened on load.

## What is left

Against whisper.cpp, after both fixes, on Whisper small:

- **The encoder's scaling.** One 30 s window took whisper.cpp 1.62 s at 4 threads and 0.60 s at 16; goinfer takes 1.07 s at 12 after fix 2 (1.54 s before). On one core the two are level.
  goinfer starts and joins goroutines for every product and runs the attention's heads one after the other; whisper.cpp keeps its threads running through a window. Matching it would
  be worth up to about a fifth of small's time at 12 threads. That is a bound and not an estimate, and the change belongs in aikit's matrix products.
- **Reusing one set of buffers a call, on a machine that holds its clock.** At this box's 32 threads it is slower than the code before fix 2, and at 12 it is the fastest build tried. It merged on
  2026-12-19 and was reversed the same day. Its 2.4 GB saving on large-v3-turbo's peak holds for 3 clips and not for 73 ([`fix2-reuse.md`](fix2-reuse.md)).
- **The decoder's steps**, 28 to 30 ms each at any thread count from 4 up, against 11 to 15 ms. Most of it is the one-row products, limited by memory. 16-bit weights would take about 5 ms off.

On Qwen3-ASR after fix 1: the prompt pass and the remaining encoder work, both held back by the clock.

## Run conditions

Exclusive timing lock; the photo server paused; 1-minute load at most 7.97 and 60 GB available at every cell's start; models on the local NVMe. Cells, loads and times are in
[`raw/profile-cells.txt`](raw/profile-cells.txt). Peers: the IS-B6 builds, whisper.cpp v1.9.6 and llama.cpp v1.2.0.
