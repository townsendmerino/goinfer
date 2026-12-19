<!-- citations-at: 8a630e8d7 -->
# IS-P51, fix 2 as merged: the Whisper encoder reuses one set of buffers a call

Exploratory, 2026-12-19, 01:32 to 03:29 PST, Ryzen 9 5900XT, boost on. This build (`8a630e8d7`) runs the encoder's light steps on every core, as [the build before it](fix2-whisper-encoder.md)
(`7f6315eac`) does, and gives each call one set of buffers that its layers reuse, where that build allocated a new slice for every norm and projection.

**It failed the speed condition on this box at its default 32 threads:** large-v3-turbo read 0.950x and small 0.848x against the code before fix 2. It takes 2,389 MiB off turbo's host
peak and 17 MiB off small's, and the texts are equal. **The maintainer decided on 2026-12-19 to merge it**, with both builds' speed and memory in front of them. `7f6315eac` is the faster
build on this box: 1.521x on turbo and 1.034x on small, with peaks 47 and 16 MiB higher. `git apply -R` of [`reuse.patch`](reuse.patch) goes back to it.

| served, 32 threads, against `89ecd2d6e` | before ÷ after, median of pairs | pairs faster | host peak, after − before, median | allocated per 30 s window |
|---|---:|---:|---:|---:|
| large-v3-turbo, 3 clips | **0.950x** (0.859 to 1.041) | 2 of 10 | **−2,389 MiB** (7,933 to 5,542) | 3,822.8 to 145.6 MB |
| small, 15 clips | **0.848x** (0.824 to 0.874) | 0 of 10 | −17 MiB (1,240 to 1,225) | 928.2 to 89.3 MB |

The text was equal on 73 of 73 clips on both models, and Voxtral's encoder output the same to the bit on 73 of 73. No pass was void. An 8-pair screen of the peak ran first, with its rule set
before it (median at most 0, or at most +5 MiB with 5 or fewer pairs higher), and passed on both models: −2,358 and −13.9 MiB.

## Why it is slower at 32 threads

Whisper small's encoder alone, 12 windows a process, medians of the last 10, two processes a build with the order reversed for the second. Exploratory:

| threads | build | s a window | collections in 10 windows | user instructions | user cycles per CPU-nanosecond | instructions a cycle |
|---:|---|---|---:|---:|---|---|
| 12 | before | 1.58 (void), 1.60 | 250 | 834 G | 2.87, 2.88 | 2.37, 2.33 |
| 12 | `7f6315eac` | 1.12, 1.12 | 280 | 835 G | 3.54, 3.58 | 2.19, 2.17 |
| 12 | `8a630e8d7`, merged | **0.98, 1.02** | 20 | 834 G | 3.80, 3.75 | 2.20, 2.18 |
| 32 | before | 1.96, 1.90 (both void) | 248 | 868 G | 1.89, 1.95 | 1.61, 1.63 |
| 32 | `7f6315eac` | 1.71, 1.75 (both void) | 250 | 870 G | 1.62, 1.70 | 1.22, 1.25 |
| 32 | `8a630e8d7`, merged | 2.31, 2.27 (both void) | 24 | 869 G | 1.26, 1.29 | 1.05, 1.07 |

**The 32-thread cells and the first 12-thread cell are void as timings:** the diagnostic started right after its builds, with the 1-minute load at 22.7 and still 8.9 at the seventh cell, over the limit
of 8.0. They were not repeated. They are listed because their order agrees with the served runs above, which were not void.

- **The work is the same.** User instructions differ by at most 0.3% between builds at either width.
- **At 12 threads the merged build is the fastest:** about 1.6x the code before and 1.1x `7f6315eac`.
- **At 32 threads each step that kept more cores busy ran them slower.** User cycles per CPU-nanosecond fell from about 1.9 to 1.7 to 1.3, and instructions per cycle fell with them. That fits the clock collapse
  in [`README.md`](README.md): the collector's and the allocator's pauses were rest for the other cores. Cycles in the kernel are not in this count, so it is not a clock reading, and the
  cells are void. It is the likely cause and not a shown one.

## The checks on the merged tree

`8a630e8d7` was merged with main at `5ac117a6b`, which brings aikit v2.3.0, and compared with that main, untimed: the text was the same on 73 of 73 clips on large-v3-turbo, small and
Qwen3-ASR, and Voxtral's encoder output the same to the bit on 73 of 73. With `--speech-concurrent 4`, 24 clips a model sent four at a time gave the texts they give one at a time
([`raw/reuse-recheck.txt`](raw/reuse-recheck.txt)). The speed was not timed again.

`TestWhisperWalkBlock_concurrentCallsShareNothing`, `TestQwenASRWalkBlock_concurrentCallsShareNothing` and `TestEncoders_concurrentForwardsMatchAlone` run the layers and the whole encoders for
several requests at once, and `TestWhisperWalkBlock_usedBuffersChangeNothing` walks a layer over buffers an earlier, longer input left full. They pass under the race detector too. Nine planted
errors, a buffer shared between calls among them, each made a test fail.

## What is left

**Confirm the speed on another x86 machine.** This box does not hold its clock at its default thread count, so it cannot say what the merged build does on one that does.

- **Expected where the clock holds:** faster than the code before fix 2 on both models, by up to the encoder's 1.6x at 12 threads here, and about 1.1x `7f6315eac` on small's encoder.
- **First step:** the served A B B A on another x86 machine at its default threads, or on this one after its hardware is repaired, with three arms: the code before fix 2, `7f6315eac` and the merged
  build.
- **Reads as:** confirmed if the merged build is faster than the code before fix 2 in at least 9 of 10 pairs on both models, with the same text on 73 of 73 clips. If `7f6315eac` is faster there too, the
  choice between the two is open again.

Files: passes and the screen `raw/reuse-*`; the diagnostic [`reuse-diagnostic.sh`](reuse-diagnostic.sh) with [`reuse-time_test.go.txt`](reuse-time_test.go.txt).
