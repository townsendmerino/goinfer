<!-- citations-at: 8a630e8d7 -->
# IS-P51: the Whisper encoder reusing one set of buffers a call (merged 2026-12-19, reversed the same day)

Exploratory, 2026-12-19, 01:32 to 03:29 PST, Ryzen 9 5900XT, boost on. This build (`8a630e8d7`) runs the encoder's light steps on every core, as [the build before it](fix2-whisper-encoder.md)
(`7f6315eac`) does, and gives each call one set of buffers that its layers reuse, where that build allocates a new slice for every norm and projection.

**It failed the speed condition on this box at its default 32 threads:** large-v3-turbo read 0.950x and small 0.848x against the code before fix 2. The texts are equal.

**Its memory saving on turbo holds for 3 clips and not for 73.** This record first gave the 3-clip figure, −2,389 MiB, without that limit:

| large-v3-turbo on the CPU, host peak | clips before the reading | before | this build |
|---|---:|---:|---:|
| the served A B B A below, medians | 3 | 7,933 MiB | 5,542 MiB |
| full passes in two other sessions ([IS-B6](../is-b6-audio-peers-2026-12/RESULTS.md) before, [IS-ASRM2](../is-asrm2-2026-12/RESULTS.md) after) | 73 | 7,958 and 7,952 MiB | 7,970 and 7,946 MiB |

**Why, shown by a trace.** An untimed run on 2026-12-19 read the peak after every one of the 73 clips, with Go's collector trace on ([`memory-trace.py`](memory-trace.py),
[`raw/memory-trace.txt`](raw/memory-trace.txt)), for this build, for `7f6315eac`'s encoder and for the code before fix 2 (`5ac117a6b`), one server each:

| large-v3-turbo, host peak in MiB after | 1 clip | 3 | 5 | 8 | 12 | 73 | collections |
|---|---:|---:|---:|---:|---:|---:|---:|
| this build | 5,535 | 5,537 | 6,081 | 6,979 | 7,905 | 7,920 | 15 |
| `7f6315eac`'s encoder | 7,833 | 7,981 | 7,981 | 7,982 | 7,982 | 7,994 | 87 |
| the code before fix 2 | 7,901 | 7,933 | 7,962 | 7,963 | 7,969 | 7,969 | 98 |

The live heap is about 3.1 GB on all three, and the collector lets the heap grow to twice that, 6.2 to 6.3 GB, before it collects. Fewer allocations only take longer to get there: this build reached it at
about the twelfth clip. On small the peaks after 73 clips were 1,231, 1,241 and 1,239 MiB.

**The decisions.** The maintainer chose to merge this build on 2026-12-19, partly for that saving, and later that day to go back to `7f6315eac`'s encoder: the saving is not there over 73 clips, and
`7f6315eac` is faster on this box. [`reuse.patch`](reuse.patch) applies this build again on top of `7f6315eac`'s encoder, so it can be tried on another x86 machine.

| served, 32 threads, against `89ecd2d6e` | before ÷ after, median of pairs | pairs faster | host peak after those clips, after − before, median | allocated per 30 s window |
|---|---:|---:|---:|---:|
| large-v3-turbo, 3 clips | **0.950x** (0.859 to 1.041) | 2 of 10 | **−2,389 MiB** (7,933 to 5,542) | 3,822.8 to 145.6 MB |
| small, 15 clips | **0.848x** (0.824 to 0.874) | 0 of 10 | −17 MiB (1,240 to 1,225) | 928.2 to 89.3 MB |

The text was equal on 73 of 73 clips on both models, and Voxtral's encoder output the same to the bit on 73 of 73. No pass was void. An 8-pair screen of the peak ran first, with its rule set
before it (median at most 0, or at most +5 MiB with 5 or fewer pairs higher), and passed on both models: −2,358 MiB on turbo after 1 clip and −13.9 MiB on small after 3.

## Why it is slower at 32 threads

Whisper small's encoder alone, 12 windows a process, medians of the last 10, two processes a build with the order reversed for the second. Exploratory:

| threads | build | s a window | collections in 10 windows | user instructions | user cycles per CPU-nanosecond | instructions a cycle |
|---:|---|---|---:|---:|---|---|
| 12 | before | 1.58 (void), 1.60 | 250 | 834 G | 2.87, 2.88 | 2.37, 2.33 |
| 12 | `7f6315eac` | 1.12, 1.12 | 280 | 835 G | 3.54, 3.58 | 2.19, 2.17 |
| 12 | `8a630e8d7`, this build | **0.98, 1.02** | 20 | 834 G | 3.80, 3.75 | 2.20, 2.18 |
| 32 | before | 1.96, 1.90 (both void) | 248 | 868 G | 1.89, 1.95 | 1.61, 1.63 |
| 32 | `7f6315eac` | 1.71, 1.75 (both void) | 250 | 870 G | 1.62, 1.70 | 1.22, 1.25 |
| 32 | `8a630e8d7`, this build | 2.31, 2.27 (both void) | 24 | 869 G | 1.26, 1.29 | 1.05, 1.07 |

**The 32-thread cells and the first 12-thread cell are void as timings:** the diagnostic started right after its builds, with the 1-minute load at 22.7 and still 8.9 at the seventh cell, over the limit
of 8.0. They were not repeated. They are listed because their order agrees with the served runs above, which were not void.

- **The work is the same.** User instructions differ by at most 0.3% between builds at either width.
- **At 12 threads this build is the fastest:** about 1.6x the code before and 1.1x `7f6315eac`.
- **At 32 threads each step that kept more cores busy ran them slower.** User cycles per CPU-nanosecond fell from about 1.9 to 1.7 to 1.3, and instructions per cycle fell with them. That fits the clock collapse
  in [`README.md`](README.md): the collector's and the allocator's pauses were rest for the other cores. Cycles in the kernel are not in this count, so it is not a clock reading, and the
  cells are void. It is the likely cause and not a shown one.

## The checks on the tree it merged in

`8a630e8d7` was merged with main at `5ac117a6b`, which brings aikit v2.3.0, and compared with that main, untimed: the text was the same on 73 of 73 clips on large-v3-turbo, small and
Qwen3-ASR, and Voxtral's encoder output the same to the bit on 73 of 73. With `--speech-concurrent 4`, 24 clips a model sent four at a time gave the texts they give one at a time
([`raw/reuse-recheck.txt`](raw/reuse-recheck.txt)). The speed was not timed again.

`TestWhisperWalkBlock_concurrentCallsShareNothing`, `TestQwenASRWalkBlock_concurrentCallsShareNothing` and `TestEncoders_concurrentForwardsMatchAlone` run the layers and the whole encoders for
several requests at once, and `TestWhisperWalkBlock_usedBuffersChangeNothing` walks a layer over buffers an earlier, longer input left full. They pass under the race detector too. Nine planted
errors, a buffer shared between calls among them, each made a test fail.

## What is left

**Try this build on another x86 machine.** This box does not hold its clock at its default thread count, so it cannot say what the build does on one that does. The reason would be speed: no lasting
memory saving was found.

- **Expected where the clock holds:** about 1.1x `7f6315eac` on small's encoder, from the 12-thread cells here.
- **First step:** `git apply` [`reuse.patch`](reuse.patch), then the served A B B A against the code it changes, on another x86 machine at its default threads, or on this one after its hardware is repaired.
- **Ships if:** it is faster in at least 9 of 10 pairs on both models, with the same text on 73 of 73 clips and a host peak, read after all 73, that is not higher.

Files: passes and the screen `raw/reuse-*`; the diagnostic [`reuse-diagnostic.sh`](reuse-diagnostic.sh) with [`reuse-time_test.go.txt`](reuse-time_test.go.txt).
