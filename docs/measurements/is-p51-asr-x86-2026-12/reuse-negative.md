<!-- citations-at: 7f6315eac -->
# IS-P51: one set of buffers for the Whisper encoder, not shipped (slower at the default width)

Exploratory, 2026-12-19, 01:32 to 03:29 PST, Ryzen 9 5900XT, boost on. [Fix 2](fix2-whisper-encoder.md) left the encoder allocating a new slice for every norm and projection in every layer.
This build ([`reuse.patch`](reuse.patch), on top of `7f6315eac`) gives each call one set of buffers that its layers reuse. **It takes 2.4 GB off large-v3-turbo's peak, and it is slower than the code
before fix 2 on both models at the default 32 threads.** It does not ship.

| served, 32 threads, against `89ecd2d6e` | before ÷ after, median of pairs | pairs faster | host peak, after − before, median | allocated per 30 s window |
|---|---:|---:|---:|---:|
| large-v3-turbo, 3 clips | **0.950x** (0.859 to 1.041) | 2 of 10 | **−2,389 MiB** (7,933 to 5,542) | 3,822.8 to 145.6 MB |
| small, 15 clips | **0.848x** (0.824 to 0.874) | 0 of 10 | −17 MiB (1,240 to 1,225) | 928.2 to 89.3 MB |

The text was equal on 73 of 73 clips on both models, and Voxtral's encoder output the same to the bit on 73 of 73. No pass was void. An 8-pair screen of the peak ran first, with its rule set
before it (median at most 0, or at most +5 MiB with 5 or fewer pairs higher), and passed on both models: −2,358 and −13.9 MiB.

## Why it is slower

Whisper small's encoder alone, 12 windows a process, medians of the last 10, two processes a build with the order reversed for the second; "fix 2" is `7f6315eac`:

| threads | build | s a window | collections in 10 windows | user instructions | user cycles per CPU-nanosecond | instructions a cycle |
|---:|---|---|---:|---:|---|---|
| 12 | before | 1.58 (void), 1.60 | 250 | 834 G | 2.87, 2.88 | 2.37, 2.33 |
| 12 | fix 2 | 1.12, 1.12 | 280 | 835 G | 3.54, 3.58 | 2.19, 2.17 |
| 12 | one set of buffers | **0.98, 1.02** | 20 | 834 G | 3.80, 3.75 | 2.20, 2.18 |
| 32 | before | 1.96, 1.90 (both void) | 248 | 868 G | 1.89, 1.95 | 1.61, 1.63 |
| 32 | fix 2 | 1.71, 1.75 (both void) | 250 | 870 G | 1.62, 1.70 | 1.22, 1.25 |
| 32 | one set of buffers | 2.31, 2.27 (both void) | 24 | 869 G | 1.26, 1.29 | 1.05, 1.07 |

**The 32-thread cells and the first 12-thread cell are void as timings:** the diagnostic started right after its builds, with the 1-minute load at 22.7 and still 8.9 at the seventh cell, over the limit
of 8.0. They were not repeated. They are listed because their order agrees with the served runs above, which were not void.

- **The work is the same.** User instructions differ by at most 0.3% between builds at either width.
- **At 12 threads reuse is the fastest build:** about 1.6x the code before and 1.1x fix 2.
- **At 32 threads each step that kept more cores busy ran them slower.** User cycles per CPU-nanosecond fell from about 1.9 to 1.7 to 1.3, and instructions per cycle fell with them. That fits the clock collapse
  in [`README.md`](README.md): the collector's and the allocator's pauses were rest for the other cores. Cycles in the kernel are not in this count, so it is not a clock reading, and the
  cells are void. It is the likely cause and not a shown one.

## What would reopen it

The patch is complete, with its tests, and nine planted errors each made one of them fail. What it lacks is a machine that holds its clock at the default thread count.

- **The item:** the Whisper encoder reuses one set of buffers a call. Expected: 2.4 GB off large-v3-turbo's served peak, about 1.1x on small's encoder where the clock holds, the same bits.
- **First step:** the served A B B A on another x86 machine at its default threads, or on this one after its hardware is repaired. A pass at 12 threads here shows the gain but not the default.
- **Rule to register:** faster than fix 2 in at least 9 of 10 pairs on both models at the default width, the same text on 73 of 73 clips, and a peak not higher.

Files: passes and the screen `raw/reuse-*`; the diagnostic [`reuse-diagnostic.sh`](reuse-diagnostic.sh) with [`reuse-time_test.go.txt`](reuse-time_test.go.txt).
