# Fix 2: Whisper's log-mel skips known work and uses up to eight cores

Whisper small is **1.25 times** as fast end to end and large-v3-turbo **1.16 times**, on top of [fix 1](fix1-wide-gemm.md), with the same output.

## Why this one: the profile again, with fix 1 in

Milliseconds over the 73 clips, mean of two passes, 2026-12-18 09:09 to 09:15 PST ([`raw/reprofile`](raw/reprofile)). "Share" is the part of what still separates goinfer from whisper.cpp.

| | small: goinfer | whisper.cpp | share | turbo: goinfer | whisper.cpp | share |
|---|---:|---:|---:|---:|---:|---:|
| log-mel features | 6,335 | 423 | 34% | 7,620 | 471 | 20% |
| encoder, with the cross-attention keys and values | 7,097 | 1,930 | 30% | 33,550 | 8,063 | 70% |
| decoder on the device | 7,918 | 3,758 | 24% | 4,652 | 2,596 | 6% |
| CPU between steps | 2,549 | 519 | 12% | 2,405 | 503 | 5% |
| **total** | **23,950** | **6,630** | | **48,270** | **11,633** | |

Log-mel is the largest cause on small. On turbo the encoder is, but most of that is float32 against f16, which no lossless change closes.

## The change

`internal/audio/whisper_features.go:whisperLogMel` transformed all 3,001 frames of the padded 30 s on one core. Now:

- **A frame of zeros is not computed.** Its mels are the floor. These clips average 6.6 s, so most frames are padding.
- **A mel is summed over its own band,** not over all 201 bins, most of whose weights are zero.
- **The frames are shared over up to eight cores,** and at most half the machine's (`whisperMelWorkers`).

Log-mel alone, ms a clip, 16 cores and 32 threads ([`raw/fix2/logmel-variants.txt`](raw/fix2/logmel-variants.txt)); every column has the same bits:

| | before | 16 goroutines, nothing skipped | skips, 1 | skips, 4 | **skips, 8** | skips, 16 |
|---|---:|---:|---:|---:|---:|---:|
| 73 clips, 80 mels | 85.2 | 7.5 | 13.1 | 3.6 | **1.9** | 1.4 |
| 73 clips, 128 mels | 104.6 | 9.4 | 13.4 | 3.7 | **2.1** | 1.5 |
| full 30 s of sound, 80 mels | 85.7 | 8.0 | 56.2 | 14.8 | **7.8** | 4.9 |
| full 30 s of sound, 128 mels | 105.8 | 11.4 | 57.8 | 15.2 | **8.1** | 4.9 |

## Served, against `main` at `e59001b5c` ([`raw/fix2/served-ab.txt`](raw/fix2/served-ab.txt))

[`served_ab.py`](served_ab.py), as for fix 1: ten pairs per model, A B B A, one session, 11:02 to 11:11 PST, no void cell.

| | before, s | after, s | ratio, median (range) | pairs faster | device MiB |
|---|---:|---:|---:|---:|---:|
| small | 5.86 | 4.67 | 1.253 (1.243 to 1.291) | 10 of 10 | 1,622 / 1,622 |
| large-v3-turbo | 10.48 | 9.04 | 1.160 (1.155 to 1.165) | 10 of 10 | 3,794 / 3,794 |

Tokens, segment times and average log-probabilities are equal on all 73 clips on both models, and in every pass.

**Host memory cost: none on small, at most about 3 MiB on turbo.** Ten more pairs of cold starts ([`hostmem.py`](hostmem.py), [`raw/fix2/hostmem.txt`](raw/fix2/hostmem.txt)): the peak after 15 clips
moves by a median of -0.2 MiB on small and +2.7 MiB on turbo (of 5,470), where single pairs spread from -12.5 to +17.1.

## Requests running at the same time

- **Four transcriptions at once on the CPU** (`--speech-concurrent 4`, six pairs, [`concurrent1.py`](concurrent1.py)): 16 clips take 5.00 s, from 6.27. The median request is 1.28 times as fast and the slowest 1.18 to 1.27. Same tokens.
- **Text generation on the CPU beside Whisper on CUDA** ([`concurrent2.py`](concurrent2.py), `raw/fix2/conc2.jsonl` and `conc3.jsonl`), seconds for 160 tokens; alone it is 0.59:

| transcription beside it | before | after, 8 cores | after, 1 core |
|---|---:|---:|---:|
| a clip every 1.2 s, which every build sustains | 0.787 | 0.787 | 0.786 |
| without pause, two clients | 0.975 (1.54 clips/s) | 1.078 (1.74 clips/s) | 1.059 (1.66 clips/s) |

For the same transcription work the text runs as fast as before. Beside transcription that never pauses it is about 10% slower, because Whisper finishes about 13% more clips in the time; the eight cores
are 1% to 2% of that, against one. A pace of one clip every 0.6 s was also run (`conc2.jsonl`) and answers nothing: the old build
could not keep up with it. `conc3.jsonl` is the same script at 1.2 s.

## A first version that was dropped

It split the frames over every core and skipped nothing. It served 1.24 and 1.16 times as fast, and raised turbo's peak host memory by 7 to 10 MiB: the process went from about 25 threads to 49.
A control of the old build against itself moved by 0.1 MiB (`raw/fix2/draft-*`). The first of its two memory runs (`draft-hostmem-ab`) is **void**: another job wrote about 650 MB to
the same disk during it. The repeat (`draft-hostmem-ab2`) was clean and agrees.

## Gates

`TestWhisperLogMel_skipsKeepTheBits` compares the bits with a plain sum over every frame and bin, on one worker and several, and fails on each of three planted defects: a band one bin short, silence judged
without a frame's last sample, and the last frame left out. On the RTX 2070 SUPER, `TestWhisperCheckpoints_clipsOnDevice` (73 of 73 texts and ids), `TestWhisperDecoder_realMatchesCPU`,
`TestAudioEncoder_realMatchesCPU` and `TestTowerIdentity_cuda` pass.

## What is left, and what it could give

Upper bounds worked out from the profile above with log-mel taken out (about 17.9 s on small and 41 s on turbo); none is built or measured.

| | small | turbo | why it is not here |
|---|---:|---:|---|
| the encoder in f16 on compute 7.5 cards, at whisper.cpp's encoder time | 1.4x | 2.6x | changes precision: a decision, not a fix |
| the encoder's attention at the matrix product's 7 TFLOPS (it runs at 2.3 to 2.6) | 1.1x | 1.2x | could keep the bits; a kernel rewrite of its own |
| the CPU work between steps at whisper.cpp's 0.35 ms a token | 1.1x | 1.05x | could keep the bits |
| a small decode step's 206 kernel submissions, batched | 1.2x | under 1.05x | overlaps device work, so the real gain is lower |
