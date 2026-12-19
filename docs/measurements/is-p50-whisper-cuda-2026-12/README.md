<!-- citations-at: 493b01d0ba -->
# IS-P50: where Whisper's time goes on CUDA, against whisper.cpp

Exploratory profile, 2026-12-18, 06:26 to 06:33 PST, goinfer `493b01d0b`, not registered: it ranks causes and publishes no peer ratio. It
follows [IS-B6](../is-b6-audio-peers-2026-12/RESULTS.md), where goinfer ran Whisper small at 0.25 and large-v3-turbo at 0.17 of
whisper.cpp's speed on the same card, with no split in either log.

**Answer.** The encoder is the largest cause on both models: 41% of the extra time on small and 81% on turbo, and most of that is its
float32 matrix product. The log-mel front end, on one CPU core, is second: 28% and 12%. On small the decoder's device time is 21% and
the CPU work between steps 10%. The HTTP server adds nothing that shows.

## The split

Milliseconds over the same 73 clips (481 s of audio), the mean of two passes each; passes of one engine agree within 0.4% for goinfer and
0.4% for whisper.cpp (its load time left out). "Share" is the part of the difference between the two totals.

| | small: goinfer | whisper.cpp | share | turbo: goinfer | whisper.cpp | share |
|---|---:|---:|---:|---:|---:|---:|
| log-mel features | 6,068 | 414 | 28% | 7,252 | 482 | 12% |
| encoder, with the cross-attention keys and values | 10,208 | 1,891 | 41% | 53,225 | 8,064 | 81% |
| decoder on the device: prompt and steps | 7,913 | 3,729 | 21% | 4,656 | 2,609 | 4% |
| CPU between steps: logit rules, argmax, log-softmax | 2,590 | 518 | 10% | 2,453 | 506 | 3% |
| everything else | 50 | 51 | 0% | 40 | 51 | 0% |
| **total** | **26,828** | **6,602** | | **67,627** | **11,714** | |

- **The server is not a cause.** IS-B6's served passes took 26.9 s and 67.8 s for the same clips, with an earlier build; these in-process
  totals are 26.8 and 67.6.
- **Reading the WAV** is 0.2 ms a clip. **Language detection** does not run: the language is given, as in IS-B6.

## Is it the same work?

Nearly. Both run one greedy decoding per window at temperature 0, no beam, no fallback on any clip, the full 1,500-position audio
context, English given. The differences:

- **Precision:** goinfer computes in float32, whisper.cpp in f16 with its flash attention. This is the difference that matters (below).
- **Windows:** 74 against 73 on small (one 29.4 s clip ends on a timestamp pair, and goinfer opens a second window), 73 and 73 on turbo.
- **Timestamps:** goinfer generates them, whisper.cpp was told not to, as in IS-B6. One-token steps: 1,637 against 1,489 on small and 1,520
  against 1,439 on turbo.
- **Best of two** is whisper.cpp's server default, and applies only above temperature 0.

## Inside each part

**Encoder** (device time by kernel class, from a separate pass that drains the queue between classes, which adds 1% to 2%), ms a window:

| | matrix products | attention | norms | GELU, im2col, adds | copies, allocation |
|---|---:|---:|---:|---:|---:|
| small | 79 | 35 | 16 | 2 | 2 |
| turbo | 549 | 144 | 19 | 7 | 2 |

- The products run at about 3.3 and 3.5 TFLOPS. The card's float32 peak is near 9.5 (2,560 multiply-adds a clock at about 1.9 GHz), so
  there is room in float32.
- **float32 cannot reach whisper.cpp here.** Turbo's window is about 2.3 TFLOP of products and attention. whisper.cpp does it in 110 ms,
  which is about 20 TFLOPS: twice the float32 peak, so it is on the tensor cores in f16. The float32 floor is about 240 ms a window.
- goinfer has an f16 tensor-core path for a checkpoint that f16 holds exactly, as turbo is. It is built for compute 8.0 and this card is
  7.5, so both towers say "weights resident" and run float32. Small is published in float32, and f16 would round its weights.

**Log-mel:** 83 ms a clip on small and 99 ms on turbo, whatever the clip's length, because the waveform is padded to 30 s first.
`internal/audio/whisper_features.go:whisperLogMel` walks the 3,001 frames on one core. The long-clip twin, `internal/runtime/whisper/features.go:logMel`, splits them
over every core with the same arithmetic.

**A decode step** (one token):

| | total | submitting kernels | waiting for the device | copies | kernels | host waits | bytes up / down |
|---|---:|---:|---:|---:|---:|---:|---|
| small | 4.23 ms | 1.93 | 2.12 | 0.17 | 206 | 3 | 3,072 / 207,460 |
| turbo | 2.64 ms | 0.65 | 1.84 | 0.14 | 70 | 3 | 5,120 / 207,464 |

The CPU then takes about 1.5 ms a token over the logits, against whisper.cpp's 0.35. On small, submitting the 206 kernels one call at a time
is 46% of the step: the device starts while they are being queued, so this overlaps its work and is an upper bound on what batching them
could save.

## What is left unexplained

Nothing in goinfer's total: the parts sum to it within 0.2%. Two splits are not pinned: how much of a decode step's submission time the
device spends idle, and how the encoder's norms (16 and 19 ms a window) divide between arithmetic and memory.

## How it was run

- **Box:** RTX 2070 SUPER 8 GB, Ryzen 9 5900XT (16 cores), 62 GB RAM, driver 620.70.06; checkpoints on local NVMe. The photo server was
  paused and the box otherwise idle. Load average, free memory, GPU temperature and clock at the start of each cell: `raw/*-cells.txt` (load 7.96
  at the first cell, under 5 after it).
- **Order:** goinfer, whisper.cpp, whisper.cpp, goinfer, then goinfer's kernel-class pass, one lock hold per model ([`profile.sh`](profile.sh)).
- **goinfer:** in process, through `internal/runtime/whisper/longform.go:Transcriber.TranscribeWith` with the server's decode policy, plus [`instrument.patch`](instrument.patch)
  (a phase clock in the two towers and the test that drives them; not merged). All three passes gave the same tokens.
- **whisper.cpp:** v1.9.6 `96ec4d982`, its own `whisper-cli` linked against IS-B6's CUDA build, with that run's server settings
  (`-l en -nt -bs 1 -bo 2`); the figures are its `whisper_print_timings` (`raw/*.timings.txt`). Its encode timer covers the cross keys and values too.
- [`summarize.py`](summarize.py) prints the totals from `raw/`.

## Fixes

- [Fix 1](fix1-wide-gemm.md): the matrix product in 128x128 tiles, 1.12 times on small and 1.39 on turbo, the same output.
- [Fix 2](fix2-logmel.md): the log-mel front end skips silence and zero weights and uses up to eight cores, 1.25 times on small and 1.16 on
  turbo, the same output. It also has the profile after fix 1, and what is left with its expected gain.
