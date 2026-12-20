# Whisper and Qwen3-ASR against their peers after the speed work: two cells ahead, one level, three behind

Run under [`REGISTRATION.md`](REGISTRATION.md), graded by IS-B6's `grade.py`, unchanged; every pass is in [`raw/grade.txt`](raw/grade.txt) (sessions A and B) and [`raw/grade-c.txt`](raw/grade-c.txt) (session C).

**Answer, CUDA (session A, goinfer `a7ab2d1e3`, 2026-12-18, 23:25 to 23:31 PST).** On an RTX 2070 SUPER goinfer transcribes 55 seconds of audio a second with Qwen3-ASR 0.6B against llama.cpp's 32:
r = 1.720, **AHEAD**. That is an int4 decoder against llama.cpp's BF16, with a WER of 5.04% against 4.17% and 5.2 GB of device memory against 2.7, and on this 8 GB card it needs `--ctx 4096`. Whisper small reads 0.369 and large-v3-turbo 0.680 of whisper.cpp's speed, both **BEHIND**.

**Answer, CPU (Whisper: session C, goinfer `02ba5a4e9`, 2026-12-19, 15:33 to 16:41 PST; Qwen3-ASR: session B, `678435ed0`, the same morning).** On the Ryzen 9 5900XT, each engine at its default threads, large-v3-turbo reads 1.486 of whisper.cpp's
speed, **AHEAD**, at 8.0 GB of host memory against 1.9. Whisper small reads 0.641, **BEHIND**, and Qwen3-ASR 0.991 of llama.cpp's, **AMBIGUOUS**, which here means level within the registered 3%. **The turbo row is against whisper.cpp's default of 4 threads:** it
was not run wider here, and on Whisper small [three clips](../is-p51-asr-x86-2026-12/README.md) took it 6.4 s at 4 threads and 3.0 s at 16.

**Why Whisper's CPU cells ran twice.** Session B measured them on #1942's encoder: small 0.549, BEHIND, and turbo 0.999, AMBIGUOUS. The encoder then went back to the build before it (#1950), and session C repeated the two cells, [registered](REGISTRATION.md)
with B's readings known and its rows to be the current ones whatever they read.

## The graded rows

RTF is audio seconds ÷ wall seconds over the 73 clips (481.0 s); higher is faster. r is goinfer's RTF ÷ the peer's, the median of the two pairs. Passes ran goinfer, peer, peer, goinfer. Memory is the
larger of an engine's two passes: peak RSS, then peak device memory.

| backend | model | goinfer's precision / the peer's | goinfer RTF | peer RTF | r | band | WER goinfer / peer (difference) | host MiB | device MiB |
|---|---|---|---|---|---:|---|---|---|---|
| CUDA | Whisper small | float32 / f16 | 26.69, 26.62 | whisper.cpp 72.18, 72.36 | 0.369 | **BEHIND** | 6.52% / 6.70% (−0.17) | 1277 / 640 | 1622 / 892 |
| CUDA | Whisper large-v3-turbo | f16 / f16 | 27.88, 27.86 | whisper.cpp 41.06, 40.98 | 0.680 | **BEHIND** | 4.35% / 4.00% (+0.35) | 5984 / 646 | 2164 / 1968 |
| CUDA | Qwen3-ASR 0.6B, **`--ctx 4096`** | int4 decoder, int8 head, float32 encoder / BF16 | 54.59, 55.04 | llama.cpp 31.88, 31.86 | 1.720 | **AHEAD** | 5.04% / 4.17% (+0.87) | 2464 / 2102 | 5182 / 2722 |
| CPU | Whisper small, **current** (session C) | float32 / f16, 4 threads | 2.14, 2.12 | whisper.cpp 3.33, 3.31 | 0.641 | **BEHIND** | 6.52% / 6.70% (−0.17) | 1268 / 840 | |
| CPU | Whisper large-v3-turbo, **current** (session C) | float32 / f16, 4 threads | 0.966, 0.964 | whisper.cpp 0.651, 0.648 | 1.486 | **AHEAD** | 4.35% / 3.91% (+0.43) | 8014 / 1928 | |
| CPU | Whisper small, `678435ed0`, #1942's encoder (session B) | float32 / f16, 4 threads | 1.81, 1.86 | whisper.cpp 3.36, 3.33 | 0.549 | **BEHIND** | 6.52% / 6.70% (−0.17) | 1265 / 840 | |
| CPU | Qwen3-ASR 0.6B, `--ctx 4096` | int4 decoder and head, float32 encoder / BF16, 16 threads | 3.71, 3.76 | llama.cpp 3.69, 3.86 | 0.991 | **AMBIGUOUS** | 5.04% / 4.17% (+0.87) | 2392 / 3604 | |
| CPU | Whisper large-v3-turbo, `678435ed0`, #1942's encoder (session B) | float32 / f16, 4 threads | 0.641, 0.663 | whisper.cpp 0.654, 0.651 | 0.999 | **AMBIGUOUS** | 4.35% / 3.91% (+0.43) | 7970 / 1924 | |

- **No pass was void, failed or re-run.** An engine's two passes differ by at most 0.8% on CUDA and 4.5% on the CPU (llama.cpp's; the limit is 5%), and every engine gave the same 73 texts twice.
- **Every goinfer pass ran where the registration asks,** read from its log: both halves of Whisper on the GPU, in f16 for turbo; Qwen3-ASR's whole encoder, prefill and decode on the GPU.
- **Qwen3-ASR was not repeated in session C:** between the two builds its encoder, its decoder's arithmetic and aikit's pin did not change. What changed outside Whisper's encoder is Metal code, the fit guard's pricing for Metal, and speculative decoding, which these
  passes do not ask for.
- **The peers read as they did on 2026-12-17/18,** within 0.5% on CUDA and 1.2% on the CPU, so the box did not move between the runs.

**Against the earlier rows,** other sessions and builds, so not an interleaved comparison:

| | r before | r now | goinfer's RTF before, now |
|---|---:|---:|---|
| CUDA, Whisper small | 0.247 (`1e7eb2e20`) | 0.369 | 17.9, 26.7 |
| CUDA, Whisper large-v3-turbo | 0.173 (`1e7eb2e20`, float32) | 0.680 | 7.1, 27.9 |
| CUDA, Qwen3-ASR 0.6B | 0.257 (`34fdbbc0e`) | 1.720 | 8.2, 54.8 |
| CPU, Whisper small | 0.621 (`1e7eb2e20`) | 0.641 | 2.07, 2.13 |
| CPU, Qwen3-ASR 0.6B | 0.643 (`1e7eb2e20`) | 0.991 | 2.42, 3.74 |
| CPU, Whisper large-v3-turbo | 0.921 (`1e7eb2e20`) | 1.486 | 0.605, 0.965 |

## What the Qwen3-ASR row on CUDA does and does not say

- **The precisions differ.** goinfer decodes int4 weights, its default, and llama.cpp runs the BF16 file its own converter writes by default. An int4 or int8 file for llama.cpp was not measured, so this is each engine as it comes, not
  the same arithmetic raced.
- **It needs `--ctx 4096` on this 8 GB card.** At goinfer's default context the KV pool leaves the encoder no room and it runs on the CPU, which is slower and was not timed here.
- **goinfer makes more word errors,** 58 of 1,150 against 48. That is 0.87 points, under the registered 1.0. goinfer's own reading moved from 51 to 58 when the encoder's front end went to the GPU; its
  [record](../is-p52-asr-encoder-cuda-2026-12/RESULTS.md) found that any change that small moves this decoder between 56 and 59 errors, and that 51 was the low draw.
- **It uses 1.9 times the device memory,** with four conversation slots against llama.cpp's one (`--parallel 1`), as in the earlier rows.

## Where the time goes

| Qwen3-ASR, 73 clips | wall | encoder step | prompt and decoding | tokens |
|---|---|---|---|---|
| goinfer, passes 1 and 4 | 8.8, 8.7 s | 2.1 s | 6.7 s, with log-mel and HTTP | 1,589 |
| llama.cpp, passes 2 and 3 | 15.1, 15.1 s | inside the prompt | 4.55 s prompt, 9.86 s decoding (5.7 ms a token) | 1,741 |

llama.cpp's decoding alone takes longer than goinfer's whole pass. That fits reading BF16 weights for each token where goinfer reads int4, but this run does not separate the causes.

**Whisper's servers log no split.** The median clip takes 0.22 s against 0.08 on small, and 0.23 against 0.16 on turbo. [The profile after the first fix](../is-p50-whisper-cuda-2026-12/fix2-logmel.md) is the last split of small's
time: without the log-mel work fixed since, its encoder (7.1 s of the 73 clips), its decoder on the device (7.9 s) and the CPU work between steps (2.5 s) add up to about this run's 18.0 s. whisper.cpp spent 1.9, 3.8 and 0.5 s on the same parts.

On the CPU, Qwen3-ASR's encoder step took 30.7 and 30.4 s of goinfer's 129.5 and 127.9 s (103 to 105 s of 199 in IS-B6's build).

## The CPU rows and this box's clock

goinfer uses every thread by default, 32 here, and [this CPU loses its clock when they are all busy](../is-p51-asr-x86-2026-12/README.md). It shows in these passes: while goinfer's clips ran, the median core read 570 to 970 MHz, pass by pass, on
Whisper in session B and 1,950 to 2,810 in session C, at 50 to 70 °C, so heat is not the cause. The same binary with `GOMAXPROCS=8`, one ungraded pass a model, with the peers as graded, at their own default threads:

| CPU, goinfer | RTF at 32 threads, the default (graded) | at 8 threads | gain | peak host MiB, 32 / 8 | the peer at its default |
|---|---|---:|---:|---|---|
| Whisper small, current (session C) | 2.14, 2.12 | 3.28 | 1.5x | 1268 / 1245 | 3.33, 3.31 (4 threads) |
| Whisper large-v3-turbo, current (session C) | 0.966, 0.964 | 1.07 | 1.1x | 8014 / 7977 | 0.651, 0.648 (4 threads) |
| Whisper small (session B) | 1.81, 1.86 | 3.53 | 1.9x | 1265 / 1211 | 3.36, 3.33 (4 threads) |
| Qwen3-ASR 0.6B | 3.71, 3.76 | 7.20 | 1.9x | 2392 / 2363 | 3.69, 3.86 (16 threads) |
| Whisper large-v3-turbo (session B) | 0.641, 0.663 | 1.12 | 1.7x | 7970 / 7910 | 0.654, 0.651 (4 threads) |

Word errors were the same as at 32 threads. Session B's encoder is the faster one at 8 threads and the slower one at 32; these are single passes in two sessions. **None of this is a claim to be ahead at 8 threads:** the peers were not run at other thread counts here, and on three clips [both were faster above or below their
defaults](../is-p51-asr-x86-2026-12/README.md) (whisper.cpp took 6.4 s at 4 threads, 4.2 at 8 and 3.0 at 16 on Whisper small).

**Peak memory on turbo is about 8 GB with either encoder.** #1942's was read at 5,542 MiB against 7,933 over 3 clips. Over 73 clips it peaks at 7,970 and 7,946 MiB (session B), the current one at 8,014 and 8,005 (session C), and IS-B6's older build at 7,958
and 7,952. [A trace](../is-p51-asr-x86-2026-12/fix2-reuse.md) shows why: the live heap is about 3.1 GB, Go's collector lets the heap grow to twice that, and allocating less only takes longer to get there.

## The ungraded pass on CUDA

**Voxtral Mini 3B on CUDA,** goinfer only: RTF 4.02, 119.8 s for the 73 clips, 41 word errors (3.57%), 8,360 MiB of host memory and 6,458 MiB on the device. It read 3.80 on `34fdbbc0e`. Its encoder step is 62.6 s of the time, because its
layers do not fit beside the decoder and are streamed from host memory one at a time. llama.cpp refuses its audio at default settings, so there is no ratio.

## Limits

- **73 short clips, one corpus, 1,150 words.** One word is 0.09 points. The WER differences are 2 to 10 words and rank nothing.
- **Language.** goinfer's chat route cannot force English for Qwen3-ASR or Voxtral; llama.cpp's Qwen3-ASR template takes the audio alone too. Both Whisper engines were sent English.
- **Host memory on turbo, on CUDA,** is 5,984 MiB against 646: the checkpoint is stored in 16 bits and goinfer widens it to float32 as it loads. The rest of the gap was not broken down.
- **Machine state, session A.** Passes started at a 1-minute load of 1.3 to 2.2 against a limit of 8.0, with the CPUs at least 99.5% idle. GPU 58 °C and 1,935 MHz at the first pass, 65 °C and 1,920 MHz at the last graded one. The desktop compositor held 117
  MiB of the GPU. Immich was paused. No server had memory swapped out; system swap in use stayed at 3,663 MiB.
- **Machine state, session B.** Passes started at a 1-minute load of 3.0 to 7.9 against the limit of 8.0, most of them just under it: the run's own earlier passes put it there, and the CPUs were at least 99.5% idle at every start. Outside load
  read at most 0.49 cores. At least 55 GB of memory was available. No server had memory swapped out; system swap in use went from 3,822 to 3,815 MiB. The CPU reached 90 °C in whisper.cpp's passes and 81 °C in goinfer's at 32 threads.
- **The one-clip dry run before session B** started its passes over the load limit, so its speeds mean nothing. It is not graded.
- **Machine state, session C.** Passes started at a 1-minute load of 3.4 to 8.0 against the limit of 8.0, with the CPUs at least 99.8% idle. CPU boost read 1 before, during and after every pass, and before and after the session. The CPU reached 90 °C in whisper.cpp's passes
  and 82 °C in goinfer's at 32 threads. At least 53,508 MiB of memory was available, no server had memory swapped out, and system swap in use stayed at 3.8 GB.

## What is left, as queue text

None of this is started.

- **Whisper small on CUDA, 0.369.** The last split puts the time in the decoder on the device (7.9 s of 18.0), the encoder (7.1 s) and the CPU between steps (2.5 s). First steps: a text gate for small in f16 on compute 7.5, which is float32 today because its
  file stores F32; then the 206 kernel submissions of each decoder step, 1.9 of its 4.2 ms.
- **Whisper large-v3-turbo on CUDA, 0.680.** Both halves are in f16 now. [Over 15 clips](../is-p53-whisper-f16-cc75-2026-12/RESULTS.md) its encoder took 2.2 s and its decoder steps 0.9 s of 5.5, and the other 2.3 s has no split. First step: the phase clock on the f16 build.
- **The CPU rows on an x86 machine that holds its clock.** This box cannot say what goinfer's default of 32 threads does on a healthy one, or which of the two Whisper encoders is faster there. First step: the three CPU cells there, with each engine also at 8 and 16 threads.
- **Turbo's peak host memory on the CPU, 8.0 GB against 1.9.** About 3.1 GB of it is live, as float32 weights of a 16-bit checkpoint, and the rest is the collector's headroom. First step: keep the weights in 16 bits on the CPU, as the GPU build does, and time it.
- **Whisper small on the CPU, 0.641.** [Its profile](../is-p51-asr-x86-2026-12/README.md) leaves the encoder's products, whose threads start and join for each one, and decoder steps of 28 to 30 ms against 11 to 15. First step: that profile's bound of up to a fifth of small's time at
  12 threads, from threads that keep running through a window.
- **The turbo row against whisper.cpp at its best width.** First step: both engines at 4, 8 and 16 threads on the 73 clips, so that the row says what each can do and not only its default.
- **Qwen3-ASR at goinfer's default context on an 8 GB card.** Its encoder still falls back to the CPU there. Making room for it changes a default, so it is the maintainer's call.
- **Like for like:** llama.cpp with a quantized Qwen3-ASR, and with `--no-jinja` so that it accepts Voxtral's audio.

## Provenance

- **Box:** RTX 2070 SUPER 8 GB, AMD Ryzen 9 5900XT (16 cores), 62 GB RAM, NVIDIA driver 620.70.06, Linux 7.3.4.
- **Engines:** goinfer `a7ab2d1e3` (`CGO_ENABLED=0 go build -tags cuda`) for CUDA, which contains #1927 and #1929, and `678435ed0` (untagged) for the CPU, which contains #1942, the second CPU fix, and `02ba5a4e9` (untagged) for session C, which contains #1950, with the encoder's two files as they are at `7f6315eac`; whisper.cpp v1.9.6 `96ec4d982` and llama.cpp v1.2.0 `7b923e60a`, IS-B6's builds. Binary hashes are in
  [`raw/a-cuda/provenance.txt`](raw/a-cuda/provenance.txt), [`raw/b-cpu/provenance.txt`](raw/b-cpu/provenance.txt) and [`raw/c-cpu-whisper/provenance.txt`](raw/c-cpu-whisper/provenance.txt).
- **The peers' model files,** converted as [IS-B6's README](../is-b6-audio-peers-2026-12/README.md) says: SHA-256 in [`raw/peer-files.sha256`](raw/peer-files.sha256).
- **Decoding:** greedy, temperature 0; seed 1 on the chat arms. Checkpoints on the local NVMe under `~/models`.
- **Raw:** `raw/a-cuda/`, `raw/b-cpu/` and `raw/c-cpu-whisper/` have every clip's wall time and text, the machine's readings and the server logs. A one-clip dry run of the same build came before each and is not graded.
- **Regrade:** unpack `server-logs.tar.gz` beside `cells.jsonl`, then `python3 asrm2.py report <that directory>`, session C on its own because its cells have session B's names.
