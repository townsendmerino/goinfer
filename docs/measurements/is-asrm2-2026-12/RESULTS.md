# Whisper and Qwen3-ASR against their peers after the speed work: on CUDA, Qwen3-ASR is AHEAD and both Whispers are BEHIND

Run under [`REGISTRATION.md`](REGISTRATION.md), graded by IS-B6's `grade.py`, unchanged; every pass is in [`raw/grade.txt`](raw/grade.txt).

**Answer, CUDA (session A, goinfer `a7ab2d1e3`, 2026-12-18, 23:25 to 23:31 PST).** On an RTX 2070 SUPER goinfer transcribes 55 seconds of audio a second with Qwen3-ASR 0.6B against llama.cpp's 32:
r = 1.720, **AHEAD**. That is an int4 decoder against llama.cpp's BF16, with a WER of 5.04% against 4.17% and 5.2 GB of device memory against 2.7, and on this 8 GB card it needs `--ctx 4096`. Whisper small reads 0.369 and large-v3-turbo 0.680 of whisper.cpp's speed, both **BEHIND**.

**The CPU cells (session B) have not run yet.** IS-B6's CPU rows stay the current ones until they do.

## The graded rows

RTF is audio seconds ÷ wall seconds over the 73 clips (481.0 s); higher is faster. r is goinfer's RTF ÷ the peer's, the median of the two pairs. Passes ran goinfer, peer, peer, goinfer. Memory is the
larger of an engine's two passes: peak RSS, then peak device memory.

| backend | model | goinfer's precision / the peer's | goinfer RTF | peer RTF | r | band | WER goinfer / peer (difference) | host MiB | device MiB |
|---|---|---|---|---|---:|---|---|---|---|
| CUDA | Whisper small | float32 / f16 | 26.69, 26.62 | whisper.cpp 72.18, 72.36 | 0.369 | **BEHIND** | 6.52% / 6.70% (−0.17) | 1277 / 640 | 1622 / 892 |
| CUDA | Whisper large-v3-turbo | f16 / f16 | 27.88, 27.86 | whisper.cpp 41.06, 40.98 | 0.680 | **BEHIND** | 4.35% / 4.00% (+0.35) | 5984 / 646 | 2164 / 1968 |
| CUDA | Qwen3-ASR 0.6B, **`--ctx 4096`** | int4 decoder, int8 head, float32 encoder / BF16 | 54.59, 55.04 | llama.cpp 31.88, 31.86 | 1.720 | **AHEAD** | 5.04% / 4.17% (+0.87) | 2464 / 2102 | 5182 / 2722 |

- **No pass was void, failed or re-run.** An engine's two passes differ by at most 0.8%, and every engine gave the same 73 texts twice.
- **Every goinfer pass ran where the registration asks,** read from its log: both halves of Whisper on the GPU, in f16 for turbo; Qwen3-ASR's whole encoder, prefill and decode on the GPU.
- **The peers read as they did on 2026-12-17/18,** within 0.5%, so the box did not move between the runs.

**Against the earlier rows,** other sessions and builds, so not an interleaved comparison:

| CUDA | r before | r now | goinfer's RTF before, now |
|---|---:|---:|---|
| Whisper small | 0.247 (`1e7eb2e20`) | 0.369 | 17.9, 26.7 |
| Whisper large-v3-turbo | 0.173 (`1e7eb2e20`, float32) | 0.680 | 7.1, 27.9 |
| Qwen3-ASR 0.6B | 0.257 (`34fdbbc0e`) | 1.720 | 8.2, 54.8 |

## What the Qwen3-ASR row does and does not say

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

## The ungraded pass

**Voxtral Mini 3B on CUDA,** goinfer only: RTF 4.02, 119.8 s for the 73 clips, 41 word errors (3.57%), 8,360 MiB of host memory and 6,458 MiB on the device. It read 3.80 on `34fdbbc0e`. Its encoder step is 62.6 s of the time, because its
layers do not fit beside the decoder and are streamed from host memory one at a time. llama.cpp refuses its audio at default settings, so there is no ratio.

## Limits

- **73 short clips, one corpus, 1,150 words.** One word is 0.09 points. The WER differences are 2 to 10 words and rank nothing.
- **Language.** goinfer's chat route cannot force English for Qwen3-ASR or Voxtral; llama.cpp's Qwen3-ASR template takes the audio alone too. Both Whisper engines were sent English.
- **Host memory on turbo** is 5,984 MiB against 646: the checkpoint is stored in 16 bits and goinfer widens it to float32 as it loads. The rest of the gap was not broken down.
- **Machine state, session A.** Passes started at a 1-minute load of 1.3 to 2.2 against a limit of 8.0, with the CPUs at least 99.5% idle. GPU 58 °C and 1,935 MHz at the first pass, 65 °C and 1,920 MHz at the last graded one. The desktop compositor held 117
  MiB of the GPU. Immich was paused. No server had memory swapped out; system swap in use stayed at 3,663 MiB.

## Provenance

- **Box:** RTX 2070 SUPER 8 GB, AMD Ryzen 9 5900XT (16 cores), 62 GB RAM, NVIDIA driver 620.70.06, Linux 7.3.4.
- **Engines:** goinfer `a7ab2d1e3` (`CGO_ENABLED=0 go build -tags cuda`), which contains #1927 and #1929; whisper.cpp v1.9.6 `96ec4d982` and llama.cpp v1.2.0 `7b923e60a`, IS-B6's builds. Binary hashes are in
  [`raw/a-cuda/provenance.txt`](raw/a-cuda/provenance.txt).
- **The peers' model files,** converted as [IS-B6's README](../is-b6-audio-peers-2026-12/README.md) says: SHA-256 in [`raw/peer-files.sha256`](raw/peer-files.sha256).
- **Decoding:** greedy, temperature 0; seed 1 on the chat arms. Checkpoints on the local NVMe under `~/models`.
- **Raw:** `raw/a-cuda/` has every clip's wall time and text, the machine's readings and the server logs. A one-clip dry run of the same build came just before and is not graded.
- **Regrade:** unpack `server-logs.tar.gz` beside `cells.jsonl`, then `python3 asrm2.py report <that directory>`.
