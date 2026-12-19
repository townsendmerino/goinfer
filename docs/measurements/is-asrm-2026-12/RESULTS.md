# Qwen3-ASR on CUDA against llama.cpp: 3.4 times its old speed, still BEHIND at about a quarter of llama.cpp's

**Superseded, 2026-12-18:** with its whole encoder on the GPU the same cell reads r = 1.720, AHEAD: [`../is-asrm2-2026-12/RESULTS.md`](../is-asrm2-2026-12/RESULTS.md). This page stays as measured.

Run 2026-12-18, 11:47 to 11:55 PST, under [`REGISTRATION.md`](REGISTRATION.md). Graded by IS-B6's `grade.py`, unchanged; its output and every
pass are in [`raw/grade.txt`](raw/grade.txt).

**Answer.** goinfer `34fdbbc0e` transcribes 8.2 seconds of audio a second with Qwen3-ASR 0.6B on an RTX 2070 SUPER, and llama.cpp 32.0: r = 0.257,
**BEHIND**. Both of goinfer's passes ran wholly where the row says: encoder layers, prefill and decode on the GPU. The old row (2.4, r 0.076) was the CPU. The word
error rates are close: 4.43% against 4.17%, 3 words of 1,150.

## The graded row

RTF is audio seconds ÷ wall seconds over the 73 clips (481.0 s); higher is faster. Passes ran goinfer, llama.cpp, llama.cpp, goinfer. Memory is the larger of an
engine's two passes.

| model | goinfer RTF (passes 1, 4) | llama.cpp RTF (passes 2, 3) | r | band | WER goinfer / peer (difference) | host MiB | device MiB |
|---|---|---|---:|---|---|---|---|
| Qwen3-ASR 0.6B, CUDA. goinfer: int4 weights, **int8 head** (its default), float32 encoder; llama.cpp: BF16 | 8.23 / 8.19 | 32.04 / 31.95 | 0.257 | **BEHIND** | 4.43% / 4.17% (+0.26) | 2718 / 2098 | 5012 / 2722 |

- **No pass was void, failed or re-run.** The two passes of goinfer differ by 0.5% and llama.cpp's by 0.3%. Each engine gave the same 73 texts twice.
- **llama.cpp read the same as in IS-B6** (31.91 and 31.86 there), so the box did not move between the two runs by more than about half a percent.
- **3.4 times is across sessions and builds** (8.2 here, 2.4 on 2026-12-17), not an interleaved comparison.

## The ungraded arms

| arm | passes | RTF | word errors of 1,150 | encoder | decoder |
|---|---|---|---|---|---|
| Qwen3-ASR, int8 head (the graded arm, for comparison) | 2 | 8.23 / 8.19 | 51 / 51 (4.43%) | GPU | GPU |
| Qwen3-ASR, int4 head (`--embed-int4=true`) | 2 | 8.17 / 8.18 | 63 / 63 (5.48%) | GPU | GPU |
| Voxtral Mini 3B, int4 weights, int8 head | 1 | 3.80 | 41 (3.57%) | GPU, its layers streamed from host memory | GPU |

- **The int4 head's gap shows again on this build:** 63 errors against 51, the two figures IS-P49 read. The int4 head is worse on 10 clips and better on none. Its speed is the
  same within 1%. The second pass of each arm repeats the first word for word, because decoding is greedy: it adds no evidence, and this is still one
  set of 73 clips.
- **Voxtral** took 126.7 s where IS-B6's build took 1,456.6 and 1,449.7 s (RTF 0.33), across sessions. It peaked at 8,405 MiB of host memory and 6,458 MiB on the
  device. llama.cpp refuses its audio at default settings, so there is no ratio.

## Where the time goes now

goinfer's log times the encoder step for each clip. The rest is everything else in the request: prefill, decode and HTTP, and for Qwen3-ASR the log-mel features
(Voxtral's are inside its encoder step).

| | wall, 73 clips | encoder | everything else |
|---|---|---|---|
| Qwen3-ASR, int8 head, passes 1 and 4 | 58.4 / 58.7 s | 49.8 / 50.2 s (85%) | 8.6 / 8.5 s |
| Voxtral, one pass | 126.7 s | 69.6 s (55%) | 57.1 s |

- **Qwen3-ASR's gap is in the encoder step.** Everything outside it takes 8.6 s, less than llama.cpp's whole 15.0 s, so the remaining gap cannot be closed without
  the encoder. That step is not all on the GPU: its convolutional front end and projector run on the CPU and only its transformer layers on the card. The log doesn't split
  the two, so which part is slow is not known.
- The median clip takes 0.66 to 0.69 s on goinfer and 0.18 s on llama.cpp.

## The build, and a pin that changed before the run

- **The build is `34fdbbc0e`,** the head of `main` at 11:44 PST. It contains PR #1891 and PR #1907, which makes int8 the default head for Qwen3-ASR on CUDA; so int8 is the
  graded arm, as the registration set out. IS-P50's second fix (PR #1910, the log-mel features) had not merged and is not in it.
- **An earlier binary, `0623cab7d`, was built at 11:00 and not used.** Its run was still waiting for the timing lock when PR #1907 was about to merge. It was withdrawn
  before any pass, the dry run included, because its default head was about to be replaced.
- **A two-clip dry run** of the same build ran just before, at 11:46. It checks the plumbing and is not graded.

## Limits

- **73 short clips, one corpus.** One word is 0.09 points. The 3-word difference between the engines ranks nothing.
- **Precisions differ:** int4 weights and a float32 encoder against BF16 throughout.
- **`--ctx 4096` matters.** It is IS-B6's flag. At the default context on an 8 GB card the KV pool leaves the encoder no room and it runs on the CPU (IS-P49), which
  this run did not time.
- **Language.** goinfer's chat route cannot force English; llama.cpp's template takes the audio alone too.
- **Slots.** goinfer ran its default four conversation slots and llama.cpp one (`--parallel 1`), as in IS-B6, which is part of the device memory difference.
- **Machine state.** Passes started at a 1-minute load of 2.1 to 6.7 against a limit of 8.0, and no pass saw measurable load from outside. The desktop compositor held 117 MiB
  of the GPU. Immich was paused. No server had memory swapped out; system swap in use stayed at 4,173 MiB. The GPU was at 59.5 °C and 1,935 MHz before the run and 66 °C and
  1,920 MHz after it.

## Provenance

- **Box:** RTX 2070 SUPER 8 GB, AMD Ryzen 9 5900XT (16 cores), 62 GB RAM, NVIDIA driver 620.70.06, Linux 7.3.4.
- **Engines:** goinfer `34fdbbc0e` (`CGO_ENABLED=0 go build -tags cuda`); llama.cpp v1.2.0 `7b923e60a`, IS-B6's CUDA build. Hashes are in [`raw/provenance.txt`](raw/provenance.txt).
- **Decoding:** greedy, temperature 0, seed 1. Checkpoints on the local NVMe under `~/models`.
- **Raw:** [`raw/cells.jsonl`](raw/cells.jsonl) has every clip's wall time and text; `raw/server-logs.tar.gz` has the server logs, which say where each pass ran.
- **Regrade:** unpack the server logs beside `cells.jsonl`, then `python3 asrm.py report <that directory>`.
