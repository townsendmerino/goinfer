# IS-B6 results: goinfer's speech recognition is behind whisper.cpp and llama.cpp in every graded cell

Run on the night of 2026-12-17/18 under [`REGISTRATION.md`](REGISTRATION.md), with the harness [`README.md`](README.md) describes. Graded
by `grade.py`, unchanged; its output is [`raw/grade.txt`](raw/grade.txt).

**Superseded, 2026-12-18/19:** the six graded cells were measured again after the speed work. CUDA: 0.369 (Whisper small), 0.680 (large-v3-turbo) and 1.720 (Qwen3-ASR, AHEAD). CPU: 0.641, 1.486 (AHEAD) and 0.991, in the same order:
[`../is-asrm2-2026-12/RESULTS.md`](../is-asrm2-2026-12/RESULTS.md). This page stays as measured.

**Answer.** goinfer build `1e7eb2e20` is **BEHIND** in all six graded cells. On CUDA it runs at 0.25 of whisper.cpp's speed on
Whisper small, 0.17 on large-v3-turbo, and 0.08 of llama.cpp's on Qwen3-ASR 0.6B. On the CPU it runs at 0.62, 0.92 and 0.64.
Accuracy is close: no WER difference reaches the registered 1.0 point. Voxtral Mini has no peer reading, because llama.cpp refuses
its audio at default settings.

**The two "CUDA" chat rows are not GPU readings of goinfer's decoder.** In this build an audio turn prefills and decodes on the CPU
whatever `--backend` says, and Qwen3-ASR's encoder ran on the CPU as well. The Qwen3-ASR "CUDA" cell is therefore goinfer on the CPU
against llama.cpp on the GPU. See "Where the time goes".

## The table

RTF is audio seconds ÷ wall seconds over the 73 clips (481.0 s of audio); higher is faster. r is goinfer's RTF ÷ the peer's, the
median of the two pairs. Passes ran goinfer, peer, peer, goinfer. Memory is the larger of an engine's two passes: peak RSS, then peak
device memory.

| backend | model | goinfer RTF (passes 1, 4) | peer RTF (passes 2, 3) | r | band | WER goinfer / peer (difference) | host MiB goinfer / peer | device MiB goinfer / peer |
|---|---|---|---|---:|---|---|---|---|
| CUDA | Whisper small (float32; peer f16) | 17.84 / 17.90 | whisper.cpp 72.33 / 72.42 | 0.247 | **BEHIND** | 6.52% / 6.70% (−0.17) | 1282 / 641 | 1622 / 892 |
| CUDA | Whisper large-v3-turbo (float32; peer f16) | 7.10 / 7.09 | whisper.cpp 41.04 / 41.14 | 0.173 | **BEHIND** | 4.35% / 4.00% (+0.35) | 6000 / 645 | 3794 / 1968 |
| CUDA | Qwen3-ASR 0.6B (int4 decoder; peer BF16). **Build `1e7eb2e20`, before PR #1847: goinfer's encoder (float32) and decoder both ran on the CPU. Not current `main`** | 2.44 / 2.42 | llama.cpp 31.91 / 31.86 | 0.076 | **BEHIND** | 5.04% / 4.17% (+0.87) | 2731 / 2100 | 4142 / 2722 |
| CUDA | Voxtral Mini 3B (int4 decoder; peer BF16). **goinfer's encoder on the GPU, its layers streamed from host memory; its decoder on the CPU** | 0.330 / 0.332 | llama.cpp: HTTP 400 | — | **NOT GRADED** | 3.91% / — | 8432 / — | 6458 / — |
| CPU | Whisper small (float32; peer f16, 4 threads) | 2.07 / 2.07 | whisper.cpp 3.35 / 3.32 | 0.621 | **BEHIND** | 6.52% / 6.70% (−0.17) | 1245 / 841 | |
| CPU | Whisper large-v3-turbo (float32; peer f16, 4 threads) | 0.607 / 0.603 | whisper.cpp 0.659 / 0.655 | 0.921 | **BEHIND** | 4.35% / 3.91% (+0.43) | 7958 / 1926 | |
| CPU | Qwen3-ASR 0.6B (int4 decoder, float32 encoder; peer BF16, 16 threads) | 2.41 / 2.42 | llama.cpp 3.70 / 3.82 | 0.643 | **BEHIND** | 5.04% / 4.17% (+0.87) | 2353 / 3608 | |
| CPU | Voxtral Mini 3B (int4 decoder, float32 encoder; peer BF16) | 0.235 / 0.229 | llama.cpp: HTTP 400 | — | **NOT GRADED** | 3.74% / — | 9453 / — | |

- **73 short clips, one corpus, 1,150 reference words.** One word is 0.09 points, so the differences are 2 to 10 words: 75 against 77
  errors on Whisper small, 50 against 46 (CUDA) and 45 (CPU) on turbo, 58 against 48 on Qwen3-ASR. They rank nothing.
- **The precisions differ,** so part of a WER or speed difference may come from them. This run cannot separate that part.
- **The spread is small:** at most 0.7% between goinfer's two passes in a graded cell and 3.2% between a peer's. Every graded engine
  gave the same 73 texts in both of its passes.
- **No pass was void and none was re-run.** The four Voxtral peer passes carry their error.
- **Voxtral's WER is not on the grader's output,** which skips an ungraded cell. It comes from applying `grade.py`'s own functions to
  goinfer's passes (45 errors on CUDA, 43 on the CPU, the same in both passes).

**The Voxtral error,** the same in all four peer passes: HTTP 400, "number of media markers in the prompt (0) does not match number of
media files (1)". llama-server loaded the model and refused the first audio request. As registered, it was not retried with other
settings; `README.md`, "Found while building it", has the cause and the flag that avoids it.

## Where the time goes

goinfer's server logs one "encoded" line per clip for the two chat models. The rest of the wall time is everything else in the
request: prefill, decode and HTTP. Seconds for the 73 timed clips, first pass / last pass:

| model | backend | wall | encoder | everything else | median clip |
|---|---|---|---|---|---|
| Qwen3-ASR 0.6B | CUDA | 197.2 / 198.6 | 103.1 / 102.9 (52%) | 94.1 / 95.7 | 2.37 / 2.51 |
| Qwen3-ASR 0.6B | CPU | 199.4 / 198.6 | 103.3 / 104.8 (52–53%) | 96.1 / 93.8 | 2.55 / 2.49 |
| Voxtral Mini 3B | CUDA | 1456.6 / 1449.7 | 92.9 / 92.4 (6%) | 1363.7 / 1357.3 | 20.0 / 20.3 |
| Voxtral Mini 3B | CPU | 2048.7 / 2097.3 | 740.5 / 740.8 (35–36%) | 1308.2 / 1356.5 | 28.1 / 28.6 |

- **The time outside the encoder is the same on both backends.** The code says why: at `1e7eb2e20`,
  `decoder/generate_audio.go:Model.GenerateAudio` runs the prefill and every decode step on the CPU engine, even when the server has
  loaded the decoder onto the GPU and prints `decode path: cuda-resident (int4)`. That comes from reading the code, not from a log line.
  The file was still the same on `main` when this page was written.
- **Streaming Voxtral's encoder layers is a small part of its time.** The server log says "encoder on cuda (layers streamed from host,
  one at a time)", which the server does when the layers do not fit beside the decoder on the card. The whole encoder step is 6% of
  the wall time.
- **llama.cpp's Qwen3-ASR** logs 4.5 s of prompt evaluation and 9.9 s of generation in 15.1 s on CUDA, and 54 to 58 s and 71 s in 126
  to 130 s on the CPU. Its log does not give the audio encoder a line of its own.
- **Whisper: not known.** Neither server logs a split. The median clip is 0.34 s (goinfer) against 0.08 s on CUDA for small, 0.92 against
  0.16 for turbo, 3.0 against 1.9 on the CPU for small, and 10.8 against 10.0 for turbo. A profile has to say where goinfer's goes.

## Limits

- **The build.** goinfer `1e7eb2e20` is from 2026-12-17 08:13 PST. PR #1847, merged at 11:38 PST the same day, gives Qwen3-ASR a CUDA
  encoder; this run's server log says "CPU float32". The row describes that build, and nothing here measures a later one.
- **Quantisation, from the server logs.** goinfer ran at its defaults. Qwen3-ASR: int4 weights and an int4 head. Voxtral: int4 weights and
  an int8 head. Both encoders float32. Whisper: float32 throughout. The peers ran what their own converters wrote: BF16 for llama.cpp, f16
  for whisper.cpp.
- **Language.** goinfer's chat route cannot force English, so Qwen3-ASR chose the language (it answered "English" on all 73 clips) and
  Voxtral got its transcription request without one. llama.cpp's Qwen3-ASR template takes the audio alone too. Both Whisper engines
  were sent English. `README.md`, "How each arm is driven", has every field.
- **Threads.** The CPU rows compare each engine at its default, as registered: 4 threads for whisper.cpp and 16 for llama.cpp on a
  16-core, 32-thread CPU. goinfer's log prints no count; it uses Go's default. whisper.cpp with more threads was not measured.
- **At night, in two jobs.** The registration said by day, in one session. The run was two night jobs back to back, 22:01 to 23:34 and
  23:35 to 01:42 PST. Every cell's four passes stayed inside one job.
- **The load average came close to the void limit.** 16 of the 28 valid passes started at a 1-minute load between 7.40 and 7.95, against a
  limit of 8.0. The run itself put it there: the preflight and each earlier pass use many CPU threads, and the 1-minute average
  decays slowly after they stop. The harness starts a pass at the first sample at or under 8.0, so starts bunch just below it. At every
  start the CPUs were at least 99.7% idle. Three cells give a check, a peer's two passes at different loads: 7.46 and 5.62, 7.40 and 4.13,
  7.59 and 3.57. They differ by 0.1%, 0.8% and 0.6%.
- **The outside-load check is weaker than it looks.** It reads as low as −1.47 cores in goinfer's CPU passes, so it under-counts outside
  load there by about that much; its limit is 2.0. It read 0.81 in both of goinfer's Voxtral CUDA passes and 0.54 in llama.cpp's CPU
  passes. What used those cores was not recorded.
- **The desktop was running.** Its compositor held 117 MiB of the GPU throughout. Immich was paused for both jobs.
- **Swap.** System swap in use was 3.5 to 3.7 GiB before and during the run. No server process had any of its own memory swapped out.
- **CPU clock and temperature were not recorded,** so there is no thermal note.

## Provenance

- **Box:** RTX 2070 SUPER 8 GB, AMD Ryzen 9 5900XT (16 cores), 62 GB RAM, NVIDIA driver 620.70.06, Linux 7.3.4.
- **Engines:** goinfer `1e7eb2e20`; whisper.cpp v1.9.6 (`96ec4d982`); llama.cpp v1.2.0 (`7b923e60a`). Binary hashes are in each
  `provenance.txt`; build flags are in `README.md`.
- **Decoding:** greedy, temperature 0; seed 1 on the chat arms. Checkpoints on the local NVMe under `~/models`.
- **Raw:** [`raw/20261217T2201-a/`](raw/20261217T2201-a/) and [`raw/20261217T2335-b/`](raw/20261217T2335-b/), each with `cells.jsonl`
  (every clip's wall time and text), `run.log`, `provenance.txt` and `server-logs.tar.gz`.
- **Regrade:** `python3 grade.py --refs <refs.json> raw/*/cells.jsonl`. The `refs.json` used here has the same SHA-256 as the run box's
  (`f7248b806bac1498`).

## What follows

By the registration, each of the six BEHIND cells opens a performance item, and no default or guard changes.
