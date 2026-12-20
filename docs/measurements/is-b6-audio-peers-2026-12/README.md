# IS-B6 harness: goinfer's speech recognition against whisper.cpp and llama.cpp, served

The rules are [`REGISTRATION.md`](REGISTRATION.md), committed before this harness and unchanged by it. This page says how the
harness carries them out, what it pins, and what was found while building it. **The run is done and graded:
[`RESULTS.md`](RESULTS.md).**

## Files

- `run.sh a|b`: the night job, in two parts (below). Pauses Immich (exits 75 if an Immich upload is running, so the queue retries), checks the NVIDIA driver is
  the registered 620.70.06, writes `provenance.txt` (binary hashes, peer commits, model files), runs `audio_peers.py preflight` (one
  goinfer load per cell and one clip: the fit check; exit 75 on a fit-guard refusal) and then `audio_peers.py run`. Output goes to
  `~/goinfer-logs/is-b6-audio-peers-2026-12/<stamp>-<part>/`: `run.log`, `cells.jsonl`, one server log per pass.
- `audio_peers.py`: starts each server, drives the clips, applies the void rule, appends one line per pass to `cells.jsonl`.
- `grade.py <cells.jsonl>...`: the registration's bands and WER, over both parts' files. The normaliser and edit distance are copied unchanged from
  [`../s14-whisper/s14f_grade.py`](../s14-whisper/s14f_grade.py).

## What is pinned

| | |
|---|---|
| box | RTX 2070 SUPER 8 GB, AMD Ryzen 9 5900XT (16 cores, 32 threads), 62 GB RAM, NVIDIA driver 620.70.06 |
| goinfer | `1e7eb2e20`, built once into serve-cpu-1e7eb2e20 (`CGO_ENABLED=0 go build ./cmd/serve`) and serve-cuda-1e7eb2e20 (`go build -tags cuda ./cmd/serve` in `backend/cuda`) |
| whisper.cpp | v1.9.6, `96ec4d9823e9d0211944172da35f9f29134af990`, `whisper-server` |
| llama.cpp | v1.2.0, `7b923e60af99239b876f33c192b736623ab573cf`, `llama-server` |
| peer builds | from source, Release, static; CUDA builds `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, nvcc 12.6.85 with a gcc 13.4 host compiler; plus a CPU-only build of each (`-DGGML_CUDA=OFF`) for the CPU arms |
| clips | the 73 clips of `hf-internal-testing/librispeech_asr_dummy` (clean/validation), 16 kHz mono 16-bit WAV, made by S14's data script (in the tree at `ea41ccf6a`, removed since), 481.0 s of audio, 1,150 reference words |

The llama.cpp CUDA build needed `nvml.h`, which ggml-cuda includes at v1.2.0 (it loads NVML at run time) and which the box's CUDA
12.6 toolkit does not ship; the header came from NVIDIA's `nvidia-nvml-dev-cu12` 12.6.77 wheel, nothing was linked against it.

**Checkpoints**, all on the local NVMe under `~/models` (`docs/benchmarks.md`, "Model storage"):

| model | goinfer reads | the peer reads, converted by the peer's own converter |
|---|---|---|
| Whisper small | ~/models/whisper-small (HF) | whisper-small-ggml/ggml-model.bin, f16: whisper.cpp's `models/convert-h5-to-ggml.py` with openai/whisper's mel filters (`86098128c0b4f24f0e2aa2994de830614b474227`) |
| Whisper large-v3-turbo | ~/models/whisper-large-v3-turbo | the same converter (whisper-large-v3-turbo-ggml), f16. In the run: IS-B3 gated goinfer's turbo on 2026-12-17 (73/73 texts equal to transformers' on the CPU and on CUDA, PR #1841). That PR's one serving change applies only to a request that names no language, and every request here names English, so the pinned binary serves turbo as the gated one does |
| Qwen3-ASR 0.6B | ~/models/qwen3-asr-0.6b | qwen3-asr-0.6b.gguf + mmproj-qwen3-asr-0.6b.gguf: llama.cpp's `convert_hf_to_gguf.py`, default `--outtype auto` (BF16 here) |
| Voxtral Mini 3B | ~/models/voxtral-mini-3b-2507 | voxtral-mini-3b-2507.gguf (8.0 GB, BF16) + mmproj-voxtral-mini-3b-2507.gguf, the same converter |

**To rebuild the peers:** their checkouts, builds and converted files were kept on the box until 2026-12-19, after [IS-ASRM2](../is-asrm2-2026-12/RESULTS.md)'s last run. [`peer-build/`](peer-build/) has the scripts as they ran: `build.sh` for all four builds,
`build-llama-cuda.sh` for llama.cpp's CUDA one, whose first attempt lacked `nvml.h`, `convert.sh` for llama.cpp's files, and the venv's package list. Both Whisper files are `python models/convert-h5-to-ggml.py <checkpoint> <openai/whisper checkout> <output folder>`, f16 by default.
The converted files' SHA-256 are in [`peer-files.sha256`](../is-asrm2-2026-12/raw/peer-files.sha256), and the binaries' in each run's `provenance.txt`.

The converted files were under ~/models/is-b6-peers/, each with its converter's log. The converters ran in a venv with
torch 2.11.0+cpu, transformers 4.57.6, numpy 2.5.5, mistral-common 1.13.1 and gguf-py from the llama.cpp checkout. The first
Voxtral attempt failed on a missing `mistral-common` (llama.cpp's converter asks for it by name); installing it was the whole fix.

## How each arm is driven

One server process per pass, cold, killed after it. Context 4096 for every chat arm. Every request is one clip; the clock runs
from sending it to having read the whole response.

- **goinfer, Whisper:** `POST /v1/audio/transcriptions`, `language=en`, `temperature=0`, `response_format=json`. At temperature 0
  goinfer runs OpenAI's decode policy (its temperature-fallback ladder; `docs/server.md`, "Speech to text").
- **whisper.cpp:** `POST /inference`, `language=en`, `temperature=0`, `response_format=json`, `no_timestamps=true`. Its own
  defaults otherwise: greedy (beam size -1), the 0.2 temperature-fallback step, 4 threads.
- **goinfer, Qwen3-ASR and Voxtral:** `POST /v1/chat/completions` with one `input_audio` part and no text, `temperature 0`,
  `seed 1`, `max_tokens 448`. The registration names goinfer's transcriptions route; it serves Whisper only, and goinfer serves
  these two families through chat, where it builds each one's own transcription prompt from the audio (Qwen3-ASR with the
  language left to the model, Voxtral's `[TRANSCRIBE]` request without a language). goinfer cannot force English for them.
- **llama.cpp:** `POST /v1/chat/completions` with `input_audio`, `temperature 0`, `seed 1`, `max_tokens 448`, `--parallel 1`. The
  user turn is what llama-server's own `/v1/audio/transcriptions` builds for that checkpoint with `language=en`
  (`common_chat_get_asr_prompt` in `common/chat.cpp`): Qwen3-ASR's template takes the audio alone (the language is the model's);
  any other template gets the text "Transcribe audio to text (language: en)" before the audio.
- **CPU arms:** the CPU-only builds and goinfer's untagged binary, with `CUDA_VISIBLE_DEVICES` empty, each engine at its default
  thread count. **CUDA arms:** the CUDA builds and `serve-cuda --backend cuda`, each engine's defaults otherwise (goinfer's default
  quantization; the peers' files as converted).
- **Warm-up:** one request per pass with the first clip time-reversed, so no prompt cache serves a timed clip from it.

## The void rule, as the harness applies it

After the warm-up, before the first timed clip, the harness waits up to 600 s for the box to settle (1-minute load ≤ 8.0 and ≥ 95%
idle over one second), then records the load average, `MemAvailable`, swap in use and any other process holding the GPU (the
desktop compositor's CUDA context shows here and is noted, not voided). A pass is **void** when, at that point, the load average is
over 8.0 (half the 16 cores) or `MemAvailable` is under the cell's fit need plus 2 GB, or when processes outside the arm used more than
2.0 cores on average while its clips ran (all CPU time on the box, less the server's process tree and the client's own). The fit
need per cell is the larger engine's peak RSS from the smoke, rounded up (`FIT_NEED_GB`). A void pass runs once more after its
cell's four and both are listed. goinfer's swap guard halting its server (HTTP 503 "halted") is the box's state, so it voids the
pass the same way. A peer pass with an error (the peer cannot load or run the model) is recorded with the error and not retried with
other settings; its log line is tagged `[expected]` so the night queue does not mark the job failed for a registered outcome. A
goinfer pass with an error makes the run exit 1.

`audio_peers.py run OUT --clips 1` is a dry run of the same control flow on one clip a pass, labelled SMOKE.

## Queued

Two night jobs on 2026-12-17, back to back from 22:00, because the whole run is over the queue's 3-hour limit for one job. Each cell's
four passes run inside one job, so every ratio is still same-session.

- **Part a** (estimated 120 minutes): the CUDA cells (Whisper small, large-v3-turbo, Qwen3-ASR, Voxtral), then Whisper small and
  Qwen3-ASR on the CPU.
- **Part b** (estimated 145 minutes): Voxtral and large-v3-turbo on the CPU. goinfer's Voxtral passes and whisper.cpp's turbo passes
  (4 threads, its default) are most of it.

The estimates come from the smoke on two clips per arm, taken by day with the box at a load of 30 to 60 from other work, with the
CPU-bound parts scaled for a quiet box. Unscaled, the same smoke gives about 160 and 236 minutes, inside the queue's default timeout
of twice the estimate.

## Found while building it

**llama.cpp v1.2.0 cannot take audio for its own converted Voxtral Mini at its default settings.** The converter writes the chat
template as the name `mistral-v7-tekken`; under llama-server's default `--jinja` that template drops the audio marker, so every
audio request, on the chat route and on llama-server's own `/v1/audio/transcriptions`, is refused: HTTP 400, "number of media
markers in the prompt (0) does not match number of media files (1)". With `--no-jinja` it loads and transcribes. By the
registration this cell is recorded as the peer not running the model, and the run does that. `--peer-extra
'voxtral-mini-3b=--no-jinja'` runs the other setting; it is not part of the registered run.
