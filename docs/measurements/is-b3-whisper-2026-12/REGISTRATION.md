# IS-B3: Whisper checkpoints beyond whisper-small, registered 2026-12-17 before any result is read

Correctness gates, not a benchmark: no number here is a speed claim. The gates are G-S14f3's and G-S14t5's
(`docs/completed/task-multimodal-support-2026-10.md`, "G-S14f" and "S14.6, lever B"), applied unchanged to three more
checkpoints. No bar is new and none is loosened.

## Checkpoints

| checkpoint | encoder | decoder | mels | published dtype | languages |
|---|---|---|---|---|---|
| `openai/whisper-large-v3-turbo` | 32 x 1280 | 4 layers | 128 | float16 | 100 (adds `yue`) |
| `openai/whisper-large-v3` | 32 x 1280 | 32 layers | 128 | float16 | 100 |
| `distil-whisper/distil-large-v3` | 32 x 1280 | 2 layers | 128 | float16 | 100 |

Each is read from `~/models/<name>` on the machine's NVMe, downloaded from the Hugging Face Hub (safetensors, configs,
tokenizer) the same day.

## The clips and the reference

The 73 clips of G-S14c4 (`hf-internal-testing/librispeech_asr_dummy`, clean validation, 16 kHz mono WAV, built by the
removed `scripts/s14c4_data.py`, git history), the same files the whisper-small gate read.

The reference is transformers 5.15.0 (the version G-S14f3's reference ran) with torch 2.12.0 on the CPU, float32,
eager attention, `generate(task="transcribe")` greedy with the language detected, run by `whisper_clips_hf.py` here
(G-S14f3's arm with the generated token ids kept). The checkpoints are published in float16; loading them as float32
widens every weight exactly, so the reference and goinfer compute in float32 from the same values.

## Gates

**G-B3a, CPU, per checkpoint.** goinfer's `Transcriber` on the CPU, short-form greedy, language detected, against the
reference on the 73 clips. **PASS: texts byte-equal on at least 70 of 73 and |WER_goinfer - WER_transformers| <= 0.30
points** (G-S14f3's bars and normaliser, `docs/measurements/s14-whisper/s14f_grade.py`). Recorded beside it, not
graded: the clips whose generated token ids are equal, and the language each side detected.

Why the byte-equal tier and not a looser one: the arithmetic allows it. Both sides compute in float32 on the same
float32 values; whisper-small at this tier read 73/73. A difference can come only from summation order at a near-tie,
which is what the three clips of slack are for.

**G-B3b, CUDA, large-v3-turbo.** The encoder and the decoder on the CUDA device (`AudioTower`, `NewWhisperDecoder`),
the same 73 clips against the same reference: **G-S14f3's bars** (G-S14t5's gate, with the decoder now on the device
too). Recorded beside it: the clips whose ids equal the CPU run's (G-B3a's goinfer arm), the VRAM held, the placement
line (f16 or float32).

**What this machine can and cannot exercise.** The float16 path (`gemm_f16_tc80.cu`) is compute_80 PTX. This machine's
card is an RTX 2070 SUPER, compute capability 7.5: the module does not load and the tower and the decoder keep float32
weights. So G-B3b here gates **turbo's CUDA path at float32**, and the float16 path on turbo is **not exercised**. It
needs a device of compute 8.0 or newer; the report names it as not run, not as passed.

**Fit check first** (8 GB card, the desktop holding a CUDA context): turbo in float32 is about 2.5 GB of encoder and
0.8 GB of decoder weights. The load line's placement (resident or streamed) and the VRAM held are read before the 73
clips start.

## Predictions

- G-B3a PASS on all three, 73/73 byte-equal, at 0.7 each; large-v3 is the likeliest to lose a clip (32 decoder layers,
  the most summation-order exposure).
- G-B3b PASS at 0.75, at least 72/73.
- The loader takes all three without a code change, at 0.8: the 128-mel front end, the language table with `yue`, and
  the token ids are already read from each checkpoint's own config and generation_config. distil-large-v3 is the
  likeliest to need one (its generation_config is the distil project's, not OpenAI's).

## Outcomes

- A checkpoint that fails a gate: the negative result is committed, its test skips with the reason, the bar stays.
- Ambiguous band: none. The bars are counts.
