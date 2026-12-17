# IS-C1 PR 2: Silero VAD in pure Go, results (2026-12-17)

Registered in `REGISTRATION.md` (committed before the first run). Machine: an Intel Core i5-8257U laptop running Linux (amd64,
8 threads), CPU only; other work shared the machine (load average about 8), which affects time, not these numbers.
Reference: `silero_ref.py`, onnxruntime 1.32.0, numpy 2.5.5, `silero_vad.onnx` v5.1.2 (sha256 `2623a295…788f`), output
`internal/runtime/vad/testdata/silero-ref.json`. goinfer: `TestSilero_matchesONNX`.

## G-C1v: PASS

| run | code | inputs | frames | max \|p − p_onnx\| | segments identical | frames within 1e-4 of a threshold |
|---|---|---|---|---|---|---|
| 1 | scalar loops | 74 | 15,620 | 2.0e-6 | 74/74 | 0 |
| 2 | the products moved onto aikit's `linalg.MatmulBT` (the shipped code) | 74 | 15,620 | 1.31e-6 | 74/74 | 0 |

Run 1 passed; the code then changed for speed (about 4 ms a 32 ms frame to about 0.36 ms on this machine), so the gate
was run again on the code that ships. Both runs are recorded; the bar did not move.

## Weights: embedded

The 16 kHz branch's tensors are 243,585 float32 values (974 KB; 909 KB gzipped), committed as
`internal/runtime/vad/silero_vad_v5_16k.f32.gz` and embedded. The STFT basis (66,048 more values) is a periodic-Hann DFT,
which the code builds (it matches the ONNX file's to 7.7e-8, float32 rounding).

Why embedded and not fetched like a checkpoint: the file is under 1 MB, MIT, and needed by an opt-in request field.
Fetching it would mean a new asset kind for `pull`, a path flag on `serve`, and a request that fails when the file is
absent. The cost is about 1 MB in the root module, and a change to `NOTICE`, which said the source tree embeds no model
weights; it now names this one. That is the maintainer's call to reverse (DECISION in the PR).

## Shown, not gated: Whisper over long quiet, with and without the VAD

`TestVAD_whisperOnLongQuiet` (whisper-small, CPU, the serve route's decode policy, English given), log
`whisper-on-quiet.log` here. Arms: no silence guard; the energy guard serve runs today (`SkipSilence`); the energy guard
after the VAD at its defaults (`TranscribeOptions.Speech`).

| clip | no guard | energy guard (today) | energy guard + VAD |
|---|---|---|---|
| speech, 40 s of zeros, speech | no invented text | no invented text | no invented text |
| speech, 40 s of noise at 0.005, speech | no invented text | no invented text | no invented text |
| 60 s of noise at 0.03 alone | nothing | nothing | nothing (no speech found, no decode) |
| speech, then 60 s of noise at 0.03 | **"The gospel is a very important part of the gospel." five times, 30–66 s** | **the same five** | none |

The one case that hallucinated is the one the energy guard cannot catch: noise loud enough to count as sound. The VAD
removes it. On the first two clips the VAD arm also differs in timing. Without it, the second sentence is timed from 30 s,
inside the quiet. With it, the first sentence's segment ends at 46.45 s: its end, 0.5 s past the first span in the joined
audio, maps into the second span. faster-whisper's map has the same property. Word times (`timestamp_granularities[]=word`)
are mapped one by one, so there it touches at most a word that straddles a boundary.

Whether the VAD should be on by default is the maintainer's call: it changes timing and text on every request, and costs
about 0.36 ms of CPU per 32 ms of audio on this machine.
