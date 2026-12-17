# IS-C1 PR 2: Silero VAD in pure Go, registered 2026-12-17 before any result is read

A correctness gate for a new capability, not a benchmark: no number here is a speed claim.

**Question.** Does goinfer's port of Silero VAD v5 (`internal/runtime/vad`, 16 kHz) give the official model's per-frame
speech probabilities and, from them, the official speech segments?

**Arms.** Reference: `silero_vad.onnx` of snakers4/silero-vad v5.1.2 (sha256 `2623a295…788f`) run by onnxruntime 1.32.0
on the CPU through the project's own streaming wrapper semantics (`OnnxWrapper`: 512-sample frames, a 64-sample context
carried from the previous frame, the LSTM state carried, the last partial frame zero-padded) and the project's
`get_speech_timestamps` at its defaults (threshold 0.5, negative threshold 0.35, 250 ms minimum speech, 100 ms minimum
silence, 30 ms padding), both copied into `silero_ref.py` here from the project's `utils_vad.py` at v5.1.2 (numpy in
place of torch; the project's file itself is not run). goinfer: `vad.Model.Probs` and `vad.Segments` with the same parameters,
in float32 on the CPU.

**Inputs.** The 73 LibriSpeech clips of G-S14c4 (asset `GOINFER_WHISPER_CLIPS`), and one clip built in the test (and
by the same rule in `silero_ref.py`): 2 s of zeros, clip 1272-128104-0000, 3 s of white noise at amplitude 0.01 from a
fixed linear congruential generator, clip 1272-128104-0001, 2 s of zeros.

**G-C1v.** PASS: the maximum |p_goinfer - p_onnx| over every frame of every input is at most 1e-4, **and** the speech
segments (start and end sample) are identical on every input. FAIL otherwise. No ambiguous band: both are exact
properties of one float32 computation against another.

**Recorded beside, not graded:** the maximum and mean difference per input, and the frames within 1e-4 of the threshold
(where a segment could flip on rounding alone).

**Stopping rule.** One run. The bar is not moved after a result is read; a FAIL is read for its cause, a bug fix is a
new run, and both are recorded in RESULTS.md.

**Outcome.** PASS: the VAD may be offered in serve as an opt-in. FAIL: it is not wired into serve.

**Not gated, shown:** what the opt-in does to Whisper's output on a clip with a long silence (the text it writes inside
the silence with nothing, with the energy silence guard, and with the VAD), recorded in RESULTS.md as evidence for the
maintainer, not as a decision rule. Making the VAD a default is the maintainer's call.
