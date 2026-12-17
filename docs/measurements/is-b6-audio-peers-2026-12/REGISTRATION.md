# IS-B6: first audio peer rows, registered 2026-12-17 before any measurement

**Question.** On the RTX 2070 SUPER box (8 GB, AMD Ryzen 9 5900XT, 16 cores), how fast and how accurate is goinfer's speech
recognition against the engines users run instead: whisper.cpp for Whisper, llama.cpp for Voxtral Mini and Qwen3-ASR?
This publishes rows in `docs/benchmarks.md`, so it takes the full discipline (CLAUDE.md § "Rigor matched to stakes").

**Inputs, fixed now.** The 73 clips of `hf-internal-testing/librispeech_asr_dummy` (the S14 clip set; 16 kHz mono WAV),
in a fixed order. Checkpoints on local NVMe in `~/models`: `whisper-small` and, if IS-B3 has gated it by run time,
`whisper-large-v3-turbo`; `voxtral-mini-3b-2507`; `qwen3-asr-0.6b`. Each peer converts from the same HF checkpoint with
its own converter at the precision named in its row (f16 for whisper.cpp; the GGUF + mmproj llama.cpp's converter gives).
Peers built from source at pinned commits recorded before the run; goinfer at the commit under test; NVIDIA driver
620.70.06. Greedy decoding, temperature 0, language forced to English, no prompt, no timestamps.

**Metric.** Served, end to end, model loaded: each engine's own HTTP server (`goinfer serve` `/v1/audio/transcriptions`;
`whisper-server` `/inference`; `llama-server` with the audio mmproj, chat completions with `input_audio`). One request per
clip from one client; wall time per clip from request to full response. Per arm and backend: **real-time factor** (sum of
audio seconds ÷ sum of wall seconds; higher is faster) and **WER** with S14's normaliser and edit distance
(`docs/measurements/s14-whisper/s14f_grade.py`, the same function). Two backends where both engines have them: CUDA and
CPU (CPU at each engine's default thread count, GPU hidden). Peak RSS and, on CUDA, peak device memory are recorded.

**Order.** One session, exclusive timing lock, by day; A B B A passes per (model, backend) cell, the whole 73-clip set per
pass, one warm-up clip discarded per pass. A pass during which load from outside the arms is present is void, re-run once,
listed, never averaged. The desktop's CUDA context is noted.

**Threshold.** r = goinfer RTF ÷ peer RTF, the median of the two pairs. **AHEAD** r ≥ 1.03, **BEHIND** r ≤ 0.97, otherwise
**AMBIGUOUS**; also AMBIGUOUS if an engine's two passes differ by more than 5%. WER is reported to two decimals with the
difference in points; a WER difference over 1.0 point is called out in the row as an accuracy difference, not a speed one.

**Stopping rule.** One session of four passes per cell; no re-runs to move a band. A cell whose peer cannot run the model
(unsupported architecture, crash, out of memory) is recorded as such with the error, not retried with other settings.

**What each outcome means.** The rows enter `docs/benchmarks.md` as measured, with this page's provenance, whatever their
band. BEHIND on a cell opens a performance queue item with the profile; AHEAD or AMBIGUOUS opens nothing. This changes no
default and no guard.
