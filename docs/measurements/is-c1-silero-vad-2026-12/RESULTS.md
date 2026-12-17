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
