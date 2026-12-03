- **Faster CPU decode on arm64 for SwiGLU models: the activation runs four elements at a time.** The float64 `x / (1 + e^-x)` that
  Llama, Qwen, Mistral and Phi-3 models apply in every layer now goes through aikit's `elem.SwiGLUAcc64`, which repeats
  `math.Exp`'s own steps with NEON. Outputs are bit-identical. On an Apple M1 Pro at depth 128, `int4`, decode is 1.071× on
  Qwen2.5-Coder-0.5B and 1.050× on the 1.5B (10 of 10 interleaved pairs each,
  `docs/measurements/ks6-arm64-swiglu-2026-12-02`). amd64 runs the same scalar code as before. The aikit pin moves from v1.84.0
  to v1.85.0.
