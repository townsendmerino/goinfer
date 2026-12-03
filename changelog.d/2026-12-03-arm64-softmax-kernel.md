- **Faster CPU decode at depth on arm64: the softmax's exponentials run four at a time with NEON.** aikit v1.86.0 gives
  `attn.SoftmaxExpAcc64` an arm64 kernel that repeats `math.Exp`'s own steps. Outputs are bit-identical and peak memory is unchanged.
  On an Apple M1 Pro at depth 3,900, `int4`, decode is 1.076× on Qwen2.5-Coder-0.5B and 1.040× on the 1.5B (10 of 10 interleaved
  pairs each, `docs/measurements/cpu-softmax-exp-2026-12-01`). Phi-3 and prefill were not measured.
