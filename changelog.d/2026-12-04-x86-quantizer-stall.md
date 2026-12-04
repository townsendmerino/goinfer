- **Q4_K, Q5_K and Q6_K models run faster on x86 CPUs** (aikit v1.86.1). The AVX2 code that rounds activations to int8 stalled
  in its setup, and these formats call it once per 32 values. On a Ryzen 9 5900XT with its clock boost off, phi3-mini at
  `Q4_K` gives its first token 1.66× as fast after 128 tokens (3.07 → 1.87 s), 1.37× after 512 (16.2 → 11.8 s) and 1.22×
  after 3,900, and decodes 1.08× as fast. Qwen2.5-Coder-1.5B at `int4` is unchanged, peak memory is flat, and the output
  is bit-identical. Record: `docs/measurements/ks12-x86-quantizer-stall-2026-12-03`.
