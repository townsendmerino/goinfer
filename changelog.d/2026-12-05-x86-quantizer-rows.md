- **Q4_K, Q5_K and Q6_K models read prompts faster on many-core CPUs** (aikit v1.87.0). The step that rounds a prompt's activations to
  int8 ran on one thread while the others waited; it now runs on all of them. On a Ryzen 9 5900XT with its clock boost off, phi3-mini at
  `Q4_K` gives its first token 1.465× as fast after 512 tokens (11.0 → 7.5 s) and 1.149× as fast after 3,900. Qwen2.5-Coder-1.5B at `int4`
  is unchanged, peak memory is flat, and the output is bit-identical. Record: `docs/measurements/ks14-x86-quantizer-rows-2026-12-05`.
- **Q4_K models read prompts faster on Apple silicon** (aikit v1.87.0): four prompt rows a weight decode. On an M1 Pro, phi3-mini at
  `q4k` gives its first token 5.75× as fast after 512 tokens and 3.77× after 3,900, bit-identical.
  Record: `docs/measurements/ks6-arm64-prompt-tiles-2026-12-04`.
