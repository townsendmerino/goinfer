- **Q4_K models read prompts faster on Apple silicon** (aikit v1.87.0): four prompt rows a weight decode. On an M1 Pro, phi3-mini at
  `q4k` gives its first token 5.75× as fast after 512 tokens and 3.77× after 3,900, bit-identical.
  Record: `docs/measurements/ks6-arm64-prompt-tiles-2026-12-04`.
