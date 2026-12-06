- **Q6_K weights read prompts faster on x86** (aikit v1.90.0): the four-row AVX2 prompt tile now covers `Q6_K` too. On a Ryzen 9 5900XT with
  its clock boost off, phi3-mini at `q4k` (half its `ffn_down` is Q6_K) gives its first token 1.045× as fast after 512 tokens (4,335 → 4,160 ms)
  and 1.035× after 3,900. Peak memory is level and the output is bit-identical. Record: `docs/measurements/ks15-q6k-prompt-tile-2026-12-05`.
