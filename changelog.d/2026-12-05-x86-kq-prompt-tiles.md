- **Q4_K and Q5_K models read prompts faster on x86** (aikit v1.88.0): four prompt rows per weight decode, in AVX2. On a Ryzen 9 5900XT
  with its clock boost off, phi3-mini at `q4k` gives its first token 1.707× as fast after 512 tokens as with aikit v1.87.0 (7.46 → 4.35 s)
  and 1.261× as fast after 3,900. Peak memory is level and the output is bit-identical. Record:
  `docs/measurements/ks15-x86-kq-prompt-tiles-2026-12-05`.
