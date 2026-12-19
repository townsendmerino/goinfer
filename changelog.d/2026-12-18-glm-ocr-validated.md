- **GLM-OCR is validated on its released checkpoint.** The text decoder of `zai-org/GLM-OCR` now matches a float64
  reference on the released weights (logit cosine 1.000000, the same 8 greedy tokens), so the capability matrix lists it as
  `full-oracle` instead of `experimental: tiny-oracle`.
