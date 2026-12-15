- **CUDA prompt prefill runs the fast tensor-core kernels for `q4k` models by default.** A `q4k` model (per-32
  activations) now prefills a prompt of 512 tokens or more on `attn_fused` and the `Q4_K`/`Q5_K`/`Q6_K` MMA GEMMs
  (`gemm_g32_mma`), as other models already did, instead of the exact path. On an RTX 2070 SUPER,
  `Phi-3-mini-4k-instruct` `q4` prefill measured 6.82x faster at 512 tokens (10/10 matched pairs faster) and 17.07x at
  3,900 tokens, with no added prefill scratch. Its prompt logits are no longer bit-identical to sequential decode: the
  fidelity gate (last-row logits cosine at least 0.999 and the same argmax against the exact path, on every prompt) passed
  at every depth on Phi-3-mini, Qwen2.5-Coder-1.5B-Instruct and Qwen2.5-7B-Instruct (`Q4_K_M`, up to 16,352 tokens on the
  Qwen models). It is on by the maintainer's decision (`docs/measurements/pf7-cuda-q4k-prefill-2026-12-14/README.md`,
  `docs/measurements/pf7-q4k-fidelity-2026-12-14/README.md`). `--exact-prefill` or `GOINFER_CUDA_FAST_PREFILL=0` turns
  it off, and `=attn` / `=gemm` select one lever for these models as for others. `--fast-prefill-q4k` and
  `GOINFER_CUDA_FAST_PREFILL=q4k` are still accepted and now change nothing.
