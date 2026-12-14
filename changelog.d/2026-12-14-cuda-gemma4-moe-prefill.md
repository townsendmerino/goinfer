- **CUDA's expert-major prompt prefill for Gemma-4 MoE models is up to 4× faster with bit-identical outputs.**
  Gemma-4's parallel dense-and-MoE FFN prefill now batches the dense branch (using exact register-blocked GEMVs),
  the pure-f32 router (`rmsnorm_nw_rows`, `gemv_f32_f32_rows`, `moe_route_rows`, and flat `scale_wgt_by_expert`), the
  MoE input norm, and the Phase 4 post-norm/residual/scalar join across all rows of a chunk, while ordering expert
  admission for cache locality, overlapping expert DMA with compute, and running grouped expert GEMVs
  (`gemv_w4a8_moe_rows` + `glu_quant_rows`). Every logit is bit-identical to the per-row path, and peak live device
  scratch is unchanged by reusing the pass's idle sandwich and FFN norm buffers. On Gemma-4-26B-A4B int4 on an RTX
  2070 SUPER (8 GB, driver 620.70.06), cold prefill speeds up 3.975× at 512 tokens (~3.94 s → ~0.99 s, 10/10 pairs)
  and 2.853× at 2048 tokens (~17.80 s → ~6.24 s, 10/10 pairs).
