- **Smaller DeepSeek-family loads: most MLA projections are int8 again.** A quantized load of a `deepseek_v2`, `deepseek_v3`,
  `kimi_k2` or `bailing_hybrid` model now holds MLA's q (or q-LoRA pair) and o projections as int8; kv-A and kv-B stay f32.
  Outputs change slightly. On DeepSeek-V2-Lite and Moonlight-16B the resident weights are about 848 MB smaller
  (`docs/measurements/mla-int8-2026-12-04`).
