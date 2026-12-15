- **Command R7B keeps the CPU f16 KV cache under `--kv auto`; its fidelity check against an f32 cache parked rather than
  passed.** On ten prompts at 3,900 tokens (int4) its mean KL is 1.087x the f32 cache's, inside the 1.05x to 1.10x band
  where the default is kept, with hard flips and agreement passing; a maintainer decision of 2026-12-15 keeps f16 for its
  halved cache, and `--kv f32` restores the f32 cache. Record: `docs/measurements/cpu-kv-f16-more-families-2026-12-12`.
