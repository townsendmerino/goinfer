- **Inkling 2 keeps its CPU KV cache in f16 by default.** With no `--kv` (or `--kv auto`), the `inkling2_loop` family's CPU cache
  is now f16, as it already is for the other families whose CPU attention reads an f16 cache; `--kv f16` asks for it explicitly and
  `--kv f32` restores the f32 cache. At the released Inkling-2-Mini configuration the cache holds 192 KiB a position instead of
  384 KiB (0.75 GiB instead of 1.5 GiB at 4,096 positions). The f16 cache is exact against an f32 cache whose rows are rounded to f16
  (0 differing bits, `TestKVF16_F1Exactness`); against an unrounded f32 cache the tiny test fixture's logits move by at most 0.006
  with the same top token at 24 of 24 positions. It has not been fidelity-checked on a real Inkling 2 checkpoint: the tiny fixture
  is the evidence. A maintainer decision of 2026-12-15: half the CPU cache, exact against the f16-rounded reference. CUDA, Metal and
  WebGPU are unchanged.
