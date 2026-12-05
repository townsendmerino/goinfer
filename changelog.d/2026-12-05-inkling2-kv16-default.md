- **Inkling-2-Mini runs on f16 KV by default on CUDA; its outputs differ from an f32-KV run.** With no `--kv` (or `--kv auto`), the
  `inkling2_loop` family now keeps its KV cache in f16 on CUDA, a decision of 2026-12-05 made over the family's failed fidelity
  gate. Against f32 KV, teacher-forced over four prompts at about 3,900 tokens, the mean KL is 0.0110 nats (the bar was 0.010;
  median 0.0014) and the top token differs at 10 of 256 positions. In return the KV takes 0.94 GiB instead of 1.69 GiB at 4,096 positions, which
  on an 8 GB card buys 46 expert-cache slots instead of 38 and decodes at 16.0 tok/s instead of 14.9. `--kv f32` restores the
  previous, exact cache. `inkling2` (not looped), Metal, the CPU and WebGPU are unchanged.
