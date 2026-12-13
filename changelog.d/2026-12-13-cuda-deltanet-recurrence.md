- **The Gated-DeltaNet recurrence runs faster when CUDA decodes, with the same output.** It reads its state through shared
  memory, once a token instead of twice. Timed alone on an RTX 5060 Ti, the kernel is 4.0 to 7.1 times as fast at the state
  shapes of Qwen3.5, 3.6 and 3.8, Qwen3-Next and Olmo Hybrid. Whole decode steps were timed on two models, at int4:
  Qwen3.5-0.8B takes 2.84 ms instead of 3.32 (1.17 times as fast) and Qwen3.5-4B 8.51 ms instead of 9.09 (1.07 times).
  A Gated-DeltaNet model whose key head dim is not a multiple of 4, or needs more than 48 KB of shared memory a block, no
  longer runs on CUDA; no model named here is near either limit.
