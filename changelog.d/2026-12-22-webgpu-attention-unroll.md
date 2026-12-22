- **WebGPU decode is faster as the context grows, with identical output.** The key-split attention shaders' two inner
  loops are unrolled. On Qwen2.5-Coder 1.5B at int4, a token at depth 2,048 takes 8.0 ms instead of 23.1 ms on an RTX 2070
  SUPER (2.9×) and 24.7 ms instead of 49.5 ms on an M1 Pro (2.0×); at depth 128 it is 1.17× and 1.10× faster. The 0.5B on an
  Intel Iris Plus 645 gains 1.06× at depth 2,048 and nothing at 128. Same-process interleaved pairs, 2026-12-22. The
  batched prefill's attention gets the same change. No optional WebGPU feature is needed.
