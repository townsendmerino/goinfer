- **WebGPU int4 prefill is faster on Metal and on Intel, with identical output.** The tiled int4 matrix product computes
  each weight group's dot products in f32, which is exact at that size, and on Intel keeps its partial sums in named
  variables instead of an array. A 512-token prefill of Qwen2.5-Coder 1.5B at int4 takes 2.1 s instead of 3.5 s on an M1
  Pro (1.66×), and a 128-token prefill of the 0.5B takes 2.1 s instead of 3.5 s on an Intel Iris Plus 645 (1.65×).
  Same-process interleaved pairs, 10 of 10 on each, 2026-12-22. Other adapters keep the integer kernel. No optional WebGPU
  feature is needed.
