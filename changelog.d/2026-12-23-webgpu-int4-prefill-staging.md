- **WebGPU int4 prefill is faster on Metal and NVIDIA, with identical output.** The tiled int4 matrix product converts
  each operand once, as it is staged into workgroup memory, instead of at every use. A 1,052-token prefill of
  Qwen2.5-Coder 1.5B at int4 takes 2.5 s instead of 4.1 s on an M1 Pro (1.60×), and 524 ms instead of 568 ms on an RTX
  2070 SUPER (1.08×). Same-process interleaved pairs, 10 of 10 on each, 2026-12-23. Intel runs it with index-order sums
  (its own entry). No optional WebGPU feature is needed.
