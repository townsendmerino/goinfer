- **WebGPU text decode is faster on NVIDIA, with identical output.** wgpu adds an iteration counter to every shader loop; on
  Vulkan with an NVIDIA card our own shaders now compile without it, and every other runtime check stays on. A decode token
  of Qwen2.5-Coder 1.5B at int4 takes 4.7 ms instead of 5.7 ms at depth 128 (1.20×) and 7.0 ms instead of 8.1 ms at depth
  2,048 (1.15×); the 0.5B gains 1.16× and 1.13×. RTX 2070 SUPER, same-process interleaved runs, 2026-12-22. Prefill changes by
  1% or less. Other adapters keep the counters.
