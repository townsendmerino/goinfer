- **WebGPU int4 prompts process faster on Intel GPUs over Vulkan; the low bits of their output change.** Intel now sums
  int4 prefill in index order, as NVIDIA and Metal do, which lets it run the faster matrix product. On an Iris Plus 645
  a 1,052-token prompt takes 14.5 s instead of 24.3 s on Qwen2.5-Coder 1.5B at int4 (1.67×) and 5.8 s instead of 9.0 s
  on the 0.5B (1.55×); same-process interleaved pairs, 6 of 6 each, 2026-12-23. It passed the same accuracy test against
  the float32 model. A turn that adds only a token to a cached conversation is slower, once a request: 472 ms instead of
  119 ms on the 1.5B.
