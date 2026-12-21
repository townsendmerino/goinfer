- **Qwen3.5+ MoE image turns decode on the GPU on CUDA.** An image turn on `qwen3_5_moe` (Qwen3.6-35B-A3B) prefilled and
  decoded on the CPU under CUDA. CUDA's resident now runs the turn's m-RoPE prefill, which builds the Gated-DeltaNet state,
  and the decode that follows, with every expert resident or through `--moe-cache-experts`. On an RTX 2070 SUPER (8 GB),
  Qwen3.6-35B-A3B Q4_K_M with the expert cache answered an image question in 3.3 s and an invoice in 6.0 s, against 13.1 s
  and 70.0 s before (one request each, not a timed comparison). Metal and WebGPU still decode these turns on the CPU.
