- **WebGPU int4 prefill is faster on NVIDIA, most of all for long prompts.** Prefill attention serves up to 16 prompt tokens at a
  time, so one read of the KV cache does for all of them. On an RTX 2070 SUPER a 1,052-token prefill of Qwen2.5-Coder at int4 is
  1.73× as fast on the 0.5B, 1.50× on the 1.5B and 1.32× on the 7B, and 1.99× on the 1.5B at 2,048 tokens. Same-process
  interleaved pairs, every pair won, 2026-12-23. Logits differ slightly from before; against the float32 model, accuracy is no
  worse on 200 prompts. Adding a handful of tokens to a long cached conversation takes up to 17 ms longer. `--kv f16`, `--kv i8`,
  sliding-window models such as Gemma, and models that take images or audio are unchanged.
