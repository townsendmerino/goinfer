- **WebGPU int4 prefill is faster on NVIDIA and on Apple GPUs, most of all for long prompts.** Prefill attention serves up to 16
  prompt tokens at a time, so one read of the KV cache does for all of them. A 1,052-token prefill of Qwen2.5-Coder at int4 is
  1.73× as fast on the 0.5B, 1.50× on the 1.5B and 1.32× on the 7B on an RTX 2070 SUPER, and 1.23× and 1.10× on the 0.5B and the
  1.5B on an M1 Pro. Same-process interleaved pairs, every pair won, 2026-12-23. Logits differ slightly from before; both adapters
  passed the accuracy gate against the float32 model on 200 prompts. Adding a few tokens to a long cached conversation is slower:
  one token after 6,144 on the 1.5B takes 17 ms longer on the RTX 2070 SUPER and 88 ms longer on the M1 Pro. `--kv f16`, `--kv i8`,
  sliding-window models such as Gemma, and models that take images or audio are unchanged.
