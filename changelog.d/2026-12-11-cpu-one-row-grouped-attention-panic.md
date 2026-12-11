- **A long image prompt to Qwen3.5-27B or Qwen3.6-27B no longer crashes the CPU engine.** A CPU prefill reads a long prompt
  in passes of 2,048 tokens, so a prompt of 2,049, 4,097 or any 2,048k+1 tokens ends in a one-token pass. When that pass
  used exact attention on a model with 6 or 7 query heads per KV head, it took the grouped attention kernels without their
  scratch and panicked, which took down `goinfer-serve`. Two cases reached it. A Qwen3.5 or Qwen3.6 27B image prompt
  (24 query heads over 4 KV heads; its gated attention is always exact) crashed with default flags on arm64 and x86 when
  the CPU read the prompt; arm64 has had this since v0.24.0. A text prompt under `--exact-prefill` or
  `--cpu-exact-prefill` on Qwen2.5 0.5B, 1.5B or 7B crashed on x86 since amd64's grouped kernels were turned on in this
  release, and on arm64, since v0.24.0, only for the 1.5B with an f32 KV cache. The pass now grows the scratch it needs;
  outputs are bit-identical to an unchunked prefill.
