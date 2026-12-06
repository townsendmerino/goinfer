- **CPU engine fixes.** Two streams decoding a Llama 4, Nemotron 3 Nano or gpt-oss `.giw` at once under `--stream-weights`
  with the owned-buffer expert pager (`--moe-pager pool`, the macOS default) could compute with each other's expert weights
  and return wrong tokens; these MoE layers now hold the pager's lock while they read, as the other MoE families do. An f16
  KV cache (`--kv-quant f16`) on a model whose KV row is padded no longer drops its up-front reservation and grows during the
  first prefill, and on a host with transparent huge pages set to `always` the padded KV reservation now stays on ordinary
  pages like the unpadded one. A model whose last layer stores no KV (Gemma 4 E-models, hybrids) now returns the memory a KV
  growth frees to the OS, as the others do.
- **WebGPU on x86 sends int4 gate and up projections to the GPU again.** With `--backend webgpu` on an x86 host and the
  model not fully resident, an int4 model ran each layer's gate and up projections on the CPU and only the down projection
  on the GPU; all three now go to the GPU. Logits in that configuration can change in the last bits; CPU-only runs are
  unchanged.
- **Whisper sampling keeps tokens tied at the top-50 cut, as transformers does.** When temperature fallback samples and two
  tokens tie for 50th place, both are now candidates (before, the higher-numbered one was dropped), so a seeded transcript
  can differ on such a step. Greedy transcription is unchanged.
