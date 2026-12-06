- **CPU engine fixes.** Two streams decoding a Llama 4, Nemotron 3 Nano or gpt-oss `.giw` at once under `--stream-weights`
  with the owned-buffer expert pager (`--moe-pager pool`, the macOS default) could compute with each other's expert weights
  and return wrong tokens; these MoE layers now hold the pager's lock while they read, as the other MoE families do. An f16
  KV cache (`--kv-quant f16`) on a model whose KV row is padded no longer drops its up-front reservation and grows during the
  first prefill, and on a host with transparent huge pages set to `always` the padded KV reservation now stays on ordinary
  pages like the unpadded one. A model whose last layer stores no KV (Gemma 4 E-models, hybrids) now returns the memory a KV
  growth frees to the OS, as the others do.
