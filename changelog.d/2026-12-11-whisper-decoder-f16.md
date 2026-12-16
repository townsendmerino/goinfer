- **Whisper's decoder keeps its weights in float16 on the GPU under `--backend cuda`, when float16 holds them exactly, and the log-mel features are
  computed on every core.** The weights take half the memory. A token's own step gives float32's bits; the cross-attention keys and a long prompt are
  computed from activations rounded to float16, so the logits can differ slightly.
