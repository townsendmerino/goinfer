- **Whisper's encoder runs in float16 on the GPU's tensor cores under `--backend cuda`, when float16 holds the checkpoint's weights exactly.**
  large-v3-turbo is published in it. The weights take half the memory, and the projections' and the attention's activations are rounded to float16.
  Other checkpoints, and cards older than compute 8.0, keep float32.
