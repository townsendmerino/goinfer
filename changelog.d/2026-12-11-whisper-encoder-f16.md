- **Whisper's encoder runs in float16 on the GPU's tensor cores under `--backend cuda`, when float16 holds the checkpoint's weights exactly.**
  large-v3-turbo is published in it. Its projections and its attention both do; a 30 s window goes from 0.82 s to 0.23 on an RTX 3050, and the card
  memory held from 3.6 GB to 2.3. Other checkpoints, and cards older than compute 8.0, keep float32.
