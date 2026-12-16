- **Whisper's decoder keeps its weights in float16 on the GPU under `--backend cuda`, when float16 holds them exactly, and the log-mel features are
  computed on every core.** A decode step gives the same bits from half the memory: on an RTX 3050 a large-v3-turbo token goes from 4.1 ms to 2.6.
