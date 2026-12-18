- **The audio and vision encoders' float32 matrix products on CUDA run in tiles twice as wide each way,** about 1.9 times as fast at a
  Whisper encoder's shapes on an RTX 2070 SUPER, with the same bits out.
