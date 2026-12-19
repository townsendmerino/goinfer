- **The Whisper encoder on the CPU uses every core for its norms, biases and attention copies, and reuses its buffers.** Transcribing with large-v3-turbo peaks at
  5,542 MiB of host memory instead of 7,933, with the same text out. Speed depends on the machine: on a Ryzen 9 5900XT, which loses clock speed under all its threads, a
  transcription at the default 32 threads takes about 5% longer on large-v3-turbo and 18% longer on Whisper small, while the encoder alone is faster than before at
  `GOMAXPROCS=12`. Voxtral's encoder has the same change.
