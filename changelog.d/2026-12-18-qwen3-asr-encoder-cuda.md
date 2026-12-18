- **Qwen3-ASR's whole audio encoder runs on the GPU with CUDA.** Its convolutions and projector used to run on the CPU and took
  most of the time. On an RTX 2070 SUPER with `--ctx 4096`, 15 short clips now take 3.0 s instead of 17.3 s. It uses about
  156 MB more GPU memory, and falls back to the CPU when that is not free. At the default flags an 8 GB card has no room left
  for the encoder, so it still runs on the CPU there. Transcripts can differ in a few words.
