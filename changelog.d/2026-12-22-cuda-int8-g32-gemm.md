- **CUDA reads prompts about four to seven times faster on `q4k` models whose row width Q4_K does not fit, with the same
  output.** A tensor whose width is no multiple of 256, as most are in Qwen2.5-Coder-0.5B and Gemma 3 1B, loads as int8 under
  `q4k`, and the prompt read those rows without a tensor-core matrix product. On an RTX 2070 SUPER (8 GB), median of ten
  interleaved pairs, each won: Qwen2.5-Coder-0.5B 3.81x at 128 tokens and 6.51x at 3,900, Gemma 3 1B 3.70x at 128 and 6.57x at
  512. Memory use does not change.
