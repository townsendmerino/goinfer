- **CUDA reads short prompts about three times faster on `q4k` models, and prompts of any length much faster on `int8int8`
  ones, with the same output.** A `q4k` prompt under 512 tokens and every `int8int8` prompt ran without a tensor-core matrix
  product; now `Q4_K`, `Q5_K`, `Q6_K` and int8 rows have one whose every output equals the decode kernel's bit for bit. It also
  serves `--exact-prefill`, speculative verify and recurrent models. On an RTX 2070 SUPER (8 GB), median of ten interleaved
  pairs, each won: Qwen2.5-Coder-1.5B `q4k` 3.03x at 128 tokens and 3.28x at 511, Phi-3-mini-4k `q4k` 2.68x and 2.67x,
  Qwen2.5-Coder-0.5B `int8int8` 9.17x at 128 and 15.13x at 3,900. Memory use does not change.
