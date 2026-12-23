- **CUDA reads `int4` prompts under 512 tokens about 2.5 to 3 times faster, with the same output.** They ran without a tensor-core
  matrix product; now `int4` rows have one whose every output equals the decode kernel's bit for bit. It also serves
  `--exact-prefill`, speculative verify and recurrent models, from 6 rows. On an RTX 2070 SUPER (8 GB), median of ten interleaved
  pairs, each won: Qwen2.5-Coder-0.5B 2.88x at 128 tokens and 2.93x at 511, Qwen2.5-Coder-1.5B 2.72x and 2.48x, Qwen2.5-7B 2.75x
  and 2.56x. Memory use does not change.
