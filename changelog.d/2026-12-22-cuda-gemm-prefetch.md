- **CUDA reads prompts of 512 tokens or more 1.5 to 1.7 times faster at `int4`, and 1.05 to 1.12 times faster at `q4k`, with the
  same output.** The tensor-core matrix products those prompts run on now load the next step's weights while they multiply the
  current ones. On an RTX 2070 SUPER (8 GB), median of interleaved pairs, each won: at `int4`, Qwen2.5-Coder-1.5B 1.70x at 512
  tokens and 1.54x at 3,900, Qwen2.5-7B 1.66x and 1.61x; at `q4k`, Qwen2.5-Coder-1.5B 1.12x and 1.08x, Phi-3-mini-4k 1.07x and
  1.05x. Model memory does not change.
