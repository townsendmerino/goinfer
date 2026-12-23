- **Metal reads a prompt in batches with a LoRA adapter bound (`serve --adapter`), 9x to 40x faster.** It ran such a prompt one
  token at a time. With a rank-16 adapter on all seven projections, 128 tokens on Qwen2.5-Coder-1.5B int4 take 0.14 s instead of
  3.5 s, and on Qwen2.5-0.5B int4 0.05 s instead of 2.1 s (Apple M1 Pro 16 GB, in process, made-up adapter weights); at 16 tokens the
  gain is 9.1x and 11.9x (10 of 10 interleaved pairs each). An adapter adds 1 to 4% to the pass when it targets only the query and
  value projections, and 8 to 33% when it targets all seven, by rank and prompt length. Output can change for prompts of 16 tokens or
  more, as it does between the batched pass and single tokens without an adapter. Decode with an adapter is unchanged, and so are
  `q4k`, MoE and recurrent models, and CUDA and WebGPU, whose adapter prompts still run token by token.
