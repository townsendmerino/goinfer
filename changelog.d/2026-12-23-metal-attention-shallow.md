- **Changes output. Metal decodes faster below 1,024 tokens of context, with a new attention kernel, `attention_shallow`.** It serves dense
  models with head dim 64 or 128 (Qwen2.5, Qwen3, Llama), in single-token decode, batched steps and speculative verify alike, and it is
  not bit-identical to the kernel it replaces: it sums the same terms in another order, with about half the error against float64. A
  decode token ran 1.05x faster at 16 tokens of context, 1.18x at 512 and 1.31x at 1,000 on Qwen2.5-Coder-1.5B int4, and 1.08x,
  1.27x and 1.44x on the 0.5B (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each). It allocates no new buffer.
  `GOINFER_METAL_ATTN_FA=0` goes back to the old kernel, and turns off `attention_fa` with it.
