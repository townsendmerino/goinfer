- **Concurrent MoE generations through the library no longer wait on each other in mmap paging.** A library caller
  running several generations at once on one MoE model loaded with `StreamWeights` and the default mmap expert pager
  (every platform but macOS) saw each generation's routed MoE FFN take the pager's read lock, so their expert matmuls
  ran one at a time. The lock is needed only by the pool pager (`--moe-pager pool`, the macOS default), which refills an
  expert's buffer in place; a mapped expert's bytes never change. The pager now takes it only in pool mode. The server is
  unchanged: it runs one generation at a time on a weight-streaming model. Output is unchanged.
