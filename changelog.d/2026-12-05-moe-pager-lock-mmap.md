- **Concurrent MoE streams no longer wait on each other in mmap paging.** Under `--stream-weights` with the default mmap
  expert pager (every platform but macOS), each stream's routed MoE FFN took the pager's read lock, so two or more
  streams (`serve --max-concurrent`) ran their expert matmuls one at a time. The lock is needed only by the pool pager
  (`--moe-pager pool`, the macOS default), which refills an expert's buffer in place; a mapped expert's bytes never
  change. The pager now takes it only in pool mode. Output is unchanged.
