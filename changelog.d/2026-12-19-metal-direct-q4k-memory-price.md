- **The memory check prices a Q4_K `.gguf` loaded directly on Metal by what it uses.** It counted the Q4_K weights twice, once as
  weights and once as part of the file they are read from in place, and left out the weights Metal copies into its own buffers.
  Both are corrected, so more models load directly: Phi-3 mini at a 1,024-token context is now priced at 4.48 GiB instead of 5.29
  (measured peak 3.76), and Qwen2.5-Coder 1.5B at 4,096 at 2.16 instead of 2.38 (measured 1.98). The share of available memory a
  load may take is unchanged. A file with few Q4_K tensors can be priced higher than before, because its copies now count.
