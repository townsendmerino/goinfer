- **The memory check prices a Q4_K `.gguf` loaded directly on Metal by what it uses.** It counted the Q4_K weights twice, once as
  weights and once as part of the file they are read from in place, and left out the weights Metal copies into its own buffers.
  Both are corrected. The share of available memory a load may take is unchanged. A file with few Q4_K tensors can be priced higher
  than before, because its copies now count.
