- **Metal reads the model's own token table instead of copying it.** For a model with a separate output head, the first request put a
  second copy of the int8 token table on the GPU and kept it. It now uses the one already loaded.
