- **On Metal, a model whose weights are copied to the GPU no longer has them counted twice when memory is short.** A
  hybrid model (Qwen3-Next, Nemotron-H) keeps its prompt checkpoint when it fits, and a long prompt can be read in larger
  blocks. Loads from a converted sidecar file are unchanged, and so is every memory limit.
