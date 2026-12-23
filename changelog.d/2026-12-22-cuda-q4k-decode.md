- **CUDA decodes `q4k` models faster, with the same output.** Qwen2.5-Coder-1.5B from a plain `Q4_K` `.gguf` gets back the speed
  it lost against `int4`. The kernels that read `Q4_K` rows unpack two groups' scales at once, and the per-32 kernels launch as
  many blocks as the card runs at a time instead of one for every few rows. On an RTX 2070 SUPER (8 GB), median of ten
  interleaved pairs, each won: Qwen2.5-Coder-1.5B 1.18x at depth 128 (230.3 to 273.0 tok/s) and 1.15x at 3,900,
  Qwen2.5-Coder-0.5B 1.07x and 1.06x, Phi-3-mini-4k 1.02x and 1.01x. A 7B, which waits on memory, does not change. Memory use
  does not change.
