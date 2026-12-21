- **A `.gguf` loaded directly on CUDA no longer holds the file in host memory after its weights reach the GPU.** Once the
  resident build has uploaded them, the load drops its own resident pages of the file's quantized tensors; the file stays
  mapped (a CPU fallback reads it back from the page cache) and the page cache is left warm for a reload. On an RTX 2070 SUPER
  the server's resident host memory fell from 1.84 to 0.93 GiB for Qwen2.5-Coder-1.5B Q4_K_M and from 6.31 to 2.24 GiB for
  Qwen2.5-7B-Instruct Q4_K_M, with the same replies and the same GPU memory
  (`docs/measurements/gap-cuda-gguf-rss-2026-12-20/README.md`). The peak during the load is unchanged.
