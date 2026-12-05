- **CUDA's per-32 q4k rows GEMV picks its shape by row count, with prefetching shapes for a speculative verify's 1 to 8
  rows.** A pass of 1 to 4 rows takes a persistent kernel that keeps the next weights in flight across its work, 5 to 8 rows
  a prefetching 8-row tile, and 9 rows and more a 16-row tile. Every shape is bit-identical to decode's `gemv_q4k_g32`. On an
  RTX 5060 Ti at a 17408x5120 projection: 1 row 172.9 -> 123.7 µs (decode's own: 121.5), 4 rows 229.7 -> 135.0, 8 rows
  335.7 -> 217.3, 16 rows 709.3 -> 417.7.
