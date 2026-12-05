- **CUDA's per-32 q4k rows GEMV picks its shape by row count, with prefetching shapes for a speculative verify's 1 to 8
  rows.** A pass of 1 to 4 rows takes a prefetching 4-row tile, or on a weight of at least 2^26 values a persistent kernel that
  keeps the next weights in flight across its work; 5 to 8 rows a prefetching 8-row tile; 9 rows and more a 16-row tile.
  Every shape is bit-identical to decode's `gemv_q4k_g32`. On an RTX 5060 Ti, against the one shape before: at a 17408x5120
  projection, 1 row 173.3 -> 123.7 µs, 4 rows 230.6 -> 135.9, 8 rows 336.5 -> 218.4, 16 rows 714.2 -> 419.6; at 6144x5120,
  4 rows 65.3 -> 41.3.
