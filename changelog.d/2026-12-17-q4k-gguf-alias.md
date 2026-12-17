- **A q4k load of a `.gguf` from its path no longer copies its K-quant weights.** With `DirectLoad` (`--direct-load`),
  each projection the file stores as Q4_K (or as Q5_K / Q6_K where they are kept natively) in file order is used in
  place, as a read-only slice of the file's mapping, instead of a heap copy; RoPE-permuted q/k projections are still
  copied. Outputs are bit-identical. The mapping stays open until the model is closed.
