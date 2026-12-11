- **Metal reads prompts with row-major GEMM kernels; outputs are bit-identical.** The two prefill kernels that
  multiply int4 weights by f16 activations, the plain one and the one fused with SwiGLU, now stage their operand
  tiles row by row instead of in 8×8 blocks. Accumulation order and dequantization are unchanged, so every output is
  the same bit (`TestPF9_GemmRowMajorBitIdentical`). It is a speed change with no committed timing record, so no
  figure is quoted here.
