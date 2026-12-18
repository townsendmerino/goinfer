- **`--native-dense` keeps a GGUF's low-bit dense tensors as stored, on the CPU.** Attention and MLP tensors in `Q2_0`, `MXFP4`,
  `NVFP4`, `IQ1_S` or `IQ2_*` run from the file's own blocks, mapped in place, instead of being re-quantized to `--quant`. That
  takes less memory and keeps the file's exact weights, but decodes slower, so it is off by default (`Options.NativeDense` in Go).
  Writing a `.giw` from a load that holds native GGUF blocks is now refused; it wrote empty tensors before.
