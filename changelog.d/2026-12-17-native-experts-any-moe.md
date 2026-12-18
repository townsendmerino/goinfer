- **`--native-experts=true` takes any MoE family's GGUF on the CPU.** A GGUF whose stacked experts are stored as `Q2_0`,
  `MXFP4`, `NVFP4`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS` or `IQ2_S` can keep them as the file's own blocks instead of re-quantized to
  `--quant`; before, only Inkling 2 could. It is opt-in: the default still applies to Inkling 2 alone, and every other load is
  unchanged. CUDA, Metal and WebGPU have no kernels for these experts outside Inkling 2, so such a load says so and runs on
  the CPU.
