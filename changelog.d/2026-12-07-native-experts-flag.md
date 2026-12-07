- **`--native-experts`, on by default: an Inkling 2 GGUF with low-bit experts keeps them as stored, on CPU, CUDA and Metal.**
  `goinfer-serve`, `goinfer-chat` and `fit` now load an Inkling 2 `.gguf` whose expert tensors are `Q2_0`, `MXFP4`, `NVFP4`,
  `IQ1_S`, `IQ2_XXS`, `IQ2_XS` or `IQ2_S` straight from the file, with those tensors as the file's own blocks
  (`decoder.Options.NativeExperts`): no `.giw` sidecar is written for it, and the experts are not rounded a second time to
  `--quant`, so its output differs from a re-quantized load of the same file. `--native-experts=false` restores the re-quantized
  load. Any other source or family, and a `--quant q4k` load, is unaffected: the default turns itself off quietly there, while
  an explicit `--native-experts=true` is refused where it would keep no tensor. A decision of 2026-12-06, made after the
  option's fidelity and speed gates passed. Metal gained the option's kernels in the same step (resident and paged); WebGPU
  still refuses it. A library caller's `Options.NativeExperts` stays off unless set.
