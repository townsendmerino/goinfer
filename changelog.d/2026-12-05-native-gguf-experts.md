- **`decoder.Options.NativeExperts` (Experimental; CPU, CUDA and Metal): a GGUF's low-bit MoE experts kept as the file's own blocks.** A
  `.gguf` whose expert tensors are stored as `Q2_0`, `MXFP4`, `NVFP4`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS` or `IQ2_S` (unsloth's
  `UD-Q2_K_XL` quants) can keep them in that form, aliasing the mapping, instead of re-quantizing them to the load's `Quant`,
  which rounds them a second time. Every other tensor loads at `Quant`. A per-expert weight scale is applied to the expert's
  output, as llama.cpp applies it. On the CPU the kernels are aikit's scalar reference (ggml's dequantization, then an f32 dot in
  a fixed order), held bit for bit to it on one real row of each type. On CUDA the expert stacks hold the same bytes, read by
  slot-indexed GEMVs for all seven kinds with f32 activations, and under the C′ expert cache (`MoECacheExperts`) the slots fill
  from the file's mapping. Inkling 2 is the family whose loader reads them. Off unless set (the commands turn it on, see
  `--native-experts`). Load refuses it on WebGPU, with `q4k`, on a source other than a `.gguf`, and on a file in which it would keep no tensor. Read against llama.cpp on
  Inkling-2-Mini's `UD-Q2_K_XL` file (int8 dense tensors, 768 positions, CPU), the mean KL is 0.0015 nats and the top token
  agrees 99.2% of the time; peak host memory with int4 dense tensors is 8.95 GiB, against 16.1 GiB when the experts are
  re-packed. Needs aikit v1.89.0.
