- **`decoder.Options.NativeExperts` (Experimental, CPU): a GGUF's low-bit MoE experts kept as the file's own blocks.** A
  `.gguf` whose expert tensors are stored as `Q2_0`, `MXFP4`, `NVFP4`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS` or `IQ2_S` (unsloth's
  `UD-Q2_K_XL` quants) can keep them in that form, aliasing the mapping, instead of re-quantizing them to the load's `Quant`,
  which rounds them a second time. Every other tensor loads at `Quant`. A per-expert weight scale is applied to the expert's
  output, as llama.cpp applies it. The kernels are aikit's scalar reference (ggml's dequantization, then an f32 dot in a fixed
  order), held bit for bit to it on one real row of each type. Inkling 2 is the family whose loader reads them. Off by default,
  and the CPU backend only: Load refuses it on a GPU backend, with `q4k`, and on a file in which it would keep no tensor. Needs
  the aikit release that carries the native kinds.
