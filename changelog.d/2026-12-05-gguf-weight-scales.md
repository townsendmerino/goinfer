- **GGUF weight scales under llama.cpp's names are applied, and an unapplied one refuses the load.** llama.cpp names a weight's
  scale `<name without .weight>.scale` (`{1}` for a 2-D weight, `{n_expert}` per expert for a 3-D expert tensor), and the loader
  looked only for `<name>.scale`. A file carrying such scales loaded without an error and gave wrong output: Inkling-2-Mini's
  UD-Q2_K_XL came out about 10⁶ times too large at the first layer (teacher-forced top-1 1.8%), and an NVFP4 GGUF converted by
  llama.cpp loaded without its per-tensor scale. Both names are read now, the per-expert form included. A weight scale that no
  reader applies is a load error naming the tensor, so a family that reads a scaled weight some other way refuses the file
  instead of loading the weight unscaled. Gemma 4's per-expert down scale is still applied once, in the forward. A `.giw` sidecar
  of a source with weight scales is rebuilt once (it carries a `.wscales` marker from now on); no other sidecar is touched. With
  aikit v1.87.0 (GGUF type `Q2_0`), Inkling-2-Mini's UD-Q2_K_XL loads.
