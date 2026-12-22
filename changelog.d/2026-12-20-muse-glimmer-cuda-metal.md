- **Muse Glimmer runs resident on CUDA and Metal.** Both backends declined the family for its second norm epsilon
  (`missing: post-norm-eps`) and ran it on the CPU. They now use it for the post-attention and post-MLP norms, and divide
  the logits by the model's output multiplier before the final softcap, as the CPU does. CUDA keeps its KV cache in f32
  for this family; Metal's default is f16. Checked against the CPU on tiny fixtures only: no released checkpoint has been
  run on either GPU.
