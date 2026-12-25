- **A new model family, Nanbeige (`nanbeige`): Nanbeige4.3-3B, a looped Llama-style decoder.** Its 22 layers run twice
  on shared weights, 44 layer visits with a cache slot each, with the final norm applied between the two passes when the
  config asks for it. It loads from safetensors and from a GGUF whose `general.architecture` is `nanbeige`, and a `.giw`
  stores the 22 layers once. It runs on the CPU and resident on Metal; CUDA and WebGPU decline it and the CPU runs it.
  Its logits match a float64 reference forward pass on a tiny random checkpoint (the capability matrix's `full-oracle`).
  On the released weights the check is goinfer against itself: the Q8_0 GGUF and the safetensors gave the same next token at
  95.7% of 326 positions. No reference has been run on the released weights.
