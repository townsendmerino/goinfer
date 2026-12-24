- **MoE, Gemma 4 and other families run on the GPU again on CUDA when no `--quant` is given.** A `.gguf` with Q4_K layers had
  started to load at `--quant q4k` whatever the model, and CUDA runs only plain dense families at that setting, so Gemma 4 26B
  and Qwen3.5 9B decoded on the CPU. Families CUDA cannot run at `q4k` (MoE, Gemma 4, Gated DeltaNet and short-convolution
  hybrids, MLA, and LayerNorm, post-norm-only and parallel-block models) now load at int4 through the sidecar `.giw`, as in
  v0.27.0, and a note says why. Plain dense models such as Llama, Qwen2.5, Phi-3 and Gemma 3 keep the direct `q4k` load.
