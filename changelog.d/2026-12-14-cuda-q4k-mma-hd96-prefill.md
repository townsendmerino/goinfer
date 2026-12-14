- **CUDA fast prefill gains `Q4_K`/`Q5_K`/`Q6_K` tensor-core GEMMs and `hd=96` attention; the `q4k` lane takes them only
  on `GOINFER_CUDA_FAST_PREFILL=q4k`.** Added `sm_75` `mma.sync.aligned.m8n8k16` tensor-core GEMMs (`gemm_g32_mma.cu`)
  for per-32 activation quantization (`actG32`, the `q4k` lane) and an `hd=96` instantiation of `attn_fused.cu`
  (`attn_fused_hd96`). With the knob unset (or `1`, `attn`, `gemm`) a `q4k` model's prefill stays on the exact kernels,
  bit-identical to sequential decode, as before; the new `--fast-prefill-q4k` flag (chat and serve) or
  `GOINFER_CUDA_FAST_PREFILL=q4k` opts it in above `fastPrefillFloor` (512 tokens), and `--exact-prefill` wins over both. The levers' fidelity evidence on this lane is one checkpoint and no registered gate. `hd=96` int4
  models take `attn_fused_hd96` by default, like `hd=64`/`128`. On an RTX 2070 SUPER (8 GB, driver `620.70.06`),
  `Phi-3-mini-4k-instruct-q4.gguf` (`q4k`, `hd=96`) prefill with the opt-in drops from 1,341 ms to 196.8 ms at 512
  tokens (6.82x, 10/10 matched A B B A pairs faster) and from 37.33 s to 2.19 s at 3900 tokens (17.07x, 2/2 pairs
  faster), with 7/7 prompt-final argmax agreement, min logits cosine 0.999754, and 101/160 (`K=512`, 5 prompts) / 59/64
  (`K=3900`, 2 prompts) 32-token free-running greedy decode agreement against the exact path.
