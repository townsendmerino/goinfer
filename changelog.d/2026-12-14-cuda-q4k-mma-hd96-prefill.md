- **CUDA fast prefill now covers `Q4_K`/`Q5_K`/`Q6_K` weights and `hd=96` attention.** Added `sm_75`
  `mma.sync.aligned.m8n8k16` tensor-core GEMMs (`gemm_g32_mma.cu`) for per-32 activation quantization (`actG32`) and an
  `hd=96` instantiation of `attn_fused.cu` (`attn_fused_hd96`), enabled by default above `fastPrefillFloor` (512 tokens)
  and overridable with `GOINFER_CUDA_FAST_PREFILL=0` or `Options.ExactPrefill`, with zero extra scratch memory. On an
  RTX 2070 SUPER (8 GB, driver `620.70.06`), `Phi-3-mini-4k-instruct-q4.gguf` (`q4k`, `hd=96`) prefill drops from
  1,341 ms to 196.8 ms at 512 tokens (6.82x, 10/10 matched A B B A pairs faster) and from 37.33 s to 2.19 s at 3900
  tokens (17.07x, 2/2 pairs faster), with 7/7 prompt-final argmax agreement, min logits cosine 0.999754, and 101/160
  (`K=512`, 5 prompts) / 59/64 (`K=3900`, 2 prompts) 32-token free-running greedy decode agreement against the exact
  path.
