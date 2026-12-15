- **CUDA prompt prefill runs the fused tensor-core attention at head dim 256 by default.** Models with 256-wide
  attention heads and no attention softcap (a Gated-DeltaNet hybrid's attention layers included, whose GEMMs stay exact;
  not the Gemma 4 E models) used the exact attention for every prefill pass; above the 512-token floor they now take
  `attn_fused_hd256`, which carries Q and the softmax weights in two f16 halves each. On Qwen3.6-35B-A3B (RTX 2070
  SUPER) a 2,048-token append at 24,576 tokens of context is 1.46x faster and an 8,192-token append onto 16,384 is 1.34x
  faster. Its fidelity gate, scored against the text's own next tokens, read ambiguous (top-1 agreement −0.78 points,
  mean negative log-likelihood +0.64%, neither resolved at 24 prompts), and it is on by the maintainer's decision;
  `GOINFER_CUDA_FAST_PREFILL=0` or `=gemm`, or `serve --exact-prefill`, turns it off. An int8 KV cache keeps the exact
  attention. `GOINFER_CUDA_FAST_PREFILL=hd256` is now the same as the default.
