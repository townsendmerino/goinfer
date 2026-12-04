- **Faster CPU prefill on amd64: batched gated activations fan out across six workers.** Elementwise gated MLP activations
  (`SwiGLU`, `GeGLU`) and large-vocabulary logit softcaps of at least 65,536 elements now fan out in place on `amd64` instead of
  running on one goroutine, while single-token MLP decode stays serial. Outputs are bit-identical and scratch memory is
  unchanged. On an AMD Ryzen 9 5900XT at 12 workers (`int4`, `K = 512`), time to first token is 1.326× faster on
  Qwen2.5-Coder-0.5B and 1.287× faster on Qwen2.5-Coder-1.5B (10 of 10 interleaved pairs each; 1.178× at `K = 3,900` and
  1.113× on Phi-3-mini-4k `q4k`, `docs/measurements/ks9-amd64-act-fanout-2026-12-03`). The entry above has the figures at the
  default worker count.
