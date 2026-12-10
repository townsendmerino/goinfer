- **Long prompts read faster on x86 CPUs: the fused attention tile has AVX2 kernels.** aikit moves to
  `github.com/townsendmerino/aikit/v2 v2.1.1-0.20261210055744-9efbfe3583bc`, which adds AVX2 assembly for the tile's
  score matmul and its two softmax passes on amd64. The tile is 1.34× to 1.46× faster on a Ryzen 9 5900XT and 1.42× to
  1.52× on an Intel Core i5-8257U. The first token after a 3,900-token prompt comes 1.11× as fast on Qwen2.5-Coder-0.5B
  (5.70 → 5.14 s) and 1.06× on the 1.5B (14.13 → 13.38 s) on the Ryzen at 12 threads; at 512 tokens nothing measurable
  changes. Outputs are bit-identical and nothing more is allocated. Record:
  `docs/measurements/pf-avx2-fused-attn-kernels-2026-12-09`.
