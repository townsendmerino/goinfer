- **Faster CPU decode at depth: the softmax's exponentials run four at a time on amd64.** The decode softmax's
  `math.Exp`, once per score, now runs through aikit's `attn.SoftmaxExpAcc64`, which repeats `math.Exp`'s own steps for four
  scores at once with AVX2. Outputs are bit-identical. Measured at depth 3,900 on a Ryzen 9 5900XT before the per-head decode
  workers landed: 1.143× tokens per second on Qwen2.5-Coder-0.5B, 1.057× on the 1.5B and 1.025× on Phi-3 mini, with memory
  unchanged (`docs/measurements/cpu-softmax-exp-2026-12-01`). The aikit pin moves from v1.82.0 to v1.83.0.
