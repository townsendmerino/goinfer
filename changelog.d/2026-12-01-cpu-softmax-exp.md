- **Faster CPU decode at depth: the softmax's exponentials run four at a time on amd64.** The decode softmax's
  `math.Exp`, once per score, now runs through aikit's `attn.SoftmaxExpAcc64`, which repeats `math.Exp`'s own steps for four
  scores at once with AVX2. Outputs are bit-identical. Measured at depth 3,900 on a Ryzen 9 5900XT beside the per-head decode
  workers: 1.054× tokens per second on Qwen2.5-Coder-0.5B, 1.027× on the 1.5B and no clear change on Phi-3 mini (1.005×), with
  memory unchanged (`docs/measurements/cpu-softmax-exp-2026-12-01`). The aikit pin moves from v1.82.0 to v1.83.0.
