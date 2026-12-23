- **Changes output for int4 prompts of 24 to 31 tokens. Metal runs them on the batched prefill pass, up to 1.5x faster.** They ran as
  exact decode rows, which the pass now beats from 24 tokens: 1.07x at 24 tokens and 1.38x at 31 on Qwen2.5-Coder-1.5B int4, 1.18x and
  1.52x on the 0.5B (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each). The pass passed its fidelity gate down to 16
  tokens, and prompts under 24 are unchanged. `q4k` and int8
  models keep the old bound of 32.
