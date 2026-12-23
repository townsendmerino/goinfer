- **Changes output for int8 prompts of 16 to 31 tokens. Metal runs them on the batched prefill pass, 2x to 3.7x faster.** They ran as
  exact decode rows, which the pass beats by 1.95x at 17 tokens and 3.23x at 31 on Qwen2.5-Coder-0.5B `int8int8`, 2.16x and 3.71x on the
  1.5B (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each). Over 80 prompts on each model the pass was also closer to a CPU
  reference with f32 activations, because decode's int8 lane quantizes activations and the pass does not. `q4k` and `int4mix` models keep
  the old bound of 32.
