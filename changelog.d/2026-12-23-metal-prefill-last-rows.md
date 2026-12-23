- **Metal prefills long prompts faster.** The last layer computes only the prompt's last block of up to 32 rows once every row's keys and
  values are stored, since only the last row's logits are read, and the prefill attention kernel for head dims 64 to 128 stages its keys
  already transposed. Output is bit-identical, and no buffer grows. A prefill ran 1.03x faster at 512 tokens and 1.06x at 3,900 on
  Qwen2.5-Coder-1.5B int4, and 1.03x and 1.04x on the 0.5B (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each).
