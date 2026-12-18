- **Short prompts on the CPU reach their first token sooner.** Attention on a prompt under 512 tokens now gives work to every
  worker whatever the model's head count, and skips the keys that come after the tokens being read. Replies are bit-identical.
  On an Intel Core i5-8257U (4 cores, 8 threads) the first token came 1.11× sooner at 384 tokens and 1.07× at 256 on
  Qwen2.5-Coder 0.5B (`int4`), and 1.09× and 1.05× on the 1.5B. On phi3-mini (`q4k`), where attention is a smaller share, the
  gain at 128 and 256 tokens is within the noise.
