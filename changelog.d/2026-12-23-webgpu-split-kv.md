- **WebGPU decodes long contexts faster on NVIDIA and Metal; the low bits of their output change.** From 2,048 tokens of
  context, attention spreads each head's cached keys over 32 workgroups instead of one. On Qwen2.5-Coder
  1.5B at int4, a token takes 5.7 ms instead of 7.1 ms at 2,048 (1.25×) and 8.6 ms instead of 14.6 ms at 8,192
  (1.69×) on an RTX 2070 SUPER, and 22.9 ms instead of 24.5 ms (1.07×) and 27.4 ms instead of 35.2 ms (1.28×) on an
  M1 Pro. Same-process interleaved pairs, every pair won, 2026-12-22/23. The new sum rounds differently, so it was
  graded against the float32 model on 144 long prompts: within its 2-point limit on both.
  It uses about 200 KB more GPU memory for each conversation slot on that model. Contexts under 2,048 tokens, `--kv f16`,
  and Intel, AMD and other adapters are unchanged. No optional WebGPU feature is needed.
