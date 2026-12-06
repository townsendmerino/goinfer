- **Fixed: DeepSeek-V2 and V2.5 chose their experts by DeepSeek-V3's rule.** A config with `topk_method:
  "group_limited_greedy"` and more than one expert group (the released DeepSeek-V2, V2-Chat and V2.5 configs: 8 groups, 3
  kept) ranked each group by the sum of its two best experts, as V3 does, instead of by its single best, so a token could
  be sent to experts the model never picks. Such a model now routes as transformers does, which changes its output. Its
  routing runs on the CPU: the CUDA, Metal and WebGPU resident paths implement only V3's group score, so they decline it
  with a reason naming the router and the model continues on the CPU path. DeepSeek-V2-Lite (one group), DeepSeek-V3,
  Kimi K2 and every other model route exactly as before. A GGUF carries no `topk_method`, so a DeepSeek-V2 GGUF is
  unchanged.
