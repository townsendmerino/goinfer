- **CUDA's exact prompt attention is faster on models with six query heads a KV head.** The exact prompt attention that reads each
  KV head once for the query heads sharing it now serves that grouping too, beside two, four and eight. Every output is
  the same float as before. It applies where the other groupings already took these kernels: a causal layer with no
  sliding window, past 12,160 keys on every model, and at every depth on a model the fused attention does not serve (a
  head size other than 64 or 128, or a recurrent model such as Qwen3.8-27B). On those models a prompt under 12,160 keys
  now allocates up to 64 MiB for the attention scores, and the load plan counts it.
