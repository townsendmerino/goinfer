- **CUDA reads long prompts faster on grouped-query models: exact prompt attention reads each KV head once, for up to
  64 MiB more scratch.** Two new kernels read a KV head's keys, then its values, once for all the query heads that
  share it; the kernels they replace read them once a query head. Every float is the one the old kernels wrote. A
  causal layer with shared KV heads, no sliding window and no image blocks takes them past 12,160 keys on every
  model, and at every depth on a model the fused attention kernel does not serve (a head size other than 64 or 128,
  a recurrent model, a Gemma 4 E-model, a per-32 activation load). On Qwen3.6-35B-A3B (int4, `--ctx 32768`) on an RTX
  2070 SUPER (8 GB), a cold 16,384-token prompt takes 61.2 s, against 113.3 s before the kernels and 89.3 s with them
  past 12,160 keys only; attention's part of it falls from 60.4 s to 8.4 s. The memory: on the models that take them
  at every depth, a prompt under 12,160 keys now allocates a score store of up to 64 MiB that it did not before.
  That is a maintainer decision of 2026-12-09, which takes the prompt speed at that price. The load plan prices the
  store at every context: Gemma-4-26B's margin at context 4,096 goes from 244.8 to 308.8 MiB and keeps its 32
  expert-cache slots, and a load with less than 64 MiB of slack would give up a cache slot. A model with an
  attention softcap (Gemma 2) takes neither these kernels nor the ones they replace: past 12,160 keys, which is
  beyond its trained context, it ran them without the cap and now takes the sequential path. Record:
  `docs/measurements/pf3-cuda-folded-exact-attention-2026-12-09`.
