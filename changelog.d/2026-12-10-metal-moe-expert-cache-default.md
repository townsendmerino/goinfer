- **Metal: a MoE model whose experts do not fit in memory runs on the GPU by default, through the expert cache.**
  `goinfer-serve` and `goinfer-chat` used to send a routed MoE whose int4 experts do not fit resident on Metal to the
  CPU. With no flag they now load it with the expert cache (`--moe-cache-experts`), its slots sized from free memory
  up to 64 a layer, and print one line saying so (`metal: expert cache: N slots a layer, …`); `goinfer-chat fit`
  prices that load. A MoE that fits stays resident, `--moe-cache-slots N` picks the count, and
  `--moe-cache-experts=false` restores the CPU path. This is a maintainer decision of 2026-11-30, made because the
  cache served Qwen3.6-35B-A3B faster than the CPU pager on a 16 GB M1 Pro and stayed out of swap, where the CPU
  pager tripped the swap guard. A library load keeps the old decline unless it sets
  `decoder.Options.MoECacheExpertsDefault`. CUDA and WebGPU are unchanged (`docs/bigger-than-memory.md`). On the same
  path, the routed experts ahead of a layer's first miss now run while the misses are read; the residual takes its
  additions in the same order, so the output is bit-identical.
