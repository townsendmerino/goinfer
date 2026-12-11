- **`--moe-cpu-misses` (CUDA, opt-in): the host CPU computes the routed experts that miss the expert cache.** With
  `--moe-cache-experts`, a routed expert that is not in the VRAM cache is copied from page-locked host memory before the
  card can run it. With `--moe-cpu-misses` the CPU computes that expert from the same bytes while its copy into the
  cache runs behind, and the card adds the CPU's sum to its own. On Qwen3.6-35B-A3B at `int4` on an RTX 2070 SUPER
  (8 GB) with 16 cores, decode went from 22.8 to 18.4 ms a token (median 1.236×, faster in 10 of 10 pairs). Tokens can
  differ from the card's own, and from one run to the next at temperature 0: the CPU rounds its sums differently, and
  which side computes an expert depends on what the cache holds. Over 256 teacher-forced positions the greedy token
  equalled the card's at 244, against 249 for the card's own path with its inputs moved by one unit in the last place.
  The misses use several CPU cores. It serves a plain MoE (not Gemma 4, Inkling 2 or gpt-oss) whose experts are int4 in
  goinfer's own packing, with SiLU and no bias; a load it cannot serve says so and runs without it. That is one model
  on one host: other hosts, other models and served throughput under load were not measured. The library field is
  `decoder.Options.MoECPUMisses`. Record: `docs/measurements/moe-cpu-misses-2026-12`.
