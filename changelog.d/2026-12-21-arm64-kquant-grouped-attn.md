- **`arm64` CPU `Q5_K`/`Q6_K` NEON SDOT kernels, `f16` & `G=7` grouped decode attention, `W4A8` `row4` batching, and P-core decode fan-out.**
  Bumps `github.com/townsendmerino/aikit/v2` to `v2.3.1`, adding bit-identical `arm64` NEON SDOT 4-row decode and `4×2`
  L1d-paneled prefill tile kernels for `Q5_K` and `Q6_K`, `arm64` grouped `acc64` decode attention for `f16` KV caches and
  `G = 7` query-to-KV head groups, zero-allocation `MatmulBTBatchInto` fusion across `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` and
  repacked-only `LayoutRow4` `int4` `(q, k, v)` and `(gate, up)` projections (with `dotW4A8SplitHalf4RowFoldF16` at `M = 1`
  and `256 KiB` L2 activation paneling at `M > 1`), caller-participating `parallelSpawnCols` dynamic column grains, and a
  physical performance-core worker cap for single-token decode matmuls on heterogeneous `darwin/arm64`. On an Apple M1 Pro
  (16 GiB, CPU only) against `llama.cpp v1.1.1` in the same session, `Phi-3-mini-4k` (`--quant q4k`) time to first token
  improves ~3.1–3.2× from `0.279–0.283×` to `0.959–0.981×` across `K = 128..512` (`4,755 ms` vs. `4,651 ms` at `K = 512`),
  decode improves from `14.7` to `21.0 tok/s` (`0.382×` to `0.595×`), and `Qwen2.5-Coder-0.5B` (`int4`, `f16` KV) decode at
  depth `3,900` improves from `65.9` to `71.9 tok/s` (`0.827×` to `0.911×`) while keeping `0.35–0.56×` of `llama.cpp`'s peak
  physical footprint (`docs/measurements/arm64-cpu-peer-2026-12-21/README.md`).
