- **`arm64` CPU `Q5_K`/`Q6_K` NEON SDOT kernels, `f16` & `G=7` grouped decode attention, `W4A8` `row4` batching, and P-core decode fan-out.**
  Bumps `github.com/townsendmerino/aikit/v2` to `v2.3.1`, adding bit-identical `arm64` NEON SDOT 4-row decode and `4×2`
  L1d-paneled prefill tile kernels for `Q5_K` and `Q6_K`, `arm64` grouped `acc64` decode attention for `f16` KV caches and
  `G = 7` query-to-KV head groups, zero-allocation `MatmulBTBatchInto` fusion across `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` and
  repacked-only `LayoutRow4` `int4` `(q, k, v)` and `(gate, up)` projections (with `dotW4A8SplitHalf4RowFoldF16` at `M = 1`
  and `256 KiB` L2 activation paneling at `M > 1`), caller-participating `parallelSpawnCols` dynamic column grains, and a
  physical performance-core worker cap for single-token decode matmuls on heterogeneous `darwin/arm64`. On an Apple M1 Pro
  (16 GiB, CPU only) against `llama.cpp v1.1.1` in the same session, `Phi-3-mini-4k` (`--quant q4k`) time to first token
  is `0.902–0.981×` at `K = 256..512` and decode is `20.0–21.0 tok/s` (`0.595–0.597×`) at `0.30×` of `llama.cpp`'s peak memory.
  Against v0.27.0 on the same machine, its first token after about 520 prompt tokens is slower, `0.81×` as fast (3.80 to 4.71 s),
  while decode is `1.03×` as fast and the weights take 2.29 GiB instead of 2.62 GiB
  (`docs/measurements/release-check-v0.27.0-2026-12-22/README.md`). In the same comparison with `llama.cpp`, `Qwen2.5-Coder-0.5B` (`int4`, `f16` KV) decode rises
  from `0.827×` to `0.935×` (`71.8 tok/s`) at depth `3,900` and from `0.798×` to `0.880×` (`143.9 tok/s`) at depth `128`, and
  `Qwen2.5-Coder-1.5B` (`int4`, `f16` KV) time to first token clears `0.90×` across `K = 256..3,900` (`0.904×` at `256`,
  `1.076×` at `512`, `0.957×` at `3,900`) while decode rises from `0.687×` to `0.787×` at `0.47×` of `llama.cpp`'s peak
  physical footprint (`docs/measurements/arm64-cpu-peer-2026-12-21/README.md`).
