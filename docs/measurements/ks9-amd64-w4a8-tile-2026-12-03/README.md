# W4A8 amd64 prefill tile with shared int16 unpack and L2 panels (2026-12-03)

> Timed at 12 workers only. At the default width (32 on this CPU) the result depends on whether the clock holds:
> `docs/measurements/ks9-x86-default-width-2026-12-03`.

Evidence for bumping `aikit` from `v1.85.0` to `v1.86.0` (`townsendmerino/aikit#101`, `3efa88c`): on `amd64`, the canonical W4A8 `M >= 4` prefill tile (`w4a8TileRows`) now sweeps activation rows in `128 KB` L2-resident panels (`w4a8TileRowsPanel`), unpacks each canonical `int4` weight row once per panel pass into pooled `int16` scratch (`unpackW4A8RowI16AVX2`), and widens activation rows straight from memory via `VPMOVSXBW m128 -> YMM` (`dotW4A8Tile4RowW16AVX2`). Every output preserves `dotW4A8FoldAVX2`'s exact per-group `int32` product, `float32` scale FMA and horizontal epilogue reduction order, so results are bit-identical by construction.

## Provenance

- **System:** AMD Ryzen 9 5900XT (Zen 3, 16 cores / 32 threads), 64 GB DDR4-3600, Linux 7.3.4 (`amd-pstate-epp`, `powersave` / `balance_performance`), local NVMe checkpoints (`$HOME/models/`), exclusive timing lock held throughout (`2026-12-03 08:59:32–09:08:08 PST`).
- **Models & quant:** Qwen2.5-Coder-0.5B-Instruct Q4_K_M (`int4`) and Qwen2.5-Coder-1.5B-Instruct Q4_K_M (`int4`), greedy (`Temperature: 0`).
- **Arms:** `A` = `goinfer` `9cb7da8a6` (post-#1530) with `aikit` `v1.85.0`; `B` = `goinfer` `9cb7da8a6` with `aikit` `3efa88c` (`v1.86.0` W4A8 tile + `128 KB` L2 panels).
- **Instrument:** `decoder/ks0_attribution_test.go:TestKS0_attribution` (`GOMAXPROCS=12`, pinned to physical cores `0–11`; 2 s ≥ 97% CPU idle gate before every cell; all 48 end-to-end cells started below the 8.0 heavy-load limit, `max load1 = 7.25`, `MemAvailable = 60.0–60.2 GiB`, zero void cells). Per-process `VmHWM` and `VmSwap` sampled from `/proc/<pid>/status` until exit; busy clock measured via `msr/aperf` and `msr/mperf` (`× 3.30 GHz`, `min_GHz >= 4.24` across all cells).

## Bit-identity

- Kernel & panel gates (`aikit` `TestDotW4A8Tile4RowW16_bitIdenticalToFold`, `TestMatmulBTW4A8_MConsistent`, `TestW4A8TileRowsPanel_bitIdenticalAcrossPanels`, `TestOverRead_everyKernel`): exact `Float32bits` match against `dotW4A8FoldAVX2` across group counts, odd `M`, and ragged `K`.
- `goinfer` kernel fingerprints (`internal/diag/kernelprint/kernelprint_test.go:TestCompute_table`): `75/75` match `testdata/kernel_fingerprints.json` on `amd64[avx2,f16c,popcnt]` and `76/76` on `arm64[dotprod]`.
- Pre-registered 4-arm width-12 screen (`K = 512` and `K = 130`): identical SHA-256 prefill and decode logits across `base`, `KS9-a` (`kernel`), `KS9-a + KS9-b` (`panel`), and `KS9-c` (`grain16`) on both Qwen2.5-Coder-0.5B and Qwen2.5-Coder-1.5B (`KS9-a` alone tripped 4/4 clock voids at `2.80–2.94 GHz` by saturating L3 without panels; `KS9-c` moved 1.5B by `0.0%` and slowed 0.5B by `+2.0%` and was killed).

## Kernel microbenchmark (`ship-ab.log`, `BenchmarkMatmulBTW4A8TilePrefill`, 6 interleaved ABBA pairs/shape)

| Shape | Base (GMAC/s) | New (GMAC/s) | Median speedup (min) | Pairs faster |
|---|---:|---:|---|---:|
| `gate/M32/w1` | 32.2 | 61.0 | **1.893×** (1.872×) | 6 / 6 |
| `gate/M32/w12` | 229.3 | 405.6 | **1.766×** (1.752×) | 6 / 6 |
| `gate/M512/w1` | 30.6 | 61.1 | **1.995×** (1.958×) | 6 / 6 |
| `gate/M512/w12` | 211.3 | 410.6 | **1.940×** (1.897×) | 6 / 6 |
| `down/M32/w1` | 33.0 | 58.5 | **1.774×** (1.771×) | 6 / 6 |
| `down/M32/w12` | 237.7 | 385.4 | **1.624×** (1.608×) | 6 / 6 |
| `down/M512/w1` | 32.5 | 59.1 | **1.820×** (1.816×) | 6 / 6 |
| `down/M512/w12` | 226.6 | 392.7 | **1.715×** (1.712×) | 6 / 6 |

## End-to-end paired ABBA results (`ship-ab.log`, graded by `grade-ship.py`)

| Cell | Pairs (`B < A`) | Median TTFT `A` → `B` | Paired TTFT `A / B` | `int4` ops (`ffn` + `qkv` + `o`) `A` → `B` (ms/tok) | Decode `A / B` | Max `VmHWM` `A` / `B` (MiB) | Peak `VmSwap` | Min busy clock |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B `int4`, `K = 512` | 10 / 10 | 1,303.1 → 917.3 ms | **1.422×** (−29.7%) | 1.96 → 1.20 (**1.636×**, −38.9%) | 0.982× | 597.3 / 597.1 | 0 kB | 4.31 GHz |
| Qwen2.5-Coder-1.5B `int4`, `K = 512` | 10 / 10 | 3,767.1 → 2,293.1 ms | **1.649×** (−39.4%) | 6.62 → 3.79 (**1.752×**, −42.9%) | 0.976× | 1,329.7 / 1,341.8 | 0 kB | 4.24 GHz |
| Qwen2.5-Coder-0.5B `int4`, `K = 3,900` | 2 / 2 | 19,418.9 → 16,391.4 ms | **1.185×** (−15.6%) | 1.86 → 1.16 (**1.607×**, −37.8%) | 1.005× | 797.5 / 797.7 | 0 kB | 4.33 GHz |
| Qwen2.5-Coder-1.5B `int4`, `K = 3,900` | 2 / 2 | 36,307.7 → 26,107.8 ms | **1.391×** (−28.1%) | 6.16 → 3.72 (**1.658×**, −39.7%) | 0.999× | 1,732.0 / 1,732.6 | 0 kB | 4.24 GHz |
