# Batched CPU activation fan-out on amd64 (2026-12-03)

> Timed at 12 workers only. At the default width (32 on this CPU) the result depends on whether the clock holds:
> `docs/measurements/ks9-x86-default-width-2026-12-03`.

Evidence for enabling `cpuengine.ActivationFanoutEnabled` on non-`arm64` platforms with `activationFanoutThreshold = 65536` (`internal/runtime/cpuengine/cpu_tuning_other.go:ActivationFanoutEnabled`, `internal/runtime/cpuengine/mlp.go:parallelElementwise`). Single-token MLP decode (`M = 1`, where intermediate widths are below 65,536) stays on the serial loop measured in `docs/measurements/cpu-decode-attribution-2026-09-22-linux.md`, while batched prefill activations (`M * inter >= 65536`) and large-vocabulary logit softcap (`internal/runtime/cpuengine/model_forward.go:SoftcapParallel`) fan out across `cpuengine.MaxAttnWorkers` (6) contiguous shards in place. Outputs are bit-identical by construction (disjoint elementwise writes, no shared reduction).

## Provenance

- **System:** AMD Ryzen 9 5900XT (Zen 3, 16 cores / 32 threads), 64 GB DDR4-3600, Linux 7.3.4 (`amd-pstate-epp`, `powersave` / `balance_performance`), local NVMe checkpoints, thermal start `Tctl` 37.9 °C, exclusive timing lock held throughout (`2026-12-03 07:55–08:04 PST`).
- **Models & quant:** Qwen2.5-Coder-0.5B-Instruct Q4_K_M (`int4`), Qwen2.5-Coder-1.5B-Instruct Q4_K_M (`int4`), and Phi-3-mini-4k-instruct Q4 (`q4k`), greedy (`Temperature: 0`).
- **Arms:** `A` = `goinfer` `4bd3e363a` (`aikit` `v1.85.0`, `ActivationFanoutEnabled = false` on `amd64`); `B` = `4bd3e363a` + `ActivationFanoutEnabled = true`, `activationFanoutThreshold = 65536`.
- **Instrument:** `decoder/ks0_attribution_test.go:TestKS0_attribution` (`GOMAXPROCS=12`, pinned to physical cores `0–11` where core clocks hold ≥ 3.92 GHz without package current-limit throttling; 2 s ≥ 97% CPU idle gate before every cell; all 48 cells started below the 8.0 heavy-load limit, `max load1 = 7.63`, `MemAvailable = 60.1 GiB`, zero void cells). Per-process `VmHWM` and `VmSwap` sampled from `/proc/<pid>/status` until exit; busy clock measured via `msr/aperf` and `msr/mperf` (`× 3.30 GHz`).

## Bit-identity

- Unit gate (`internal/runtime/cpuengine/swiglu_test.go:TestParallelElementwise_prefillThreshold`): `ActSiLU`, `ActGeluTanh`, and `ActGelu` over `71,680` elements match `Float32bits` bit for bit between `ActivationFanoutEnabled = false` and `true`.
- Full-checkpoint prefill logits (`K = 512`, `!=` over every vocabulary logit): `0 / 151,936` differ on Qwen2.5-Coder-0.5B, `0 / 151,936` differ on Qwen2.5-Coder-1.5B, and `0 / 32,064` differ on Phi-3-mini-4k.

## Paired ABBA results (`ab-run.log`, graded by `grade.py`)

| Cell | Pairs (`B < A`) | Median TTFT `A` → `B` | Paired TTFT `A / B` median (range) | Prefill `ffn` `A / B` | Decode `A` → `B` (ms/tok) | Max `VmHWM` `A` / `B` (MiB) | Peak `VmSwap` | Min busy clock |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B `int4`, `K = 512` | 10 / 10 | 1,744.0 → 1,315.1 ms | **1.326×** (1.301–1.337×) | 1.483× | 14.68 → 14.93 (0.993×) | 597.4 / 597.4 | 0 kB | 4.37 GHz |
| Qwen2.5-Coder-1.5B `int4`, `K = 512` | 10 / 10 | 4,859.5 → 3,782.7 ms | **1.287×** (1.265–1.307×) | 1.350× | 38.09 → 38.06 (1.021×) | 1,326.3 / 1,328.2 | 0 kB | 4.18 GHz |
| Phi-3-mini-4k `q4k`, `K = 512` | 2 / 2 | 14,697.5 → 13,202.7 ms | **1.113×** (1.093–1.134×) | 1.186× | 79.63 → 86.87 (2 pairs; `inter = 8192 < 65536`, identical serial code) | 2,874.4 / 2,878.8 | 0 kB | 3.92 GHz |
| Qwen2.5-Coder-1.5B `int4`, `K = 3,900` | 2 / 2 | 44,542.3 → 37,814.9 ms | **1.178×** (1.178–1.178×) | 1.297× | 53.30 → 52.72 (1.011×) | 1,679.7 / 1,682.4 | 0 kB | 4.37 GHz |

Gemma-scale final-logit softcap microbenchmark (`internal/runtime/cpuengine/softcap_test.go:BenchmarkSoftcap_gemmaVocab_parallel` vs `BenchmarkSoftcap_gemmaVocab_serial`, `262,144` logits on the same Ryzen 9 5900XT): `3.61 ms/op` → `0.98 ms/op` (**3.70×**).
