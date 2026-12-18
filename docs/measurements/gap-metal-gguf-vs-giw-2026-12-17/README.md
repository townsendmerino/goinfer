# Metal Direct Zero-Copy GGUF (`q4k`) vs. `.giw` (`int4`) and Multi-Tool Agent Check — Pre-Registration (2026-12-17)

Parent analysis: [`../../competitor-gap-analysis-2026-12-17.md`](../../competitor-gap-analysis-2026-12-17.md) (`N2` and `N1`).

## Why Tier 1 / Night Queue

1. **Part A (`N2`: Metal `-direct-load -quant q4k` vs. `.giw` `-quant int4`):** Evaluates the storage-and-throughput trade-off on an Apple M1 Pro (8 cores, 16 GB unified memory, Metal) between zero-copy GGUF mapping (`-direct-load -quant q4k`, zero extra disk) and a precompiled `.int4.metal.v19.giw` sidecar (`-quant int4`, +1.1 GB disk on 1.5B). Requires real resident Metal buffers, cold-start server timing, and full-context KV reservation while desktop apps are closed (Night Case (a)).
2. **Part B (`N1`: Metal agent multi-tool & `--chat-template` check across 1.5B / 3.8B / 4B):** Exercises `--chat-template native` vs. `--chat-template jinja` and `constrain` JSON Schema tool arguments (`minimum`/`maximum`, `minLength`/`maxLength`, `pattern`, `enum`) on real locally cached Metal weights (`Qwen2.5-Coder-1.5B-Instruct`, `Phi-3-mini-4k-instruct`, and `Gemma-3-4B-IT`), recording actual prompt/KV token consumption alongside `fit` plan banners.

## Protocol & Void Rule

- **Hardware & checkpoints (internal SSD `~/models` only):**
  - Primary paired comparison (`N2`, 3 ABBA blocks = 6 matched pairs): `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (1.0 GB) vs. `qwen2.5-coder-1.5b-instruct-q4_k_m.int4.metal.v19.giw` (1.1 GB) at `-ctx 4096 -backend metal -require-backend`.
  - Secondary direct-load baseline (`N2`, 2 BA/AB blocks = 2 cells): `Phi-3-mini-4k-instruct-q4.gguf` (`-direct-load -quant q4k -ctx 4096`).
  - Agent multi-tool check (`N1`): `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`, `Phi-3-mini-4k-instruct-q4.gguf`, and `gemma-3-4b-it-Q4_K_M.gguf` (`-ctx 4096`).
- **Arms (`N2` primary):**
  - **Arm A (`direct_q4k`):** `serve-metal -model bench=<gguf> -backend metal -require-backend -direct-load -quant q4k -ctx 4096`
  - **Arm B (`giw_int4`):** `serve-metal -model bench=<gguf> -backend metal -require-backend -quant int4 -ctx 4096` (loads verified `.int4.metal.v19.giw` sidecar)
- **Metrics per cell:**
  1. Cold startup wall time (`cold_start_ms`: process spawn to HTTP `/health` 200 after `goinfer serving on`).
  2. Server `RSS` (`peak_rss_mib`) and extra sidecar disk bytes (`sidecar_bytes`: `0` for Arm A vs. `.giw` size for Arm B).
  3. Greedy TTFT (`temperature: 0`, `max_tokens: 1`) at `K ≈ 512` and `K ≈ 2048` tokens.
  4. Greedy decode throughput (`tok/s`, `max_tokens: 128`) at prompt depth `128` and prompt depth `2048`.
- **Heavy-load void rule (recorded at every cell start):**
  - `1-min loadavg > 4.0` (half of 8 cores), or
  - `hostmem -reclaimable -mb < fit_need_mib + 2048` (`4,608 MiB` for 1.5B at `-ctx 4096`; `8,200 MiB` for 3.8B/4B at `-ctx 4096`).
  - Any cell starting above the load ceiling or below the reclaimable floor is skipped/re-queued after a settle wait (up to 3 retries per cell) rather than averaged in.

## Pre-Registered Decision Bands (`N2`, `direct_q4k ÷ giw_int4` paired median over 6 pairs)

- **Default-ready candidate on Metal (`PASS_DEFAULT_CANDIDATE`):** `direct_q4k` decode `tok/s` at depth 128 and 2048 is `>= 0.90x` of `giw_int4` (`<= 10%` slower) AND `cold_start_ms <= 1.10x` of `giw_int4`, saving 100% of `.giw` sidecar disk bytes (subject to explicit maintainer review before changing any default).
- **Expected opt-in split (`CONFIRMS_TWO_TIER_POSTURE`):** `direct_q4k` decode `tok/s` is `0.72x–0.89x` of `giw_int4` (matching the ~1.20–1.35x `W4A8` / Metal no-copy `.giw` advantage) while `cold_start_ms` is within `1.25x` and sidecar disk overhead is `0 B` — confirming zero-copy GGUF as the zero-disk default and `.giw` as the explicit opt-in speed tier.
- **Ambiguous / investigate (`PARKED_INVESTIGATE`):** `direct_q4k` decode `tok/s < 0.72x` or `cold_start_ms > 1.50x` of `giw_int4` (indicates an unexpected host-copy or repack remaining on the Metal direct-load path).
