# Metal Direct Zero-Copy GGUF (`q4k`) vs. `.giw` (`int4`) and Multi-Tool Agent Check (2026-12-18)

Parent analysis: [`../../competitor-gap-analysis-2026-12-17.md`](../../competitor-gap-analysis-2026-12-17.md) (`N2` and `N1`).

**Decision, 2026-12-21:** Metal keeps the int4 sidecar as its default for a Q4_K `.gguf`. Direct loading was the default from
2026-12-18 to 2026-12-21 and is now chosen with `--quant q4k --direct-load`; it decodes and reads prompts slower than the sidecar.

## Pre-Registration & Protocol

1. **Part A (`N2`: Metal `-direct-load -quant q4k` vs. `.giw` `-quant int4`):** Evaluates the storage, startup, memory, and throughput trade-off on an Apple M1 Pro (8 cores, 16 GB unified memory, Metal) between direct GGUF loading (`-direct-load -quant q4k`, zero extra disk, using the `ON-6` in-place `Weights.GGUF` slices) and a precompiled `.int4.metal.v19.giw` sidecar (`-quant int4`, +1,155.4 MiB disk on 1.5B).
2. **Part B (`N1`: Metal `--chat-template` & `constrain` JSON Schema check):** Exercises `--chat-template auto` vs. `--chat-template jinja` and `constrain` JSON Schema constraints (`minimum`/`maximum`, `minLength`/`maxLength`, regex `pattern`, `enum`) on real Metal weights (`Qwen2.5-Coder-1.5B-Instruct` and `Gemma-3-4B-IT`).

- **Commit & binary:** `f68c8e5422a8` (`serve-metal` `sha256: c7f1bde56e7c9fcc6c983a8b8e22c9d98cd51cfc708abdb8bf55f22a6132e7fd`, `lowpowermode=0`, internal SSD `~/models`).
- **Heavy-load void rule (checked at every cell start):** `1-min loadavg <= 4.0` and `hostmem -reclaimable >= 4,608 MiB` for 1.5B at `-ctx 4096`. All 12 ABBA cells cleared both gates (`loadavg1` `2.23–3.22`, `reclaimable` `5,984–7,867 MiB`; 0 void cells).
- **Pre-registered decision bands (`direct_q4k ÷ giw_int4` paired median across 6 ABBA pairs):**
  - `PASS_DEFAULT_CANDIDATE`: decode `tok/s >= 0.90x` and `cold_start_ms <= 1.10x`.
  - `CONFIRMS_TWO_TIER_POSTURE`: decode `tok/s` in `0.72x–0.89x` and `cold_start_ms <= 1.25x` with `0 B` sidecar disk.
  - `PARKED_INVESTIGATE`: decode `tok/s < 0.72x` or `cold_start_ms > 1.50x`.

---

## Results

### Part A (`N2`): 6 Matched ABBA Pairs on `Qwen2.5-Coder-1.5B-Instruct` (`Q4_K_M`, `-backend metal -ctx 4096`)

Raw per-cell readings: [`abba.tsv`](abba.tsv).

| Metric | Arm A (`direct_q4k`) median | Arm B (`giw_int4`) median | Paired median `A ÷ B` (`min`–`max`) | Finding |
|---|---:|---:|---:|---|
| Extra sidecar disk (`MiB`) | `0.0` | `1,155.4` | `0.000x` | Saves `1.13 GiB` sidecar disk |
| Server startup `cold_start_ms` (all 6 pairs) | `694.2 ms` | `1,532.5 ms` | **`0.529x`** (`0.373x`–`2.494x`) | ~1.9× faster startup (`0.503x` on warm-cache pairs 2–6) |
| Process `peak_rss_mib` | `3,325.7 MiB` | `337.1 MiB` | **`9.866x`** (`9.817x`–`9.955x`) | `.giw` aliases `925 MB` via `newBufferWithBytesNoCopy`; direct GGUF still copies to anonymous Metal buffers |
| Greedy TTFT `K ≈ 512` (`ms`) | `696.0 ms` | `516.8 ms` | **`1.347x`** (`1.336x`–`1.352x`) | `0.742x` prefill speed vs. `.giw` `int4` |
| Greedy TTFT `K ≈ 2048` (`ms`) | `2,702.4 ms` | `2,025.0 ms` | **`1.332x`** (`1.325x`–`1.338x`) | `0.751x` prefill speed vs. `.giw` `int4` |
| Greedy decode `depth 128` (`tok/s`) | `81.26 tok/s` | `110.69 tok/s` | **`0.733x`** (`0.729x`–`0.814x`) | `.giw` `int4` is `1.36x` faster on Metal decode |

*(Note: In [`abba.tsv`](abba.tsv), the second `depth 2048` decode probe reused the automatic `>= 2,048`-token host prefix KV snapshot taken on the preceding TTFT probe (`kv snapshot: took 2176 rows (60 MiB host) from slot 0 in 16.0 ms`), so `decode_128_toks` is the clean un-snapshotted decode throughput column.)*

**Verdict (`N2`): `CONFIRMS_TWO_TIER_POSTURE`** (`decode = 0.733x` inside `0.72x–0.89x`; `startup = 0.529x <= 1.25x`; `0 B` extra disk).

**Key architectural finding unlocked by `peak_rss_mib` and daytime 3.8B fit check:**
- On `.int4.metal.v19.giw`, `backend/metal/alias.go:weightAlias` binds `925 MB` in-place via `newBufferWithBytesNoCopy` (`1 MB` copied), keeping server RSS at **`337 MiB`**.
- On `-direct-load -quant q4k`, Metal does not yet `newBufferWithBytesNoCopy`-alias page-aligned `Weights.GGUF` ranges, so it allocates anonymous `MTLBuffer` copies (`3,326 MiB` RSS) and `decoder/fitguard.go` charges both `~2.64 GiB resident` and `2.23 GiB reading the checkpoint` on `Phi-3-mini-4k-instruct-q4.gguf` (`6.42 GiB` required vs. `5.15 GiB` daytime budget with desktop apps open).
- **Follow-up required before any Metal default flip (`P1.4`):** Extend `backend/metal/alias.go` to `newBufferWithBytesNoCopy`-alias page-aligned `Weights.GGUF` `Q4_K` tensor ranges on Apple Silicon unified memory and reflect aliased GGUF residency in `decoder/fitguard.go`.

### Part B (`N1`): `--chat-template` (`auto` vs. `jinja`) and `constrain` Multi-Field Schema Check on Metal

Raw readings: [`agent-check.tsv`](agent-check.tsv).

- **`Qwen2.5-Coder-1.5B-Instruct` (`-chat-template auto`, forced `inspect_file` tool call):** `219` prompt tokens, `52` completion tokens, valid constrained tool-call arguments `{"path":"internal/chat/resolve.go","start_line":12,"mode":"read"}` satisfying `minLength`/`maxLength`, regex `pattern` (`^[a-z0-9_./-]+$`), integer `minimum`/`maximum` (`1..500`), and `enum` (`read|stat`).
- **`Qwen2.5-Coder-1.5B-Instruct` (`-chat-template jinja`, forced named `tool_choice`):** Cleanly refused with `HTTP 400` because pure Jinja templates format prompts without defining an output `ToolGrammar` — empirically confirming why curated Go renderers remain required alongside `CompileJinja` for grammar-constrained tool calls.
- **`Gemma-3-4B-IT` (`-chat-template auto` and `-chat-template jinja` with `response_format: json_schema`):** Both modes produced identical `30` prompt tokens, `36` completion tokens, and valid schema-constrained JSON `{"start_line":12,"path":"internal/chat/resolve.go","mode":"read"}`.
