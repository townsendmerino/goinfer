# Apple M1 Pro arm64 CPU peer benchmark: post-v0.27.0 short-prompt TTFT, decode and peak memory (2026-12-21)

**Status: PRE-REGISTERED 2026-12-21, committed before the first timed cell.**

## Question

After the post-`v0.27.0` CPU changes — short-prompt (<512-token) row-tile attention fan-out and masked-key skip
(`changelog.d/2026-12-18-cpu-short-prompt-attention.md`), single-copy arm64 `row4-only` `int4` weight layout, and
in-place CPU `q4k` / `Q8_0` GGUF aliasing (`docs/competitor-gap-analysis-2026-12-17.md` §4 `P1.2`, `P1.4`) — where
does `goinfer` stand against `Ollama 0.40.22` and `llama.cpp v1.1.1` on an Apple M1 Pro (16 GB unified memory, CPU
only, GPU offloaded layers set to zero) on:
1. time to first token across `<512` (`128`, `256`) and standard (`512`, `3,900`) prompt depths,
2. greedy and sampled decode tokens per second, and
3. peak server physical footprint (`darwin: peak phys_footprint summed over the server's process tree`)?

## Metrics, thresholds and decision rules

Graded by `go run ./cmd/repotool bench-peer-grade` under the registered bands of
[`peer-refresh-v0.27.0-2026-12/README.md`](../peer-refresh-v0.27.0-2026-12/README.md):
- **Speed ratio `r`** (`goinfer ÷ peer` for decode, `peer ÷ goinfer` for first token):
  - **AHEAD:** every pair `> 1.03`, and neither arm's run-to-run spread `(max - min) ÷ mean` exceeds `5%`.
  - **LEVEL:** every pair in `[0.97, 1.03]`, within the `5%` spread cap.
  - **BEHIND:** every pair `< 0.97`, within the `5%` spread cap.
  - **AMBIGUOUS-HIGH / AMBIGUOUS-LOW:** pairs straddle a boundary, or an arm's spread exceeds `5%` (reported with pair
    bounds and no directional claim).
- **Peak memory (`phys_footprint_peak`):** **LOWER** or **HIGHER** when every run differs by `> 5%` in the same
  direction, **LEVEL** otherwise.
- **`P1.2` roadmap check (`>= 0.90x llama.cpp` on 128–512 token CPU TTFT and decode):** every graded row is recorded
  verbatim, including `BEHIND` and `AMBIGUOUS` cells. No code default changes on this run; remaining `< 0.90x` cells
  identify which CPU kernel axis stays open in `P1.2`.

## Tier, cells, stopping rule and wall-clock estimate

- **Testing tier:** Tier 2 served peer comparison (`repotool bench-peer-suite -backend cpu`), one server lifecycle per
  `(model, engine)` under the machine's exclusive timing lock (`repotool timing-lock`), `3` runs of `4 × 64` greedy
  tokens per decode cell (`8 × 64` for sampled decode at depth `128` on `0.5B`), `6` requests per first-token depth,
  context `4,096`, greedy (`temperature 0`, `seed 1`), fixed `N` with no ad-hoc early stop.
- **CPU enforcement on macOS:** `-backend cpu` passes `options.num_gpu = 0` on every `Ollama` request and `-ngl 0` to
  `llama-server`, and asserts `goinfer`'s reported decode path starts with `cpu`. Peer prompt-cache RAM is capped to
  `goinfer`'s 10%-of-RAM snapshot budget (`LLAMA_ARG_CACHE_RAM=1638` MiB). Instant idle gate cap `BENCH_MAX_BUSY=20`.
- **Two steps in one locked run (`run.sh`):**
  1. **`qwen`:** `0.5B` and `1.5B` × `goinfer,ollama,llamacpp` at `-prefill-depths 128,256,512,3900` and
     `-decode-depths 128,3900` (covering both `<512` short-prompt tile attention and the `512` / `3,900` peer-refresh
     depths).
  2. **`phi3`:** `phi3-mini` × `goinfer,ollama,llamacpp` at `-prefill-depths 128,256,512` and `-decode-depths 128`.
     Depths past `2,047` are excluded for `phi3-mini` because `main` applies `Phi-3-mini-4k`'s 2,047-token sliding
     window while `Phi-3-mini-4k-instruct-q4.gguf` omits the window metadata in `Ollama` and `llama.cpp`
     ([`benchmarks.md`](../../benchmarks.md) §B14 note); `<= 512` is the like-for-like full-attention regime across all
     three engines.
- **Heavy-load void rule:** before each step, 1-minute load average must be `< 4.0` (half of 8 physical cores) and
  reclaimable memory (`cmd/hostmem -reclaimable`) must be at least the step's largest checkpoint plus `2,048 MiB`
  (`3,114 MiB` for `qwen`, `4,298 MiB` for `phi3`). Any session voided by swap or load is recorded and re-run in place,
  never averaged.
- **Estimated wall time:** ~22–26 min for `qwen` + ~10–14 min for `phi3` = **~32–40 minutes total** (start ~11:10 PST,
  expected finish ~11:42–11:50 PST).

## Pins and pre-run fit checks (2026-12-21)

- **Machine:** Apple M1 Pro (8 cores, 16 GiB unified memory), macOS 26.7.3 (`25G342`), AC power (100% charged).
- **goinfer:** `2b14399f4d6e4958f2aa3a625018d1e990d21208` (`go1.27.2 darwin/arm64`, `aikit v2.3.0`):
  - `serve-cpu` (`CGO_ENABLED=0 go build ./cmd/serve`): sha256 `198ee2920bcc28cf0e7cd617f8ea21e3cf51f5ce86dfd4bb96539005f17edba3`
  - `repotool`: sha256 `8c40b7d1fa4524cdc6a5091cf4a590653b4683ef293ce926d0c668b2665f9184`
  - `hostmem`: sha256 `9e94dbee7c1500405cb1748080ff939534a166f9a6ea149007cd5e19fd1ca4e2`
- **Peers (local SSD):**
  - `Ollama 0.40.22`: sha256 `b832300874dd6fa293feffe4c876266e7a3b01e403368bc2b1c4c7d58c0717e9` (tags `q05`, `q15`, `p3m-local`)
  - `llama.cpp v1.1.1` (`1579b02`): sha256 `9c2c81eb12125e2001ab90a431cc9b7ca16dbaa45bcda3e398cd342759f74834`
- **Checkpoints (local internal NVMe SSD):**
  - `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` (491,400,064 B): sha256 `1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32`
  - `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (1,117,320,768 B): sha256 `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046`
  - `Phi-3-mini-4k-instruct-q4.gguf` (2,393,231,072 B): sha256 `8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef`
- **Fit checks & 1-token preflight (all 9 `(model, engine)` pairs passed before registration):**
  - `0.5B`: `decode path: cpu (int4) [int4 layout: row4-only (down, embed, gate/up, lm_head, qkv)]`, `weights 0.33 GiB, KV 0.05 GiB, budget 3.57 GiB`
  - `1.5B`: `decode path: cpu (int4) [int4 layout: row4-only (down, gate/up, qkv)]`, `weights 1.12 GiB, KV 0.11 GiB, budget 3.60 GiB`
  - `phi3-mini`: `decode path: cpu (q4k)`, `weights 2.29 GiB, KV 0.75 GiB, budget 4.62 GiB`
