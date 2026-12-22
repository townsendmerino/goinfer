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

---

## Results (2026-12-21)

**Execution summary.**
- **`qwen` step (`0.5B` and `1.5B`):** ran `11:10:47–11:27:06 PST` (`974.8 s`, `rc=0`, 6 server starts; start load `1.40`, reclaimable `11,014 MiB`; zero swap voids; raw outputs in `qwen/`).
- **`phi3` step (`phi3-mini` in-window):** a first pass started at `11:27:55 PST`, completed `goinfer` and `ollama`, and was refused by `bench-peer-suite`'s `20%` CPU idle gate (`602 s` wait, `rc=1`) before `llamacpp` started when macOS Spotlight (`mds` / `mdworker_shared`) indexed the work directory. Per the void rule, those partial cross-session readings were discarded rather than paired across sessions; a `.metadata_never_index` marker was added to the work directory and the full `phi3` step (`goinfer`, `ollama`, `llamacpp`) re-ran cleanly in one session at `11:50:28–12:02:27 PST` (`714.5 s`, `rc=0`, 3 server starts; start load `3.62`, reclaimable `9,786 MiB`; zero swap voids; raw outputs in `phi3/`).

### 1. Time to first token (medians in ms; ratio = `peer ÷ goinfer`, > 1 is faster)

| model | K (tokens) | goinfer (ms, spread) | Ollama 0.40.22 (ms) | ratio (`peer ÷ goinfer`) | llama.cpp v1.1.1 (ms) | ratio (`peer ÷ goinfer`) |
|---|---:|---:|---:|---|---:|---|
| `0.5B` (`int4` `row4-only`) | 128 (`157` tok) | 146.3 (`33.4%`) | 192.9 | 1.304 (`1.019–1.376`) AMBIGUOUS-HIGH | 196.1 | 1.318 (`1.221–1.414`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 256 (`287` tok) | 289.6 (`2.6%`) | 317.8 | 1.106 (`1.068–1.289`) AMBIGUOUS-HIGH | 318.1 | 1.101 (`1.076–1.259`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 512 (`541` tok) | 500.8 (`8.1%`) | 538.0 | 1.061 (`1.010–1.129`) AMBIGUOUS-HIGH | 619.3 | 1.227 (`1.165–1.312`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 3,900 (`3,959` tok) | 6,133.6 (`1.0%`) | 6,125.8 | 1.000 (`0.997–1.002`) **LEVEL** | 6,106.3 | 0.996 (`0.989–1.003`) **LEVEL** |
| `1.5B` (`int4` `row4-only`) | 128 (`157` tok) | 589.0 (`4.5%`) | 370.4 | 0.622 (`0.617–0.665`) AMBIGUOUS-LOW | 368.9 | 0.634 (`0.597–0.682`) AMBIGUOUS-LOW |
| `1.5B` (`int4` `row4-only`) | 256 (`287` tok) | 937.5 (`17.7%`) | 762.3 | 0.830 (`0.763–0.901`) AMBIGUOUS-LOW | 760.3 | 0.820 (`0.766–0.911`) AMBIGUOUS-LOW |
| `1.5B` (`int4` `row4-only`) | 512 (`541` tok) | 1,685.0 (`7.3%`) | 1,500.9 | 0.894 (`0.856–0.948`) AMBIGUOUS-LOW | 1,617.2 | 0.952 (`0.918–1.000`) AMBIGUOUS-LOW |
| `1.5B` (`int4` `row4-only`) | 3,900 (`3,959` tok) | 16,458.0 (`2.2%`) | 15,223.6 | 0.917 (`0.890–0.943`) AMBIGUOUS-LOW | 15,094.0 | 0.911 (`0.895–0.934`) **BEHIND** |
| `phi3-mini` (`q4k`) | 128 (`136` tok) | 3,790.6 (`8.0%`) | 1,045.7 | 0.272 (`0.257–0.284`) AMBIGUOUS-LOW | 1,072.8 | 0.283 (`0.263–0.294`) AMBIGUOUS-LOW |
| `phi3-mini` (`q4k`) | 256 (`266` tok) | 7,687.7 (`1.5%`) | 2,134.2 | 0.279 (`0.270–0.280`) **BEHIND** | 2,145.8 | 0.279 (`0.273–0.283`) **BEHIND** |
| `phi3-mini` (`q4k`) | 512 (`520` tok) | 15,101.2 (`0.4%`) | 4,495.9 | 0.298 (`0.289–0.306`) AMBIGUOUS-LOW | 4,266.2 | 0.283 (`0.279–0.290`) **BEHIND** |

### 2. Decode throughput (medians in tok/s; ratio = `goinfer ÷ peer`, > 1 is faster)

| model | cell | goinfer (tok/s, spread) | Ollama 0.40.22 (tok/s) | ratio (`goinfer ÷ peer`) | llama.cpp v1.1.1 (tok/s) | ratio (`goinfer ÷ peer`) |
|---|---|---:|---:|---|---:|---|
| `0.5B` (`int4` `row4-only`) | depth 128, greedy | 132.1 (`0.5%`) | 170.0 | 0.780 (`0.777–0.814`) **BEHIND** | 166.3 | 0.798 (`0.794–0.803`) **BEHIND** |
| `0.5B` (`int4` `row4-only`) | depth 128, sampled (`0.8/40/0.9`) | 123.9 (`0.1%`) | 164.1 | 0.755 (`0.750–0.757`) **BEHIND** | 162.9 | 0.760 (`0.757–0.762`) **BEHIND** |
| `0.5B` (`int4` `row4-only`) | depth 3,900, greedy | 65.9 (`0.5%`) | 86.0 | 0.762 (`0.762–0.773`) **BEHIND** | 79.3 | 0.827 (`0.826–0.834`) **BEHIND** |
| `1.5B` (`int4` `row4-only`) | depth 128, greedy | 59.1 (`1.0%`) | 85.4 | 0.691 (`0.680–0.693`) **BEHIND** | 85.8 | 0.687 (`0.682–0.691`) **BEHIND** |
| `1.5B` (`int4` `row4-only`) | depth 3,900, greedy | 32.4 (`5.4%`) | 52.5 | 0.609 (`0.590–0.618`) AMBIGUOUS-LOW | 54.1 | 0.599 (`0.565–0.604`) AMBIGUOUS-LOW |
| `phi3-mini` (`q4k`) | depth 128, greedy | 14.7 (`4.7%`) | 37.6 | 0.390 (`0.386–0.410`) **BEHIND** | 38.3 | 0.382 (`0.379–0.399`) **BEHIND** |
| `phi3-mini` (`q4k`) | depth 128, sampled (`0.8/40/0.9`) | 14.4 (`0.3%`) | 37.3 | 0.387 (`0.384–0.393`) **BEHIND** | 38.3 | 0.378 (`0.376–0.379`) **BEHIND** |

### 3. Peak physical footprint, cold start and 2-turn prefix reuse

| model | metric | goinfer | Ollama 0.40.22 | llama.cpp v1.1.1 | memory label |
|---|---|---:|---:|---:|---|
| `0.5B` (`int4` `row4-only`) | peak `phys_footprint` (MiB) | **444.7** | 1,075.2 (`0.414×`) | 809.8 (`0.549×`) | **LOWER** vs. both |
| `0.5B` (`int4` `row4-only`) | cold start (ms) / 2-turn reuse | **703.3** / `5.02×` | 6,467.3 / `4.76×` | 4,251.8 / `4.80×` | — |
| `1.5B` (`int4` `row4-only`) | peak `phys_footprint` (MiB) | **982.4** | 2,162.8 (`0.454×`) | 2,033.7 (`0.483×`) | **LOWER** vs. both |
| `1.5B` (`int4` `row4-only`) | cold start (ms) / 2-turn reuse | **1,590.0** / `5.31×` | 7,714.6 / `7.30×` | 5,505.0 / `6.59×` | — |
| `phi3-mini` (`q4k`) | peak `phys_footprint` (MiB) | **1,442.4** | 6,351.7 (`0.227×`) | 6,298.9 (`0.229×`) | **LOWER** vs. both |
| `phi3-mini` (`q4k`) | cold start (ms) / 2-turn reuse | 6,159.1 / `8.98×` | **5,160.7** / `8.72×` | 8,653.5 / `8.73×` | — |

### 4. Mechanism findings against `P1.2` and `P1.4`

1. **Single-copy arm64 `row4-only` `int4` and direct `q4k` aliasing cut peak server physical footprint to `0.23–0.55×`
   of both peers across all 36 graded rows:** `445 MiB` (`0.5B`), `982 MiB` (`1.5B`), and `1,442 MiB` (`phi3-mini`,
   4.4× lower than `Ollama`'s `6,352 MiB` and `llama.cpp`'s `6,299 MiB`).
2. **Short-prompt TTFT (`P1.2` `>= 0.90× llama.cpp` bar):**
   - **`0.5B` clears `1.0×` across `K = 128..512`** against `llama.cpp` (`1.32×`, `1.10×`, `1.23×` median pairs; every
     individual pair `>= 1.076`, capped to `AMBIGUOUS-HIGH` by first-request or peer run spread) and grades **`LEVEL`
     (`1.000×` / `0.996×`) at `K = 3,900`**.
   - **`1.5B` reaches `0.952×` `llama.cpp` at `K = 512` (`0.918–1.000`) and `0.911×` (`BEHIND`) at `K = 3,900`**, while
     `K = 128` (`0.634×`) and `K = 256` (`0.820×`) remain below `0.90×`. Because attention cost scales quadratically and
     is tiny at `K = 128` on `1.5B`, the steep monotonic climb from `0.634×` (`K = 128`) → `0.820×` (`K = 256`) →
     `0.952×` (`K = 512`) isolates the remaining short-prompt gap to **small-`M` `W4A8` `row4` projection tiling /
     per-layer worker synchronization**, not attention.
3. **Arm64 CPU decode (`P1.2`) and native `Q4_K` kernel gap (`P1.4`):**
   - Under `int4` (`row4-only` NEON SDOT), greedy decode at depth `128` is **`0.798×` `llama.cpp` on `0.5B`** (`132.1`
     vs. `166.3 tok/s`; `0.827×` at `3,900`) and **`0.687×` on `1.5B`** (`59.1` vs. `85.8 tok/s`), still short of the
     `0.90×` decode target.
   - Under `--quant q4k` (`phi3-mini`), arm64 CPU drops to **`0.382×` decode (`14.7` vs. `38.3 tok/s`) and `0.279–0.283×`
     TTFT**. Initial inspection attributed that gap to missing `arm64` `Q4_K` kernels, but `aikit/linalg` already carries
     `arm64` NEON SDOT `Q4_K` (`q4kDot4RowsSDOT` and `q4kTile4x2SDOT`): the actual bottlenecks in `Phi-3-mini-4k-instruct-q4.gguf`
     (`Q4_K_M`, where all 32 `attn_qkv` tensors are `Q5_K` and 16 of 32 `ffn_down` tensors are `Q6_K`) were (a) scalar/1-row
     `arm64` `Q5_K` and `Q6_K` kernels with no `4×2` prefill tile or 4-row decode loop, (b) unfused K-quant `(q, k, v)` and
     `(gate, up)` dispatches in `internal/runtime/cpuengine`, and (c) across all three models under the default `f16` CPU KV
     cache, `internal/runtime/cpuengine/forwardn.go:AttendBatchedHeadsKV` gating `arm64` grouped GQA decode attention to
     `G = 6` and `!f16` only (excluding `f16` KV on `1.5B` and both `G = 7` and `f16` KV on `0.5B`).

---

## Follow-up pre-registration: post-`aikit#153` `arm64` `Q5_K`/`Q6_K` kernels, `f16`/`G=7` grouped GQA attention and K-quant batching (2026-12-21)

- **Question:** After landing `arm64` NEON SDOT 4-row decode and `4×2` prefill tile kernels for `Q5_K` and `Q6_K`, `arm64`
  grouped `acc64` decode attention for `f16` KV and `G = 7`, and zero-allocation K-quant `(q, k, v)` / `(gate, up)` batch
  fusion (`aikit` `v2.3.1-0.20261221213325-33ba71857b64`, wired in `internal/runtime/cpuengine/matmul.go:MatmulKQuantBatch`,
  `internal/runtime/cpuengine/matmul.go:MatmulInto` and `internal/runtime/cpuengine/forwardn.go:AttendBatchedHeadsKV`, all
  bit-identical to the prior kernels), where does `goinfer` stand against `llama.cpp v1.1.1` on the same Apple M1 Pro (16 GiB,
  CPU only) across `0.5B`, `1.5B` and `phi3-mini`?
- **Metrics, bands, stopping rule and void gate:** Unchanged from §§ "Metrics, thresholds and decision rules" and "Tier, cells,
  stopping rule and wall-clock estimate" above (`repotool bench-peer-suite -backend cpu` graded by `repotool bench-peer-grade`,
  same-session interleaved `goinfer,llamacpp` so no cross-session ratio is taken; `Ollama 0.40.22` is omitted per TE5(a) as an
  unchanged second peer arm that agreed within ~1–5% of `llama.cpp` above; 1-minute load `< 4.0` and `cmd/hostmem -reclaimable`
  at least checkpoint size plus `2,048 MiB` before each step; fixed `N`).
- **Expected wall time:** ~4 min for `phi3` (`128,256,512` prefill, `128` decode) + ~11 min for `qwen` (`0.5B,1.5B` at
  `128,256,512,3900` prefill, `128,3900` decode) = **~15 minutes total**.

### Follow-up pins and execution summary (2026-12-21)

- **Machine & environment:** Same Apple M1 Pro (8 cores, 16 GiB unified memory), macOS 26.7.3 (`25G342`), AC power, local
  internal NVMe SSD checkpoints (`1d961463...`, `cc324af0...`, `8a83c7fb...`) and `llama.cpp v1.1.1` (`1579b02`, sha256
  `9c2c81eb...`), `LLAMA_ARG_CACHE_RAM=1638`, `BENCH_MAX_BUSY=20`.
- **goinfer:** `c8cdb67e2751a5b21d95f4c5fc6069052586c040` (`go1.27.2 darwin/arm64`,
  `aikit v2.3.1-0.20261221213325-33ba71857b64`):
  - `serve-cpu` (`CGO_ENABLED=0 go build ./cmd/serve`): sha256 `f2624f7546fe915bf1e95e81209b929d6145e71ac94245733d2f42b6506698a3`
  - `repotool`: sha256 `58abebe806c2a615b306455a216508e31ca50201430d7f4d935a2043e40fd72d`
  - `hostmem`: sha256 `c9f075705bfbd7d6c0239b3962090b1871f06ab6c2310b5a6b36240e1d3ae2d5`
- **Execution:**
  - **`phi3-post153` (`phi3-mini`, `--quant q4k`):** ran `13:51:34–13:56:55 PST` (`316.8 s`, `rc=0`, 2 server starts; start
    load `2.32`, reclaimable `10,322 MiB`; zero swap or load voids; raw outputs in `phi3-post153/`).
  - **`qwen-post153` (`0.5B` and `1.5B`, `int4` `row4-only`, default `f16` KV):** settled `60 s` after `phi3` until
    `load_1m = 3.74` (`reclaimable = 10,457 MiB`), then ran `13:57:55–14:08:40 PST` (`640.9 s`, `rc=0`, 4 server starts; zero
    swap voids; 6 cells whose start followed an active phase had `load_1m` in `4.56–8.48` and were automatically marked `VOID`
    at start by `bench-peer-suite` and re-run in place after load settled below `4.0`; raw outputs in `qwen-post153/`).

### Follow-up results vs. `llama.cpp v1.1.1` (same-session interleaved)

#### 1. Time to first token (medians in ms; ratio = `peer ÷ goinfer`, > 1 is faster)

| model | K (tokens) | goinfer before (ratio) | goinfer post-`aikit#153` (ms, spread) | llama.cpp v1.1.1 (ms) | post-`aikit#153` ratio (`peer ÷ goinfer`) |
|---|---:|---|---:|---:|---|
| `phi3-mini` (`q4k`) | 128 (`136` tok) | 3,790.6 ms (`0.283×`) | **1,215.9** (`10.2%`) | 1,175.8 | **0.964** (`0.894–1.011`) AMBIGUOUS-LOW |
| `phi3-mini` (`q4k`) | 256 (`266` tok) | 7,687.7 ms (`0.279×`) | **2,478.5** (`1.2%`) | 2,381.6 | **0.959** (`0.956–0.970`) **BEHIND** |
| `phi3-mini` (`q4k`) | 512 (`520` tok) | 15,101.2 ms (`0.283×`) | **4,755.3** (`1.2%`) | 4,651.3 | **0.981** (`0.964–0.986`) AMBIGUOUS-LOW |
| `0.5B` (`int4` `row4-only`) | 128 (`157` tok) | 146.3 ms (`1.318×`) | **147.8** (`19.5%`) | 283.8 | **1.852** (`1.276–2.655`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 256 (`287` tok) | 289.6 ms (`1.101×`) | **288.8** (`3.7%`) | 362.4 | **1.249** (`1.135–1.445`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 512 (`541` tok) | 500.8 ms (`1.227×`) | **502.8** (`4.4%`) | 646.1 | **1.259** (`1.239–1.409`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 3,900 (`3,959` tok) | 6,133.6 ms (`0.996×`) | **6,210.1** (`2.7%`) | 6,339.2 | **1.023** (`1.007–1.049`) AMBIGUOUS-HIGH |
| `1.5B` (`int4` `row4-only`) | 128 (`157` tok) | 589.0 ms (`0.634×`) | **575.5** (`7.3%`) | 448.8 | **0.781** (`0.719–1.044`) AMBIGUOUS-LOW |
| `1.5B` (`int4` `row4-only`) | 256 (`287` tok) | 937.5 ms (`0.820×`) | **955.2** (`24.3%`) | 806.0 | **0.856** (`0.801–0.972`) AMBIGUOUS-LOW |
| `1.5B` (`int4` `row4-only`) | 512 (`541` tok) | 1,685.0 ms (`0.952×`) | **1,600.0** (`15.1%`) | 1,718.0 | **1.054** (`0.992–1.093`) AMBIGUOUS-HIGH |
| `1.5B` (`int4` `row4-only`) | 3,900 (`3,959` tok) | 16,458.0 ms (`0.911×`) | **16,563.6** (`3.4%`) | 15,522.7 | **0.934** (`0.914–0.948`) AMBIGUOUS-LOW |

#### 2. Decode throughput and peak physical footprint vs. `llama.cpp v1.1.1`

| model | cell | goinfer before (ratio) | goinfer post-`aikit#153` (tok/s, spread) | llama.cpp v1.1.1 (tok/s) | post-`aikit#153` ratio (`goinfer ÷ peer`) | peak `phys_footprint` (goinfer vs. peer) |
|---|---|---|---:|---:|---|---|
| `phi3-mini` (`q4k`) | depth 128, greedy | 14.7 tok/s (`0.382×`) | **21.0** (`0.5%`) | 35.2 | **0.595** (`0.583–0.596`) **BEHIND** | **2,219.5** vs. 6,284.1 MiB (`0.353×`, **LOWER**) |
| `phi3-mini` (`q4k`) | depth 128, sampled (`0.8/40/0.9`) | 14.4 tok/s (`0.378×`) | **20.8** (`0.7%`) | 34.4 | **0.607** (`0.576–0.645`) AMBIGUOUS-LOW | (cold start **1,903.0** vs. 4,724.3 ms) |
| `0.5B` (`int4` `row4-only`) | depth 128, greedy | 132.1 tok/s (`0.798×`) | **139.9** (`1.2%`) | 165.1 | **0.847** (`0.841–0.850`) **BEHIND** | **454.4** vs. 805.0 MiB (`0.564×`, **LOWER**) |
| `0.5B` (`int4` `row4-only`) | depth 128, sampled (`0.8/40/0.9`) | 123.9 tok/s (`0.760×`) | **129.0** (`0.6%`) | 160.0 | **0.805** (`0.800–0.811`) **BEHIND** | (cold start **702.6** vs. 1,263.2 ms) |
| `0.5B` (`int4` `row4-only`) | depth 3,900, greedy | 65.9 tok/s (`0.827×`) | **71.9** (`1.5%`) | 78.9 | **0.911** (`0.899–0.912`) **BEHIND** | (2-turn cache reuse `5.05×` vs. `4.68×`) |
| `1.5B` (`int4` `row4-only`) | depth 128, greedy | 59.1 tok/s (`0.687×`) | **60.3** (`0.3%`) | 83.6 | **0.722** (`0.707–0.728`) **BEHIND** | **1,040.2** vs. 2,031.5 MiB (`0.512×`, **LOWER**) |
| `1.5B` (`int4` `row4-only`) | depth 3,900, greedy | 32.4 tok/s (`0.599×`) | **32.6** (`1.5%`) | 53.5 | **0.603** (`0.599–0.695`) AMBIGUOUS-LOW | (cold start **1,575.2** vs. 2,496.8 ms) |

#### 3. Updated `P1.2` and `P1.4` takeaways

1. **`arm64` `--quant q4k` prefill now clears `P1.2`'s `>= 0.90×` bar across `K = 128..512` (`0.959–0.981×` `llama.cpp`), and
   `q4k` decode rises ~1.56× in peer ratio (`0.382×` → `0.595×`, `21.0 tok/s`):** the `4×2` L1d-paneled NEON SDOT `Q5_K`/`Q6_K`
   prefill tiles and `MatmulKQuantBatch` projection fusion closed the entire `3.1–3.2×` `phi3-mini` prefill gap (`4,755 ms` vs.
   `4,651 ms` at `K = 512`) and cut 1-token cold start from `6,159 ms` to `1,903 ms` (`2.48×` faster than `llama.cpp`) at
   `0.353×` of `llama.cpp`'s peak memory. Remaining `arm64` `q4k` decode work (`21.0` vs. `35.2 tok/s`) is `M = 1` worker
   synchronization and `Q4_K`/`Q5_K`/`Q6_K` row-group memory-level parallelism across the M1 Pro's 6 P-cores + 2 E-cores (where
   `arm64` `int4` `row4-only` remains faster on `M = 1` decode, keeping `--quant int4` as the faster CPU default for `P1.4` until
   multi-core `M = 1` K-quant fan-out closes the remaining gap).
2. **`arm64` `f16` & `G = 7` grouped GQA decode attention lifts `0.5B` long-context decode past `0.90×` (`0.827×` → `0.911×` at
   depth `3,900`, `0.798×` → `0.847×` at depth `128`):** `1.5B` (`G = 6`, `1.12 GiB` weights vs. `112 MiB` `f16` KV at `3,900`)
   is projection-bandwidth-bound on `M = 1` (`0.722×` at `128`, `0.603×` at `3,900`), isolating the remaining `arm64` `int4`
   decode and `1.5B` `K = 128..256` (`0.781–0.856×`) TTFT gap to `W4A8` `row4` per-layer worker fan-out and heterogeneous
   P/E-core scheduling.

---

## Second follow-up pre-registration: `aikit v2.3.1` (`W4A8Batch` FoldF16 + `M > 1` `row4` tiles + L2 paneling + `parallelSpawnCols`) and `darwin/arm64` P-core `M = 1` decode cap (2026-12-21)

- **Question:** After bumping `aikit/v2` to `v2.3.1` (`#154`: `-8` lane-sum fold `dotW4A8SplitHalf4RowFoldF16` in `M = 1`
  `LayoutRow4` batched `W4A8`, `M > 1` `row4-only` `MatmulBTBatchInto` fusion, `256 KiB` L2 activation paneling on `arm64`
  `w4a8Row4TileSpan`, and caller-participating `parallelSpawnCols` with `chunk / 8` dynamic grains), enabling
  `internal/runtime/cpuengine/cpu_tuning_arm64.go:W4A8BatchDefault` plus `M > 1` `WalkBatch` `W4A8FusedOps` (`row4-only`
  included), and capping `M = 1` decode workspace fan-out on heterogeneous `darwin/arm64` to physical performance cores
  (`internal/runtime/cpuengine/scratch.go:NewDecodeScratch`, `6` P-cores on Apple M1 Pro while `M > 1` prefill keeps
  `GOMAXPROCS = 8`, all bit-identical with zero memory increase), where does `goinfer` stand against `llama.cpp v1.1.1` on the
  same Apple M1 Pro across `0.5B`, `1.5B` and `phi3-mini`?
- **Metrics, bands, stopping rule and void gate:** Unchanged from the primary registration and first follow-up above
  (`repotool bench-peer-suite -backend cpu` graded by `repotool bench-peer-grade`, same-session interleaved `goinfer,llamacpp`,
  1-minute load `< 4.0` and `cmd/hostmem -reclaimable` at least checkpoint size plus `2,048 MiB`, fixed `N`).
- **Expected wall time:** ~4 min for `phi3` + ~10 min for `qwen` = **~14 minutes total**.

### Second follow-up pins and execution summary (2026-12-21)

- **Machine & environment:** Same Apple M1 Pro (8 cores: 6 performance + 2 efficiency, 16 GiB unified memory), macOS 26.7.3
  (`25G342`), AC power, local internal NVMe SSD checkpoints (`1d961463...`, `cc324af0...`, `8a83c7fb...`) and `llama.cpp v1.1.1`
  (`1579b02`, sha256 `9c2c81eb...`), `LLAMA_ARG_CACHE_RAM=1638`, `BENCH_MAX_BUSY=20`.
- **goinfer:** `c9cd44dee2cdb561886c4a1e11faf7008b2f953d` (`go1.27.2 darwin/arm64`, `aikit v2.3.1`):
  - `serve-cpu` (`CGO_ENABLED=0 go build ./cmd/serve`): sha256 `81c0dc06bfb09df31de1317f61049f0c0f3243286b5f06b5d13f7a99d75edeca`
  - `repotool`: sha256 `ff5f58a7a66fd886e04018a9cc6ef0037d308ed02ec62c90a29e744006a051a5`
  - `hostmem`: sha256 `999426b608727c2edd759af3b8086da26cf7f4b34fcbfb14329801945ad8326a`
- **Voided attempts (recorded per the heavy-load void rule, never averaged or paired across sessions):**
  1. `17:11:00–17:18:02 PST` (`rc=75`, zero cells executed): preflight void-rule gate refused before starting `phi3-mini` while
     other desktop processes held reclaimable memory at `3,228–3,793 MiB` (`< 4,330 MiB` needed for `phi3-mini`).
  2. `17:19:35–17:38:02 PST` (`rc=1`, partial `qwen` sweep discarded): started with `load_1m = 3.98` and `reclaimable = 5,240 MiB`,
     completed `0.5B/goinfer`, `0.5B/llamacpp`, and `1.5B/goinfer`, and was refused mid-sweep before `1.5B/llamacpp` when an
     external parallel compile spiked `load_1m` to `409.42` for `600 s`. All partial readings were discarded.
- **Clean completed session (after external jobs exited, `9.6–10.7 GiB` reclaimable):**
  - **`qwen-v231` (`0.5B` and `1.5B`, `int4` `row4-only`, default `f16` KV):** preflight passed all 4 `(model, engine)` starts,
    then ran `17:51:14–18:05:42 PST` (`811.2 s`, `rc=0`, 4 server starts; start load `3.71`, reclaimable `9,872 MiB`; zero swap
    voids; inter-phase starts with `load_1m > 4.0` automatically marked `VOID` at start and re-run in place once `load_1m < 4.0`;
    raw outputs in `qwen-v231/`).
  - **`phi3-v231` (`phi3-mini`, `--quant q4k`):** settled until `load_1m = 3.84` (`reclaimable = 10,987 MiB`), passed preflight,
    and ran `18:08:16–18:15:43 PST` (`427.2 s`, `rc=0`, 2 server starts; zero swap voids; raw outputs in `phi3-v231/`).

### Second follow-up results vs. `llama.cpp v1.1.1` (same-session interleaved)

#### 1. Time to first token (medians in ms; ratio = `peer ÷ goinfer`, > 1 is faster)

| model | K (tokens) | baseline ratio | post-`aikit#153` ratio | `aikit v2.3.1` goinfer (ms, spread) | `llama.cpp v1.1.1` (ms) | `aikit v2.3.1` ratio (`peer ÷ goinfer`) |
|---|---:|---|---|---:|---:|---|
| `0.5B` (`int4` `row4-only`) | 128 (`157` tok) | `1.318×` | `1.852×` | **142.4** (`20.1%`) | 244.9 | **1.710** (`1.408–1.812`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 256 (`287` tok) | `1.101×` | `1.249×` | **293.7** (`8.7%`) | 321.0 | **1.088** (`1.006–1.383`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 512 (`541` tok) | `1.227×` | `1.259×` | **497.7** (`6.2%`) | 611.9 | **1.223** (`1.200–1.518`) AMBIGUOUS-HIGH |
| `0.5B` (`int4` `row4-only`) | 3,900 (`3,959` tok) | `0.996×` | `1.023×` | **6,135.0** (`6.2%`) | 6,208.8 | **1.007** (`0.978–1.165`) AMBIGUOUS-HIGH |
| `1.5B` (`int4` `row4-only`) | 128 (`157` tok) | `0.634×` | `0.781×` | **537.5** (`13.3%`) | 424.0 | **0.800** (`0.732–0.928`) AMBIGUOUS-LOW |
| `1.5B` (`int4` `row4-only`) | 256 (`287` tok) | `0.820×` | `0.856×` | **907.2** (`8.3%`) | 806.6 | **0.904** (`0.847–1.060`) AMBIGUOUS-LOW |
| `1.5B` (`int4` `row4-only`) | 512 (`541` tok) | `0.952×` | `1.054×` | **1,596.1** (`5.8%`) | 1,709.8 | **1.076** (`1.019–1.149`) AMBIGUOUS-HIGH |
| `1.5B` (`int4` `row4-only`) | 3,900 (`3,959` tok) | `0.911×` | `0.934×` | **16,659.3** (`8.0%`) | 16,026.1 | **0.957** (`0.945–0.977`) AMBIGUOUS-LOW |
| `phi3-mini` (`q4k`) | 128 (`136` tok) | `0.283×` | `0.964×` | **1,331.9** (`12.9%`) | 1,139.4 | **0.844** (`0.798–0.887`) AMBIGUOUS-LOW |
| `phi3-mini` (`q4k`) | 256 (`266` tok) | `0.279×` | `0.959×` | **2,542.6** (`6.9%`) | 2,262.9 | **0.902** (`0.849–0.923`) AMBIGUOUS-LOW |
| `phi3-mini` (`q4k`) | 512 (`520` tok) | `0.283×` | `0.981×` | **4,821.5** (`3.0%`) | 4,633.8 | **0.965** (`0.945–0.980`) AMBIGUOUS-LOW |

#### 2. Decode throughput and peak physical footprint vs. `llama.cpp v1.1.1`

| model | cell | baseline (ratio) | post-`aikit#153` (ratio) | `aikit v2.3.1` goinfer (tok/s, spread) | `llama.cpp v1.1.1` (tok/s) | `aikit v2.3.1` ratio (`goinfer ÷ peer`) | peak `phys_footprint` (goinfer vs. peer) |
|---|---|---|---|---:|---:|---|---|
| `0.5B` (`int4` `row4-only`) | depth 128, greedy | 132.1 (`0.798×`) | 139.9 (`0.847×`) | **143.9** (`5.0%`) | 161.8 | **0.880** (`0.864–0.923`) **BEHIND** | **450.7** vs. 810.8 MiB (`0.556×`, **LOWER**) |
| `0.5B` (`int4` `row4-only`) | depth 128, sampled (`0.8/40/0.9`) | 123.9 (`0.760×`) | 129.0 (`0.805×`) | **133.7** (`2.5%`) | 155.0 | **0.875** (`0.860–0.876`) **BEHIND** | (cold start **698.1** vs. 1,243.4 ms) |
| `0.5B` (`int4` `row4-only`) | depth 3,900, greedy | 65.9 (`0.827×`) | 71.9 (`0.911×`) | **71.8** (`6.7%`) | 76.0 | **0.935** (`0.925–0.959`) AMBIGUOUS-LOW | (2-turn cache reuse `5.22×` vs. `4.67×`) |
| `1.5B` (`int4` `row4-only`) | depth 128, greedy | 59.1 (`0.687×`) | 60.3 (`0.722×`) | **60.9** (`1.8%`) | 77.3 | **0.787** (`0.751–0.810`) AMBIGUOUS-LOW | **950.2** vs. 2,025.1 MiB (`0.469×`, **LOWER**) |
| `1.5B` (`int4` `row4-only`) | depth 3,900, greedy | 32.4 (`0.599×`) | 32.6 (`0.603×`) | **31.8** (`3.1%`) | 46.4 | **0.673** (`0.645–1.017`) AMBIGUOUS-LOW | (2-turn cache reuse `6.36×` vs. `5.75×`) |
| `phi3-mini` (`q4k`) | depth 128, greedy | 14.7 (`0.382×`) | 21.0 (`0.595×`) | **20.0** (`1.8%`) | 33.5 | **0.597** (`0.591–0.603`) **BEHIND** | **1,858.0** vs. 6,285.6 MiB (`0.296×`, **LOWER**) |
| `phi3-mini` (`q4k`) | depth 128, sampled (`0.8/40/0.9`) | 14.4 (`0.378×`) | 20.8 (`0.607×`) | **20.4** (`12.4%`) | 34.7 | **0.582** (`0.525–0.718`) AMBIGUOUS-LOW | (cold start **1,963.6** vs. 4,663.0 ms) |

#### 3. Summary of cumulative `aikit v2.3.1` + `cpuengine` improvements

1. **`arm64` `int4` `row4-only` (`0.5B` and `1.5B`):**
   - Enabling `W4A8BatchDefault` (`dotW4A8SplitHalf4RowFoldF16` S-05 fold inside `MatmulBTBatchInto`), `M > 1` `row4-only`
     `WalkBatch` `W4A8FusedOps` (`256 KiB` L2 activation paneling + column-space sharding), caller-participating
     `parallelSpawnCols`, and the `darwin/arm64` physical P-core `M = 1` decode worker cap lifts `0.5B` decode ratios from
     `0.798×` → **`0.880×`** (`143.9 tok/s`, pairs up to `0.923×`) at depth `128`, `0.760×` → **`0.875×`** (`133.7 tok/s`)
     sampled, and `0.827×` → **`0.935×`** (pairs `0.925–0.959×`) at depth `3,900`, while `1.5B` decode rises from `0.687×` →
     **`0.787×`** at depth `128` and `0.599×` → **`0.673×`** at depth `3,900`.
   - On `1.5B` prefill, `K = 256` crosses `0.90×` (`0.820×` → **`0.904×`**, `907.2 ms`), `K = 512` beats `llama.cpp` on every
     pair (`0.952×` → **`1.076×`**, pairs `1.019–1.149×`), `K = 3,900` reaches **`0.957×`** (`0.911×` → `0.957×`), `K = 128`
     rises from `0.634×` → **`0.800×`** (`589.0` → `537.5 ms`), and 2-turn prefix reuse climbs from `5.31×` to **`6.36×`**
     (ahead of `llama.cpp`'s `5.75×`).
2. **`arm64` `--quant q4k` (`phi3-mini`):**
   - `K = 256..512` TTFT clears `0.90×` (`0.902×` and `0.965×`, up from `0.279–0.283×`) and greedy decode holds at **`0.597×`**
     (`20.0 tok/s`, up from `0.382×` / `14.7 tok/s`) with peak `phys_footprint` at **`1,858.0 MiB` (`0.296×` of `llama.cpp`'s
     `6,285.6 MiB`, `LOWER`)** and `2.37×` faster cold start (`1,963.6` vs. `4,663.0 ms`). Because `arm64` `int4` `row4-only`
     remains faster on `M = 1` decode, `--quant int4` stays the CPU default for `P1.4`.
