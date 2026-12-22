# Competitor gap analysis and overnight execution plan (2026-12-17)

> **Status: dated product analysis, recorded decisions, and overnight execution plan.** Baseline: `v0.27.0`
> ([`CHANGELOG.md`](../CHANGELOG.md), 2026-12-12) plus unreleased changes on `main` through 2026-12-16
> (`changelog.d/`); roadmap annotations in §4 updated through 2026-12-20. Current capabilities and measured peer
> standings stay owned by [`benchmarks.md`](benchmarks.md), [`capability-matrix.md`](capability-matrix.md),
> [`hardware-matrix.md`](hardware-matrix.md), and [`tool-call-coverage.md`](tool-call-coverage.md).

---

## 1. Product wedge and competitor landscape

goinfer targets in-process open-weight LLM inference for Go (`CGO_ENABLED=0`) and zero-dependency single-file local
binaries ([`README.md`](../README.md), [`positioning.md`](positioning.md)), backed by cgo-free GPU drivers (CUDA and
Metal), bit-identical or fidelity-gated fast paths, reference-forward parity gates across 71 model families,
schema-guaranteed Go struct output with per-field confidence, and bigger-than-VRAM MoE expert caching.

Prospective adopters evaluate goinfer against three distinct peer classes depending on the job:

| Adopter segment | Primary peers | Where goinfer leads today | Where goinfer trails today |
|---|---|---|---|
| **1. Embeddable Go library** *(in-process Go services, CLIs, RAG and extraction pipelines)* | `hybridgroup/yzma`, `dianlight/gollama.cpp`, `go-skynet/go-llama.cpp` (cgo/FFI `llama.cpp`), `goccy/go-llama` (WASM-to-Go `llama.cpp`), sidecar + OpenAI Go SDK | `CGO_ENABLED=0` cross-compile with multi-threaded SIMD and CUDA/Metal GPUs (`goccy/go-llama` is single-threaded, CPU-only, GGUF-only); native `constrain.GrammarFromStruct` and `CaptureConfidence`; GGUF, safetensors, GPTQ, and AWQ loaders; avoids the native-library build/load failures that accounted for 43% of user-filed issues across seven Go inference trackers ([`demand-evidence-2026-10-01.md`](demand-evidence-2026-10-01.md)) | Pre-1.0 (`v0.27.0`); zero-value `decoder.Options{}` loads slow `f32` weights and `f32` KV rather than CLI defaults; bare `go get` of the root module path fetches no root Go package; incomplete JSON Schema keywords (`pattern`, general numeric bounds, >64 caps); CPU speed in GPU-less cloud VMs |
| **2. Local server and coding-agent runtime** *(Claude Code, opencode, Open WebUI, local dev)* | **Ollama**, **`llama.cpp` (`llama-server`)**, **LM Studio**, **`mlx-lm`** (Apple Silicon) | Dense 4-bit GPU greedy decode ahead of Ollama v0.32.5 in 10 of 11 graded CUDA cells (1.04–1.94× on an RTX 2070 SUPER, 8 GB, 2026-11-19/20) and all 12 Metal cells (1.05–1.40× on an Apple M1 Pro, 16 GB, 2026-10-04); 26B MoE on an 8 GB RTX 2070 SUPER at 2.27× Ollama (50.2 vs 22.2 tok/s at ctx 2048, 2026-11-20, [`benchmarks.md`](benchmarks.md)); multi-turn recurrent and `<think>` KV reuse (21,126 of 21,126 tokens reused on Qwen3.6-35B-A3B, [`CHANGELOG.md`](../CHANGELOG.md)); OpenAI, Anthropic Messages, and Responses endpoints in one binary | Windows release binaries are CPU-only; only one checkpoint is proven end-to-end under real coding agents; fingerprinted chat templates drop tool calls on unrecognized families; default `.giw` sidecars duplicate GGUF disk usage; no lazy on-demand model loading with idle TTL; 0.67–0.76× `mlx-lm` single-request decode on Apple Silicon |
| **3. Single-file / air-gapped binary** *(baked-in weights, edge appliances, workshops)* | **Mozilla `llamafile`**, ONNX Runtime / LiteRT | `pull ... -embed` builds native static binaries (~0.48 s cold start, 77 MB resident heap, [`benchmarks.md`](benchmarks.md)); startup kernel self-test steps down or declines rather than returning wrong numbers | Unsigned/unnotarized macOS binaries hit Gatekeeper; no Homebrew, `winget`, or official container image; CPU decode and short-prompt TTFT lag `llama.cpp` |

**Explicit non-goals (not gaps to chase):** Datacenter multi-tenant continuous batching, multi-GPU tensor parallelism,
and remote provider routing ([`positioning.md`](positioning.md)). goinfer's 4-slot batched resident decode (1.38–1.83×
serialized aggregate on CUDA and 1.59× on Metal at 4 clients, [`positioning.md`](positioning.md)) already covers one
user's parallel local subagents without vLLM's serving complexity.

---

## 2. Strategic product decisions recorded on 2026-12-17

Four product decisions govern how the competitive gaps below are sequenced:

1. **Balance the Go library and local agent-server wedges (decided 2026-12-17).** Order work by shared-spine leverage
   first—investing in `decoder`, `chat`, `constrain`, and `backend/*` primitives that upgrade in-process Go callers and
   `goinfer-serve` users simultaneously—while pairing surface-specific work 1:1 in each tier (one Go library/API track
   beside one server/CLI/distribution track), so neither adopter path stalls the other.
2. **Ship both curated Go chat renderers and a pure-Go Jinja2 subset interpreter behind explicit flags (decided
   2026-12-17).** Curated Go renderers remain required for flagship agentic models because raw Jinja templates define
   only prompt formatting, not output tool grammars (`chat/toolgrammar.go:Template.ToolGrammar`), reply/thinking
   parsers, or KV-preserving multi-turn history rules. A pure-Go Jinja2 subset interpreter alongside them eliminates
   Day-0 and long-tail template drops permanently and gives operators an exact upstream reference mode via
   `--chat-template`.
3. **Default native-block GGUF loads to zero-copy `mmap`, keeping `.giw` for `safetensors`, `-embed`, and explicit
   opt-in `W4A8 int4` / Metal-fused compilation (decided 2026-12-17).** Zero-copy GGUF `mmap` removes the 2× disk cost,
   first-load transcode wait, silent down-quantization of `Q5_K`/`Q6_K`/`Q8_0` files, and `.giw` version-bump rebuilds,
   while retaining `.giw` where it delivers measured value: 4× compression and `0.01 s` warm reloads on `safetensors`
   directories ([`measurements/cpu-giw-vs-direct-2026-09-24.md`](measurements/cpu-giw-vs-direct-2026-09-24.md)),
   `-embed` single-file binaries, Metal fused `q‖k‖v` no-copy buffers (`backend/metal/alias.go:weightAlias`), and
   opt-in `W4A8 int4` compilation (~1.35× faster CUDA decode than `q4k` on Qwen2.5-Coder-1.5B on an RTX 2070 SUPER,
   2026-09-26, [`measurements/q4k-lever1-2026-09-26/e2e.txt`](measurements/q4k-lever1-2026-09-26/e2e.txt)).
4. **Freeze model-family breadth at 71 families until the current `experimental` backlog is largely validated on
   released weights (decided 2026-12-17).** Real-checkpoint validation of the 18 `experimental: tiny-oracle` families
   in [`capability-matrix.md`](capability-matrix.md) takes priority over adding family #72, because synthetic tiny
   fixtures miss released-config hazards (such as `hunyuan_v1_dense`'s `alpha` rotary scaling, fixed 2026-12-11 in
   `changelog.d/2026-12-11-hunyuan-rope-alpha.md`).

---

## 3. The six most important gaps vs. peers

### Gap 1: Platform and hardware reach (Windows GPU, modern GPU qualification, distribution channels)
- **Windows default binaries are CPU-only:** `goinfer-serve-windows-*.exe` and `goinfer-chat-windows-*.exe` link no GPU
  backend ([`README.md`](../README.md), [`.github/workflows/release-assets.yml`](../.github/workflows/release-assets.yml)),
  and the separate cgo WebGPU Windows binary has not been executed on a Windows GPU or DX12
  ([`hardware-matrix.md`](hardware-matrix.md)). Because `backend/cuda` loads the CUDA Driver API dynamically without cgo
  on Linux (`libcuda.so.1`), binding `nvcuda.dll` on Windows unlocks the largest consumer NVIDIA desktop base while
  keeping `CGO_ENABLED=0`.
- **Unrecorded modern hardware paths:** 11 of 33 hardware-selected paths in [`hardware-matrix.md`](hardware-matrix.md)
  have no recorded execution in `docs/hardware-coverage.json`, including `cuda-tc80-prefill-gemm` (`sm_80+` Ampere/Ada/Blackwell
  tensor-core prompt GEMMs), `cuda-vram-above-8gb`, `metal-newer-gpus` (M2/M3/M4), `metal-unified-memory-above-16gib`,
  and `webgpu-vendors` (AMD and Windows DX12).
- **Distribution friction:** macOS assets are unsigned/unnotarized (hitting Gatekeeper on download,
  [`release-1.0-gate.md`](release-1.0-gate.md)), and there is no Homebrew tap, `winget` manifest, or official container
  image.

### Gap 2: Agentic reliability and chat/tool-template coverage
- **Template fingerprinting gaps:** Tool-call parser and template faults are the top live complaint on incumbents (81 of
  181 sampled Ollama tool-call issues, [`demand-evidence-2026-10-01.md`](demand-evidence-2026-10-01.md)). Today
  `chat/chat.go:Detect` fingerprints ~11 Go renderers with no `--chat-template` flag and no Jinja fallback: DeepSeek-V2/V3,
  GLM-4.5, Llama 4, Granite-4.0-H, SmolLM3, Olmo 3, Command-R, and Laguna drop to raw completion without tools; Gemma 3,
  Ministral, and Phi-3/4 have no tool support; and LFM2.5 misroutes to ChatML Hermes JSON tools while trained on
  `<|tool_call_start|>[pythonic]<|tool_call_end|>` ([`tool-call-coverage.md`](tool-call-coverage.md)).
- **Thin proven coding-agent bench and false-positive check:** Only `Qwen2.5-7B-Instruct q4_k_m` on an 8 GB RTX 2070
  SUPER is verified end-to-end on `opencode` and Claude Code ([`integrations/opencode.md`](integrations/opencode.md)).
  In the 2026-12-12 cold-user run on an Intel Core i5-8257U laptop (16 GB RAM, CPU-only, `v0.27.0`), `demo:1.5b`
  (Qwen2.5-Coder-1.5B `q4_k_m` at `int4`) passed `goinfer-serve check`'s `tools, harness-scale` check yet failed twice
  to make a one-line edit in `opencode` v2.5.1, emitting fenced JSON naming unoffered tools
  ([`measurements/cold-user-2026-12-12-mbp2.md`](measurements/cold-user-2026-12-12-mbp2.md)).

### Gap 3: CPU speed (x86 and ARM) and Apple Silicon decode vs. `mlx-lm`
- **x86 CPU vs. `llama.cpp` and Ollama:** On an AMD Ryzen 9 5900XT (16 cores, boost off at a 3.3 GHz ceiling, Q4_K_M
  GGUFs on local NVMe, greedy, ctx 4096, 2026-12-11), goinfer (`a932c0499`, `aikit` v2.2.1) trails `llama.cpp`
  (`a37cc46`) on 20 of 23 graded rows: 0.72–0.91× across all 12 decode rows and 0.61–0.93× on 8 BEHIND TTFT rows (0.61×
  on Qwen2.5-7B and 0.62× on 1.5B at 128 prompt tokens; ahead on 0.5B at 3,900 tokens at 1.16×)
  ([`measurements/x86-llamacpp-v0.27.0-2026-12-11/README.md`](measurements/x86-llamacpp-v0.27.0-2026-12-11/README.md)).
  Against Ollama v0.32.5 on the same CPU (2026-12-03), decode at depth 128 is 0.73–0.92× ([`benchmarks.md`](benchmarks.md)).
- **Apple Silicon CPU decode and `int4` footprint inversion:** On an Apple M1 Pro (16 GB, 2026-12-03), CPU prefill leads
  Ollama at K=3,900 (1.12–1.55×), while CPU decode trails `llama.cpp` at 0.37–0.79× at depth 128 and 0.46–0.57× at
  3,900 ([`benchmarks.md`](benchmarks.md)). On arm64 and non-VNNI amd64 hosts, `int4` also keeps a second repacked buffer
  beside canonical nibbles (1.2500 vs `int8int8`'s 1.0156 bytes/element, [`quantization.md`](quantization.md)).
- **Metal vs. `mlx-lm` and CUDA `q4k` decode:** Metal decode beats Ollama across all 12 cells but sits at 0.67–0.76×
  `mlx-lm`'s single-request path on an M1 Pro (depth 128, 2026-10-17/18, [`benchmarks.md`](benchmarks.md)) and lacks
  native Metal `int8` GEMV and `int4` embedding-table kernels ([`quantization.md`](quantization.md)). On CUDA, 2026-12-14's
  `gemm_g32_mma` and `attn_fused_hd96` accelerated Phi-3-mini `q4k` prefill by 6.82–17.07× on an RTX 2070 SUPER
  (`changelog.d/2026-12-14-cuda-q4k-fast-prefill-default.md`), leaving CUDA `q4k` decode at 0.79–0.91× Ollama
  ([`benchmarks.md`](benchmarks.md)).

### Gap 4: Go library ergonomics, `v1.0` readiness, and JSON Schema completeness
- **Zero-value `decoder.Options{}` divergence and root import friction:** `decoder.Load(path, decoder.Options{})` loads
  `f32` weights on CPU with an `f32` KV cache, requiring library callers to copy a 14-field table from
  [`use-from-go.md`](use-from-go.md) to match CLI speed, memory, and greedy outputs. Bare `go get` of the module root
  also fails because the root directory has no Go package, and `constrain.JSONSchema` plus `CaptureConfidence` remain
  listed under Experimental in [`api-tiers.md`](api-tiers.md).
- **JSON Schema limitations in `constrain`:** `constrain/schema.go:JSONSchema` rejects regular-expression `pattern`,
  `minLength`/`maxLength`, numeric `minimum` (other than `0`)/`maximum` (leaving narrow Go integer fields such as
  `uint8` open to `json.Unmarshal` overflow, [`use-from-go.md`](use-from-go.md)), `allOf`/`not`, and >64 object
  properties or >64 enum values ([`server.md`](server.md)).

### Gap 5: GGUF `.giw` sidecar overhead, gated HuggingFace auth, and server lifecycle UX
- *(Closed on `main` 2026-12-12..16: pre-sidecar GGUF/safetensors fit refusal, interrupted `.tmp.giw` cleanup, projected
  sidecar byte reporting, and default-on CUDA MoE expert caching.)*
- **Redundant sidecars on native-block GGUFs:** Even `--quant q4k` currently copies raw `Q4_K` super-blocks out into a
  second multi-GB `.q4k.*.giw` file (2.81 GB on Phi-3-mini on an RTX 2070 SUPER, 2026-11-03,
  [`measurements/q4k-serve-smoke-2026-11/README.md`](measurements/q4k-serve-smoke-2026-11/README.md)) because
  `internal/runtime/wbuild/gguf.go:q4kMat` copies/permutes rows and closes the GGUF mapping at the end of load.
- **Anonymous-only `pull`, dense low-bit readers, and CLI polish:** `pull` has no HuggingFace token option for gated
  repositories ([`README.md`](../README.md)); low-bit native formats (`IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `NVFP4`, `Q2_0`) are
  wired for MoE experts (`internal/runtime/wbuild/gguf_native.go:NativeExpertsFor`) but not yet general dense tensors
  (plus `IQ3_XXS`, `IQ1_M`, `TQ1_0`/`TQ2_0`, FP8 `ue8m0`); `goinfer-serve` lacks Ollama-style on-demand model loading
  with idle TTL unload; and `goinfer-chat --help` plus the `"single-threaded"` CPU prefill banner carry internal jargon
  or misleading text ([`measurements/cold-user-2026-12-12-mbp2.md`](measurements/cold-user-2026-12-12-mbp2.md)).

### Gap 6: Validation depth behind the 71 families, residency gaps, and RAG/MTP extensions
- **18 `experimental: tiny-oracle` families:** Including Qwen4-MoE, GLM-4.5/4.6, GLM-OCR, Llama 4, Mixtral, OLMoE,
  Qwen3-VL MoE, Inkling 2
  Mini, Hunyuan-V1 MoE, MiniCPM5-MoE, Seed-OSS, and Flint ([`capability-matrix.md`](capability-matrix.md)).
- **Flagship residency and vision KV holes:** Qwen4-MoE is CPU-only on Metal and WebGPU; Nemotron 3 Nano / 3.5 Lightning
  MoE checkpoints decline to CPU on CUDA and Metal ([`hardware-matrix.md`](hardware-matrix.md)); Qwen3.5+ vision turns
  decode on CPU on Metal/WebGPU (and on CUDA for MoE, [`README.md`](../README.md)). *(CPU vision turns: an identical
  resend reuses its prompt KV since 2026-12-17, LFM2-VL included since 2026-12-18. In `goinfer-serve`, a follow-up that
  leaves the image in an earlier message still reads the prompt again from the image on, because the server places the
  image in the newest user turn.)*
- **Reranking and hybrid MTP speculation:** `--embed-model` serves `EmbeddingGemma 2`, `NomicBert`/`CodeRankEmbed`, and
  decoder-as-embedder GGUFs ([`flags.md`](flags.md)), but goinfer has no `/v1/rerank` cross-encoder route or Hard-tier Go
  embed/rerank API, and skips built-in Multi-Token Prediction (MTP) heads on Qwen3.5/4 and DeepSeek-V3
  ([`next-models.md`](next-models.md)).

---

## 4. Prioritized roadmap (P0–P3)

| Tier & ID | Surface | Initiative | Target outcome |
|---|---|---|---|
| **P0.1** | Shared spine *(both)* | **Dual-engine chat templates (`native` + pure-Go `jinja`) and tool grammars** | `--chat-template` (`auto \| native \| jinja \| raw \| <family> \| @<file.jinja>`) in `serve`, `goinfer-chat`, per-model `chat-template=`, and `chat`; LFM2.5 mismatch fixed; taint-safe pure-Go Jinja2 subset fallback; curated Go renderers + constrained tool grammars for DeepSeek-V3, GLM-4.5/4.6, Gemma 3/4, and Phi-4. *(2026-12-20: closed — `--chat-template` modes and `chat/jinja.go:CompileJinja` shipped alongside curated renderers and constrained `ToolGrammar`s for DeepSeek-V3, GLM-4.5, Ministral 3, Phi-4, Gemma 4, Harmony/`gpt-oss`, Llama 4, and Muse Glimmer 1.5; LFM2.5 Hermes false-positive fixed.)* |
| **P0.2** | Go library *(+ shared defaults)* | **`decoder.DefaultOptions()`, root Go package, and `JSONSchema` Hard-tier promotion** | `decoder.DefaultOptions()` matches CLI/server defaults; bare `go get github.com/townsendmerino/goinfer@latest` builds cleanly; concise high-level Chat / struct generation helper; `constrain.JSONSchema` promoted to Hard in [`api-tiers.md`](api-tiers.md). *(2026-12-18: closed — `decoder/defaults.go:DefaultOptions`, the root `goinfer` package, the `infer` package (`Open`, `Chat`, `StreamChat`, `GenerateStruct`, `Session`, `Embed`, `Rerank`), and Hard-tier `constrain.JSONSchema` promotion landed.)* |
| **P0.3** | Agent server & CLI | **Agent golden path, distribution, gated HF auth, and CLI/disk hygiene** | Tighter `serve check` `harness-scale` + vetted agent checkpoint per hardware tier; `--hf-token` / token-file support for gated HF repos; clean `--help` and CPU prefill banner; automatic cleanup of superseded `.giw` cache versions; macOS notarization, Homebrew tap, and container image. *(2026-12-18: `--hf-token` / `--hf-token-file`, short `--help` pointer and banner cleanup, superseded sidecar byte reporting, `serve check` distractor tool-selection/forced-call grading, static `Dockerfile`, Homebrew/`winget` release manifest generators, and [`.github/workflows/release-containers.yml`](../.github/workflows/release-containers.yml) landed; macOS notarization and live multi-model coding-agent runs remain open.)* |
| **P1.1** | Shared spine *(both)* | **Windows cgo-free CUDA (`nvcuda.dll`) + modern GPU qualification** | Windows release binaries run CUDA with `CGO_ENABLED=0`; hardware census records runs on `sm_80+` / >8 GB NVIDIA, M2/M3/M4 Apple Silicon, and AMD / Windows DX12 WebGPU. *(2026-12-17: `backend/cuda` cross-compiles `CGO_ENABLED=0` for `windows/amd64` against `nvcuda.dll`; physical execution records on Windows NVIDIA, `sm_80+` / >8 GB NVIDIA, M2–M4 Apple Silicon, and AMD / Windows DX12 WebGPU remain open.)* |
| **P1.2** | Shared spine *(both)* | **CPU short-prompt TTFT & decode campaign + arm64 `int4` memory deduplication** | Reach ≥0.90× `llama.cpp` on 128–512 token CPU TTFT and decode on x86/arm64; drop the duplicate canonical `int4` nibble buffer after repacking on arm64 and non-VNNI amd64. *(The duplicate buffer: a direct `cpu` load keeps row4 alone; the last holders were a Phi-3/Phi-4 GGUF's fused projections. 2026-12-18: prefill attention under 512 tokens fans out over row tiles and skips masked keys. 2026-12-19: single-copy arm64/non-VNNI `int4` pricing and Phi-3 fused GGUF single-copy landed, CPU conversations past a sliding window reuse their prompt, and `v0.27.0` x86 CPU peer cells on an AMD Ryzen 9 5900XT are graded in [`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md). 2026-12-21: Apple M1 Pro arm64 CPU peer suite and `aikit v2.3.1` (`#153`, `#154`) + `cpuengine` follow-ups graded in [`measurements/arm64-cpu-peer-2026-12-21/README.md`](measurements/arm64-cpu-peer-2026-12-21/README.md) — peak physical footprint is `0.23–0.56×` of Ollama and `llama.cpp` (`LOWER` across every row); `arm64` NEON SDOT `Q5_K`/`Q6_K` 4-row decode + `4×2` prefill tiles + `MatmulKQuantBatch` lifted `Phi-3-mini-4k` (`q4k`) TTFT ~3.1–3.2× from `0.279–0.283×` to `0.902–0.981×` `llama.cpp` at `K = 256..512` (`0.844–0.964×` at `K = 128`) and decode from `0.382×` to `0.595–0.597×` (`20.0–21.0 tok/s`); `arm64` `f16` & `G = 7` grouped GQA decode attention, `W4A8BatchDefault` (`dotW4A8SplitHalf4RowFoldF16` at `M = 1` + `row4-only` `WalkBatch` `W4A8FusedOps` with `256 KiB` L2 paneling at `M > 1`), caller-participating `parallelSpawnCols`, and the `darwin/arm64` physical P-core `M = 1` decode worker cap lifted `0.5B` decode to `0.935×` at depth `3,900` (`0.880×` greedy / `0.875×` sampled at `128`, up from `0.798×` / `0.760×`) with `0.5B` TTFT `1.007–1.710×` across `K = 128..3,900`, and lifted `1.5B` TTFT past `0.90×` across `K = 256..3,900` (`0.904×` at `256`, `1.076×` at `512` with all 6 pairs `> 1.0`, `0.957×` at `3,900`, and `0.800×` at `128` up from `0.634×`) and `1.5B` decode from `0.687×`/`0.599×` to `0.787×`/`0.673×`; `1.5B` `K = 128` TTFT (`0.800×`), `1.5B`/`q4k` `M = 1` decode (`0.60–0.79×`), and x86 MoE expert-activation fan-out remain open.)* |
| **P1.3** | Shared spine *(both)* | **`constrain` JSON Schema completeness** | Support regex `pattern`, integer/number `minimum`/`maximum` (auto-emitted by `GrammarFromStruct` for narrow Go integers), `minLength`/`maxLength`, and >64 property/enum counts. *(2026-12-17: closed — integer and float `minimum`/`maximum` bounds, narrow Go integer bounds in `constrain.GrammarFromStruct`, string `minLength`/`maxLength`, regex `pattern`, `allOf`/`not`, 256 properties, and 1,024 `enum` literals landed.)* |
| **P1.4** | Shared spine *(both)* | **Zero-copy GGUF `mmap` default for native-block GGUFs (opt-in `.giw` compilation)** | Persistent `.gguf` `mmap` on `decoder.Model`, kernel-side GGUF `q`/`k` RoPE permutation, arm64/Metal `Q5_K`/`Q6_K`/`Q8_0` native kernels, and gated default flip before `v1.0` freezes flag behavior. *(2026-12-18: a direct CPU q4k load aliases every `Q4_K`, `Q5_K` and `Q6_K` projection, `q`/`k` included, where `linalg` has a K-quant kernel. So does a `Q8_0` one from `aikit` v2.3.0 on, with the file's scale per 32 weights where goinfer's int8 has one per row. A `.giw` still holds `Q8_0` projections as int8, and Metal and CUDA do not bind them. 2026-12-18..19: Metal binds contiguous `Q4_K`, `Q5_K`, `int8` group projections, and the token table in place via `MAP_SHARED`, and direct `--quant q4k` loading became the default for `Q4_K` `.gguf` files on Metal and CUDA (`internal/runtime/modelload/modelload.go:nativeGGUFDefault`, measured in [`measurements/gap-metal-gguf-vs-giw-2026-12-17/README.md`](measurements/gap-metal-gguf-vs-giw-2026-12-17/README.md) and [`measurements/gap-cuda-gguf-vs-giw-2026-12-18/README.md`](measurements/gap-cuda-gguf-vs-giw-2026-12-18/README.md)) with sidecar fallback when direct memory does not fit. 2026-12-21: Metal went back to the int4 sidecar for speed; Phi-3 and Phi-4 there, and CUDA, keep the direct load. 2026-12-20..21: CUDA direct `.gguf` loads drop uploaded tensor pages from host RSS (`measurements/gap-cuda-gguf-rss-2026-12-20/README.md`), and `arm64` NEON SDOT `Q5_K`/`Q6_K` decode + `4×2` prefill tile kernels and K-quant batching (`aikit v2.3.1`) closed `arm64` `q4k` TTFT to `0.902–0.981×` `llama.cpp` at `K = 256..512` (`0.844–0.964×` at `K = 128`) and lifted `q4k` decode from `0.382×` to `0.595–0.597×` at `0.296×` of `llama.cpp`'s peak memory ([`measurements/arm64-cpu-peer-2026-12-21/README.md`](measurements/arm64-cpu-peer-2026-12-21/README.md)); closing the remaining `arm64` `q4k` vs. `int4` `row4-only` `M = 1` decode gap before flipping the CPU default, plus GPU `Q8_0` binding, remain open.)* |
| **P1.5** | Paired release gate | **Real-checkpoint parity backfill (under 71-family freeze) & `v1.0.0` gate** | Validate the 18 `experimental: tiny-oracle` families on released weights; pass `C1` CUDA drain, `C4` overnight soak, and `C2` blind audit ([`release-1.0-gate.md`](release-1.0-gate.md)); tag `v1.0.0`. *(2026-12-18: the Qwen3-VL MoE two-image item is withdrawn. Its served check compared CUDA's reply with the CPU int4 reply; graded against HF float32 on 2026-11-08, G-S10q-e, the paged path is as near as the CPU's, on one-image prompts; a two-image prompt has not been graded against HF. 2026-12-20: `glm_ocr` promoted to `validated` (`full-forward-oracle`, 54/71 validated), all 17 remaining `experimental` families pass real-weight slice checks recorded in [`next-models.md`](next-models.md), and the CUDA agent check + 20/60-cycle multi-model unload/reload drain soak ran in [`measurements/cuda-agent-and-drain-2026-12-20/README.md`](measurements/cuda-agent-and-drain-2026-12-20/README.md). 2026-12-21: all 71 registered families are now `validated` in `testdata/parity/*.json` (71/71 validated, 0 experimental) — `gpt_bigcode`, `qwen`, `llama-nsa`, and `helium` via full-model `full-forward-oracle` gates on released checkpoints (`decoder/real_oracle_test.go:TestGPTBigCodeReal_gate`, `TestQwen1Real_gate`, `TestLlamaNSAReal_gate`, `TestHeliumReal_gate`), and the 13 larger families via T3 `layer-slice` ([`parity-coverage-policy.md`](parity-coverage-policy.md)); unload host-heap and glibc arena reclamation (`decoder.ReturnFreedMemory`, `malloc_trim`) flattened unloaded RSS on CUDA ([`measurements/cuda-agent-and-drain-2026-12-20/README.md`](measurements/cuda-agent-and-drain-2026-12-20/README.md)), and the Apple M1 Pro Metal agent check + 20-cycle dual-model unload/reload drain soak passed with flat unified memory (`176–195 MiB` unloaded `phys_footprint`, `174–175 MiB` `internal`, `23` fds, `21` exit goroutines; [`measurements/metal-agent-and-drain-2026-12-21/README.md`](measurements/metal-agent-and-drain-2026-12-21/README.md)); overnight multi-hour `C4` runs, `C2` blind RC audit, and `v1.0.0` tagging remain open.)* |
| **P2.1** | Shared spine *(both)* | **Dense low-bit community quant readers (`IQ*`, `TQ1/2`, `NVFP4`, FP8 `ue8m0`)** | Extend MoE native low-bit block support (`aikit` v2.2.4) to dense tensors for Unsloth dynamic quants and Nemotron 3.5 Bolt. *(2026-12-17: a GGUF with dense `IQ1_S`, `IQ2_*`, `NVFP4`, `MXFP4` or `Q2_0` tensors already loads, re-quantized to `--quant`; `--native-experts=true` now keeps the experts of any MoE family as stored on the CPU. `ue8m0` is open. 2026-12-18: `--native-dense` keeps the dense projections as stored too, on the CPU. It is opt-in: these kinds' CPU kernels are slower than the int8 and int4 ones a plain load re-quantizes to.)* |
| **P2.2** | Shared spine + server | **Flagship GPU residency closures & lazy model loading (`--keep-alive`)** | Qwen4-MoE on Metal, Nemotron MoE on CUDA/Metal, Qwen3.5+ VL GPU decode + CPU vision prompt KV reuse, and on-demand model loading/unloading in `goinfer-serve`. *(2026-12-17: `--keep-alive` unloads an idle model and loads it again on the next request. 2026-12-18: CPU vision reuse covers identical resends; a served follow-up to an earlier image is open. 2026-12-20..21: `qwen4_moe` runs GPU-resident on CUDA, Metal, and WebGPU with vision support; `muse_glimmer` (with vision tower), `nanbeige`, `laguna`, and Nemotron MoE run GPU-resident on CUDA and Metal; Llama 4 vision + Metal residency and Granite Docling v2 DeepStack VL prefill landed; and `qwen3_5` dense image turns run GPU-resident on CUDA and Metal while `qwen3_5_moe` image turns run GPU-resident on CUDA. Remaining: `qwen3_5_moe` image-turn language decode on Metal/WebGPU and `qwen3_5` on WebGPU.)* |
| **P2.3** | Shared spine *(both)* | **Pure-Go local RAG stack (`/v1/rerank` + Hard-tier embed/rerank API)** | Cross-encoder reranking endpoint and Go package surface alongside `--embed-model`. *(2026-12-17: `/v1/rerank` scores documents with the served generative model; a cross-encoder and the Go surface remain. 2026-12-20..21: `infer` added `Model.Embed` and `Model.Rerank`, dedicated ModernBERT and DeBERTa-v2/v3 sequence-classification cross-encoders landed behind `/v1/rerank`, and System-One `/v1/systemone` added Clef 2, bidirectional Ministral 3 / Nemotron 3.5 Decision 8B, and Clairic typed extraction; Hard-tier promotion of `infer` remains open.)* |
| **P3** | Opportunistic | **Built-in MTP head speculation, Metal vs. `mlx-lm` kernel gap, dense partial GPU offload** | Trigger-gated accelerators after `v1.0` and `P0`–`P1` close. *(2026-12-20: Qwen4, Qwen3.5, and DeepSeek-V3 built-in Multi-Token Prediction draft heads, forward steps, lossless speculative loops, and `engine`/`serveapp` runtime wiring landed; the Metal vs. `mlx-lm` decode gap and dense partial GPU offload remain open.)* |

---

## 5. Tonight's autonomous overnight execution plan

This sequence breaks the unblocked, Tier-0-verifiable front of `P0` and `P1` into **six self-contained pull-request
slices (`ON-1` through `ON-6`)**, ordered so each slice compiles, passes every fast gate on its own, changes **no
un-gated numerical or storage default**, and merges cleanly via `--auto --merge` before the next slice branches from it.

### Standing house rules for every slice (`CLAUDE.md`)
1. **Worktree and module setup:** Ensure `go.work` exists (`scripts/make_work.sh`) for cross-module vet/test; never stage
   `go.work` or use `git add -A` / `git add .` (stage explicit file paths only).
2. **No new `GOINFER_*` production env reads:** `decoder/envvars_registry_test.go:TestEnvVars_docAndCodeAgree` and
   `testdata/env_reads.txt` only shrink. Every new operator knob is a CLI flag, a per-model override, and/or an exported
   Go option struct field.
3. **Code structure and style:** Group new subsystems into small leaf packages (`internal/chat/jinja`,
   `internal/chat/deepseek`, `internal/chat/glm4`, `constrain/schema_pattern.go`) rather than growing large structs or
   files. Present-tense contract comments only (no history markers; check `go run ./cmd/repotool comment-census diff`).
4. **Pre-push gates on every slice (all must pass before `git push`):**
   - `gofmt -l .` across every touched module prints nothing.
   - Vet tagged variants where touched (`go vet -tags realckpt ./...`).
   - `go run ./cmd/lint` ends with `VERDICT: PASS`.
   - `go run ./cmd/repotool touched` ends with `VERDICT: PASS`.
   - `go run ./cmd/repotool citation-lint` ends with `VERDICT: PASS`.
   - If a non-test file tracked in `testdata/parity/shared_sets.json` or a family's `own` list changed, run
     `scripts/refresh_parity_hashes.sh`.
   - Every user-visible change carries one bullet file in `changelog.d/YYYY-MM-DD-<slug>.md` naming any new `serve` flag
     or public surface (`gate changelog` rule).
5. **Landing protocol (no CI polling):** `git fetch origin main` and merge `origin/main` (no rebase, no force-push,
   never `--no-verify`), push branch, `gh pr create`, and immediately arm
   `gh pr merge <n> --repo townsendmerino/goinfer --auto --merge` as its own bare command, print
   `BRANCHES READY: #<n> <sha>`, and start the next slice. Check prior PR states (`gh pr view <n> --json state`) at
   each natural branch cut and stop/fix immediately if any check went red.

---

### Slice `ON-1` (~45 min) — `P0.2`: `decoder.DefaultOptions()`, root Go package facade, and Hard-tier sync
- **Scope:**
  1. Add `decoder/defaults.go` exporting `DefaultOptions() Options` with the exact production defaults `goinfer-chat`
     and `goinfer-serve` use (`Quant: "int4"`, `KVQuant: "auto"`, `KVPrecision: "auto"`, `EmbedInt4: true`,
     `EmbedInt4Default: true`, `Backend: "auto"`, `NativeExperts: true`, `NativeExpertsDefault: true`,
     `MoECacheExpertsDefault: true`, `FlashDecodeHD96: true`, `FlashDecodeHD96Default: true`, `ResidentMoEStep: true`,
     `ResidentWindowedKV: true`, and `Knobs` containing `GOINFER_AMD64_ROW4=1` and `GOINFER_CPU_FAST_ATTENTION=1`).
  2. Wire `internal/app/loadflags/loadflags.go:Resolve` to build on or cross-test against `decoder.DefaultOptions()` so
     CLI defaults, `decoder.DefaultOptions()`, and [`use-from-go.md`](use-from-go.md)'s `binary-defaults` table
     (`internal/app/loadflags/usefromgo_test.go:TestDefaults_matchUseFromGo`) have one source of truth.
  3. Add root `doc.go` (`package goinfer`) and `example_test.go` at the repository root so bare
     `go get github.com/townsendmerino/goinfer@latest` resolves a buildable Go package with clear pointers to `decoder`,
     `tokenizer`, `chat`, `constrain`, and `server`.
  4. Update `apps/examples/embed/main.go` and [`use-from-go.md`](use-from-go.md) to demonstrate
     `decoder.DefaultOptions()` (keeping the doc/example sync test green).
  5. Add `decoder.DefaultOptions` and promote `constrain.JSONSchema` to Hard in [`api-tiers.md`](api-tiers.md) and
     `testdata/apidiff/hard_tier.txt` (`TestAPITiers_hardListMatchesDoc`).
  6. Add `changelog.d/2026-12-17-default-options-root-pkg.md`.
- **Red-first tests & gates:**
  - `TestDefaultOptions_matchesLoadflagsResolve` in `internal/app/loadflags/`.
  - `TestAPITiers_hardListMatchesDoc`, `TestDefaults_matchUseFromGo`, `go test . ./apps/examples/...`, `cmd/lint`,
    `repotool touched`.

---

### Slice `ON-2` (~90 min) — `P0.1a`: Pure-Go Jinja2 subset interpreter (`internal/chat/jinja`) with taint-safe `RenderSegments`
- **Scope:**
  1. Create zero-dependency leaf package `internal/chat/jinja` (`lexer.go`, `parser.go`, `eval.go`, `filters.go`,
     `jinja_test.go`, `fuzz_test.go`) implementing the HuggingFace chat-template Jinja2 subset:
     - Whitespace trimming (`{{-`, `-}}`, `{%-`, `-%}`, `trim_blocks`, `lstrip_blocks`).
     - Expressions: string/number/bool/none/list/dict literals, dot and bracket indexing, Python-style slices
       (`messages[1:]`, `messages[::-1]`), string concatenation (`~` and `+`), arithmetic, comparisons, boolean logic,
       `in` / `not in`, `is [not] defined|undefined|none|string|mapping|iterable|sequence|boolean|number`, and ternary
       `a if cond else b`.
     - Statements: `for ... in ...` (with `loop.index`, `loop.index0`, `loop.first`, `loop.last`, `loop.length`,
       `loop.previtem`, `loop.nextitem`), `if`/`elif`/`else`, `set` (including `namespace(...)` field mutation
       `{% set ns.flag = true %}`), `macro` definitions and calls with default arguments, and `raise_exception(...)`
       mapped to `chat.ErrRefused`.
     - Filters and string/collection methods: `tojson` (including `indent`), `trim`, `length`/`count`, `first`, `last`,
       `join`, `default`, `string`, `int`, `lower`, `upper`, `title`, `replace`, `selectattr`, `rejectattr`, `map`,
       `.strip()`/`.lstrip()`/`.rstrip()`, `.split()`, `.startswith()`, `.endswith()`, `.items()`/`.keys()`/`.values()`/`.get()`,
       and `strftime_now`.
     - **Segment taint tracking:** Emit `[]tokenizer.Segment` where template literals and `bos_token`/`eos_token` carry
       `Special: true` and interpolated `messages[*]` / `tools[*]` / `system` values carry `Special: false`, coalescing
       adjacent matching spans so user input cannot forge control tokens in `Tokenizer.EncodeSegments`.
     - Bounded evaluation: recursion/AST depth limit, loop-step budget, and output byte cap, covered by `FuzzJinjaEval`.
  2. Export `chat.CompileJinja` in `chat/jinja.go` returning a `*chat.Template` satisfying `Render`, `RenderSegments`,
     and `StopIDs`.
  3. Update `internal/layout/imports.json` if required by layout tests (`go test ./internal/layout/...`).
- **Red-first tests & gates:**
  - Golden comparisons proving `CompileJinja` matches existing curated renderers on `testdata/chat_goldens` and renders
    real upstream Jinja templates for SmolLM3, Olmo 3, DeepSeek-V3, GLM-4.5, Command-R, and Llama 4.
  - Injection test proving `<|im_end|>` or `<|eot_id|>` inside user message text produces `Special: false`.
  - `FuzzJinjaEval` seed corpus run + `cmd/lint` + `repotool touched`.

---

### Slice `ON-3` (~75 min) — `P0.1b`: `--chat-template` flags, LFM2.5 tool fix, and `auto` native-to-Jinja fallback
- **Scope:**
  1. **Fix LFM2.5 tool mismatch (`chat/`):** Fingerprint LFM2/LFM2.5 templates carrying `<|tool_call_start|>` ahead of
     generic `chatml` in `chat/chat.go:Detect` so LFM2.5 no longer advertises Hermes JSON tool calls it was not trained
     to emit ([`tool-call-coverage.md`](tool-call-coverage.md) Finding 4).
  2. **Template resolution modes (`chat/resolve.go`):** Add `chat.ResolveMode` supporting:
     - `auto` (default): use curated Go renderer when `Detect` matches; when `Detect` returns `ErrUnknownTemplate` and
       the tokenizer carries a non-empty `ChatTemplate()`, compile it via `chat.CompileJinja` instead of falling back
       to raw completion.
     - `native`: curated Go renderers only; error when unrecognized.
     - `jinja`: force `chat.CompileJinja` on the checkpoint's template string (binding `enable_thinking` from
       `--thinking`), even when a curated Go renderer exists.
     - `<family>`: pin a named curated renderer (`chatml`, `qwen4`, `llama3`, `mistral`, `ministral`, `gemma3`,
       `gemma4`, `harmony`, `mellum2`, `phi3`).
     - `@<path.jinja>`: load and compile a `.jinja` file from disk.
     - `raw`: disable chat templating (raw completion).
  3. **Flag wiring:** Add `--chat-template` (default `auto`) to `internal/app/serveapp` (plus per-model
     `chat-template=` in `--model name=path,chat-template=...` and startup banner reporting whether `native` or `jinja`
     resolved) and `internal/app/chatapp`.
  4. Register `--chat-template` in `docs/flags.meta.json`, regenerate [`flags.md`](flags.md)
     (`go test ./internal/app/serveapp -run TestFlagsDoc -update`), and add
     `changelog.d/2026-12-17-chat-template-flag-jinja.md`.
- **Red-first tests & gates:**
  - `TestDetect_lfm2DoesNotAdvertiseHermesTools`, `TestResolveTemplate_modes` (all six modes), `serveapp` end-to-end
    chat request test under `chat-template=jinja` and `chat-template=@file`, `TestFlagsDoc`, `cmd/lint`,
    `repotool touched`.

---

### Slice `ON-4` (~75 min) — `P0.1c`: Curated Go renderers and constrained tool grammars for DeepSeek-V3 and GLM-4.5
- **Scope:**
  1. Add leaf packages `internal/chat/deepseek` (DeepSeek-V2.5 / V3 / R1 `<｜User｜>`, `<｜Assistant｜>`,
     `<｜tool▁calls▁begin｜>` / `<｜tool▁call▁begin｜>` format) and `internal/chat/glm4` (GLM-4.5 / 4.6 `<|user|>`,
     `<|assistant|>`, `<|observation|>`, XML/JSON `<tool_call>` format), keeping `chat/chat.go` slim.
  2. Wire both into `chat.Detect`, `Template.ParseToolCalls`, `Template.SplitThink`, and `Template.ToolGrammar` (so
     `required`, named, and `auto` tool calls constrain tool names and JSON argument schemas via `constrain`).
  3. Cross-verify prompt rendering directly against `chat.CompileJinja` on each family's released Jinja template string
     (`TestDeepSeek_matchesJinja`, `TestGLM4_matchesJinja`).
  4. Update [`tool-call-coverage.md`](tool-call-coverage.md) and add
     `changelog.d/2026-12-17-deepseek-glm4-tool-calls.md`.
- **Red-first tests & gates:**
  - Prompt byte-identity tests vs. Jinja, multi-tool `ToolGrammar` masking tests proving malformed JSON and unsupplied
    tool names are unreachable, `cmd/lint`, `repotool touched`, `repotool citation-lint`.

---

### Slice `ON-5` (~90 min) — `P1.3`: `constrain` JSON Schema completeness (integer bounds, string lengths, regex `pattern`, >64 caps)
- **Scope:**
  1. **Lift 64-entry ceilings (`constrain/schema.go`):** Raise `enum` literal limit from 64 to 1,024, and widen object
     property bitsets (`requiredMask`, `seen`, `cand`) from `uint64` to a value-type `[4]uint64` bitset (up to 256
     properties with zero heap allocation during `Masker.Process`).
  2. **General integer bounds and Go struct widths (`constrain/schema.go`, `constrain/schema_grammar.go`,
     `constrain/reflect.go`):** Support integer `minimum`, `maximum`, `exclusiveMinimum`, and `exclusiveMaximum` via
     incremental digit-range pruning; have `GrammarFromStruct` emit exact bounds for `int8`, `int16`, `int32`, `uint8`,
     `uint16`, and `uint32` fields so `json.Unmarshal` cannot overflow on narrow integer struct fields.
  3. **String `minLength` / `maxLength` and `pattern` (`constrain/schema_pattern.go`):** Enforce Unicode rune-count
     `minLength`/`maxLength` on string nodes, and compile JSON Schema `pattern` regular expressions via Go's
     `regexp/syntax` into a lazy, bounded-state UTF-8 byte DFA stepped after JSON string unescaping (refusing patterns
     that exceed the compiled DFA state budget with a clear 400 compile error rather than silently dropping them).
  4. Update [`server.md`](server.md) and [`use-from-go.md`](use-from-go.md), and add
     `changelog.d/2026-12-17-constrain-bounds-pattern.md`.
- **Red-first tests & gates:**
  - Property-based generation-validates-against-schema tests, `TestGrammarFromStruct_narrowIntCannotOverflow`,
    `FuzzJSONSchema` / `constrain/maskcost_test.go` benchmark guard verifying per-step masking cost stays within
    budget, `cmd/lint`, `repotool touched`.

---

### Slice `ON-6` (~60 min) — `P0.3` + `P1.4a`: Gated HuggingFace token support, CLI/banner polish, and zero-copy GGUF direct-slice foundation
- **Scope:**
  1. **Gated HuggingFace pulls (`pull/` and `internal/app/pullcmd/`):** Add `--hf-token` / `--hf-token-file` (with
     standard `~/.cache/huggingface/token` and `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` fallback at the CLI/pull edge;
     `TestEnvVars_docAndCodeAgree` governs `GOINFER_*` only). Send the `Authorization: Bearer` header **strictly** to
     `huggingface.co` over HTTPS, stripping it on cross-host CDN redirects (`pull/http_hardening_test.go`) and never
     logging it.
  2. **Cold-user CLI and banner cleanup (`internal/app/chatapp/main.go`, `internal/app/serveapp/banner.go`):** Print a
     one-line pointer to `-h` at the top of `--help`, strip internal task IDs, commit hashes, and machine nicknames
     from flag help strings, and replace the inaccurate `"this path is single-threaded"` phrase in the CPU batched-shape
     prefill banner ([`measurements/cold-user-2026-12-12-mbp2.md`](measurements/cold-user-2026-12-12-mbp2.md)).
  3. **Zero-copy GGUF slice-in-place on direct `q4k` loads (`internal/runtime/wbuild/gguf.go:q4kMat`):** When a `.gguf`
     keeps its mapping open on `darch.Weights.GGUF` (already used by `internal/runtime/wbuild/gguf_native.go:nativeExperts`) under
     `DirectLoad: true`, slice contiguous un-permuted `Q4_K`/`Q5_K`/`Q6_K` tensor bytes directly from the mapping
     instead of allocating and copying into a fresh heap `[]byte`. Bit-identical by construction, no default changed,
     and lays the zero-copy foundation for `P1.4`'s kernel-side RoPE permutation and default flip.
  4. Add `changelog.d/` entries, update `docs/flags.meta.json` / [`flags.md`](flags.md) if any `serve` flag was added,
     and run `scripts/refresh_parity_hashes.sh` if `wbuild` hashes are tracked.
- **Red-first tests & gates:**
  - `TestPull_hfTokenSentOnlyToHubAndStrippedOnRedirect` in `pull/http_hardening_test.go`,
    `TestChatHelp_noInternalTaskIDs` in `internal/app/chatapp/`, `TestQ4KDirectLoad_aliasesGGUFMapping` in
    `internal/runtime/wbuild/`, `cmd/lint`, `repotool touched`, `repotool citation-lint`.

---

### Optional bedtime hardware queue (only on explicit owner start, `.claude/skills/night-start/SKILL.md`)

Per `CLAUDE.md` ("Run budget") and `.claude/skills/night-start/SKILL.md`, no unattended GPU/CPU timing queue is started
without the owner's explicit bedtime invocation. When invoked after the code slices above:

1. Preflight `go run ./cmd/repotool night status`, `go run ./cmd/repotool timing-lock status` (`free`), `uptime`,
   `df -h ~`, and `pmset -g batt` (AC power, lid open).
2. Queue and run (with `--deadline 06:30`):
   - **Job N1 (`P0.3` agent `harness-scale` calibration):** Run `goinfer-serve check` and a deterministic multi-tool
     harness prompt across locally cached 1.5B, 3B/4B, and 7B/8B checkpoints on Apple Silicon Metal/CPU to calibrate
     `harness-scale` against real `opencode` tool-edit behavior.
   - **Job N2 (`P1.4` zero-copy GGUF vs. `.giw` baseline measurement):** Pre-registered interleaved ABBA run on an
     Apple M1 Pro comparing `-direct-load -quant q4k` (with `ON-6` zero-copy mapping) against the `.giw` `int4` sidecar
     on cold start, resident footprint, TTFT (K=512, 3,900), and decode tok/s (depth 128, 2,048).
   - **Job N3 (`P1.5` real-checkpoint parity backfill):** Run T3 real-checkpoint parity gates (`GOINFER_HEAVY_TESTS=1`)
     for any of the 18 `experimental: tiny-oracle` families whose released weights are present on local disk.
3. Morning review: `go run ./cmd/repotool night morning` + check PR merge states (`gh pr list --state all --limit 10`
   and `gh run list --limit 10`).
