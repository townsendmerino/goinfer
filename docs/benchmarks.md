# goinfer — capability & performance vs the field

> **What this page is.** An evaluator-facing, provenance-gated comparison of goinfer
> against the engines people actually weigh it against. **Rule:** no number or ✓/✗
> without a traceable source — every cell is either measured (with the goinfer commit +
> date + machine), copied from an in-repo measurement with its doc/commit cited, or
> marked `—` (not applicable / not verified). If you can't trace it, it isn't here.
>
> **This page carries CURRENT claims only.** Every section below is either the current anchor
> for what it measures or a dated row nothing has superseded. Everything superseded, retired or
> withdrawn — with its chronology and its retraction reasoning — lives in
> [`legacy-benchmarks.md`](legacy-benchmarks.md), moved there verbatim. Section IDs (§B2, §B4.1,
> §B8 …) are stable and are cited from code; the *Retired section IDs* index near the end maps
> the IDs that no longer have a block here to where their record went.

## TL;DR — generated from committed grader records (`docs/benchmarks-tldr.json`)

<!-- OPEN DECISION, filed 2026-09-05, carried over from 2026-09-01: should this TL;DR section move
     ABOVE the "What this page is" blockquote? The Apple Silicon rows below already exist either
     way (§A) — this is a pure ordering/presentation call, maintainer's judgment. -->

**Latest: the CUDA peer rows were read on 2027-01-01 against llama.cpp v1.3.0 and Ollama 0.40.26 (§B19), and the Apple Silicon rows on 2026-12-21 and 2026-12-23 (§B17, §B18); the x86 CPU rows are from 2026-12-19 (§B14), and speech recognition from 2026-12-18/19 (§B12).** Earlier re-anchor chronology and superseded readings live verbatim in [`legacy-benchmarks.md`](legacy-benchmarks.md). Regenerate the peer table below with `go run ./cmd/repotool benchmarks-tldr -write`.

> **Note, 2026-12-19: phi3-mini at 3,900 tokens.** Phi-3-mini figures at prompts past 2,047 tokens were measured with full attention, on a file that omits the model's
> 2,047-token window and whose replies break down at that length; they have not been re-measured with the window.
> In this table it covers the x86 row's phi3-mini figures at 3,900 tokens; the CUDA rows of 2027-01-01 and the Apple rows of 2026-12-23 stop at 1,024. Record:
> [`measurements/pf10-steel-vs-fused-gate-2026-12-18/README.md`](measurements/pf10-steel-vs-fused-gate-2026-12-18/README.md).

<!-- begin generated benchmarks-tldr -->
| surface | setting | readings (goinfer ÷ peer) | date & build | source |
|---|---|---|---|---|
| **CUDA decode, short context** (RTX 2070 SUPER 8 GB) | default (`q4k`), depth 128, greedy vs Ollama 0.40.26 / llama.cpp v1.3.0 | 0.5B 1.06× / 0.98× (AHEAD / LEVEL) · 1.5B 1.12× / 1.11× (AHEAD) · 7B 1.03× / 1.03× (AHEAD) · gemma3-1b 1.05× / 0.99× (AHEAD / LEVEL) · phi3-mini 1.05× / 1.04× (AHEAD) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **CUDA decode, short context** (RTX 2070 SUPER 8 GB) | `--quant int4`, depth 128, greedy vs Ollama 0.40.26 / llama.cpp v1.3.0 | 0.5B 1.33× / 1.23× (AHEAD) · 1.5B 1.11× / 1.10× (AHEAD) · 7B 1.04× / 1.04× (AHEAD / no claim) · gemma3-1b 1.27× / 1.20× (AHEAD) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **CUDA decode, deep context** (RTX 2070 SUPER 8 GB) | default (`q4k`), depth 3,900 (`phi3-mini` at 1,024), greedy vs Ollama 0.40.26 / llama.cpp v1.3.0 | 0.5B 0.92× / 0.86× (BEHIND) · 1.5B 1.03× / 1.02× (no claim / LEVEL) · 7B 0.96× / 0.96× (BEHIND) · gemma3-1b 0.87× / 0.81× (BEHIND) · phi3-mini@1024 1.00× / 0.99× (LEVEL) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **CUDA decode, deep context** (RTX 2070 SUPER 8 GB) | `--quant int4`, depth 3,900, greedy vs Ollama 0.40.26 / llama.cpp v1.3.0 | 0.5B 1.10× / 1.03× (AHEAD) · 1.5B 1.01× / 1.01× (LEVEL) · 7B 0.97× / 0.97× (BEHIND) · gemma3-1b 1.01× / 0.95× (LEVEL / BEHIND) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **CUDA prefill (TTFT)** (RTX 2070 SUPER 8 GB) | default (`q4k`), 512 tokens vs Ollama 0.40.26 / llama.cpp v1.3.0 | 0.5B 0.69× / 0.70× (no claim) · 1.5B 0.86× / 0.90× (no claim) · 7B 0.79× / 0.84× (BEHIND) · gemma3-1b 0.65× / 0.67× (no claim / BEHIND) · phi3-mini 0.94× / 0.90× (no claim) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **CUDA prefill (TTFT)** (RTX 2070 SUPER 8 GB) | default (`q4k`), 3,900 tokens (`phi3-mini` at 1,024) vs Ollama 0.40.26 / llama.cpp v1.3.0 | 0.5B 0.57× / 0.56× (BEHIND) · 1.5B 0.95× / 0.92× (BEHIND) · 7B 0.86× / 0.84× (BEHIND) · gemma3-1b 0.56× / 0.55× (BEHIND) · phi3-mini@1024 0.89× / 0.90× (no claim) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **CUDA prefill (TTFT)** (RTX 2070 SUPER 8 GB) | `--quant int4`, 512 tokens vs Ollama 0.40.26 / llama.cpp v1.3.0 | 0.5B 1.45× / 1.47× (no claim) · 1.5B 1.22× / 1.27× (no claim) · 7B 1.03× / 1.10× (no claim / AHEAD) · gemma3-1b 1.31× / 1.32× (no claim) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **CUDA prefill (TTFT)** (RTX 2070 SUPER 8 GB) | `--quant int4`, 3,900 tokens vs Ollama 0.40.26 / llama.cpp v1.3.0 | 0.5B 1.02× / 1.02× (no claim / LEVEL) · 1.5B 1.30× / 1.26× (AHEAD) · 7B 1.10× / 1.08× (AHEAD) · gemma3-1b 1.17× / 1.14× (no claim) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **26B MoE on an 8 GB card** | all-experts-on-GPU int4 sidecar vs CPU-offload Q4_K_M, ctx 2,048 vs Ollama 0.40.26 / llama.cpp v1.3.0 | decode@128 1.57× / 1.56× (AHEAD) · TTFT@512 0.70× / 0.76× (BEHIND) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **26B MoE on an 8 GB card** | all-experts-on-GPU int4 sidecar vs Q4_K_M with an expert cache, ctx 2,048 vs llama.cpp v1.3.0 `--moe-cache-fit` | decode@128 1.26× (no claim) · TTFT@512 0.67× (BEHIND) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **35B MoE conversation on 8 GB** | Qwen3.6-35B-A3B 4-turn conversation vs llama.cpp v1.3.0 at its defaults | r1 (16,375 tok) 1.75× (AHEAD) · r2 1.58× (AHEAD) · r3 1.45× (AHEAD) · r4 (repeat) 0.73× (BEHIND) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **35B MoE conversation on 8 GB** | Qwen3.6-35B-A3B 4-turn conversation vs llama.cpp v1.3.0 `--moe-cache-fit` | r1 (16,375 tok) 0.41× (BEHIND) · r2 0.44× (BEHIND) · r3 0.56× (BEHIND) · r4 (repeat) 0.62× (BEHIND) | 2027-01-01, `e0e51e4d0` (post-v0.28.0) | §B19; [`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md) |
| **x86 CPU decode** (Ryzen 9 5900XT, 16 cores) | depth 128, greedy, boost off, 2,133 MT/s vs Ollama 0.40.24 / llama.cpp v1.2.0 | 0.5B 0.97× / 0.93× (no claim / BEHIND) · 1.5B 0.85× / 0.85× (BEHIND) · 7B 0.96× / 0.96× (BEHIND) · phi3-mini 0.85× / 0.85× (BEHIND) · gpt-oss 20B 0.94× / 0.94× (BEHIND) | 2026-12-19, `v0.27.0` | §B14; [`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md) |
| **x86 CPU decode** (Ryzen 9 5900XT, 16 cores) | depth 3,900, greedy, boost off, 2,133 MT/s vs Ollama 0.40.24 / llama.cpp v1.2.0 | 0.5B 0.88× / 1.16× (BEHIND / AHEAD) · 1.5B 0.82× / 1.04× (BEHIND / AHEAD) · phi3-mini 0.90× / 0.93× (BEHIND) | 2026-12-19, `v0.27.0` | §B14; [`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md) |
| **x86 CPU prefill (TTFT)** (Ryzen 9 5900XT, 16 cores) | 512 tokens, boost off, 2,133 MT/s vs Ollama 0.40.24 / llama.cpp v1.2.0 | 0.5B 1.14× / 1.20× (no claim) · 1.5B 0.79× / 0.89× (BEHIND) · 7B 0.72× / 0.82× (no claim) · phi3-mini 0.82× / 0.86× (BEHIND) · gpt-oss 20B 0.53× / 0.54× (BEHIND) | 2026-12-19, `v0.27.0` | §B14; [`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md) |
| **x86 CPU prefill (TTFT)** (Ryzen 9 5900XT, 16 cores) | 3,900 tokens, boost off, 2,133 MT/s vs Ollama 0.40.24 / llama.cpp v1.2.0 | 0.5B 1.07× / 1.06× (AHEAD) · 1.5B 0.85× / 0.89× (BEHIND) · phi3-mini 0.81× / 0.82× (BEHIND) | 2026-12-19, `v0.27.0` | §B14; [`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md) |
| **Apple Silicon Metal decode** (M1 Pro 16 GB) | depth 128, greedy vs Ollama 0.40.25 / llama.cpp v1.2.0 / mlx-lm 0.32.2 | 0.5B 1.76× / 1.85× / 1.54× (no claim) · 1.5B 1.54× / 1.57× / 1.16× (AHEAD) · 7B 1.48× / 1.48× / 0.97× (AHEAD / AHEAD / no claim) · phi3-mini (`q4k`) 0.99× / 0.97× / 0.63× (no claim / BEHIND / BEHIND) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **Apple Silicon Metal decode** (M1 Pro 16 GB) | depth 3,900 (`phi3-mini` at 1,024), greedy vs Ollama 0.40.25 / llama.cpp v1.2.0 / mlx-lm 0.32.2 | 0.5B 1.17× / 1.30× / 1.09× (no claim) · 1.5B 1.27× / 1.58× / 1.03× (AHEAD / no claim / no claim) · 7B 1.34× / 1.48× / 0.89× (AHEAD / AHEAD / BEHIND) · phi3-mini@1024 (`q4k`) 0.87× / 0.88× / 0.63× (BEHIND) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **Apple Silicon Metal prefill (TTFT)** (M1 Pro 16 GB) | 512 tokens vs Ollama 0.40.25 / llama.cpp v1.2.0 / mlx-lm 0.32.2 | 0.5B 1.18× / 1.31× / 1.10× (no claim) · 1.5B 1.10× / 1.18× / 1.02× (no claim) · 7B 1.16× / 1.22× / 1.03× (no claim) · phi3-mini (`q4k`) 0.87× / 0.88× / 0.75× (BEHIND / BEHIND / no claim) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **Apple Silicon Metal prefill (TTFT)** (M1 Pro 16 GB) | 3,900 tokens (`phi3-mini` at 1,024) vs Ollama 0.40.25 / llama.cpp v1.2.0 / mlx-lm 0.32.2 | 0.5B 1.27× / 1.28× / 0.97× (AHEAD / AHEAD / no claim) · 1.5B 1.15× / 1.15× / 0.95× (AHEAD / AHEAD / BEHIND) · 7B 1.14× / 1.14× / 0.94× (AHEAD / AHEAD / BEHIND) · phi3-mini@1024 (`q4k`) 0.85× / 0.88× / 0.74× (BEHIND / no claim / no claim) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **Apple Silicon CPU decode** (M1 Pro 16 GB) | Qwen int4, greedy vs llama.cpp v1.1.1 | 0.5B@128 0.88× (BEHIND) · 0.5B@3900 0.94× (no claim) · 1.5B@128 0.79× (no claim) · 1.5B@3900 0.67× (no claim) | 2026-12-21, `c9cd44dee` (post-v0.27.0) | §B17; [`measurements/arm64-cpu-peer-2026-12-21/README.md`](measurements/arm64-cpu-peer-2026-12-21/README.md) |
| **Apple Silicon CPU decode** (M1 Pro 16 GB) | phi3-mini (`q4k`), greedy vs Ollama 0.40.25 / llama.cpp v1.2.0 | phi3-mini@128 0.57× / 0.57× (no claim) · phi3-mini@1024 0.63× / 0.72× (no claim) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **Apple Silicon CPU prefill (TTFT)** (M1 Pro 16 GB) | Qwen int4 vs llama.cpp v1.1.1 | 0.5B@512 1.22× (no claim) · 0.5B@3900 1.01× (no claim) · 1.5B@512 1.08× (no claim) · 1.5B@3900 0.96× (no claim) | 2026-12-21, `c9cd44dee` (post-v0.27.0) | §B17; [`measurements/arm64-cpu-peer-2026-12-21/README.md`](measurements/arm64-cpu-peer-2026-12-21/README.md) |
| **Apple Silicon CPU prefill (TTFT)** (M1 Pro 16 GB) | phi3-mini (`q4k`) vs Ollama 0.40.25 / llama.cpp v1.2.0 | phi3-mini@512 0.82× / 0.82× (BEHIND) · phi3-mini@1024 0.86× / 0.87× (BEHIND) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **Speech recognition, served** (RTX 2070 SUPER 8 GB) | 73 LibriSpeech clips, greedy vs llama.cpp v1.2.0 / whisper.cpp v1.9.6 | Qwen3-ASR 0.6B 1.72× (AHEAD) · Whisper large-v3-turbo 0.68× (BEHIND) · Whisper small 0.37× (BEHIND) · Voxtral Mini 3B: — *(gap: llama.cpp refuses its audio at default settings)* | 2026-12-18, `a7ab2d1e3` | §B12; [`measurements/is-asrm2-2026-12/RESULTS.md`](measurements/is-asrm2-2026-12/RESULTS.md) |
| **Speech recognition, served** (Ryzen 9 5900XT, 16 cores) | 73 LibriSpeech clips, greedy, default threads vs whisper.cpp v1.9.6 / llama.cpp v1.2.0 | Whisper large-v3-turbo 1.49× (AHEAD) · Whisper small 0.64× (BEHIND) · Qwen3-ASR 0.6B 0.99× (no claim) | 2026-12-19, `02ba5a4e9` / `678435ed0` | §B12; [`measurements/is-asrm2-2026-12/RESULTS.md`](measurements/is-asrm2-2026-12/RESULTS.md) |
| **Total request time** | end-to-end crossover vs peers | — *(gap: not re-derived since the prefill re-anchor)* | — | [`legacy-benchmarks.md`](legacy-benchmarks.md) §B2 |
<!-- end generated benchmarks-tldr -->

| | verdict | source |
|---|---|---|
| **Apple Silicon CPU prefill vs our own past** | **8.61× faster than the pre-2026-09-01 record at 3020 tokens** (334.9 s → 38.9 s); the rate no longer falls with length (78.4 → 77.7 tok/s where it used to collapse 51.5 → 9.0) | §A |
| **Cold start & footprint** | **goinfer alone** — first token in **0.48 s**, **77 MB** resident, model compiled *into* the binary | §A, Table 1 |
| **Peer-independent** | pure Go, `CGO_ENABLED=0` (no libcuda/libnvrtc linked), **bit-identical** decode, HF logit-parity gate as a contract | Table 1 |
| **goinfer does not have** | continuous batching as the native servers do it (a dense model's concurrent generations do batch their decode steps on Metal, CUDA and CPU since 2026-09-26/27, MC3; MoE, recurrent and hybrid families serve one generation at a time; `docs/server.md`) · GPU breadth · broad multimodal (images and audio in on some families, text out only: no image generation, speech output or video; [`multimodal.md`](multimodal.md)) · 72 architectures ʲ vs peers' dozens | Table 1 |

**One-line reading:** goinfer is a single-request-first engine that trades breadth for a static binary,
no native dependency, and a decode you can reproduce bit-for-bit. **On an RTX 2070 SUPER at its defaults** (2027-01-01, §B19) it decodes faster than Ollama
after a short prompt on all five dense models read (1.03–1.12×), and than llama.cpp v1.3.0 on three of them, level on the other two; after 3,900 tokens it is ahead of neither on any, and its first token
is behind them, or has no graded claim, in every cell. With `--quant int4` it leads on short-prompt decode by 1.04–1.33× on the four models read, with no claim against llama.cpp on the 7B, and on the first
token after 3,900 tokens on the 1.5B and 7B (1.08–1.30×). **On a mixture-of-experts model larger than that card** it decodes the 26B faster than Ollama and than llama.cpp at its defaults (1.57× and 1.56×) and
starts its reply later; on the 35B's long conversation it is ahead of llama.cpp at its defaults on three requests of four, and behind llama.cpp with `--moe-cache-fit` on all four (0.41–0.62×).
**On an M1 Pro's GPU** it decodes faster than Ollama on the 1.5B and 7B (1.27–1.54×) and its first token after 3,900 tokens is ahead of Ollama and llama.cpp on
all three Qwens (1.14–1.28×); mlx-lm is ahead of it on the 1.5B's and 7B's first token there and on the 7B's decode. On phi3-mini goinfer is behind, or has no graded claim,
in every cell. **On a CPU it is mostly behind:** decode at depth 128 reads 0.85–0.96× llama.cpp on x86 (2026-12-19, §B14) and 0.57–0.88× on the M1 Pro (§B17, §B18).
Where it loses it loses honestly, and the losses are in this table rather than below it.

> **The lane.** goinfer runs open-weight model weights *in-process, in pure Go* — the
> single-file, zero-install, HF-parity-gated lane. The native engines (llama.cpp,
> Ollama, vLLM, mistral.rs) are far broader, and — against **current** Ollama (0.40.25 and 0.40.26, 2026-12 and 2027-01) —
> faster or at parity on most surfaces. The GPU backends are the exception on decode: against current peers (CUDA 2027-01-01, §B19; Metal 2026-12-23, §B18) the cgo-free CUDA backend is
> ahead of Ollama at depth 128 on all five dense models read, and of llama.cpp v1.3.0 on three and level on two, and Metal is ahead of both on the 1.5B and 7B and mixed against mlx-lm.
> The first token is the weak side on CUDA at the default quant. Its durable wins are
> peer-independent: pure-Go/no-native-dep, model-in-binary, bit-identical decode, and running a 26B
> **fully GPU-resident** on an 8 GB card (§B4 — current Ollama also runs it on 8 GB, via CPU
> offload; goinfer's distinction is all-experts-on-GPU, not that peers can't run it. It also
> decodes faster than Ollama there, 1.57× at ctx 2048, and starts its reply later — an architecture comparison,
> 2027-01-01, §B19). The Go *bindings*
> (gollama.cpp, yzma) reach llama.cpp's speed but still ship its native `.so`.
> **The pure-Go lane is occupied.** `goccy/go-llama` (MIT, active) runs llama.cpp in-process with
> no cgo, no shared library and no wasm runtime at execution time, by compiling it to
> `wasm64-wasip1` and transpiling that to Go (`goccy/llamawasm2go` v0.2.4, llama.cpp base b10223 /
> `11924d4c`). It inherits llama.cpp's kernels and model coverage. Its engine is single-threaded —
> no `pthread_create` and no ggml threadpool symbols in the bundle, `ContextParams.NThreads`
> (`llama.go`) documents the clamp to 1, and its own `scripts/bench-compare.sh` runs native
> `llama-bench` with `-t 1` to match — GGUF-only, with no GPU backend. What separates goinfer is
> narrower than the lane: it implements the forward pass rather than inheriting one, which is what
> carries multi-threaded CPU decode, a GPU backend, checkpoint formats beyond GGUF (safetensors,
> GPTQ, AWQ), and compiling the model **into** the binary. No head-to-head numbers exist in either
> direction; neither project has published any. It trades peak throughput and breadth (no continuous batching,
> image and audio input on some families only, CPU-slow — 72 architectures ʲ) for a static binary that
> boots in ~0.5 s.

> **Anchor stack for the CUDA rows of §B1 to §B10: driver `595.91.07`, Nobara 44 / kernel 7.2.0, CUDA 13.2, since
> 2026-08-26. §B16 is on driver `620.70.06`, kernel 7.3.4, and §B19 on `620.85.02`, kernel 7.3.8.** The box's OS and driver stack was replaced on 2026-08-25, which under this repo's
> rules forced a deliberate re-anchor of every Linux row; that work is **finished** (closed
> 2026-08-31) and parity was re-established before any timing — `gate gpu` PASS at `a161bd6`,
> 24/24 PTX byte-identical. The chronology, per-leg discharge notes and the retirements are in
> [`legacy-benchmarks.md`](legacy-benchmarks.md). Re-measure with `go run ./cmd/repotool bench-peer` (peer
> Ollama v0.32.5 at `~/ollama-0325`, both sides over HTTP, interleaved) — **not**
> `bench_compare.sh`, which by its own design note never drives the peer.

---

## Methodology (non-negotiable — applies to every number on this page)

A measurement enters a table **only if it satisfies all of**:

- **Same machine** for goinfer and any peer it's compared against (rig named per row).
- **Same model checkpoint** and **same quant** — the exact GGUF/`.giw` named.
- **Greedy decode, fixed seed** (we measure the engine, not sampling luck).
- **Pinned versions**: goinfer commit + each peer's version, inline.
- **Date** of the run, and a **thermal note** (plugged in, warm, repeated runs, median).
- **Local disk only** — the checkpoint is read from local NVMe/SSD. A model read from the
  SMB archive mount is **not a measurement**; see *Model storage* below.
- **COUNT TOKENS FROM THE ENGINE'S OWN `usage`, NEVER BY COUNTING SSE FRAMES — AND THE ERROR DOES
  NOT CANCEL IN A RATIO.** A chunk is not a token: streams hold bytes back for UTF-8 continuation and
  stop-string matching, so several tokens can share one frame and frame-counting under-reads, always
  downward. The tempting argument is that a peer ratio is safe because both sides are biased the same
  way. **Measured 2026-08-27/28 across 130 recorded cells, they are not:**

  | engine | tok/chunk range | worst single cell |
  |---|---|---|
  | goinfer | 1.0000 – 1.0456 | phi3-mini T=0.6 |
  | Ollama | 1.0000 – **1.0909** | 1.5B T=0.4 |

  On the SAME cell the two engines differ by up to **9 points** — goinfer at 1.0000 where Ollama
  reads 1.0909 — so a chunk-counted paired difference carries a residual in the peer's favour rather
  than cancelling. The peer harness (`go run ./cmd/repotool bench-peer`) now takes each side's reported `usage` where the engine gives one
  and records `tokens_per_chunk` per cell, so this is a checked number and not an assumption. **Read
  that column on every peer run.**

  Those same rows exposed a second thing worth checking for: Ollama returned **576 tokens where 3072
  were requested** on one cell (1.5B, T=0.4), i.e. its completions terminated early. A cell that
  generated a fifth of the requested tokens is not the cell it claims to be, whatever its rate says.
  The Ollama figures here come from temperature-only cells: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.
- **A REPLY THAT ENDS EARLY IS NOT A SLOW ONE, AND THE PROMPT DECIDES WHETHER IT DOES.** Every engine
  honours end-of-turn, and none of the three can be told symmetrically not to (Ollama rejects
  `ignore_eos` as an invalid option). **Measured 2026-09-25:** on the old `"Continue this text. the
  the …"` prompt, replies ended at 34–58 of 64 tokens and voided 7 of 24 decode cells in the
  pre-registered peer sweep ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md)).
  Which cells stopped was noise, not engine behaviour: a near-tie flipped by quantization
  (goinfer's gemma3-1b stopped at 34 on int4 and 54 on f32, llama.cpp at 51) and prompt-cache state
  (llama-server's gemma3-1b stopped at 51 on a cold request and ran to 64 on every warm repeat, so the
  timed repeats and the cold warm-up disagree). Two fixes, both in the harness:
  - **The prompt asks for a long reply** (`prompts.json` format `essay-v2`: filler, then "The text
    above is only filler. Now write a long, detailed essay about the history of the printing
    press."). It ran to 64 tokens on goinfer, Ollama and llama.cpp, cold and warm, at every depth
    tried on the 0.5B/1.5B/7B, gemma3-1b and phi3-mini.
  - **The token gate is proportional and stamped per cell** (`counts.token_gate` in the results
    JSON, from the per-completion `counts.completion_tokens`; `counts.warmup_tokens` records the cold
    request). A cell is **void** only if some completion returned fewer than half the requested tokens
    (floor 10) or the engine reported no count; **short** cells are graded with their counts shown.
    A pre-registration should adopt this rule rather than the 2026-09-25 one (≥ 95%), which voided
    cells whose rates matched their neighbours.
- **`scripts/prompts.json` IS CALIBRATED FOR TOKEN DEPTH AND IS NOT VALID INPUT FOR ANY
  CONTENT-DEPENDENT MEASUREMENT.** Every prompt in it is repeated filler (`"the the the … the"`)
  followed by one fixed instruction (format `essay-v2` since 2026-09-25; before that,
  `"Continue this text. the the … the"`, whose short replies are the bullet above; each result
  records `prompt_format`). For throughput that is correct and deliberate —
  decode cost per token does not depend on which tokens they are, and filler hits exact token
  counts. For anything whose value depends on WHAT IS GENERATED — speculation acceptance, drafter
  hit rates, optimistic-forward overlap — it measures a regime the engine never serves.
  **Measured 2026-08-27/28:** the same optFwd A/B on filler vs a 127-token prose paragraph moved by
  up to **9.4 percentage points on one cell**, turning a measured 5.1% WIN into a 4.3% LOSS and
  shifting a model's break-even temperature from 0.95 to 0.37. Use a realistic prompt and say which
  one; `docs/spec/10-optfwd-gate.md` has the procedure and the raw cells.
- **A longer measurement window does NOT reliably buy precision — check before spending on it.**
  The intuition is that averaging over N tokens shrinks the spread as 1/sqrt(N), so a noisy cell can
  be fixed by measuring for longer. **Measured 2026-08-27, it does not hold here.** Per-window
  coefficient of variation over decode windows of 64 / 128 / 256 tokens:

  | model | 64 | 128 | 256 | 1/sqrt(N) would predict at 256 |
  |---|---|---|---|---|
  | phi3-mini (sampled) | 3.29% | 2.59% | 1.75% | 1.65% |
  | 1.5B (sampled) | 7.86% | 6.40% | **6.89%** | 3.93% |

  The 1.5B gets **worse** from 128 to 256. There is a persistent per-window component that averaging
  cannot touch, so past some length a longer window costs more tokens for the *same* confidence —
  total cost scales as CV²·N, and CV stops falling while N keeps rising. In that case 64-token
  windows were **3.3x cheaper** than 256 for equal power.

  **The general rule: treat "measure for longer" as a hypothesis to test on two window lengths, not
  a lever you can pull.** Where the noise is a property of the mechanism rather than of sampling —
  a speculative hit/miss lottery here — it survives averaging and the floor is where you land.
  Raw: `docs/measurements/g26-winvar-*.json`; the reasoning it fed is `docs/spec/10-optfwd-gate.md`.
- **Verified-idle box, with the machine state recorded beside the number** — load average at the
  start of the run, and nothing else of ours running. Added 2026-08-25 after this list failed to
  catch a bad number: a 3020-token prefill timing came back **1587.1 s** where three later
  measurements of the identical thing give ~350 s. It satisfied every other bullet on this list —
  same machine, same checkpoint, same quant, dated — and was wrong by 4.5×, most likely because an
  abandoned prefill from a killed client was still burning a core (the defect now fixed as G18).
  It survived into three documents and a release note before a disagreeing instrument caught it.
  **A number with no recorded machine state cannot be argued with later**; that is what made this
  one expensive rather than merely wrong. See the withdrawn G15 in a private queue.

  **macOS qualifier, added 2026-09-17.** The rule above was written against the Linux rig, which
  is headless and idles at load 0.00 — on that box, `BENCH_MAX_LOADAVG=1.0` (the peer harness's
  default) is trivially achievable and "idle" means what it says. The MacBook is not that box: a
  full desktop session (WindowServer, Dock, an IDE, this repo's own agent sessions) carries a
  nonzero floor that does not go away by closing windows — **measured 2026-09-17**, a "quiet as it
  gets" MacBook (2 editor windows, nothing else user-facing) held 1-min load average **1.2–2.4**
  sustained, spiking to **3.5–6.8** for several minutes under a macOS telemetry-daemon burst
  (`duetexpertd`/`logd`, not this repo's process or user activity) that neither party could
  identify a cause for or shut down. A `BENCH_MAX_LOADAVG=1.0` run on this rig spent over ten
  minutes retrying a single cell and still timed out. Chasing a literal-zero-load Mac is not a
  fight worth having — it does not converge, and the two real CUDA-side mistakes this qualifier's
  own sibling section exists to avoid (`Re-run 2026-09-17` below) were about silent state
  corruption and scope leakage, not about a loaded box, so the lesson does not transfer unmodified.
  **Mac rows therefore use `BENCH_MAX_LOADAVG=2.0`** (roughly 20% aggregate utilization on this
  10-core M1 Pro) instead of the Linux-implicit near-zero floor, and compensate with more
  repetitions on the cells cheap enough to afford it (`BENCH_RUNS`, see `cmd/repotool/bench_peer_config.go:bpGenParams`'s own
  §B5/phi3-mini precedent for why the run count itself has to be recorded, not just raised) —
  **statistical averaging over environmental purity**, on the theory that discarding outliers from
  more samples finds the real number faster than gating harder ever will on a machine that will
  not go quiet. The machine-state-recorded-beside-the-number half of this rule is UNCHANGED — every
  Mac row still carries its load average and thermal note, same as every other row; only the
  ACCEPTANCE THRESHOLD is platform-specific, and it is why the threshold used is now a stated fact
  next to the number, not a silent assumption.

  **Update 2026-10-02: on the Mac the default gate is no longer the load average.** `bench_peer.py`
  now defaults to `BENCH_IDLE_GATE=instant` on darwin: before each cell it samples the share of all
  CPUs busy (≤ `BENCH_MAX_BUSY`, 10%) and checks that no other timed workload is running. TE1
  attempt 5 passed its pre-registration (`docs/completed/task-test-efficiency-2026-09.md`): the A/A
  spread matched the load gate's (RMS ratio 1.04), and the gate held through an all-core hog and
  released within 10 s. Linux keeps the load gate at 1.0 for `bench-peer`. A Mac row records which gate admitted
  it, and rows from before this date were admitted by the load average as described above.

  **Update 2026-12-14: `BENCH_IDLE_GATE=instant` validated on Linux.** On an RTX 2070 SUPER / Ryzen 9
  5900XT box (`serve-cuda` v0.27.0 A/A, 1.5B @ 128, 4 ABBA blocks / 12 pairs per gate), `instant`
  matched and beat the load gate's A/A spread (RMS `ln(A/A)` 0.074% vs 0.188%, ratio 0.39), held
  through a 32-thread CPU hog at 100.0% busy, and released 6.4 s after the hog stopped
  ([`measurements/te1-linux-instant-2026-12-14/README.md`](measurements/te1-linux-instant-2026-12-14/README.md)).
  `repotool bench-peer-suite` defaults to `-idle-gate instant` on both Linux and macOS.

Anything not matching all of these is `—` and a re-measure, never a guess. This page
exists *because* a sloppy comparison is worse than none: `docs/completed/gpu-assessment.md`
caught one of its own early runs comparing a **Qwen1.5-1.8B q4** against the
**Qwen2.5-1.5B** target (a 191 tok/s number) and discarded it. Same-checkpoint,
same-quant, same-machine is the whole discipline.

Reproduce a row with `go run ./cmd/repotool bench-peer` ([`cmd/repotool/bench_peer_run.go`](../cmd/repotool/bench_peer_run.go)), the peer harness, which drives both engines over
their own HTTP servers ([Reproduce it](#reproduce-it)). [`scripts/bench_compare.sh`](../scripts/bench_compare.sh) is for
goinfer-against-goinfer work only: it drives no peer.

**Two pinned peers — a CURRENT one and a historical one.** A live competitive claim must be
measured against the *current* peer; a *reproducible* historical row is kept beside it. As of
2026-08-04:
- **Current: Ollama v0.32.5** (2026-07-27) at `~/ollama-0325` (`OLLAMA_HOST=127.0.0.1:11436
  OLLAMA_MODELS=~/ollama-0325/models LD_LIBRARY_PATH=~/ollama-0325/lib/ollama
  ~/ollama-0325/bin/ollama serve`). **All current §B2 claims use this** (see the re-anchor box in §B2).
- **Historical: Ollama 0.5.7** (2025-01-16) at `~/ollama-587/bin/ollama` (port 11435). Kept ONLY to
  reproduce the labeled-historical rows, all of which are now in `legacy-benchmarks.md` §B2 — it is
  **~18 months stale** and must **never** back a current claim. The original §B2 tables were measured
  against it; that was the bug corrected on 2026-08-04.

Both import the 1.5B as `q15`. When re-measuring, use v0.32.5; keep 0.5.7 for the historical rows.

**Forward vs serve split (new — future rows may state both).** Every published row here is a
**serve-path, client-wall-clock** number (prefill, sampling, detok, HTTP all inside it) — the
methodology-symmetric bar, and it stays. But a direct decomposition now exists
(`GOINFER_DECODE_TIMING=1`, `docs/completed/task-moe-streaming.md`): on the 26B the greedy **forward** is
~36 ms/tok while the **serve** number is ~57 ms/tok, the gap being **prefill amortization** (sequential
full-logits prefill, no batched `PrefillLast`) plus context-depth growth — *not* a per-token serve tail
(greedy `sample`/`embed` ≈ 0). So future rows may state both a forward rate and a wall-clock rate, the
way §B2 already prints Ollama's decode-only rate alongside its wall clock — with the wall-clock number
remaining the one that counts for a peer comparison. Existing rows (incl. §B4's 16.98 tok/s, re-confirmed)
are correctly measured and unchanged.

**New in `bench_peer.py` (2026-09-12), not yet reflected in any row on this page:**

- **A goinfer-vs-goinfer before/after A/B** (`BENCH_ENGINES=goinfer,goinfer_old,...`, `SERVE_OLD` /
  `GOINFER_SERVE_*_OLD`): a second, named-prior-commit binary interleaved against the current one
  AND a real peer in one sweep, so a "did the last N days move this row" question gets the same
  session-interleaving discipline as a peer claim already does, not a comparison against a number
  written in a prior doc. Record the old binary's commit in the path you give it
  (`serve-cpu-c7ef16a`, not just `serve-cpu-old`) — the binary itself carries no `-version` flag,
  so the path is the only provenance for which commit it was built from.
- **An RSS column** (`rss_peak_kb`/`rss_peak` per cell): peak resident set of the WHOLE process
  group the cell's server launched, polled every 200ms, not a single post-hoc sample. Group, not
  the one PID this harness itself spawns — found live smoke-testing this, not assumed: Ollama's
  `ollama serve` is a thin supervisor whose child `llama-server` process holds the actual model
  weights, so sampling only the parent PID measured the supervisor's own overhead (tens of MB) and
  would have reported Ollama's memory footprint as near-zero, backwards from the true number (1.5
  GB, confirmed for a 1.5B q4_k_m checkpoint). Subject to the same darwin RSS caution already on
  record for a different memory guard in this repo (CLAUDE.md's "a guard that INVERTS" note): the
  OS can reclaim clean pages under pressure, so RSS can under-report true peak on a loaded box —
  useful as a same-session comparative number between engines, not as an allocation-accurate one.
- **Embeddings throughput** (`BENCH_EMBED_LENGTHS`, `GOINFER_EMBED_MODEL`): goinfer's
  `-embed-model` path (a CodeRankEmbed-family HF dir, not a GGUF) against Ollama's `nomic-embed-text`
  — the same NomicBERT architecture family, confirmed via `internal/app/serveapp/embeddings_test.go`'s
  own compatibility table, but NOT the same weights or quantization. A throughput comparison only;
  never present it as a quality/parity claim, the same restriction §M26 above already states for
  its own cross-provenance quant pairing.
- **Vision TTFT, one image** (`BENCH_VISION=1`, `BENCH_VISION_MODEL`): goinfer's served
  `/v1/chat/completions` (image content part) against Ollama's `/api/chat` (`images` field),
  time-to-first-token only. This is a NEW instrument, not a re-measurement of the 31.3 s/image
  SigLIP-tower row above — that figure comes from an in-process Go driver timing the tower alone;
  this one is a served-HTTP round trip on both sides. Both are evidence about the same underlying
  cost; they are not the same number and must not be plotted as if they were.

None of the four above has a published row yet — see `docs/measurements/` for the first pass once
one exists, following this page's own Methodology bullets above (same machine, same checkpoint,
pinned versions, dated, thermal note, verified-idle box).

---

### Prompt changes that move comparability

- **2026-10-09: ChatML templates' own default system message.** A Qwen 2.5 checkpoint (text, coder or VL) now gets the
  system message its own template inserts when a request has none: "You are Qwen, created by Alibaba Cloud. You are a
  helpful assistant." (Qwen2.5-VL: "You are a helpful assistant."). Before, goinfer sent no system turn
  (`chat/default_system.go`; owner, 2026-10-09).
  - This matches HF, llama.cpp and Ollama, so peer rows become more like for like.
  - **A goinfer-against-goinfer A/B across this change (`goinfer_old` built before it) compares different prompts for
    these models.** A row's prompt token counts from `usage` show it: about +20 tokens on Qwen 2.5 text without a system
    message.
  - Qwen 3, Mellum and every family whose template declares no default are unchanged.

### Sampling changes that move comparability

- **2026-10-17: sampled configs send temperature, top_p and top_k to every arm.** Since goinfer `352fea05`, a request that
  omits a sampling field gets the model's recommended value where the checkpoint carries one (`docs/server.md`, "Sampling
  defaults"); Ollama already applied its own (top_k 40, top_p 0.9). The peer harness's sampled configs now send all
  three to every arm, "off" values included (top_p 1.0, top_k 0), and `cmd/repotool/bench_peer_test.go:TestBenchPeer_SamplingAndQuant` holds every
  arm's payload to it.
  - **A sampled-config reading taken after `352fea05` and before this change is not comparable**, with peers or with
    goinfer before `352fea05`, for a model that carries recommended values: goinfer's arm took e.g. top_k 64 on a Gemma 4
    GGUF that no other arm received.
  - **The "notrunc" rows before this change sent no top_k or top_p**, so Ollama's arm took its own (documented defaults
    top_k 40 and top_p 0.9, unless the model's Modelfile sets others; not checked per model) while goinfer's sampled the
    whole vocabulary. A new reading of the same config does not continue those rows.
  - `greedy` (temperature 0) and `own_defaults` (nothing sent, by design) are unchanged.
  - **`min_p`:** goinfer has no `min_p` request field, so a model that recommends one gets it on goinfer's arm only (no
    checkpoint in the Mac bench set carries one, checked 2026-10-17).
- **2026-10-17, later: the same seed, context, `min_p` and quant class on every arm.**
  - Every sampled config sends `seed 1` to every arm, and `min_p 0` to Ollama and llama-server (goinfer has none).
  - Every arm gets the same context: goinfer `-ctx`, Ollama `num_ctx` and llama-server `--ctx-size` are all 4096 unless the
    run pins one. Before, goinfer ran at its own default context. mlx-lm has no context setting, and its cells record that.
  - A run whose arms load different quant classes is refused unless it is marked unmatched. The classes are read from the
    peer's file and goinfer's decode path, and each cell records both labels. phi3-mini's default is now `q4k`, 4-bit like
    its Q4_K_M peers. Before, it was `int8int8`.
- **2026-10-17, evening: every config sends every arm `seed 1`, greedy and `own_defaults` included.**
  - mlx_lm.server routes a request by its seed (0.31.3, `server.py` `_is_batchable`). With a seed it takes the one-request
    `stream_generate` loop; without one, the batch engine, whose one-client decode is slower.
  - Before, the greedy config sent MLX no seed and the sampled configs did. MLX's greedy rows therefore ran the batch
    engine and its sampled rows the one-request loop: the 2026-10-17 Metal run read MLX 110.8 tok/s greedy and 136.2
    untruncated on the 1.5B (`docs/measurements/peer-notrunc-2026-10-17.md`).
  - **An MLX greedy row from before this change is not comparable with one after it.** goinfer, Ollama and llama-server
    rows are unaffected: none of them changes path on a seed.
  - Each MLX cell records `mlx_path`. `temp0.8_topk40_topp0.9_unseeded` is a diagnostic that sends no arm a seed, and it is
    never a comparison row.
  - A reading before this change is not continued by one after it.

## Model storage — archive remote, benchmark local

> **This section is the authority on where a measurement may read its checkpoint from.**
> `CLAUDE.md` states the rule and the two forbidden roots and points here; nothing else should
> restate the detail. Consolidated 2026-08-26 after the rule was found in three places, complete
> in only this one.

**Models are stored on the Linux box and benchmarked from local disk only. Nothing that
produces a number is ever read over the network mount.** Paged decode over SMB turns
weight loading into network round-trips at arbitrary times during the run, so the result
silently measures the LAN and the server's disk instead of the engine — and it fails
*quietly*, producing a plausible-looking number rather than an error. That is exactly the
class of bad row the Methodology gate above exists to reject.

| | Path | Role |
|---|---|---|
| Archive | `//192.168.1.240/models` → `/srv/models` (5.5 TB ext4) | **Cold storage. A bench surface for neither machine** — it is a 5400 rpm SMR disk. |
| MacBook bench set | `~/models` (internal SSD) | The only place a darwin/Metal row may be measured from. |
| Linux bench set | `/home/francis/models` (NVMe) | The only place an amd64/CUDA row may be measured from. Unchanged by the archive. |

Note the Linux box benches from its **own NVMe `~/models`**, not from `/srv/models`. The
archive is storage on both machines, never a read path for a timed run.

**`/srv/models` needs saying out loud, because the `/Volumes/` rule does not reach it.** On the
MacBook the archive is only ever a network mount, so "don't benchmark over the network" and "don't
benchmark from the archive" are the same sentence. On the Linux box they are not: `/srv/models` is
a local mount point on the very machine that measures every CUDA row, so a reader applying "measure
from local disk" can satisfy it and still be reading the 5400 rpm SMR archive. Same wrong number,
no network involved, and no rule violated as the older phrasing was written. Both roots are
therefore named wherever the rule appears.

### Working from the archive

`~/bin/models-pull` copies a checkpoint from the archive onto local disk before you
benchmark it; `models-push` archives a local one and refuses to report success unless the
byte counts match on both sides. Both ride **rsync over SSH**, not SMB, so the share does
not need to be mounted.

```sh
models-pull -l                     # list the archive
models-pull -l qwen                # filtered
models-pull qwen3.6-35b-a3b-int4.giw   # archive -> ~/models, resumable
models-push my-new-download.gguf       # ~/models -> archive, size-verified
```

They honour `MODELS_HOST` (default `nobara`), `MODELS_ARCHIVE` (`/srv/models`) and
`MODELS_LOCAL` (`~/models`).

**Mount the share only to browse it, and unmount when done.** It is deliberately not
automounted: a permanently-present `/Volumes/models` is precisely how a checkpoint path on
the mount ends up in a benchmark by accident. **If a row's model path starts with `/Volumes/`
or with `/srv/models`, the row is void** — re-measure it from the local bench set (on the
MacBook, after a `models-pull`; on the Linux box the file is already on the NVMe, so this is a
path mistake rather than a missing copy).

---

## Table 1 — Capability matrix

Durable, mostly-boolean axes. goinfer's `✗` stay in the table. Legend: **✓** yes ·
**✗** no · **~** partial / caveated · **—** not verified or N/A. Peer cells verified
against each project's repo/docs on **2026-06-10** (citations in *Sources*); the `go-llama`
column on **2026-08-27**; re-verify at each goinfer tag. Its `—` cells are unchecked, not
absent — this pass read the engine and packaging, not the library surface.

| Capability | **goinfer** | llama.cpp | Ollama | mistral.rs | vLLM | Go bindings¹ (gollama.cpp · yzma) | pure-Go ports² (llama2.go) | go-llama³ (goccy) |
|---|---|---|---|---|---|---|---|---|
| Runs weights in-process, **no native dep** | ✓ pure Go, no cgo ᵃ | ✗ *is* the C/C++ lib | ✗ spawns native `llama-server` (GGUF) + MLX ᵇ | ✗ Rust; GPU links CUDA/Metal | ✗ Python + PyTorch + CUDA | ✗ dlopen prebuilt llama.cpp `.so/.dll/.dylib` ᶜ | ✓ genuinely pure Go | ✓ pure Go, transpiled wasm ᵏ |
| Single static binary, zero install | ✓ ᵃ | ~ standalone binary, model separate | ~ binary + `llama-server` companion ᵇ | ~ one CLI binary; GPU needs CUDA/Metal | ✗ pip / Python env | ✗ needs the native lib ᶜ | ✓ (but toy) | ✓ (bundle ~126 MB) ᵏ |
| Model **embeddable in the binary** | ✓ `.giw` mapped from the image ᵈ | ✗ | ✗ | — | ✗ | ✗ | ✗ | — |
| HF logit-parity gate (a contract) | ✓ ᵉ | — | — | — | — | — | — | — |
| Constrained / structured decode | ✓ **struct-derived** grammar ᶠ | ✓ GBNF + JSON-schema | ✓ JSON schema | ✓ grammar + strict schema | ✓ xgrammar / `guided_json` | — | ✗ | — |
| OpenAI-compatible server | ✓ pure stdlib ᵍ | ✓ `llama-server` | ✓ | ✓ (+ Anthropic) | ✓ (heavy deps) | ✗ (library only) | ✗ | — |
| LoRA adapters | ✓ PEFT, merged at load ʰ | ✓ | ✓ | ✓ | ✓ | — | ✗ | — |
| GPU | ~ WebGPU (broad residency) + **cgo-free CUDA & Metal** (dense + MoE; `features.go`-gated) ⁱ | ✓ CUDA/Metal/Vulkan | ✓ CUDA/ROCm/Vulkan/Metal | ✓ CUDA/Metal | ✓ CUDA/TPU/+ | ✓ inherits llama.cpp | ✗ CPU only | ✗ no GPU backend ᵏ |
| Continuous batching | ✗ | ✓ | ~ parallel slots via llama-server ᵇ | ✓ | ✓ PagedAttention | — | ✗ | — |
| Multimodal (vision/audio) | ~ **vision in** (Gemma 3 VL + Qwen2.5-VL, pure-Go SigLIP/ViT → serve + agent; **31.3 s/image CPU** (SigLIP) — 2026-09-08 row, §A; `-tags gpu` webgpu resident figure (18.8 s) not re-measured at this row's date; no audio; **2026-10-02: five families now (Gemma 3, Gemma 4, Qwen2.5-VL, Qwen3.5+ dense, GLM-OCR), and a CUDA Gemma 3 tower is 4.1 s/image since 2026-09-21, `docs/multimodal.md` status; audio input since then (Whisper, Gemma 4 E2B/E4B, Qwen3-ASR, Voxtral), its peer comparison is §B12: on CUDA, 2026-12-18, Qwen3-ASR AHEAD and Whisper BEHIND; on the CPU, 2026-12-19, Whisper large-v3-turbo AHEAD, Qwen3-ASR level, Whisper small BEHIND**) | ✓ | ✓ | ✓ | ✓ | ~ (yzma VLMs; gollama —) | ✗ | — |
| Model coverage | ~ **72 architectures** ʲ | ✓ dozens | ✓ broad | ✓ broad | ✓ 200+ | ✓ inherits llama.cpp | ✗ Llama-2 toy | ✓ inherits llama.cpp (GGUF only) ᵏ |
| Multi-threaded CPU decode | ✓ | — | — | — | — | — | — | ✗ single-threaded ᵏ |

**Reading it:** *no-native-dep pure-Go execution* is no longer goinfer's alone — `go-llama`
reaches it by transpiling llama.cpp, and what separates the two is where the forward pass lives
(implemented vs inherited), which is what carries threading, GPU and non-GGUF formats. goinfer is
still alone here on *model-in-binary*, and on
cold-start/footprint (Table 2). It ties on the library surface (constrained decode,
LoRA, OpenAI server). It **loses**, honestly, on GPU breadth, continuous batching,
multimodal, and model coverage — those are the native engines' and vLLM's turf.

¹ Go *bindings*: "no CGO" (purego/ffi) but still download/bundle and `dlopen` a native
llama.cpp shared library — not pure-Go inference. ² nikolaydubina/llama2.go, the
in-process port this column was built around, is **archived (2024-11-30)**, CPU-only,
Llama-2-in-`llama2.c`-format, ~0.87 tok/s on 7B. That column described the pure-Go
lane when it was written; ³ is why it no longer describes the lane.

³ **`goccy/go-llama`** (MIT, active) with `goccy/llamawasm2go` v0.2.4: llama.cpp built for
`wasm64-wasip1` and transpiled to Go by `goccy/wasm2go`, so the engine is ordinary Go — no cgo, no
shared library, and no wasm runtime at execution time. Base llama.cpp b10223 (`11924d4c`).

ᵏ go-llama cells, read from the two repos on 2026-08-27. **Single-threaded:** no `pthread_create`
and no ggml threadpool symbols anywhere in the ~126 MB bundle; `ContextParams.NThreads` (`llama.go`)
documents the clamp to 1; `scripts/bench-compare.sh` runs native `llama-bench` with `-t 1` "to match
the engine's single-threaded wasm build". **Bundle:** p0 46 MB + p1 45 MB + p2 35 MB, including
~15 MB `arm64.s` and ~14 MB `amd64.s`. Hand-spliced arm64 assembly covers **q8_0 only**
(`DbgGemvQ8_0_4x4` / `DbgGemmQ8_0_4x4` in `llamawasm2go/wasm2go.go`, exercised by
`go-llama/internal/gemv_repack_numeric_test.go`); q4 takes the generic transpiled path. **No
published numbers** in either repo — a harness exists (`bench_test.go`: `BenchmarkDecode`,
`BenchmarkPromptEval`, plus `bench-compare.sh`) but no results, so every performance cell here is
*not measured* rather than unfavourable. Note go-llama's README still describes a wasm32 4 GiB
ceiling and a ~3B-at-Q4 limit; the shipped bundle is wasm64 (int64 pointers, `MaxMem` is `uint64`,
and `WithMaxMemory` documents a 64 GiB default of reserved address space), so that text is stale
and is not repeated here.

Cell provenance: ᵃ `README.md` (pure Go, no cgo, cross-compiled static binary) ·
ᵇ Ollama PR #16031 (CGO runner removed → upstream `llama-server` for GGUF + MLX for
safetensors; merged 2026-05-29 — so continuous batching is whatever `llama-server`'s
`-np` slots give, not an Ollama-documented feature) · ᶜ gollama.cpp / yzma READMEs
(purego/ffi that `dlopen` a prebuilt llama.cpp lib) · ᵈ `ARCHITECTURE.md` §2 (`.giw`
weights mapped from the binary's read-only image) · ᵉ `README.md` + `CHANGELOG.md`
(forward-pass numerics parity-gated vs HF; per-family logit-parity tests) ·
ᶠ `README.md` (`GrammarFromStruct` — grammar derived from a Go struct) · ᵍ `README.md` /
`cmd/serve` (OpenAI-compatible server in pure stdlib) · ʰ `README.md` (LoRA PEFT,
merged at load) · ⁱ `ARCHITECTURE.md` §3 + `docs/completed/gpu-assessment.md` (WebGPU full
residency; cgo quarantined behind `-tags gpu`) + §B2/§B3 below (`cuda/`, `metal/`:
driver-JIT / MSL, **CGO_ENABLED=0**, admission-gated by
`decoder/features.go`) ·
ʲ **72 architectures** (M-57, audit-2026-09-10.md: this footnote's own "13 keys, 11
architectures" was stale) — `docs/capability-matrix.json`'s row count, generated from
`decoder/registry.go` by `go test ./decoder -run CapabilityMatrix -update`; one row per family,
`model_type` aliases (e.g. `gemma3_text`/`qwen3_5_moe_text`) grouped rather than counted twice.
Cited by row count rather than restated as a literal here on purpose — the number moves with
the registry, this footnote should not need editing every time a family ships.

---

---

## Table 2 — Measured performance

Two rigs, both the repo's existing ones. Apple-Silicon CPU is the pure-Go lane; the
RTX section is the GPU-residency story. Peer columns are filled **only** from
same-machine/same-quant runs; where we have none, the cell is `—` and `scripts/bench_peer.py`
is how you fill it.

**The two rigs, precisely** — stated once here so rows can say "M1 Pro" or "the Ryzen box"
without the reader having to guess what that means:

| | `apple-m1pro` | `linux-62gb` / `nobara-pc` |
|---|---|---|
| machine | MacBook Pro `MacBookPro18,3` (14", 2021) | desktop |
| CPU | Apple M1 Pro — **8 cores: 6 performance + 2 efficiency** | Ryzen 7 3700X — 8c/16t, **until 2026-11-30**; since the boot at 2026-11-30 18:28 PST, **Ryzen 9 5900XT** (Zen 3, 16c/32t, two CCDs of 32 MiB L3). Every row on this page measured before that date is a 3700X row and stays true as one; it is not a baseline for the 5900XT ([`measurements/ks0-2026-12-01/README.md`](measurements/ks0-2026-12-01/README.md)) |
| RAM | **16 GB** unified | **62 GB** |
| GPU | integrated (Metal) | RTX 2070 SUPER, **8 GB** |
| OS at the time of writing | macOS 26.6.2 | Nobara 44, kernel 7.2.0, CUDA 13.2 |

**Several numbers on this page are properties of those rigs, not of the code, and the
distinction is easy to lose.** The clearest cases:

- **`maxAttnWorkers = 6`** is the M1 Pro's *performance*-core count, not `GOMAXPROCS`; the 2
  efficiency cores measured harmful for this class of work. A part with more P-cores has more
  headroom than any speedup here shows. Since 2026-12-01 x86 decode no longer uses it: decode attention there takes one worker per query head up to
  `GOMAXPROCS` (1.20× and 1.45× on the 1.5B and 0.5B at depth 3,900 on the Ryzen 9 5900XT,
  [`measurements/ks5a-decode-attn-heads-2026-12-01/README.md`](measurements/ks5a-decode-attn-heads-2026-12-01/README.md)); prefill and arm64 keep 6.
- **The 16 GB** is why prefill scratch had to be budgeted and then tiled at all (G16/G20): six
  workers × an untiled 8k `scores` buffer is ~1.6 GB on a machine that was already swapping.
  On a 64 GB part the untiled version would simply have worked, and the tiling would read as
  premature.
- **The 8 GB card** is what makes "a 35B decodes resident" a story rather than a footnote.

So a *larger* Apple Silicon part should show **bigger** parallel speedups and hit the tiling
threshold later — the CPU rows here are a floor for that family, not a ceiling. Re-measuring on a
different Mac is a new rig and a new row, not an update to these.

### A. Apple Silicon CPU (the pure-Go lane)

Rig: **Apple M1 Pro** (6P+2E), plugged in. Every row below states its own provenance; the
cold-start/footprint table is from the v0.5.0-era CPU campaign (`docs/ARCHITECTURE.md` §2 +
`docs/completed/perf-campaign.md`, "after the v0.5.0 perf work"), the rest is 2026-08-24 or later.

**Decode vs Ollama, 2026-08-24 — the current Mac CPU peer row.** Provenance: **Apple M1 Pro**,
`bench_peer.py` method, decode-only, greedy, depth 128, quiet box, goinfer commit **`a11c56b`**
(2026-08-24, the LM-head W8A8 default). An earlier reading (2026-08-22, `d469c7c`) had the ranking
the other way — int8int8 ahead of int4 at 0.52×/0.39× vs 0.32×/0.25× of Ollama — because int4's LM
head ran a slow weight-only-Q8 path that was, at the time, undiagnosed; once the W4A8 NEON kernel
(`docs/completed/task-w4a8-neon-bandwidth.md`) and the int4-mode LM head both shipped, that asymmetry closed.
That reading and its diagnosis are preserved in `legacy-benchmarks.md` §A —

| model | goinfer int4 | goinfer int8int8 | ollama Q4_K_M | int4 ratio | int8int8 ratio |
|---|---|---|---|---|---|
| 0.5B | 81.9-83.75 tok/s | 85.25 tok/s (Step-0 cell, unaffected by the LM-head fix — see below) | 109.0 tok/s | 0.75-0.77x | 0.78x |
| 1.5B | 39.1-40.7 tok/s | 37.56 tok/s (Step-0 cell, unaffected) | 68.3 tok/s | 0.57-0.60x | 0.55x |

**int4 now matches or beats int8int8 at both sizes, at half the weight RAM.** The int8int8 cells
here are the item-3+4 harness's own Step-0 baseline (`docs/completed/task-w4a8-neon-bandwidth.md`), not
re-measured for this correction: the LM-head fix only touches `embedding()`'s `quantInt4`/
`quantInt4Mix` branch — int8int8's base mode passes through unchanged, so its LM head was already
full W8A8 before and after that fix, and its decode rate did not move. **Current guidance: `int4`
is the right default on Apple Silicon CPU decode** — equal-or-better speed at half the RAM, the
inverse of what this section said as of `d469c7c`. That advice is not deleted (legacy §A) because it
was a correctly-diagnosed reading of the box at the time; it is superseded because the
thing it was measuring around — the LM head's drag — no longer exists.

**Cold start & footprint** (v0.5.0-era CPU campaign, M1 Pro, `.giw` int8 — dated, and nothing has
superseded it; the decode rows that used to share this table are in legacy §A, replaced by the
2026-08-24 peer row above):

| metric (M1 Pro · `.giw` int8 · greedy/fixed seed) | goinfer 0.5B | goinfer 1.5B | peers |
|---|---|---|---|
| cold start → first token | **0.48 s** | **1.23 s** | — |
| resident heap (`phys_footprint`) | **77 MB** | **87 MB** | — |
| install footprint | one static binary, model included | one static binary, model included | — |

Context for the footprint win (same 0.5B, M-series, `docs/ARCHITECTURE.md` §2):
embedded-GGUF path → prequant `.giw` cuts **cold start 2.30 s → 0.48 s (~5×)** and
**resident heap 772 MB → 78 MB (~10×)** — the weights are mapped from the binary's
read-only image, not heap-copied.

**Sidecar-by-default footprint (S1, `task-never-swap-2026-09.md`) — 2026-09-22, MacBook arm64,
`footprint`/`sysctl vm.swapusage`, full run: `docs/measurements/sidecar-default-2026-09-22.md`.**
The same win as above, generalized from "embedded in the binary" to "any `.gguf` on disk, sidecar
built once": on darwin this is now the DEFAULT, not something `-stream-weights` has to be asked
for.

| metric (2 real dense models, direct vs sidecar, int4) | qwen2.5-coder-1.5b | qwen3-1.7b |
|---|---|---|
| anonymous (dirty) footprint, direct | 1572–1573 MB | 1506 MB |
| anonymous (dirty) footprint, sidecar | 319–327 MB | 241 MB |
| sidecar / direct ratio | 20.3–20.8% | 16.0% |
| swap-used delta, either arm | 0 MB | 0 MB |
| greedy output, direct vs sidecar (3 prompts × 64 tok) | byte-identical | byte-identical |

**Metal binds the sidecar's weights in place (S6, `task-never-swap-2026-09.md`) — 2026-09-24, MacBook M1 Pro 16 GB,
`footprint` at token 32, full run: [`measurements/s6-alias-2026-09-24.md`](measurements/s6-alias-2026-09-24.md), "Build
step 2".** The same win on the Metal backend: the resident build wraps the `.giw` mapping in no-copy Metal buffers instead
of copying the weights into new ones, so a 7B on Metal holds about 0.1 GB that is not file-backed. Aliasing is the default
since `723fa854`; the off arm below is the copy path a load took before it.

| metric (Metal resident, `-quant int4`, weights format v14 `-target metal` sidecar, `-ctx 512`, greedy, 32 tokens) | qwen2.5-coder-1.5b-instruct q4_k_m | qwen2.5-7b-instruct q4_k_m |
|---|---|---|
| phys footprint at token 32, weights copied (aliasing off) | 1,013 MB | 4,134 MB |
| phys footprint at token 32, weights aliased (the default) | **90 MB** | **105 MB** |
| of which GPU side (IOAccelerator: KV and scratch) | 17 MB | 32 MB |

One run per arm, checkpoints read from local `~/models`. The build is the tree committed as `f9c9fd4e` (weights format
v14). The rest of the aliased footprint, about 60 MB, is host runtime (Go heap, tokenizer), not weights. Not in the record:
a thermal note, and the step-2 build's aikit version (the record's header names aikit gpu v0.33.1 for its first runs;
`metal/go.mod` at `f9c9fd4e` pins v0.33.3), and a load average for the footprint runs (it gives about 2.1 for the same
step's decode gates).

#### CPU prefill — re-anchored 2026-09-01

Four changes landed on 2026-09-01, and every CPU-prefill number before them is superseded (the
pre-2026-09-01 record, including the *"CPU prefill is single-threaded"* prose that is no longer
true, is in legacy §A):

| change | effect | record |
|---|---|---|
| **A3 head fan-out** — f32 prefill attention parallelised over query heads | 1.58× @K=2048, **1.92× @K=4096** (dense 0.5B, e2e) | `measurements/a3-f32-attention-fanout-2026-09-01.md` |
| **P18 expert-major MoE prefill** (default ON) | **4.364×** at K=4096 on 28-layer Mellum2, bit-identical | `measurements/p18-expert-major-e2e-2026-09-01.md` |
| **P19 fused attention** (default ON, changes output) | +8.0% e2e; 1.69–1.73× at the kernel | `measurements/p19-fused-attention-2026-09-01.md` |
| (earlier) f32 prefill attention became the default above a 512-token floor | 1.15×–2.28× by depth | CHANGELOG |

**Re-measured 2026-09-01 — and the rate no longer falls with length.**

Same configuration as the original cells (dense **1.5B**, `int8int8`, prefill + 1 token, M1 Pro),
best of 3 rather than the original's single shot — an improvement to the method, stated so the
two are not read as identically obtained. goinfer `cfec302`.

| prompt | recorded (pre-2026-09-01) | **measured** | **tok/s** | speedup |
|---|---|---|---|---|
| 170 | 3.3 s | **2.2 s** | **78.4** | 1.52× |
| 620 | 19.7 s | **7.0 s** | **89.0** | 2.83× |
| 1520 | 93.2 s | **18.1 s** | **84.1** | 5.16× |
| 3020 | 334.9 s | **38.9 s** | **77.7** | **8.61×** |

**The structural claim is the flat rate, not the speedup.** The recorded cells fell from
51.5 tok/s to 9.0 tok/s across this range — a 5.7× collapse — and the pre-2026-09-01 prose (legacy
§A) attributed that to the serial attention half. It is now **78.4 → 77.7 tok/s, flat**, because that is precisely
what A3's head fan-out removed. The speedup grows with length (1.52× → 8.61×) for the same
reason: the term that was superlinear is the one that got fixed.

Attribution, since three changes landed together: the f32 prefill default and **A3's head
fan-out** do the work here, plus **P19's fused schedule** (+8%). **P18 is inert for this row** —
it is MoE-only and this is a dense model.


**First peer CPU-prefill comparison — re-anchored 2026-09-05.** aikit's S-01 register-blocked
int4 tile landed in v1.34.0. Re-measured on the same M1 Pro against the same Ollama v0.32.5 (same
GGUF both sides, Ollama forced to CPU with `num_gpu: 0`, goinfer at **int4** so the weights match
q4_K_M, engines interleaved): **1.54× behind at K=512, 0.91× at K=3900 (goinfer AHEAD), whole-curve
marginal ratio 0.86×, goinfer faster.** The tile roughly doubled goinfer's rate (67.6 → 141.7 tok/s
at K=512, measured pre/post on one box), and a pre-tile arm re-run the same day reproduced the
2026-09-01 row to within 4% (3.10× / 1.81×), which is what makes the two comparable. int8int8 no
longer beats int4 at M>1 — the tile removed the unpack repetition behind that inversion, and int4
now wins by 1.10–1.14×. Record: `measurements/cpu-peer-prefill-2026-09-05.md`. The 2026-09-01 row
(2.98× / 1.80×, aikit v1.31.0) and its quant note are superseded and sit in legacy §A under the box
that superseded them.

**Ollama caches prompts hard on CPU** — repeat/fresh 0.05 → 0.00 across these depths. Every
request here carries a unique prefix; reusing one would have compared our prefill against its
cache lookup. Record: `measurements/cpu-peer-prefill-2026-09-01.md`.

**Not re-anchored:** the Mellum2 sparse-MoE CPU prefill row (2.4×, Ryzen 7 3700X, `08acc11`,
2026-06-10) is a pre-2026-08-25 Linux row the re-anchor never scoped, still kept in legacy §A,
marked stale. The SigLIP vision-prefill row below it **is** current as of 2026-09-08 (see next).

#### Metal prefill (fast f16-MMA path, default ON) — re-measured 2026-09-18, post M-03/M-04

> **Superseded 2026-09-25 by R16's GEMM redesign** ([`measurements/metal-prefill-gemm-s2-2026-09-25.md`](measurements/metal-prefill-gemm-s2-2026-09-25.md)):
> TTFT 1.05× behind Ollama at K=512 and 1.96× at K=3900, measured through serve. **That in turn is superseded 2026-09-30**
> (after R19, [`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md) cell h): LEVEL at K=3900 (0.983),
> AMBIGUOUS-HIGH at K=512; the headline row above has the detail.

> **Superseded 2026-09-25 ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cell h):** TTFT 0.377× Ollama at K=512 (AMBIGUOUS-LOW, spread cap) and 0.239× at
> K=3900 (BEHIND). goinfer's fast path is unchanged (225.0 → 223.8 TTFT tok/s at 3900); the ratio moved because this
> run uses Ollama's default f16 KV where this row pinned `OLLAMA_KV_CACHE_TYPE=q8_0`.

**R4 step 0** (`docs/completed/red-october.md`) — same-session re-run against the current kernels,
superseding the 2026-09-09 pre-fix row (now in `legacy-benchmarks.md` §A) per N-01's flag. Full
record: [`metal-prefill-ladder-2026-09-18.md`](measurements/metal-prefill-ladder-2026-09-18.md).

goinfer `e2927f41`, Ollama v0.32.5 (FA on, `OLLAMA_KV_CACHE_TYPE=q8_0`), M1 Pro 16 GB, `~/models`
(internal SSD). Model: `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (1.5B int4). Three engines
interleaved per cell: `goinfer_exact` (`--exact-prefill`, sequential), `goinfer` (fast path,
default), `ollama`. n=6 distinct prefixes per cell; medians reported.
`scripts/bench_peer_prefill.py --backend metal --models 1.5B --depths 256,512,1024,2048,3900 --n 6`.

**TTFT tok/s:**

| K | goinfer exact | goinfer fast | fast / exact | Ollama | Ollama / goinfer fast |
|---|---|---|---|---|---|
| 256 | 84.9 | 366.2 | 4.31× | 773.0 | 2.11× |
| 512 | 83.0 | 349.5 | 4.21× | 886.3 | **2.54×** |
| 1024 | 77.6 | 294.1 | 3.79× | 923.1 | 3.14× |
| 2048 | 68.2 | 262.5 | 3.85× | 874.5 | 3.33× |
| 3900 | 56.4 | 225.0 | 3.99× | 781.8 | 3.47× |

**Improved over the pre-fix baseline** (K=512: 3.33×→2.54×; K=3900: 8.81× TTFT / ~4.3× L2-record
→ 3.47×) — M-03/M-04 measurably helped, and the internal fast/exact speedup now holds flat around
3.8–4.3× at every depth rather than shrinking with depth (pre-fix: 3.75×→2.04×).

**Short of the registered band, and R4 step 2 is KILLED on this result.** The audit's own
post-M-03 projection was ≤1.8× behind at K=512 to ship a further GEMM-tile change, 1.8–2.4× to
park it, above 2.4× to kill it and say the tile is not the lever the gap needs. K=512 measured
2.54× — past the kill line. The whole-curve marginal fit is invalid for all three arms
(TTFT is superlinear in K on every arm, including Ollama this time); on local intervals goinfer
fast's own marginal cost grows with depth (2.99→5.16 ms/token) faster than Ollama's does
(0.94→1.43 ms/token), so the ratio widens from 3.17× to 3.60× rather than holding flat — see the
full record for the per-interval table and what step 2 being killed does and does not mean for
R4's remaining scope (attention, MoE prefill, and the short-prompt floor stay out of scope here
and are R2/R11/R3's respective territory).

#### Metal short-prompt prefill floor — R3, 2026-09-20

**Floor lowered 256 → 64 tokens.** Full record:
[`metal-prefill-floor-2026-09-20.md`](measurements/metal-prefill-floor-2026-09-20.md). Same setup
as the R4 table above (goinfer `aaf73268`, Ollama v0.32.5, M1 Pro 16 GB, S model int4), depths
below R4's own 256 floor: `scripts/bench_peer_prefill.py --backend metal --models 1.5B --depths
32,64,128,256 --n 6`, batched arm forced past the *pre-existing* floor via
`GOINFER_METAL_FAST_PREFILL_FLOOR=0` to measure what it would do there.

| K | goinfer exact | goinfer fast | fast / exact | Ollama |
|---|---|---|---|---|
| 32  | 104.9 | 263.4 | 2.51× | 328.7 |
| 64  | 95.4  | 365.5 | **3.83×** | 485.6 |
| 128 | 90.6  | 422.2 | **4.66×** | 639.5 |
| 256 | 86.1  | 337.6 | 3.92× | 782.6 |

Both K=64 and K=128 clear the registered ≥2× ships band by a wide margin, and both pass the §3.2
pooled fidelity gate (K=64 alone and K=64+128 pooled; see the record). K=64, the smaller
candidate, is the new floor. `backend/metal/backend.go`'s `metalFastPrefillFloor` moved from 256 to 64.

*2026-10-01 note (A-D01, `docs/audit-metal-2026-09-30.md`):* these rows predate R16's prefill GEMM (2026-09-25) and R19's
prefill attention (2026-09-27), and none has been re-measured since. The floor's fidelity verdict stands; the ratios
to Ollama are not current.

**Update 2026-10-05, the re-measure (T1.11's other half, pre-registered in
a private task doc item 1):** the same command on goinfer `93d586af` (R16, R19,
A-P01, A-P02's floor of 16; MacBook Pro M1 Pro 16 GB, macOS 26.6.2, the 1.5B q4_k_m from `~/models` at int4, every
goinfer cell `metal-resident (int4)`), Ollama 0.32.5 and mlx-lm 0.31.3 interleaved per cell, 6 unique-prefix prompts a
point. Run from the night queue at 13:17 PDT on the owner's start, with the owner away. Prompt tokens per second, each
engine's own token count over its TTFT (the chat templates differ: 42 / 63 / 53 tokens at K=32); pairs decide; a spread
over 5% caps a cell:

| K | goinfer tok/s (spread) | ÷ Ollama, median (pairs) | ÷ mlx-lm, median (pairs) | grade |
|---|---|---|---|---|
| 32  | 546.1 (7.2%)  | 1.62 (1.50–1.67) | 2.02 (1.89–2.07) | AMBIGUOUS-HIGH: goinfer's spread caps it |
| 64  | 831.2 (51.5%) | 1.71 (1.14–1.76) | 1.89 (1.30–1.97) | AMBIGUOUS-HIGH (spread) |
| 128 | 924.3 (42.1%) | 1.42 (1.05–1.47) | 1.53 (1.12–1.55) | AMBIGUOUS-HIGH (spread) |
| 256 | 794.1 (0.8%)  | 1.06 (1.06–1.08) | 1.04 (1.03–1.05) | **AHEAD** of both |

Every pair at every K is above 1.03; only the spread cap keeps K = 32-128 from AHEAD. On 2026-09-20 goinfer's fast arm
was 0.80× / 0.75× / 0.66× / 0.43× of Ollama at these K (from the table above). The `--exact-prefill` arm did not start in
any cell (the harness's `-require-backend` refused its sequential prefill; fixed in `scripts/bench_peer_prefill.py`), so
batched ÷ exact is not re-read here. Raw: [`measurements/metal-audit-2026-10/night-2026-10-05/shortk-ttft-cells.txt`](measurements/metal-audit-2026-10/night-2026-10-05/shortk-ttft-cells.txt)
and the JSON beside it.

#### Vision tower CPU prefill — re-measured 2026-09-08

**SigLIP/Gemma 3 tower** (`gemma-3-4b-it`, 896², 4096 patches) and **Qwen2.5-VL tower**
(`qwen25vl-3b-instruct`, real pre-sized image, `testdata/qwen25vl_preprocess_image.png`): **31.3 s
/image median (SigLIP)**, **157 ms/image median (Qwen2.5-VL)** — the two towers are very
different scales (so400m depth/patch-count vs a 3B model's smaller ViT), not a same-model
comparison. f32, AMD Ryzen 7 3700X (16 threads), aikit v1.38.0, goinfer `ff8993cf`, n=5 timed
visits + 1 discarded warm-up each, median of the 5. This supersedes the 2026-06-11 ~171 s/image
CPU row in legacy §A as the current number — not a like-for-like delta against it (different
method: that row is not documented as a warm-up-discarded median).

**Fused/head-parallel attention (aikit v1.38.0, replacing v1.37.0's per-head materialized
QKᵀ→softmax→scores·V loop) measured FLAT on CPU wall-clock, not a speedup: 31.38 s → 31.26 s
(SigLIP), 156.9 ms → 157.0 ms (Qwen2.5-VL), both within run-to-run noise.** Interleaved A/B, same
box, same session — `go.mod`'s aikit pin swapped v1.38.0 ↔ v1.37.0 in place, 5 visits + discarded
warm-up each arm. **This is a genuine negative result, recorded rather than dropped**: the
include-the-do-nothing-arm discipline applies to a component's own history, not only to a peer
comparison. Plausible (not yet isolated) reason: the OLD per-head serial loop's own
`linalg.MatmulBT` calls already parallelize internally over output columns, so each head already
used the whole machine, one head at a time; the NEW schedule instead runs every head at once,
each on a private *serial* Workspace — at head count ≈ core count on this box (SigLIP so400m's
heads ≈ this box's 16 threads), the two arrangements do close to the same total work, distributed
across time in one case and across workers in the other. Kept regardless of the flat result:
parity holds (`TestSiglipEncoder_parity`/`TestQwenVisionEncoder_parity`, cosine 1.0 both, `-race`
clean), it is the identical mechanism the text decoder already ships (`attendBatchedHeads`), and
it removes a real np×np score-matrix materialization whose benefit just didn't show at this
box's config — untested: a memory-constrained box, or a shape where per-head parallelism can't
already saturate the core count. `aikit` CHANGELOG `[1.38.0]`, `docs/multimodal.md` P6a.

#### Resident CUDA vision tower (P6's other half) — 2026-09-08, superseded by R8 phase A 2026-09-21

**SUPERSEDED as of 2026-09-21**: the `attn_img_batched` tower this section measures is no longer the
default. R8 phase A's fused non-causal attention kernel now runs by default (26.1 s -> 4.1 s/image,
6.4x): tower-level cosine vs this section's own output is 0.96 (below the pre-registered 0.98 pass
line) and a served downstream check found it perturbs greedy generation somewhat more than a 1-LSB
pixel-jitter control (registered pass line f_N<=1 of 8, measured 6/8) — no defect found in either
check, and the owner chose the speedup anyway, overriding both pre-registered rules.
`GOINFER_CUDA_VISION_ATTN=exact` restores the path this section describes. See
`docs/measurements/vision-tower-mma-2026-09-21.md` and `vision-tower-downstream-2026-09-21.md`. The
numbers below are the pre-2026-09-21 baseline, kept for the historical comparison.

**The CUDA/Metal half of P6, previously "not started, lower priority"** (`docs/multimodal.md`)
now has a real, measured CUDA implementation for the SigLIP/Gemma-3 tower — see that doc's P6
entry for the full design writeup (three genuinely new kernels: `layernorm_quant_batched` /
`layernorm_f32_batched` / `gelu_quant_batched`; everything else — attention, every linear
projection, activation quantization — reuses kernels this same session's text-decoder work
already shipped).

**Measured: real checkpoint (`gemma-3-4b-it`), real tower shape (896², 4096 patches, 27 layers),
int8 both arms (`vision.LoadEncoder(dir, quant=true)` puts BOTH the CPU and resident paths on
identical W8A8 weights — a matched-precision, same-session-interleaved comparison, not int8-vs-f32),
1 discarded warm-up + 5 measured. RTX 2070 SUPER, driver `595.91.07`, Nobara 44. Harness: a
throwaway timing driver (`backend/cuda/zztiming_vision_test.go`, matching this session's own precedent —
not committed).**

| | median forward time | speedup |
|---|---|---|
| CPU (int8) | 41.3 s | — |
| resident CUDA (int8) | 26.1 s | **1.58×** |

A real, positive, but modest win — **not** the ~9× WebGPU's own resident tower measures
(`backend/webgpu/vision_encoder.go`'s own doc comment), because this v1 implementation deliberately keeps the
residual adds and the position-embedding add as HOST ROUND-TRIPS (download → CPU add → upload,
`addInPlaceHost`, `backend/cuda/vision_encoder.go`) rather than a device-side elementwise-add kernel —
"correctness first," explicitly logged as the natural next optimization if profiling ever shows it
matters, not attempted in this pass. 27 layers × 2 residual adds per layer × a full [4096,1152]
round-trip each is real, uncounted overhead this number does NOT hide. The CPU-side absolute number
here (41.3 s) is higher than the 31.3 s figure the section above measured earlier the same day —
expected, not a methodology error: this box's load grew across the session (many real-checkpoint
loads and kernel compiles since), and the CPU-vs-resident RATIO here is the valid comparison
(same-session interleaved, both arms under identical load), not the absolute CPU number against an
earlier, differently-loaded baseline.

**Real-checkpoint correctness gate** (`backend/cuda/gemma3_vision_resident_real_test.go`,
`TestGemma3VisionResidentReal_gate`): matched int8 precision both arms, cosine **0.910** on this
run (measured range 0.91–0.96 depending on the input pixel pattern — logged, not cherry-picked).
**Lower than this repo's usual ≥0.99 matched-precision bar, investigated rather than waved through**:
patch-embed alone matches the CPU path at cosine 0.999999, and a matched-precision CPU probe
reconstructed from the SAME int8 weight data (`linalg.WrapInt8`+`MatmulBTInto`) reproduces one
layer's raw FC2 GEMV output at cosine **1.000000** — i.e. the kernels are exact; the divergence is
genuine accumulated per-layer rounding-order difference (LayerNorm's mean/variance sums, the
attention softmax denominator, the int8 GEMV's own accumulation — none bit-identical between CPU
and CUDA, the same "not bit-identical, cosine-gated" property this repo's other batched kernels
already carry) compounded over 27 layers, SigLIP so400m being unusually deep for a tower this
project has resident-ported. Confirmed via a real, reproducible bug found and fixed along the way:
the position-embedding add was broadcasting row 0's positional embedding to every patch instead of
adding per-patch (`addRowsHost` misused where the per-patch `addInPlaceHost` was needed) — caught
because row 0 matched the CPU reference exactly while every other row diverged, fixed, and the gate
now goes from cosine ~0.1 (broken) to ~0.91-0.96 (accumulated int8 rounding, confirmed genuine).

**Out of scope for this pass**: Metal (not attempted), Qwen2.5-VL's own tower (different attention
pattern), and the host-round-trip residual-add optimization named above.

#### Vision-language resident decode (gap 0) — 2026-09-08

**The actual lever, not the tower's own kernel speed.** `docs/multimodal.md`'s gap 0:
`GenerateVL`/`GenerateQwenVL` used to be CPU-only end to end — an image turn's DECODE, not only
the vision tower, ran on CPU even on this GPU box. Fixed via a hybrid design: CPU prefill
(unchanged — the bidirectional image-block attention mask has no resident equivalent) followed by
pushing that prefill's KV into the resident GPU cache (`UploadKV`) and decoding on GPU from there.

**Measured: real checkpoint (Qwen2.5-VL-3B), real image
(`testdata/qwen25vl_preprocess_image.png`), int4 both arms (holds precision constant — a
CPU-vs-GPU-only comparison, not CPU-vs-GPU-and-quantization), interleaved-paired (CPU, GPU, CPU,
GPU, …), 5 visits + 1 discarded warm-up pair, `maxTokens=32` so decode dominates over the one-time
prefill:**

| | median turn time | tokens | decode tok/s |
|---|---|---|---|
| CPU-only (staged, int4) | 3.191 s | 19 | **5.95** |
| Hybrid resident (CUDA, int4) | 0.870 s | 20 | **22.98** |

**3.86× — clears the pre-registered ≥1.5× ship bar by a wide margin.** RTX 2070 SUPER, driver
`595.91.07`, Nobara 44, goinfer `a630a2cc`, harness: a throwaway timing driver following the P6a
precedent (interleaved-paired, warm-up discarded, median), not committed.

Prefill-only calibration (single sample each, not interleaved — TTFT is CPU either way, unaffected
by this change, included for completeness not as a paired measurement): CPU prefill 840 ms, GPU
(resident-eligible load) prefill 711 ms — both stay CPU-bound at this stage by design, the ~130 ms
gap is model-load/warm-cache noise, not a claim.

**Gemma 3 (`GenerateVL`) — measured 2026-09-08, closing the gap noted above at the time of the
Qwen measurement.** Same discipline, one difference: the vision tower's own ~31 s/image cost
(§A "Vision tower CPU prefill" above, unaffected by gap 0 either way) was precomputed ONCE outside
the timed region rather than paid per visit, so this number isolates the text-decoder
prefill+decode path specifically — arguably a cleaner isolation of what gap 0 actually changed
than the Qwen number above, which folds a much smaller vision cost into every visit. Real
checkpoint (`gemma-3-4b-it`), real pre-sized 896×896 image, int4 both arms, interleaved-paired,
5 visits + 1 discarded warm-up pair, `maxTokens=32`, decode-only isolated via a `maxTokens=1`
calibration subtracted from each arm's own turn time (valid because both arms run the identical
CPU text-prefill code path — only decode differs):

| | median decode time (32-tok turn minus 1-tok calibration) | decode tok/s |
|---|---|---|
| CPU-only (staged, int4) | 4.454 s | **6.96** |
| Hybrid resident (CUDA, int4) | 0.336 s | **92.27** |

**13.26× — larger than Qwen's 3.86×, consistent with Gemma 3 having no m-RoPE overhead on the
resident decode path.** Same box/driver/harness as the Qwen measurement, goinfer `a630a2cc`+
(includes the follow-up `backend/cuda/gemma3_resident_real_test.go` gate this measurement's own harness
reused the golden from). Real-checkpoint parity gate: cosine 0.998167, exact argmax, on a
forced-trajectory decode step past the real image block — tighter than Qwen's 0.99, as expected
with no m-RoPE noise in the comparison.

**Not yet measured**: WebGPU decode timing (the CUDA numbers above are the only ones measured;
WebGPU's `ForwardMRoPE`/`UploadKV` correctness is validated on real hardware but not timed).

#### Image-aware resident prefix reuse (P9a) — 2026-09-08

**Skipping the tower and the CPU prefill entirely, not just decode.** Gap 0 above put an image
turn's DECODE on the resident GPU, but every turn — even one resending the identical image — still
paid the vision tower's own cost plus a full CPU prefill before decode could start. `docs/multimodal.md`'s
P9(a): when the resident KV already holds a verified-identical image (same content hash, same
placeholder span), decode reseeds directly from it and both the tower and the CPU prefill are
skipped.

**Measured: real checkpoint (`gemma-3-4b-it`), real image (`testdata/gemma3_preprocess_image.png`),
int4, `maxTokens=4` (this changes prefill, not decode, so a short generation isolates it).
Phase-based rather than call-by-call interleaved** — two resident int4 instances of this checkpoint
(weights + a 4096-position KV cache each) do not fit together on this 8GB card: measured directly,
the second `Load()` in a concurrent-instance design declined residency at "0.77 GB free" against
1.14 GB needed. So each arm gets its own model load, is measured, and is closed before the next
arm's model loads — same session, close together in wall-clock time, but not alternated turn by
turn. A real deviation from this page's usual interleaved-pairing discipline, justified here by the
effect size below (1-2 orders of magnitude, not a few percent) swamping any plausible drift between
adjacent phases of one run. RTX 2070 SUPER, driver `595.91.07`, Nobara 44, goinfer `3a1af8b7`.
Machine state at run start: single user (`who`), load average 7.9/7.4/3.9 — traced directly to
bursty background btrfs/kworker I/O and this session's own concurrent `go build`s (checked via `ps
aux --sort=-%cpu`), not a competing GPU/CPU job; GPU otherwise idle. Harness: a throwaway timing
driver (`cuda/cmd/tmp_p9a_timing/`), matching gap 0's own precedent above — not committed.

Isolated lever (tower excluded from every visit — its own cost is unaffected by P9(a) either way,
the same isolation gap 0's own Gemma 3 row above uses), 1 discarded warm-up + 5 measured:

| | median turn time | speedup |
|---|---|---|
| cold (forced full CPU prefill, no reuse) | 8.215 s | — |
| warm (P9a resident reuse) | 0.051 s | **159.98×** |

Full end-to-end, including a real vision-tower forward pass on every cold visit — the actual "does
resending a screenshot get fast" claim (`docs/completed/task-first-hour.md` scenario F), 4 visits each (no
warm-up discard — the tower cost alone dominates any startup noise):

| | median turn time | speedup |
|---|---|---|
| cold (real tower + CPU prefill) | 39.822 s | — |
| warm (P9a resident reuse) | 0.054 s | **737.24×** |

The vision tower's own single-run cost measured here (31.324 s) is consistent with §A's `gemma-3-4b-it`
median above (31.3 s).

**Not yet measured**: CUDA is the only backend measured (Metal has no `UploadKV`/resident image-turn
decode at all — out of scope, see `docs/multimodal.md` **[corrected 2026-10-02: Metal has had a real `UploadKV` and `ForwardMRoPE` since 2026-09-17, so the bridge exists there; still never run on a Mac]**; WebGPU declines `gemma-3-4b-it` residency
on this box for an unrelated reason, missing arch features — see `backend/cuda/resident_reuse_vl_parity_test.go`'s
own doc comment).

#### Resident image-block PREFILL, finishing gap 0 — 2026-09-08

**The remaining bottleneck on a COLD (first-time) image turn.** Gap 0 moved image-turn DECODE onto
the resident GPU; P9(a) above made a *resent* image skip the tower and the CPU prefill entirely by
reusing the resident KV. Neither touches a first-time image's own PREFILL — the P9(a) row above
measured that cost in isolation at **8.215 s** (tower excluded) for this same 266-token Gemma-3 VL
prompt, dwarfing everything gap-0/P9a already fixed on a cold turn. This closes that: a new resident
CUDA kernel (`backend/cuda/attn_img_prefill.cu`, `attn_img_batched`) runs the SAME bidirectional image-block
attention `decoder/kvcache.go`'s CPU reference (`attendHi`/`SetImageBlocks`) computes, so a cold
turn's prefill runs on the resident GPU too — `decoder.ResidentImagePrefill`, CUDA only, v1 requires
the whole prompt (image block included) to fit in one weight-stationary pass (confirmed against
this fixture: 266 ≤ the 512-row default chunk, ~246 tokens of margin).

**Measured: real checkpoint (`gemma-3-4b-it`), real image (`testdata/gemma3_preprocess_image.png`),
int4, PREFILL ONLY (tower excluded — computed once, unaffected by this change either way, same
isolation the P9(a) row above uses), 1 discarded warm-up + 5 measured. Both arms write into the
same resident KV positions on ONE model instance (each call fully overwrites `[0,len(ids))`
regardless of prior content), so — unlike P9(a)'s two-arm design — this needed no second resident
instance and stayed within the true interleaved-pairing discipline. RTX 2070 SUPER, driver
`595.91.07`, Nobara 44, goinfer `a27a9014`+. Harness: a throwaway timing driver
(`cuda/cmd/tmp_imgprefill_timing/`), matching this session's own precedent — not committed.**

| | median turn time | speedup |
|---|---|---|
| old (CPU prefill + `UploadKV` bridge, gap 0's path) | 8.165 s | — |
| new (resident image-prefill kernel) | 0.367 s | **22.27×** |

**Real-checkpoint correctness gate** (`backend/cuda/gemma3_img_prefill_resident_real_test.go`,
`TestGemma3ImgPrefillResidentReal_gate`): matched int4 precision both arms, forced-trajectory
cosine on raw logits (same discipline as gap-0's own gate, avoiding the f32-vs-int4 quantization-noise
trap) — resident image-prefill logits vs the CPU reference, cosine **0.997042**, exact argmax match
(496 == 496); the same turn driven through the real `GenerateVL` entrypoint confirms the fast path
actually engaged (`Generation.ImgPrefillResident == true`) and streams the identical first token.
Kernel-level parity (`backend/cuda/attn_img_batched_test.go`, synthetic Q/K/V, no real checkpoint needed):
bidirectional-block and outside-block masking pinned from both sides (mirrors
`TestAttnBlockFull_nonCausal`'s boundary-equality proof), plus a dedicated poison-key test proving
the kernel's sliding-window start stays DECOUPLED from the image-widened key count — a naive port of
`attn_batched`'s own coupled formula would have silently under-sized the shared-memory allocation for
any windowed layer whose image block starts more than one window-length into the sequence (a
shared-memory out-of-bounds write, not a clean wrong answer — invisible on this fixture's own
`imgStart=6`, which is why the synthetic test exists at all).

**Combined with gap-0/P9(a): a cold turn's non-tower cost drops from ~8.2 s to ~0.37 s** — the
vision tower (~31.3 s, §A, untouched by any of gap 0/P9a/this) is now essentially the ENTIRE cost of
a cold image turn on this checkpoint; CPU prefill is no longer a meaningful contributor.

**Not yet measured / explicitly out of scope for v1**: `attn_fused`'s L2 tensor-core path (v1 uses
only the exact `attn_batched`-family kernel; `attn_fused`'s tile-level aggregates assume monotonic
per-row key counts, which an image block breaks — never engages below the 512-token
`fastPrefillFloor` anyway, so low priority until a real VL prompt crosses it); Metal/WebGPU
(same reasons as the P9(a) row above).

#### Resident m-RoPE PREFILL (Qwen2.5-VL), same gap for the second VL family — 2026-09-08

**Qwen2.5-VL's own version of the gap closed above.** Its image tokens already attend causally in
prefill (no bidirectional mask, so `attn_batched` serves it unmodified), but the batched-prefill
rope kernel only knew a single row-sequential rotation angle — m-RoPE needs a per-row, 3-component
one (`internal/runtime/rope/rope.go`'s `ApplyMRoPE`), and — a real subtlety, not just a formatting change — even
ORDINARY text rows after an image block need it too, since `mropePositions` compresses their
position by the merged image grid rather than counting sequentially. Closed via a new resident
kernel (`backend/cuda/rope_mrope_prefill.cu`, `rope_kv_mrope_batched`) — `decoder.ResidentMRoPEPrefill`,
CUDA only, chunkable (no cross-row attention coupling, unlike Gemma-3's bidirectional block).

**Measured: real checkpoint (`Qwen2.5-VL-3B-Instruct`), real image
(`testdata/qwen25vl_real_golden.json.gz`'s fixture, 14 tokens, image run `[5,11)`), int4, PREFILL ONLY
(vision tower excluded, computed once), 1 discarded warm-up + 5 measured, both arms on the SAME
resident instance (each fully overwrites `[0,len(ids))`). RTX 2070 SUPER, driver `595.91.07`,
Nobara 44. Harness: a throwaway timing driver (`backend/cuda/zztmp_qwen_mrope_timing_test.go`, matching
this session's own precedent — not committed).**

| | median turn time | speedup |
|---|---|---|
| old (CPU prefill + `UploadKV` bridge) | 711.2 ms | — |
| new (resident m-RoPE prefill kernel) | 19.7 ms | **36.14×** |

(This prompt is 14 tokens against Gemma-3's 266 above — the two speedups are not directly
comparable in absolute terms, only each internally consistent against its own old/new pair.)

**Real-checkpoint correctness gate** (`backend/cuda/qwen25vl_mrope_prefill_resident_real_test.go`,
`TestQwen25VLMRoPEPrefillResidentReal_gate`): matched int4 precision both arms, forced-trajectory
cosine on raw logits — resident m-RoPE prefill logits vs the CPU reference, cosine **0.993995**,
exact argmax match (264 == 264); the same turn through the real `GenerateQwenVL` entrypoint
confirms the fast path actually engaged (`Generation.ImgPrefillResident == true`) and streams the
identical first token. Kernel-level parity (`backend/cuda/rope_kv_mrope_batched_test.go`, synthetic
Q/K/V/positions, no real checkpoint needed): the degenerate case (every row's (t,h,w) collapsed to
one scalar) proven bit-identical to the existing scalar `rope_kv_batched` kernel regardless of how
the frequency sections are split, plus an adversarial case with per-row triples that diverge from
each other AND from the naive `pos=startPos+m` formula, checked directly against
`decoder.applyMRoPE` (via `ApplyMRoPEForTest`) rather than reimplemented in the test.

**Not yet measured / explicitly out of scope**: a prompt whose image block spans more than one
`prefillChunkRows()` chunk is unaffected by this (m-RoPE has no cross-row coupling — it chunks
cleanly), but a multi-chunk IMAGE-BLOCK prompt (Gemma-3-style bidirectional attention) remains
structurally blocked, see the section above; `attn_fused`'s L2 path (same reasoning as Gemma-3's);
Metal/WebGPU.

### B2. cgo-free CUDA (`-tags cuda`) vs Ollama-CUDA — 4-bit both sides

> **Decode is §B8** (the current anchor). This section keeps what §B8 does not carry: the
> 2026-09-01 **prefill** re-anchor and the peer-independent engineering results. The historical
> peer tables (Ollama 0.5.7, the 2026-08-04 v0.32.5 box) and the full batched-prefill chronology are
> in [`legacy-benchmarks.md`](legacy-benchmarks.md) §B2.

The `cuda/` backend is a **driver-JIT, CGO_ENABLED=0** path (dlopen `libcuda` via purego; PTX
embedded, no toolkit at build or run time — `ldd` shows no `libcuda`/`libnvrtc` linked). It admits
an architecture only when it implements every feature that architecture needs, else declines to the
staged/CPU path (`decoder/features.go`, the authoritative set).

**Prefill: RE-ANCHORED 2026-09-01** on the §B8 stack (driver `595.91.07`, Nobara 44, goinfer
`fb43caf`, Ollama v0.32.5), via the new `scripts/bench_peer_prefill.py`. Full record:
[`docs/measurements/cuda-prefill-reanchor-2026-09-01.md`](measurements/cuda-prefill-reanchor-2026-09-01.md).

**SUPERSEDED 2026-09-05 by the tensor-core prefill (L2+L3), which is now the DEFAULT above a
512-token prompt floor.** The re-anchor rows below are retained as the "before", and remain what
`GOINFER_CUDA_FAST_PREFILL=0` reproduces. Full record:
[`prefill-l2l3-phase4-peer-2026-09-05.md`](measurements/prefill-l2l3-phase4-peer-2026-09-05.md),
goinfer `f966fa0c`, same box/driver/peer, both arms interleaved against Ollama per cell.

**There is no single ratio. It crosses over.** TTFT rate (`prompt_tokens / TTFT`), medians of 6
distinct prompts per cell, engines interleaved with a server restart between. **(<1 means goinfer
is faster.)**

| K | 0.5B before | **0.5B now** | 1.5B before | **1.5B now** |
|---|---|---|---|---|
| 128 | 0.11× | **0.07×** | 0.26× | **0.14×** |
| 512 | 0.49× | **0.10×** | 0.92× | **0.22×** |
| 1024 | 1.00× | **0.17×** | 1.77× | **0.43×** |
| 2048 | 2.21× | **0.38×** | 3.21× | **0.85×** |
| 3900 | **4.45×** | **0.66× (AHEAD)** | **5.92×** | **1.52×** |

**The crossover moves from ~K=600 to past K=2048 on the 1.5B, and off the measured ladder entirely
on the 0.5B — goinfer is now faster to first token at every depth swept there.** The "before"
column is this session's own exact arm, which reproduces the 2026-09-01 re-anchor within a few
percent on every cell (1.5B K=3900: 707.1 vs 702 tok/s), so the two columns are comparable.

> **TTFT RATE IS NOT PREFILL THROUGHPUT, AND THE GAP IS WORSE THAN THE TABLE.** TTFT carries each
> engine's fixed per-request overhead, and that overhead is not common-mode: Ollama's fitted floor
> is **340–356 ms** against goinfer's tens of ms. That floor is most of why goinfer "wins" at
> K=128, and it flatters Ollama's rate at depth. Overhead-free, the **marginal cost per prefill
> token** is 0.377 → 0.932 ms on goinfer across the ladder (**2.5× growth**, the O(K²) attention
> signature) against Ollama's flat 0.064 → 0.063. At the deepest interval that is **14.8× (0.5B)
> and 12.7× (1.5B) behind** — the honest number for a prefill-speed claim.
>
> **AFTER L2+L3 (2026-09-05), that honest number is 1.89× (0.5B) and 3.16× (1.5B).** Marginal
> ms/token at the deepest interval: 0.8905 → **0.1173** (0.5B, 7.59×) and 1.8391 → **0.4810**
> (1.5B, 3.82×), against Ollama's 0.0616 / 0.1521. Ollama's own marginal is identical across both
> arms (0.1520 vs 0.1521 on the 1.5B), which is the control that makes the delta goinfer's.
> goinfer's marginal STILL RISES with K (0.0402 → 0.1173 on the 1.5B) where Ollama's is flat: the
> residual O(K²) attention term. It is headroom rather than a floor — `ncu` puts the fused kernel
> at **1.72% of tensor peak and 12.6% achieved occupancy**.
>
> The retired `4.7×` was not wrong at the depth it was taken; it was one point on a curve running
> 0.13× → 6.13×, published without a depth. It also hid a real win: goinfer is 2–8× faster to
> first token on short prompts, which this page had never said.

> **METHOD NOTE — Ollama caches prompts and goinfer does not** (repeat/fresh 0.53 vs 1.00,
> measured). Reusing one prompt per cell, as the decode harness does, would have compared our
> prefill against the peer's cache lookup and reported ~6.3× where that cell reads ~3.4×. Every
> request in this sweep carries a unique prefix; the check is recorded per cell in the results.

**Consequence for total request time — not re-derived.** The crossover-prompt-length paragraph
that used to sit here was computed from the retired pre-re-anchor prefill figure; its direction
survives (a decode edge cannot cover a per-token prefill deficit at depth) but its token counts
have not been recomputed against the 2026-09-01 sweep, so it is held in legacy §B2 until it is.

**What is peer-independent, and where the release should lead:**

- **cgo-free** (CGO_ENABLED=0, driver-only `ldd`), **portable**, **bit-identical** decode.
- **The batched-prefill campaign as an absolute engineering result:** real qwen2.5-coder-1.5b
  **2048-token TTFT 13.1 s → 2.1 s (6.17×)** vs the old sequential path — a measured TTFT win with
  **no peer involved**, and **bit-identical to sequential prefill**. *That bit-identity claim was
  briefly FALSE on real models (84% token-stream divergence from an fma-vs-mul+add contraction
  difference); it is restored and enforced at build time by `cuda.TestKernelFMALint`, evidenced by
  `TestPrefillDivergenceRate` = 0/50 on the real 1.5B. Write-up:
  `docs/completed/task-batched-prefill-bitidentity.md`.*
- **§B4's 26B-A4B on an 8 GB card, fully GPU-resident.** Current Ollama also runs it, faster, via a
  42/58 GPU/CPU split — so the honest claim is the architecture one: all experts on the GPU.
- **The prefill ceiling, stated plainly.** Kernel tuning will not close the 2048-token gap: GEMV
  Compute sits at 54% of the *dp4a* peak and dp4a is ~1/3 of Turing IMMA, so the ceiling itself is
  dp4a. Closing it needs the tensor-core GEMM in `docs/completed/task-rotation-perrow-imma.md`,
  which reorders a group-scaled float sum and therefore **cannot be bit-identical** — scoped and
  unfunded. A stated trade of the cgo-free, bit-identical thesis, not a deficiency.
- **Correctness is gated, not assumed.** CUDA decode is held to the repo's 3% near-tie parity rule
  against the CPU path on a real q4_k_m checkpoint (9/10 exact argmax, 0 hard fails).

**Scope:** these are dense-lane numbers. Coverage is `decoder/features.go`, which grants `cuda` MoE
(routed + ungated shared) + partial rotary + the Gemma set; MoE-resident *speed* is unmeasured here.

*The most reusable content in legacy §B2 is not a number: it is the record of the prefill GEMV
gap being **mis-attributed five times**, each refuted by the next measurement, before `ncu` named it
(L1TEX latency from 49.99%-bytes-per-sector uncoalesced loads). Read it before recording a mechanism
as a bound.*

### B2.1 — CUDA f16 KV against f32, the cost row (nobara, 2026-11-09, PARKED)

Question (`docs/measurements/f16-speed-2026-11/registration.md`): does CUDA's `auto` f16 KV cost served decode speed against f32 on the paged KV. Machine nobara (RTX 2070 SUPER 8 GB, driver 595.112.07, Nobara, 16 cores), CUDA. One serve binary, main `f5f06f4b2` (aikit v1.76.0), arms `-kv f16` and `-kv f32`. Greedy, five runs a cell, both arm orders, exclusive timing lock per pass. Checkpoints from local `~/models`: Qwen2.5-Coder 0.5B and 1.5B Q4_K_M GGUF, Phi-3-mini-4k Q4 GGUF, Qwen2.5-7B-Instruct Q4_K_M GGUF. Night run 23:12 to 00:01 PST. Thermal: no reading; each cell started at a 1-minute load of at most 1.00. Raw data and grade: `measurements/f16-speed-2026-11/run-2026-11-09/`.

| model | keys | f16 tok/s | f32 tok/s | f16 / f32 |
|---|---|---|---|---|
| 0.5B | 128 / 512 / 2048 / 3900 | 519.6 / 441.1 / 444.6 / 410.1 | 514.7 / 432.8 / 437.8 / 405.7 | 1.010 to 1.019 |
| 1.5B | 128 / 512 / 2048 / 3900 | 277.3 / 242.1 / 250.0 / 234.2 | 274.3 / 233.8 / 245.4 / 229.2 | 1.011 to 1.035 |
| phi3-mini | 128 / 512 / 2048 / 3900 | 114.5 / 105.3 / 77.9 / 59.1 | 113.7 / 103.1 / 73.0 / 53.0 | 1.007 to 1.115 |
| 7B | 128 | 85.7 | 85.6 | 1.001 |
| **7B** | **8000** | **68.1** | **70.1** | **0.972** (the cost) |

> **Note, 2026-12-19, for goinfer's 3,900-token phi3-mini figures above.** Phi-3-mini figures at prompts past 2,047 tokens were measured with full attention, on a file that omits the model's
> 2,047-token window and whose replies break down at that length; they have not been re-measured with the window.

VERDICT PARKED (worst cell 0.972 in the 0.95-0.98 band); 13 of 14 cells at or above 1.0. The prediction (7B at 8000 at least 1.10) missed. Owner decision, 2026-11-10: the 0.98 bar was too strict for this trade, the cost is accepted for f16's halved KV memory, `auto` stays f16 with no per-family rule, and no follow-up cells run. This is an owner decision, not a pass.

### B3. cgo-free Metal (darwin, `--backend metal`) vs Ollama-Metal — 4-bit both sides

> **Superseded 2026-09-25 by the pre-registered peer sweep ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cell g):** Metal greedy decode against Ollama
> v0.32.5 at its defaults is AHEAD only at 0.5B depth 128 (1.18×) and BEHIND at every 2048/3900 cell (0.58–0.75×);
> 1.5B and 7B at depth 128 are VOID. The rows below are kept as the earlier record.

> **2026-10-01 note (F-D01, `docs/audit-metal-2026-09-30.md`):** this banner is no longer the latest Metal decode
> reading. R17, R18 and R18b (2026-09-25/26) put the 1.5B and 7B ahead of Ollama in same-session interleaved A/Bs,
> which are not the pre-registered sweep, and the 2026-09-30 pre-registered re-run measured only the 0.5B at depth 128
> (AHEAD 1.296×); the headline table's Metal decode row has both. The heading's "4-bit both sides" also leaves out that
> goinfer's LM head runs int8 (N-40).

> **A newer, less rigorous datapoint exists — recorded here rather than folded into the table
> below, because its method is not the same.** Run 2b's cold-user report
> ([`docs/measurements/cold-user-2026-09-07-macbook-arm64.md`](measurements/cold-user-2026-09-07-macbook-arm64.md),
> Scenario E) measured Qwen2.5-Coder-1.5B, q4_K_M GGUF (goinfer computing int8int8, Ollama its own
> default), M1 Pro, both engines confirmed on Metal (`decode path: metal-resident (int8int8)` /
> `offloaded 29/29 layers to GPU`), **interleaved 2 runs each** (not best-of-3, no thermal
> soak, no depth control), client-side tok/s first-to-last chunk, 256-token cap:
>
> | run | goinfer (tok/s) | Ollama (tok/s) | note |
> |---|---|---|---|
> | 1 | 72.9 | 85.1 | goinfer hit real EOS at 99 tok both runs — shorter sample than the cap intended |
> | 2 | 75.5 | 85.8 | |
>
> **goinfer ~13–18% behind Ollama** at this size class, on `v0.17.1` (vs. this section's `38e5cd7`
> — many decode-path commits apart). Consistent in *direction* with the table below (goinfer
> trails Ollama on 1.5B here too) but not a replacement for it — 2 interleaved runs at one prompt
> depth is a spot-check, not a re-anchor. Superseding this section properly needs the same
> best-of-3 / depth-swept protocol run on `v0.17.1`; that has not happened. Also: this pass tests
> the **README's Mac hedge**, which until now cited a **v0.16.0** number that R2 later found was a
> packaging defect (the Mac asset had no Metal backend linked in), not an engine result — this
> `v0.17.1` figure is a real engine-vs-engine number on a Metal-carrying asset, and is what the
> README's hedge now cites instead.
>
> **✅ RE-ANCHORED 2026-08-04 against current peer (Ollama v0.32.5, FA-on) and current
> goinfer (`38e5cd7`, post-Aug decode work: f16 scales, encode-ahead, half4 coalescing).**
> The old 0.32.0 rows (`~128`/`~61`, 2026-07-16) are superseded by the table below; the
> ratios barely moved (0.5B 1.03×→0.96×, 1.5B 0.77×→0.74×) — the peer got a bit faster on
> this box, goinfer's server-path figure is a touch lower than the stale approximate. The
> conclusion is unchanged: parity-ish on 0.5B, a real deficit on 1.5B, and **Metal's story
> is cgo-free, not raw speed.**

Provenance: **Apple M1 Pro, 16 GB**, macOS **26.5.2** · peer **Ollama v0.32.5** (FA `auto`,
`Flash Attention enabled` in the load log — the M0 on-box confirmation) · both engines driven
from the **identical local q4_K_M GGUF** (Ollama models `ollama create`d `FROM` the same file
goinfer loads — same checkpoint, not a different quantizer's build), **goinfer W4A8** (int4
weights / int8 activations — the 4-bit lane, speed-equivalent to int8int8 on this issue-bound
chip, §metal-verdict §4), warm, greedy (`temperature:0`), **short prompt**, 256-token
completions (both hit the cap), **client wall clock**, interleaved reps for thermal control,
first (session-start) run dropped, best-of-3. Measured on the Mac, **2026-08-04**. The `metal/`
package is `//go:build darwin` (N-02, `docs/audit-metal-2026-09-12.md`: every file in the package
carries this tag, not a `metal`-specific one) and is selected at runtime with `--backend metal`;
it registers via `decoder.RegisterBackend` and must be blank-imported by the binary.

| model · q4_K_M (M1 Pro, warm, greedy, short prompt, wall-clock) | goinfer (Metal, W4A8) | Ollama-Metal v0.32.5 | goinfer vs peer |
|---|---|---|---|
| Qwen2.5-Coder-0.5B | **~116 tok/s** | **~121** | **0.96×** |
| Qwen2.5-Coder-1.5B | **~54 tok/s** | **~73** | **0.74×** |

- **Metal's story is not raw speed — it's cgo-free / no-Xcode.** goinfer is near parity on
  0.5B and **loses ~1.35×** on 1.5B. Apple GPUs have no DP4A, so integer decode is issue-bound;
  the CUDA ratio does **not** carry over. The figure is size-dependent (0.96× → 0.74×).
- Do not quote a Metal speed *multiple* as a headline. The defensible Metal claims are
  portability (no Xcode, no toolchain, static binary) and correctness parity.
  *2026-10-01 note (F-D01):* these two bullets are the 2026-08 verdict. The headline table now quotes Metal
  multiples, each labelled with its protocol (the pre-registered sweep, or a same-session A/B); portability and
  correctness parity still stand.
- **This is a SHORT-prompt number, deliberately, but "declines by default" is now STALE (N-02).**
  At the time this row was measured (2026-08-04) goinfer's Metal backend declined batched prefill
  by default (it was not bit-identical to sequential decode — 54% stream divergence, a figure once
  measured by a test that no longer exists, superseded by `TestPrefillGateVsReference`'s pooled
  §3.2 criteria; see `docs/audit-metal-2026-09-12.md` G-07). Batched prefill has been default ON
  above the fast-prefill floor since 2026-09-09 (§3.2 gate passed), so a prompt at or above 256
  tokens no longer takes the sequential path this bullet describes. Below the floor (or with
  `--exact-prefill`), the sequential path still runs and the long-prompt-gap reasoning below still
  applies at those short lengths — this row's own prompt is short enough to be unaffected either
  way. Ollama batches prefill (llama.cpp GEMM), so on a genuinely long, still-sub-floor prompt the
  wall-clock gap widens (measured: a ~70-token prompt drops 0.5B to 0.83× and 1.5B to 0.66×). The
  short-prompt rows above isolate decode+serving, matching the §B2 method.
- **Where the 1.5B wall-clock (~54) sits vs the decode-only spike (73.6, `task-metal-cgofree-spike`):**
  the spike is best-of-40 at a *shallow fixed* depth with zero serving cost; the wall-clock
  averages decode over depth ~10→266 (decode decays with KV depth — §A1-Metal 63.8@128→39.8@1024)
  and adds prefill + HTTP/JSON + detokenize + sampling. The two are consistent; the served rate
  asymptotes ~55–58 tok/s as fixed per-request overhead amortizes (16-tok req 30 tok/s → 512-tok 55).

> **R7b addendum, 2026-09-20 — the first Mac sampled peer cell, ever.** Every row above is
> `temperature 0` (greedy) only; no sampled Metal cell existed before this because
> `scripts/bench_peer.py`'s Phase C (the sampling axis) was hard-coded to `backend="cuda"` with no
> override, so a `BENCH_BACKENDS=metal` sampled run silently tried a nonexistent CUDA binary and
> produced nothing — fixed same-day by adding `BENCH_SAMPLED_BACKEND`, mirroring
> `BENCH_DEPTH_BACKEND`'s existing pattern. goinfer built from `561e72f6` vs Ollama v0.32.5, both
> Metal, qwen2.5-coder-0.5b int4/q4_K_M, **same weights verified per-tensor**
> (`scripts/gguf_same_weights.py`, 291/291 identical), depth 128, `scripts/bench_peer.py`'s standard
> protocol (16×64-token completions × 2 runs, decode-only, server-restart-interleaved) — **not**
> this section's own best-of-3/dropped-first-run protocol above, so treat this as its own
> comparison point rather than a same-table update. `BENCH_MAX_LOADAVG` raised from the default 1.0
> to 3.0 (disclosed, not silent — this box's own ambient load with the measuring session itself
> running sits at 1.6-2.2; recorded per-cell loadavg 1.5-2.2, i.e. idle for this machine, but a
> looser bar than usual). Raw cells + log: `docs/measurements/b5-mac-r7b-561e72f6.json` /
> `_run.log`. Full writeup: `docs/measurements/r7b-metal-mac-2026-09-20.md` §4.
>
> | config | goinfer | Ollama v0.32.5 | verdict |
> |---|---:|---:|---|
> | greedy | 163.4 | 141.6 | **goinfer 1.15×** |
> | temp 1.0, no truncation | 159.1 | 144.7 | **goinfer 1.10×** |
>
> The temp 1.0 row: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like. Re-measured on 2026-10-17, like for like: §B11 ([`measurements/peer-notrunc-2026-10-17.md`](measurements/peer-notrunc-2026-10-17.md)).
>
> goinfer leads on both cells here — unlike the 0.96×/0.74× greedy-only table above (`38e5cd7`,
> 2026-08-04, 6 weeks and many decode-path commits earlier). Not a contradiction: different
> goinfer commit, different protocol, and the table above's `~116`/`~121` absolute values on this
> same 0.5B model are also far below this row's 163/142 — the stack has materially sped up since
> August, this row just isn't presented as a re-anchor of the table above (different method, per
> the note two paragraphs up). goinfer's own sampled/greedy ratio here (159.1/163.4 = 0.974×)
> independently confirms `docs/measurements/r7b-metal-mac-2026-09-20.md`'s internal-harness result
> (0.958-0.964× across three runs) via a completely different instrument.

#### Metal greedy decode by KV depth — qwen2.5-coder-1.5b (the depth axis, peer-paired 2026-09-18)

> **Superseded 2026-09-25 ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cell g):** 1.5B at 2048 / 3900 now reads 0.701× / 0.609× (goinfer 56.3 / 46.6
> vs Ollama 80.3 / 76.6 tok/s, 3 pairs each, BEHIND), with the 0.5B and 7B at the same depths beside it.

The §B3 rows above are a single short-prompt point; this is the depth curve, the Metal analogue of
the CUDA §B6/§B7 sweep. **Split-KV was never enabled on Metal** (built, measured a regression,
reverted — ollama-chase §A2-Metal), so unlike the CUDA 0.5B curve these rows carry **no split-KV
caveat**: this is the single attention path Metal ships.

**R2 step 0** (`docs/completed/red-october.md`), full record:
[`metal-depth-r2-2026-09-18.md`](measurements/metal-depth-r2-2026-09-18.md). Provenance: Apple M1
Pro, 16 GB, macOS 26.6.2, qwen2.5-coder-1.5b int4, both engines driven over their real HTTP
servers (`scripts/bench_peer.py`), goinfer `a0924fb6`, Ollama v0.32.5 (FA on). Unlike the
superseded row below, this measures goinfer's real production serving path, not the internal
`ForwardArgmax` test harness — closing N-03's labelling caveat (`docs/audit-metal-2026-09-12.md`)
by measuring the path it argued was merely "representative" rather than relying on that argument.

| depth | goinfer | Ollama | ratio (Ollama/goinfer) |
|---|---|---|---|
| 128 | 73.7 tok/s | 85.9 tok/s | 1.17× |
| 512 | 69.1 tok/s | 113.5 tok/s | 1.64× ¹ |
| 1024 | 61.9 tok/s | 82.6 tok/s | 1.33× |
| 2048 | 50.7 tok/s | 80.2 tok/s | 1.58× |
| 3900 | 39.1 tok/s | 76.7 tok/s | 1.96× |

¹ K=512 on Ollama shows a streaming-chunking artifact (`tokens_per_chunk=1.25`, reproduced twice)
that likely inflates this one cell — see the full record.

**Against the one truly matched same-session comparison that exists** (`completed/metal-verdict.md`
M0, 2026-08-04: goinfer 63.8/39.8/28.4/18.5 vs Ollama 85.2/79.1/~80/77.5, ratio 1.34×→4.19×),
**Ollama's Metal decode-at-depth is flat within ordinary session noise (−1.0% to +4.4%) across the
six weeks between the two runs, while goinfer more than doubled at the deep end** (18.5→39.1
tok/s, +111%) and improved substantially at every depth. The true same-session ratio moved from
**4.19× behind at 4000 to 1.96× behind at 3900** — a real, held-constant-peer improvement, not a
peer regression or a measurement artifact. (A same-day isolation caught and removed one: the first
pass of this run used `OLLAMA_KV_CACHE_TYPE=q8_0`, inherited from the prefill protocol, which was
independently costing Ollama 14–36% of its decode throughput, growing with depth — see the record
for the isolation that found and excluded it.)

**2026-09-21 — `attention_fa` shipped as Metal's default decode attention past depth 1536** (R2
Build, `docs/completed/red-october.md`), by owner decision, despite missing the peer-parity band this
brief itself registered (needed ≥60 tok/s at depth 4000; measured 44.9). Full record:
[`r2-attn-fa-speed-2026-09-21.md`](measurements/r2-attn-fa-speed-2026-09-21.md) (speed) and
[`r2-attn-fa-rootcause-2026-09-21.md`](measurements/r2-attn-fa-rootcause-2026-09-21.md) (fidelity
gate PASSES, and why the 2026-09-19/20 "divergence" that first parked this kernel was an
instrument artifact, not a defect). Same box/model/protocol as the row above; not replacing it —
this is the "after" beside that "before".

| depth | shipped `attention` | `attention_fa` (now default) | ratio |
|---|---|---|---|
| 128 (served) | 73.6 tok/s | 74.0 tok/s | 1.01× (same kernel below the 1536 floor) |
| 512 (depth bench) | 67.0 tok/s | 67.0 tok/s | 1.00× (same kernel) |
| 2048 (depth bench) | 49.4 tok/s | 54.9 tok/s | 1.11× |
| 3900 (served) | 39.1 tok/s | 46.4 tok/s | **1.19×** |

Against Ollama at 3900 (flat at 76.2–76.6 across both runs, the drift control): the gap narrows
from **1.96× behind to 1.64× behind**. Not bit-identical to the previous kernel — see
`docs/env-vars.md`'s `GOINFER_METAL_ATTN_FA` entry for the full consequence list (test pins added,
the `TestMetalSnapshotGolden` coverage gap closed 2026-09-21 via `llama-attnfa-tiny`, a second
pre-existing source of decode/`ForwardN` divergence on the already-non-viable Metal spec-decode
verify path).

### B4. Host↔VRAM MoE streaming — a 26B that does not fit the card (cgo-free CUDA)

> **Slot-count sweep: §B4.1** (re-anchored 2026-08-27 on driver `595.91.07` / Nobara 44) — **16.12 tok/s**
> at the 30 slots the card now grants, **17.62 tok/s** at 40 slots with the resident context halved. **These are the
> pre-DMA-overlap rows. The current rate is 50.2 tok/s (2026-11-20, peer re-anchor cell c; 39.3 on 2026-09-29 and 40.2 on 2026-09-25, the note below).**
> The **16.98 tok/s @ 38 slots** figure measured 2026-08-02 on driver `595.58.03` is preserved in
> [`legacy-benchmarks.md`](legacy-benchmarks.md) §B4 as *measured-but-unsafe, not retracted*: that
> configuration is no longer grantable (§B4.2 has the arithmetic), so it is not a current rate.

> **⚠ RE-VERIFIED against current Ollama (v0.32.5) — the "peers fail to load it" claim was
> false and has been retracted.** On the same RTX 2070 SUPER, Ollama **v0.32.5 loads and runs**
> Gemma 4 26B-A4B (google QAT q4_0 GGUF) by **splitting it 42% GPU (6.35 GB VRAM) / 58% CPU-RAM**,
> decoding at **~24.5 tok/s** — coherent (*"…the city of Paris."*, via `raw:true`; the bare
> `FROM gguf` Modelfile's empty templated output was a chat-template gap, not a load failure).
> That is **faster than goinfer's 16.98 tok/s** here. Current mainstream loaders offload
> oversized models to CPU rather than refusing them, so "peers can't run it" is not true of the
> 2026 peer. What remains true and specific to goinfer: it runs this model **fully GPU-resident**
> (every expert executes on the GPU, streamed host→VRAM per token) instead of running the
> oversized 58% on CPU — an *architecture* difference, not a capability the peer lacks. On **this**
> 8 GB / 15 GB-model mismatch, CPU offload (Ollama) wins on rate; goinfer's GPU-resident bet only
> pays off on a card the model nearly fits (see the capacity analysis below).

This is a **capability/architecture** row. **Gemma 4 26B-A4B** (128 experts, top-8, ~11.4 GB of
int4 experts) does not fit an 8 GB card. goinfer decodes it **fully GPU-resident** by keeping the
~1.3 GB non-expert core in VRAM and streaming the experts from pinned host memory into a VRAM slot
cache (host↔VRAM "C′" path, `docs/completed/task-moe-streaming.md`) — the experts execute on the GPU, not
CPU. Current Ollama runs the same model by CPU-offloading the part that doesn't fit (measured
above); the two take opposite approaches to the same over-capacity problem.

- The 81.6%-hit-rate-at-30%-residency is the empirical basis of the design: trained MoE routing
  is a stationary skew, so an LRU cache over a small resident fraction captures most reads
  (`turbo-fieldfare` reaches the same conclusion via 16-slot LFU — two mechanisms, one property).
- **The bottleneck is CAPACITY, not MoE and not the kernels — and MoE is what would make it fast.**
  MoE is *cheap per token by design*: only top-8 of 128 experts activate, so ~4B of the 26B
  parameters are touched per token. A 26B-A4B that FIT VRAM would therefore decode *faster* than a
  dense 7B (fewer active weights/token). This one is at 16.98 tok/s only because it does not fit:
  the ~714 MB/token of routed experts stream host→VRAM over **PCIe (~12 GB/s, ~30× slower than
  VRAM's ~450 GB/s)**, and that DMA — not compute, router, or quantization — is the wall. Put the
  same model on a card that holds it (16 GB+) and it should beat the dense 7B, not trail it. So the
  26B's low rate is a **hardware-mismatch** result (`docs/completed/task-26b-prefill-bound.md`), and "other
  MoE models run faster" reduces to "other MoE models fit." Do not read this as an MoE or kernel
  deficiency and do not point IMMA/kernel work at it — the fix is memory, or a model that fits.

> **Superseded 2026-09-25 as the peer comparison ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cell c):** at ctx 2048, goinfer's C′ path with this
> release's DMA overlap (`5ccba8de`) decodes at **40.2 tok/s** against Ollama's CPU offload at **22.2** (1.82×) and
> llama.cpp's at 27.6 (1.45×), same card, driver `595.91.07`. This is an architecture comparison on different checkpoints
> (int4 `.giw` vs Q4_K_M). So the "Ollama is faster (~24.5 tok/s)" reading above no longer holds, and the 16.1 / 17.6
> tok/s rows below are the pre-overlap record of the slot-count sweep, not the current rate.

### B4.1 — Re-anchored 2026-08-27 (driver `595.91.07`, Nobara 44)

**Provenance.** RTX 2070 SUPER 8 GB · driver `595.91.07` · Nobara 44 · 2026-08-27 · goinfer
`d559c82` · Gemma 4 26B-A4B int4 (128 experts, top-8), checkpoint in `~/models/gemma-4-26b-a4b-it`
· `GOINFER_HEAVY_TESTS=1`, `-tags "cuda goinfer_testhooks"`, `TestGemma4_26B_cache_B` · 64 greedy
tokens, capture OFF, synchronous H2D · logs `b4-26b-cache-slots48_d559c82.log`,
`b4-26b-cache-slots16_d559c82.log`.

| `GOINFER_MOE_CACHE_SLOTS` | slots granted | ms/tok | tok/s | cache hit rate | load |
|---|---|---|---|---|---|
| 16 | 16 | 88 | **11.42** | 57.3% (12524 / 9316) | 4m56s |
| 48 | **30** (capped) | 62 | **16.12** | 76.1% (16611 / 5229) | 3m57s |

**The like-for-like row reproduces.** 16 slots gives 11.42 tok/s against the 11.3 recorded on
`595.58.03`, with the hit rate landing on 57.3% both times. The host↔VRAM streaming path is
unchanged by the driver, kernel, libc and distro move.

**What changed is the cap, not the throughput.** The cache sizes itself against free VRAM, and on
this stack the driver reports less of it:

    C′ cache: 48 slots/layer would need 4.9 GB VRAM but only 3.6 GB free — capping to 30 (3.1 GB)

38 slots is therefore not requestable here, which is the specific reason **16.98 tok/s is not
reproducible** — the configuration cannot be granted, rather than the path having regressed. Forcing
it is not an option worth taking: granting a cap one step past what fits is exactly the A1 defect
(`TestSlotAllocation_matchesGranularityForm`), where the forward died in a routing kernel with
189.6 MiB still nominally free.

**Hit rate scales with slots as the mechanism predicts** — 57.3% at 16, 76.1% at 30, 81.6% at 38
historically — and tok/s tracks it, since each hit is one expert DMA not paid.

**Why the cap moved, established by experiment rather than inferred.** The resident KV cache is
allocated BEFORE the expert cache is sized, and at the `cudaCtxCapDefault` of 4096 positions it
takes 2.01 GB of the card (30 layers × 8 kv heads × 256 head_dim × 2 × 4 B = 480 KB per position).
Halving the context to 2048 should therefore free ~1.0 GB, and at ~0.103 GB per slot buy ~9–10 more
of them. **Predicted 39–40 before running it; measured 40:**

| `GOINFER_26B_CTX` | KV | free VRAM | slots granted | hit rate | ms/tok | tok/s |
|---|---|---|---|---|---|---|
| 4096 (default) | 2.01 GB | 3.6 GB | 30 | 76.1% | 62 | 16.12 |
| **2048** | 1.01 GB | 4.5 GB | **40** | 82.2% | 57 | **17.62** |

So **the host↔VRAM path is not slower than it was on `595.58.03`; the default context starves the
cache.** 40 slots overshoots the historical 38, at a hit rate that brackets it (82.2% vs 81.6%),
and 17.62 tok/s sits above the 16.98 recorded there. Trading half the resident context for 33% more
slots is worth 9.3% of decode rate on this card.

That makes context-vs-slots a real knob rather than a footnote, and it is the *only* one that moves
the slot count here: everything else in the 8 GB is either the model core (~1.3 GB), the CUDA
context and allocator overhead, or the desktop. `GOINFER_26B_CTX` (test-only) and
`Options.ResidentContext` / `--ctx` (shipping) are the same lever.

**Still a capability number, not a benchmark.** The gate's own docstring says so: this is a
correctness-plus-latency run over a synchronous H2D path, with ~714 MB/token crossing PCIe. Both
runs pass their coherence floor (distinct-trigram 0.789 against a 0.70 bar). Current Ollama runs
this model faster on the same card by CPU-offloading 58% of it (~24.5 tok/s, §B4 above); goinfer's
distinction here is all-experts-on-GPU, which is an architecture difference rather than a rate win.

### B4.2 — What the expert-cache cap actually is, and why 38 was never safe

**This section is arithmetic plus already-published measurements — it adds no new timing row.** The
closed form is A1's; the measured caps and rates are legacy §B4 and §B4.1.

The cache asks for `GOINFER_MOE_CACHE_SLOTS` slots per layer and the runtime caps the request to
what free VRAM allows. **The cap is not a property of the card or of the build** — it is a function
of free VRAM at the moment `allocSlots` runs, and that number moves with the driver, the distro, and
the resident KV cache. A slot count is therefore only meaningful with the free-VRAM figure beside it.

Per slot, per layer, the backend allocates four buffers of `123,904 × {1, 2, 8, 16}` bytes, and the
driver rounds **each independently** up to its 2 MiB quantum. So the cost is a step function, not a
line:

```
  x   = n × 123,904 / 2,097,152
  Q(n) = ceil(x) + ceil(2x) + ceil(8x) + ceil(16x)          quanta per layer
  requirement(n) = 30 layers × Q(n) × 2,097,152
  grantable      when  requirement(n) + 402,653,184 ≤ free   (the margin)
```

**The form predicts the runtime's own log lines exactly, on a stack it was not derived on.** It was
fitted on driver `595.58.03`; these are `595.91.07`:

| the runtime printed | the form gives |
|---|---|
| "48 slots/layer would need **4.9 GB**" | requirement(48) = 4,907,335,680 |
| "capping to 30 (**3.1 GB**)" | requirement(30) = 3,145,728,000 |
| capped to 30 at "**3.6 GB** free" | cap 30 ⟺ free ∈ [3,548,381,184 , 3,611,295,744) |
| capped to 40 at "**4.5 GB** free" | cap 40 ⟺ free ∈ [4,492,099,584 , 4,617,928,704) |

Both bracket checks contain the logged figure, so the form survived a driver and distro major
upgrade without refitting.

| slots/layer | Q(n) | requirement | free needed (= req + 384 MiB margin) |
|---|---|---|---|
| 8 (default) | 14 | 880,803,840 | 1,283,457,024 |
| 16 | 27 | 1,698,693,120 | 2,101,346,304 |
| **30** | 50 | 3,145,728,000 | 3,548,381,184 |
| 31 | 51 | 3,208,642,560 | 3,611,295,744 |
| 33 | 54 | 3,397,386,240 | 3,800,039,424 |
| 34 | 58 | 3,649,044,480 | 4,051,697,664 |
| 38 | 62 | 3,900,702,720 | 4,303,355,904 |
| **40** | 65 | 4,089,446,400 | 4,492,099,584 |
| 48 | 78 | 4,907,335,680 | 5,309,988,864 |

Note 33 → 34: four quanta at once, because at n = 34 all four buffers cross a boundary together. 34
is the worst step in the range, and it is the value that was once recommended.

**What each stack actually granted, with the leftover column that distinguishes safe from lucky:**

| stack | context | free at `allocSlots` | cap | leftover after `allocSlots` | hit rate | tok/s |
|---|---|---|---|---|---|---|
| `595.58.03` | 4096 | 3,847,880,704 | **33** | 450,494,464 | *not measured* | *not measured* |
| `595.91.07` | 4096 | ~3.6 GB | **30** | 402,653,184 – 465,567,744 | 76.1% | **16.12** |
| `595.91.07` | 2048 | ~4.5 GB | **40** | 402,653,184 – 528,482,304 | 82.2% | **17.62** |

**Leftover is what the 38-slot figure was missing.** `16.98 tok/s @ 38 slots` (legacy §B4) is recorded as
**measured-but-unsafe, not retracted** — it ran, and it produced coherent output. It was granted by
the old, quantum-blind cap, which sized the request without rounding each of the four buffers up
independently and so believed 38 fit.

**Two records of that run disagree, and the disagreement is left visible rather than resolved by
choosing.** a private queue's A2 records it surviving on *~133 MB of leftover*; the closed
form puts requirement(38) at 3,900,702,720, which already exceeds the 3,847,880,704 free recorded for that machine state, before the 384 MiB margin is even considered.
Both cannot be exact. The likeliest reading is that the ~133 MB was observed at a free-VRAM figure
that was never written down and differed from the one A1 later used to derive the form, which is
precisely why free VRAM now appears as a column here instead of being assumed. **The safety verdict
does not depend on which is right**: under either reading 38 was granted without the margin the cap
exists to preserve, and 34 — one step below it — is the worst quantum boundary in the whole range.

**The current best configuration is not 38 and is not on the historical stack.** Halving the
resident KV context frees ~1 GB, which buys ten more slots, which is worth more than the context
was: **40 slots at 17.62 tok/s** beats the old 16.98 outright. So the honest statement of this
row's history is that the peak was never reproduced *at 38* and did not need to be — the
configuration that beats it is a different, and safe, one.

**Operating guidance.** Request generously and let the cap decide (`GOINFER_MOE_CACHE_SLOTS=48`
grants whatever fits); the default of 8 is **inert** on this model, because top-8 routing fills it
exactly and nothing survives to the next token. If you want more slots, the lever is the resident
context, not the request.

> **Superseded 2026-09-25 for the 0.5B and phi3-mini sampled cells ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cell f), and a
> correction to every phi3-mini peer row here.** Ollama's `p3m` tag on this box (nobara-pc) is **not the same weights** as
> `~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf`: 0 of 195 tensors match (`scripts/gguf_same_weights.py`,
> 2026-09-25). **Every phi3-mini Ollama cell below compared different weights.** The sweep re-imported the file as
> `p3m-local` (195/195 match). The Mac's `p3m` is the same weights, so this is nobara-pc's rows only. The new cells, depth
> 128, 3 pairs: 0.5B temp 0.8 + top_p 0.95 **AHEAD 1.19×** (318.5 vs 266.6 tok/s); 0.5B temp 1.0 VOID (goinfer
> stopped short on a sampled end-of-sequence; raw 1.27×); phi3-mini temp 1.0 **AHEAD 1.14×** (142.9 vs 125.6);
> phi3-mini temp 0.8 + top_p 0.95 **AMBIGUOUS-HIGH 1.03×**, i.e. level (129.3 vs 125.8). **Superseded 2026-09-29** (`measurements/peer-sweep-2026-09-29.md` cell f): the phi3-mini cells are BEHIND at the real `q4k` default (0.89–0.90×) and the 0.5B top-p cell BEHIND 0.92× on a regression in goinfer's top-p path. gemma3-1b is not re-measured
> sampled; its `g31b` tag is the same weights. **The phi3-mini cells are provisional** for the reasons in the TL;DR's
> controls row: a raw completion on goinfer's side (no Phi-3 chat template before `ff196886`) and an open phi3-mini
> output-quality bug.
>
> The temp 1.0 cells in this box: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like. Re-measured on 2026-10-17, like for like: §B11 ([`measurements/peer-notrunc-2026-10-17.md`](measurements/peer-notrunc-2026-10-17.md)).

### B5.1 — Re-anchored 2026-08-27 (driver `595.91.07`, Nobara 44)

> **Every sampled cell here is superseded by §B11 (2026-10-17, like for like):** the same seed, context, sampling fields
> and quant class on every arm. The tables below are kept with their notes as the 2026-08 and 2026-09 readings.

**Provenance.** RTX 2070 SUPER · driver `595.91.07` · Nobara 44 · 2026-08-27 · harness
`scripts/bench_peer.py` at goinfer `61b1e03`, serve binaries **built from `74718c2`** (cpu / cuda /
webgpu — the binaries are what was measured, not the harness commit) · peer **Ollama v0.32.5**
(`~/ollama-0325`); the superseded §B5 rows (legacy) used **v0.32.6** · both sides over HTTP, interleaved,
servers restarted per cell · 64 tokens × 8 completions × 2 runs, spread shown · sampling sent
explicitly to both sides, never assumed · int4 / q4_K_M · raw cells `b5-reanchor-61b1e03.json`
(34 cells) and `b5-reanchor-05b-61b1e03.json` (15), zero errors.

**Sampled configurations, depth 128, CUDA** — the rows legacy §B5 could not carry forward:

| config | model | goinfer | Ollama v0.32.5 | verdict | old goinfer |
|---|---|---|---|---|---|
| temp 1.0, no truncation | qwen2.5-coder-0.5b | 237.7 | 268.7 | Ollama 1.13× | 219.2 → **+8.4%** |
| temp 1.0, no truncation | gemma3-1b | 143.7 | 148.2 | Ollama 1.03× | 131.7 → **+9.1%** |
| temp 1.0, no truncation | phi3-mini | 109.8 | 125.6 | Ollama 1.14× | 116.6 → **−5.8%** |
| temp 0.8 + top_p 0.95 | qwen2.5-coder-0.5b | 227.2 | 265.2 | Ollama 1.17× | 190.3 → **+19.4%** |
| temp 0.8 + top_p 0.95 | gemma3-1b | 124.7 | 148.2 | Ollama 1.19× | 115.2 → **+8.2%** |
| temp 0.8 + top_p 0.95 | phi3-mini | 102.1 | 125.7 | Ollama 1.23× | 99.4 → +2.7% |
| temp 0.8 + top_k 40 | gemma3-1b | **156.4** | 148.0 | **goinfer 1.06×** | — (new cell) |
| temp 0.8 + top_k 40 | phi3-mini | 112.1 | 125.7 | Ollama 1.12× | — (new cell) |

The three `temp 1.0, no truncation` rows: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.

> **R7 addendum, 2026-09-20 — the goinfer-side figures for the `top_p` / `top_k` rows above are STALE on
> CUDA (the temperature-only rows are not).** CUDA now samples `top_k` / `top_p` / `min_p` from a device
> top-K (`docs/measurements/sampled-topk-2026-09-20.md`). Measured **goinfer-only**, same binary, same
> session, interleaved n=15, qwen2.5-coder-0.5b int4, RTX 2070 SUPER, driver `595.91.07`: paired ratio to
> greedy **top_p 0.95: 0.657 → 0.957; top_k 40: 0.961; min_p 0.05: 0.971**. **Temperature-only (T=1.0) was 0.739
> here and is superseded by R7b (`docs/measurements/sampled-gumbel-2026-09-20.md`): 0.744 with the device draw off →
> 1.008 with it on (CUDA, same session, n=15); WebGPU 0.796 → 1.035 (n=12).** **The peer was not re-run**, so no Ollama ratio is claimed for the new state, and the
> 237.7 / 143.7 / 109.8 temperature-only cells, the 227.2 / 124.7 / 102.1 top_p cells and the top_k rows above should not
> be quoted as current for CUDA (the temperature-only draw changed too: R7b, same date).
> The temperature-only cells: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.
> **Peer sweep, 2026-09-20 — the tables above are superseded by this one for CUDA.** goinfer serve built from
> `cbf2c25d` (tree clean, includes R7 + R7b) vs Ollama v0.32.5, RTX 2070 SUPER, driver `595.91.07`, Nobara 44,
> `scripts/bench_peer.py`, both over HTTP, interleaved cell by cell with server restarts, depth 128, 64 tokens x 8
> completions x 2 runs, idle box (load < 1.0), int4 / q4_K_M, zero errors. Raw cells `b5-r7b-cbf2c25d.json`, log
> `b5-r7b-cbf2c25d_run.log` (in `docs/measurements/`). Not measured here: thermal beyond the harness's per-cell GPU
> temperature stamp; no repeat sweep, so cross-session drift (~3.5% on this box) is not bounded.
>
> | config | model | goinfer | Ollama v0.32.5 | verdict |
> |---|---|---|---|---|
> | greedy | qwen2.5-coder-0.5b | 335.0 | 269.2 | goinfer 1.24x |
> | greedy | gemma3-1b | 190.0 | 149.8 | goinfer 1.27x |
> | greedy | phi3-mini | 124.4 | 125.8 | Ollama 1.01x |
> | temp 1.0, no truncation | qwen2.5-coder-0.5b | 329.5 | 268.6 | goinfer 1.23x |
> | temp 1.0, no truncation | gemma3-1b | 191.8 | 149.8 | goinfer 1.28x |
> | temp 1.0, no truncation | phi3-mini | 124.3 | 125.8 | Ollama 1.01x |
> | temp 0.8 + top_p 0.95 | qwen2.5-coder-0.5b | 316.4 | 268.0 | goinfer 1.18x |
> | temp 0.8 + top_p 0.95 | gemma3-1b | 186.8 | 149.7 | goinfer 1.25x |
> | temp 0.8 + top_p 0.95 | phi3-mini | 114.1 | 125.9 | **Ollama 1.10x** |
> | temp 0.8 + top_k 40 | qwen2.5-coder-0.5b | 323.7 | 286.9 | goinfer 1.13x |
> | temp 0.8 + top_k 40 | gemma3-1b | 182.9 | 149.3 | goinfer 1.23x |
> | temp 0.8 + top_k 40 | phi3-mini | 123.1 | 125.7 | Ollama 1.02x |
>
> The three `temp 1.0, no truncation` rows: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like. Re-measured on 2026-10-17, like for like: §B11 ([`measurements/peer-notrunc-2026-10-17.md`](measurements/peer-notrunc-2026-10-17.md)).
>
> Sampling now costs goinfer almost nothing on CUDA (temp-only within 2% of greedy on all three models); phi3-mini
> is bandwidth-bound and sits at parity with Ollama, and its **top_p** cell (114.1, -8% vs its own greedy) is the one
> place a sampling cost remains; it is a flat-prompt fallback effect (17% of steps on the sweep's "the the the" filler, 0.2% on twelve ordinary prompts, where top_p is 0.990 of greedy) — see `docs/measurements/sampled-topk-2026-09-20.md`. Ollama's 0.5B top_k cell (286.9) is **real, not noise**: three further separate-session repeats
> (server restarts, interleaved, idle box; `b5-r7b-repeat{1,2,3}-cbf2c25d.json`) gave Ollama top_k 287.4 / 287.7 / 287.0
> against 267.5 / 266.9 / 267.5 for its top_p and 268.0 / 267.9 / 268.6 for greedy — ~7% faster with `top_k 40` than with
> greedy, every time. goinfer over the same repeats: top_k 321.1 / 325.5 / 322.0, top_p 314.0 / 317.1 / 314.2, greedy 336.9 /
> 332.4 / 334.4, so the top_k ratio is **goinfer 1.12x** and top_p **1.18x**. The MECHANISM behind Ollama's top_k speed-up is
> not measured (a plausible reading is a cheaper host-side sampler on the truncated set, but that is a guess, not a result).
> The earlier version of this section's temp-only 0.5B/gemma cells were Ollama-ahead (1.13x / 1.03x); they are now
> goinfer-ahead, from R7b plus the earlier stack changes, not separated here.

**The peer did not move, so the goinfer-side deltas are attributable.** Ollama reads 125.6 → 125.6
on phi3-mini and 149.1 → 148.2 on gemma3-1b across the two anchors, despite the point-release
difference. Five of six comparable cells improved, three of them by 8–19%.

**One regression, recorded rather than explained: phi3-mini at `temperature 1.0` is down 5.8%**
(116.6 → 109.8), well outside the old ±0.5 spread — while gemma3-1b and the 0.5B *gained* 8–9% on
the same configuration. That rules out a uniform sampler change and makes it model-specific. No
cause is offered here: guessing one in the same sitting as the measurement is how a wrong
explanation gets attached to a right number.

The temperature 1.0 comparisons in these two paragraphs: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.

> **RESOLVED 2026-08-28 (G26) — the cause is optimistic forward, and HALF THE MAGNITUDE WAS THE
> ANCHOR'S OWN SPREAD.** Leaving the paragraph above as written: declining to guess was right, and
> the number it reports is a real measurement at its protocol. Both halves of it need amending.
>
> **The −5.8% overstates it by about 2x.** Re-measured at n=15, the anchor build's own temp1.0 cell
> spans **109.6 → 116.9**, and the 116.6 recorded above is the 14th of 15 sorted values — roughly its
> **90th percentile**. It was compared against a low-to-central draw of the newer build. Built from
> the same toolchain on the same driver and measured together, the two differ by **−2.6%**
> (114.40 ± 2.07 → 111.40 ± 0.55), not −5.8%.
>
> **The cause is `6a4e0ae`, optimistic forward**, gated `!fastGreedy` so it runs on sampled decode and
> never on greedy — which is why greedy was unaffected across 746 commits (−0.15%). A kill-switch A/B
> settles it: disabling the feature is worth **+5.8%** on that cell, landing HEAD 3.0% above the
> anchor. The sampler itself is exonerated — it is 12% *faster* at this vocab.
>
> **Fixed in `c9a79b4`**: the overlap is now capped at T ≤ 0.2, below the lowest measured break-even.
> **This row is therefore historical for a second reason** — it measures a binary whose sampled-decode
> behaviour has since changed.
>
> **And a caveat that outlives this row:** these cells use `scripts/prompts.json`, in which every
> prompt has four unique words. Correct for throughput, wrong for anything content-dependent. On a
> realistic prose prompt the same A/B moves by up to **9.4 points** on one cell. See
> `docs/spec/10-optfwd-gate.md` and G28.

**Greedy backends, depth 128** (the other cells legacy §B5 could not carry):

| model | goinfer CPU | Ollama CPU | goinfer CUDA | Ollama CUDA | goinfer WebGPU |
|---|---|---|---|---|---|
| phi3-mini | 8.5 ±0.0 | 10.8 ±0.0 | 124.9 ±0.1 | 125.9 ±0.1 | 10.0 ±0.0 |
| gemma3-1b | 23.9 ±0.0 | 29.8 ±0.0 | **170.7** ±0.6 | 149.1 ±0.5 | 15.3 ±0.0 |

*Superseded 2026-10-07 for phi3-mini's CPU pair:* its Ollama CPU figure compared different weights (the correction above).
Re-measured with the same weights on both sides (`p3m-local`, 195/195 tensors), goinfer at `--quant q4k`: 8.2 vs 10.8 tok/s,
BEHIND 0.763 ([`measurements/peer-vetted-2026-10-07-nobara-pc.md`](measurements/peer-vetted-2026-10-07-nobara-pc.md), cell 1a).

**Depth curve, CUDA greedy — it splits by architecture, which is the useful part:**

| depth | goinfer phi3-mini | Ollama | goinfer gemma3-1b | Ollama |
|---|---|---|---|---|
| 512 | 112.6 | 113.5 (Ollama 1.01×) | **164.3** | 148.4 (goinfer 1.11×) |
| 2048 | 78.3 | 92.2 (Ollama 1.18×) | **159.0** | 147.3 (goinfer 1.08×) |
| 3900 | 56.2 | 73.3 (Ollama 1.30×) | **165.1** | 147.9 (goinfer 1.12×) |

> **Note, 2026-12-19, for goinfer's 3,900-token phi3-mini figure above.** Phi-3-mini figures at prompts past 2,047 tokens were measured with full attention, on a file that omits the model's
> 2,047-token window and whose replies break down at that length; they have not been re-measured with the window.

phi3-mini degrades with depth exactly as §B8 records for the dense qwen models — parity at 512,
then 1.18× and 1.30× behind. **gemma3-1b does not degrade at all**: 164 / 159 / 165, ahead at every
depth. Its sliding window is 512, so attention stops growing past it and the decode-depth penalty
never arrives. Stated as the mechanism rather than a general claim: goinfer's depth problem is a
property of full attention over a growing KV, and a windowed model does not have one.

### B6.3 — Re-anchored 2026-08-27 (driver `595.91.07`, Nobara 44)

**Provenance.** RTX 2070 SUPER · driver `595.91.07` · Nobara 44 · 2026-08-27 · int4 q4_K_M,
greedy, `max_tokens=64`, one warm request discarded then 2 blocks of 8, decode-only rate timed
client-side from the first streamed token · a freshly started `serve` per cell · prompts
token-calibrated per model against `usage.prompt_tokens` · arms **paired** per (geometry, depth)
and adjacent in time, with arm order alternating so a first-cell effect cannot land on the same
arm every time · `scripts/bench_splitkv.py`, 48 cells per mode, ~53 min each.

**The binary is the anchor, not the commit field.** Both modes ran against one binary built from
`bb42106` (`serve-cuda-bb42106`, built once and reused). The JSON's `goinfer_commit` reads
`d1d3505` / `30a63f7` with `goinfer_tree_dirty: true`, because HEAD moved under the runs during
unrelated release work that day. Those fields record the working tree at write time and are **not**
what was measured; the pinned binary is.

**Two modes, because `GOINFER_SPLITKV_ATTN=1` does not force the split path** — it enables the
gate, which then decides per geometry from the table this section produced. Conflating the two
yields a table of 1.000s that looks like a null result.

**Mode `force` — split-KV itself (`GOINFER_SPLITKV_MIN_KEYS=0`) ÷ off.** This is the question the
2026-08-09 table (legacy §B6) asked, and the comparison against it is direct at 256+:

| geometry | 128 | 256 | 512 | 1024 | 2048 | 3900 |
|---|---|---|---|---|---|---|
| qwen2.5-coder-0.5b | 0.858 | 0.843 | 0.824 | 0.825 | 0.967 | 1.111 |
| qwen2.5-coder-1.5b | 0.933 | 0.943 | 0.948 | 1.080 | 1.189 | 1.282 |
| gemma3-1b (win 512) | 0.915 | 0.888 | 0.900 | 0.935 | 0.959 | 1.090 |
| phi3-mini (MHA) | 0.990 | 0.992 | 0.968 | 0.915 | 0.814 | 0.746 |

> **Note, 2026-12-19, for goinfer's 3,900-token phi3-mini cells in this section.** Phi-3-mini figures at prompts past 2,047 tokens were measured with full attention, on a file that omits the model's
> 2,047-token window and whose replies break down at that length; they have not been re-measured with the window.

Against 2026-08-09, cell by cell at 256+: 0.5B `0.843/0.824/0.825/0.967/1.111` vs
`0.839/0.819/0.869/0.955/1.197`; 1.5B `0.943/0.948/1.080/1.189/1.282` vs
`0.941/0.939/1.078/1.191/1.280`; gemma3-1b `0.888/0.900/0.935/0.959/1.090` vs
`0.890/0.909/0.919/0.941/1.084`; phi3-mini `0.992/0.968/0.915/0.814/0.746` vs
`0.993/0.969/0.919/0.815/0.754`. **The driver, kernel, libc and distro upgrade did not move these
ratios** — most cells agree to ±0.005, and phi3-mini's monotone decline to ~0.75 reproduces almost
exactly. The two visible gaps are 0.5B at 1024 and 3900.

**The 128 column is NOT comparable and is new information.** In 2026-08-09 it was a control: the
old gate fired only from 256 up, so its "ON" arm did not split at 128 and read ~1.000 by
construction. Forcing the split path at 128 costs 7–14% on three of the four geometries — the
shallow cost the control could not show.

**Mode `gate` — the shipped default ÷ off.** Not a re-anchor of anything; it asks whether the
per-geometry table now in `backend/cuda/resident.go` costs anything against not splitting at all. **~1.000
is the pass condition here, not a null result.**

| geometry | 128 | 256 | 512 | 1024 | 2048 | 3900 |
|---|---|---|---|---|---|---|
| qwen2.5-coder-0.5b | 1.020 | 0.981 | 1.020 | 0.999 | 0.995 | 1.114 |
| qwen2.5-coder-1.5b | 1.008 | 0.984 | 1.009 | 1.083 | 1.193 | 1.281 |
| gemma3-1b (win 512) | 1.001 | 1.020 | 0.974 | 0.996 | 0.994 | 1.150 |
| phi3-mini (MHA) | 1.000 | 1.000 | 1.001 | 0.999 | 1.000 | 1.000 |

**Every regression the 2026-08-09 table recorded is gone, and the wins are kept.** phi3-mini's
`0.919 / 0.815 / 0.754` at 1024/2048/3900 — a −25% loss at depth, paid in production under the old
one-constant gate — is now flat `1.000` across the row: the "never" class declines to split, so
both arms run the same kernel. gemma3-1b's `0.890/0.909/0.919/0.941` return to ~1.0. And 1.5B's
wins survive intact: `1.083 / 1.193 / 1.281` against the forced arm's `1.080 / 1.189 / 1.282`,
because the gate correctly takes the split path exactly where it pays.

The three cells reading 0.974–0.984 (0.5B and 1.5B at 256, gemma3-1b at 512) are small and sit
near the crossover; they are recorded, not explained.

### B7.1 — Re-anchored 2026-08-27 (driver `595.91.07`, Nobara 44)

**Provenance.** RTX 2070 SUPER · driver `595.91.07` · Nobara 44 · 2026-08-27 · goinfer `444b9a9`,
serve binaries built from `74718c2` · peer **Ollama v0.32.5** (`~/ollama-0325`) — the superseded
rows used **v0.32.6** · `-ctx 32768` on goinfer, `num_ctx 32768` and `OLLAMA_FLASH_ATTENTION=false`
on the peer, matching legacy §B7's recorded configuration · deep protocol as §B7 defined it (`num_predict`
128, 1 warm + 2×2, not the shallow 17 completions) · token-calibrated prompts · decode-only,
client-timed from the first streamed token · 11 cells, zero errors · raw cells
`b7-deep-444b9a9.json`.

| depth | goinfer | Ollama v0.32.5 | verdict | goinfer 2026-08-09 | Ollama 2026-08-09 |
|---|---|---|---|---|---|
| 8000 ᵃ | 127.1 | 223.1 | Ollama 1.76× | 124.4 (@8192) | 259.1 (@8192) |
| 16000 ᵃ | 72.3 | 175.7 | Ollama 2.43× | 70.6 (@16384) | 239.7 (@16384) |
| **32000** | **39.1** | **128.4** | Ollama 3.28× | **39.0** | 215.9 |

ᵃ **Depth mismatch, stated rather than smoothed:** the anchor used 8192 / 16384; these prompts were
calibrated at 8000 / 16000. At the observed slope that is worth about 1% on the goinfer side and
under 1% on the peer's, so it does not carry the comparison — but **32000 is depth-matched exactly**
and is the row to read.

**goinfer did not move.** 39.1 against 39.0 at identical depth, and the two mismatched rows are
within ~2% once the depth difference is allowed for. The driver, kernel, libc and distro upgrade did
nothing to deep-context decode, which is the same answer §B4 and §B6 gave.

**The peer moved, hard: −40% at 32000** (215.9 → 128.4), −27% at ~16k, −14% at ~8k. That is a
different Ollama version (v0.32.6 → v0.32.5, i.e. the current bench peer is the OLDER build) on a
new driver stack, so the cause is not isolated here and is not attributed.

**Read the ratio in that light.** Ollama 5.54× → 3.28× at 32000 looks like goinfer halving a gap.
It is not: goinfer's number is the same to within 0.3%. Every part of the change is on the peer's
side. A ratio has two operands and this page has been bitten before by moving one and reporting the
quotient.

**Shallow backends at depth 128** (Phase A, same run, deep-ctx protocol): goinfer CPU 22.4, Ollama
CPU 57.4; goinfer CUDA **339.6**, Ollama CUDA 258.3 (goinfer 1.31×); goinfer WebGPU 126.9 (the 2026-08-26 build; superseded by [B8.1](#b81--goinfers-webgpu-against-its-own-native-backends)). The CUDA
row is consistent with §B8's 332.7 at the same depth on the same stack.

**Scope kept as the original set it.** The 1.5B/32000 cell is still skipped — 45–70 minutes for a
cell whose own note says no decision turns on it, and the 0.5B 32000 pair is the bend-detection
probe. It shows no second regime change past 16k: the goinfer curve continues its established
decline rather than bending.

### B8 — RE-ANCHORED to the Nobara 44 / driver 595.91.07 stack (2026-08-26, goinfer `a161bd6`)

**This section is the current anchor for goinfer-vs-Ollama greedy CUDA decode.** It supersedes the
peer rows in §B2 and §B5. §B4, §B6 and §B7 are **not** re-anchored by it — `bench_peer.py` does not
produce them, and marking them off this run would bless rows nothing measured; each was re-anchored
separately on 2026-08-27 (§B4.1, §B6.3, §B7.1). The sampled (`temp` / `temp+top_p`) rows and the
phi3-mini / gemma3-1b cells are likewise **not** covered here (this sweep is greedy-only,
qwen2.5-coder-only); they are §B5.1.

**Provenance, every row below:** goinfer **`a161bd6`** · peer **Ollama v0.32.5** (`~/ollama-0325`) ·
RTX 2070 SUPER, **driver 595.91.07**, **Nobara 44 / kernel 7.2.0-202.fc44 / glibc 2.43-8**, CUDA
13.2 reported by the driver · Ryzen 7 3700X · qwen2.5-coder **0.5B / 1.5B / 7B** at **q4_K_M**, same
weights both sides, from local NVMe under `~/models` · **2026-08-26** · **greedy** (`temperature 0`
sent explicitly to both; peer also `seed 1`) · **decode-only, prefill excluded** (inter-token rate
timed client-side from the first streamed token) · servers restarted per cell, **interleaved cell by
cell** · 64 tokens × 8 completions × 2 runs per cell, spread shown · **33/33 cells, zero errors** ·
GPU exclusive at start (the supervisor refuses to launch if anything beyond the compositor holds the
card) · **parity established first**: `gate gpu` PASS at the same sha, 39 minutes before the sweep.

> **Machine state on this row-set is ATTESTED, not instrument-read, and that is a defect being
> retired rather than a convention.** `bench_peer.py` recorded no load average until the change
> committed alongside these numbers; the operator attests the box was idle for the duration, and the
> GPU-exclusivity above *was* machine-enforced. Later runs carry a real header (driver, distro,
> kernel, commit, tree-dirty, peer version, binary mtimes, and load average + GPU temperature at
> every cell) and the harness now **refuses to start** on a non-idle box. Do not read this
> attestation as equivalent to that record — the archived results JSON marks the header
> `RECONSTRUCTED` and separates instrument-read from attested fields, field by field.

> **Superseded 2026-09-25 by the pre-registered peer sweep ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cell a)** — the first peer
> measurement with flash-decode on by default. Same card, driver and peer, with Ollama at its defaults: goinfer is AHEAD
> at 128 (1.27× / 1.30× on 0.5B / 1.5B), 2048 (1.27× / 1.08× on 1.5B / 7B), 3900 (1.17× / 1.23× / 1.05×) and 8000
> (1.15× / 1.13× on 0.5B / 1.5B), and LEVEL on the 7B at 8000 (0.99×). 0.5B @2048 and 7B @128 are VOID (Ollama stopped
> early; raw 1.13× / 1.10×). The 2048 and 3900 losses below (0.71–0.95×) no longer describe goinfer. The tables are kept
> as the 2026-08-26 record.

#### Greedy decode by KV depth — the anchor table

Cells are **tok/s** — decode-only, inter-token rate at that KV depth (prefill excluded; the
provenance block above states the full protocol). The second table below is the goinfer/Ollama
ratio at each cell, unitless.

| depth | goinfer 0.5B (tok/s) | Ollama 0.5B (tok/s) | goinfer 1.5B (tok/s) | Ollama 1.5B (tok/s) | goinfer 7B (tok/s) | Ollama 7B (tok/s) |
|---|---|---|---|---|---|---|
| 128 | **332.7** ±4.9 | 268.7 ±0.9 | **220.8** ±1.0 | 195.8 ±0.1 | **73.1** ±0.0 | 72.8 ±0.1 |
| 512 | **304.0** ±10.7 ᵍ | 267.9 ±0.5 | **196.5** ±1.9 | 171.2 ±14.8 ʰ | 69.6 ±0.1 | 72.3 ±0.0 |
| 2048 | 253.3 ±0.1 | 266.4 ±0.4 | 159.3 ±0.3 | 179.2 ±0.2 | 58.4 ±0.1 | 70.9 ±0.0 |
| 3900 | 202.5 ±0.2 | 258.6 ±0.0 | 123.1 ±0.3 | 174.2 ±0.3 | 49.0 ±0.0 | 69.5 ±0.1 |

| depth | 0.5B | 1.5B | 7B |
|---|---|---|---|
| 128 | **1.24×** | **1.13×** | 1.00× |
| 512 | **1.13×** | **1.15×** | 0.96× |
| 2048 | 0.95× | 0.89× | 0.82× |
| 3900 | 0.78× | 0.71× | 0.71× |

ᵍ 3.5% spread — the widest cell in the set and the only one near this page's 5% threshold. Indicative.
ʰ 8.6% spread on the PEER side, reproducing the instability §B5 recorded at this exact cell
(spread 27.0 there, 146–182 over ten runs in the campaign before it). Three campaigns, three
binaries, two OS stacks, same cell: this is a property of Ollama at 1.5B/512 on this card, not of a
session. Treat the 1.15× at that cell as indicative.

**The picture is unchanged by the upgrade**: a real win on tiny models at short context, parity at
7B/128, and a widening loss with depth on every model. Depth still stops at 3900 (`cudaCtxCap`).

> **Superseded 2026-09-25 for the CUDA and CPU columns ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cells a and e):** CUDA depth 128 goinfer
> 341.9 / 252.9 / 81.4 against Ollama 268.8 / 195.1 / 74.1 tok/s; CPU goinfer 45.9 / 19.4 / 5.1 against Ollama 57.6 /
> 24.2 / 6.1 (0.5B BEHIND 0.80×; 1.5B and 7B VOID on the token gate, raw 0.80× / 0.84×). The WebGPU column is not
> re-measured.

#### The backend table, 128 context, greedy

Cells are **tok/s**, same decode-only protocol as the table above (this is depth 128 restated by
backend rather than by model).

> **The goinfer CPU column was RE-ANCHORED 2026-09-22** (`measurements/cpu-peer-reanchor-2026-09-22.md`,
> `scripts/bench_peer.py`, same protocol as this table, interleaved same-session against Ollama v0.32.5 and a
> `3ea2f93d` before/after): **0.5B 37.5, 1.5B 17.8, 7B 4.9** (was 23.5/17.6/4.9) — 1.5B and 7B ROSE from R9's
> two non-arm64 fixes (1.35×/1.09× served, matching the in-process A/B); the 0.5B carries a small
> (~2.6%), reproducible, investigated-but-unexplained regression against its own pre-fix build, named in the
> re-anchor record rather than hidden. goinfer still trails Ollama on CPU at every size (0.65×/0.74×/0.82× —
> closer than the 08-26 fit implied, not parity). The 2026-08-26 fit this column supported ("~13 ms fixed at
> 22 GB/s") no longer describes the box; see the record for the replacement reading.
>
> **UPDATE 2026-09-23 — the CPU cells below are re-measured with the fused gate+up+SwiGLU fork/join**
> (`measurements/cpu-decode-roofline-2026-09-23.md`; same protocol, same session as Ollama v0.32.5 and the previous build):
> **0.5B 46.9, 1.5B 19.4, 7B 5.0** against Ollama 57.1 / 23.8 / 6.0 — **0.82× / 0.815× / 0.83×** (the previous build read
> 37.8 / 17.1 / 4.9 in this same session: 0.66× / 0.72× / 0.82×), a 1.24× / 1.135× / 1.02× served gain that is larger than the
> in-process A/B predicted on the two small models and not yet explained. Still behind Ollama at every size. The record also shows the
> remaining gap is achieved memory bandwidth (goinfer 17–23 GB/s streaming *fewer* bytes than Ollama's 26–28, against a measured ~30 GB/s
> ceiling), not bytes or format. The 2026-09-22 numbers in the callout above are kept as the dated record of the build before this change.

| model | goinfer CPU (tok/s) | Ollama CPU (tok/s) | goinfer CUDA (tok/s) | Ollama CUDA (tok/s) |
|---|---|---|---|---|
| 0.5B | **46.9** (2026-09-23) | 57.1 ±0.0 | **332.7** ±4.9 | 268.7 ±0.9 |
| 1.5B | **19.4** (2026-09-23) | 23.8 ±0.0 | **220.8** ±1.0 | 195.8 ±0.1 |
| 7B | **5.0** (2026-09-23) | 6.0 ±0.0 | 73.1 ±0.0 | 72.8 ±0.1 |

goinfer's WebGPU backend has no peer and no column here. It is read against goinfer's own CUDA and Metal in
[B8.1](#b81--goinfers-webgpu-against-its-own-native-backends) below; the 2026-08-26 WebGPU column (127.6 / 90.1 / 46.1 tok/s
and its "38 / 41 / 63%" footnote) is retired to [`legacy-benchmarks.md`](legacy-benchmarks.md), verbatim.

#### The peer is the control, and it held to <0.5%

The point of re-measuring both sides is that the peer becomes a control on everything that is not
goinfer. Across a **distro major upgrade** — new driver, new kernel, new libc, new graphics stack —
Ollama reproduced its 2026-08-09 numbers cell for cell:

| cell | Ollama 2026-08-09 (driver 595.58.03) | Ollama 2026-08-26 (driver 595.91.07) | Δ |
|---|---|---|---|
| 0.5B @128 | 269.4 | 268.7 | −0.3% |
| 0.5B @512 | 269.6 | 267.9 | −0.6% |
| 0.5B @2048 | 266.4 | 266.4 | 0.0% |
| 0.5B @3900 | 259.8 | 258.6 | −0.5% |
| 1.5B @128 | 195.4 | 195.8 | +0.2% |
| 1.5B @2048 | 179.5 | 179.2 | −0.2% |
| 1.5B @3900 | 174.3 | 174.2 | −0.1% |

Seven cells, every one inside **0.7%** (largest deviation 0.63%, at 0.5B @512), on a box whose
documented between-session drift is ~3.5%. Two
things follow, and only two. **The stack upgrade did not move decode throughput** for an engine that
did not change. And **the harness and the box are stable enough that a goinfer-side delta of more
than ~1% is attributable** rather than dismissible as session noise.

goinfer's own cells moved **+0.7% to +4.3%** against 2026-08-09 at every depth except 0.5B @512
(243.2 → 304.0) and 1.5B @512 (181.9 → 196.5). Those two are not claimed as a speedup here: the
0.5B @512 cell carries this set's widest spread, the old 0.5B row was **non-monotonic** (512 read
*below* 2048, 243.2 vs 244.0, which a depth curve should not do), and the binaries differ — so the
honest reading is that the old 512 cells were suspect, not that something got 25% faster. **The
comparison in this subsection is cross-session and indicative; the anchor is the table above it.**

### B8.1 — goinfer's WebGPU against its own native backends

**Cross-backend, never a peer cell:** Ollama has no WebGPU build, so nothing here compares goinfer with another engine. Each
fraction is goinfer's WebGPU backend divided by goinfer's own native backend on the same machine, same build, same session,
per A B B A pair; median of 4 pairs, min–max beside it. TTFT fractions are the native TTFT ÷ the WebGPU TTFT, so every
column reads as WebGPU's share of the native speed. Raw files, the prediction it was graded against and the notes on single cells:
[`measurements/webgpu-shares-2026-12/README.md`](measurements/webgpu-shares-2026-12/README.md). November's reading is in
[`legacy-benchmarks.md`](legacy-benchmarks.md).

**RTX 2070 SUPER, 8 GB, 2026-12-23 09:16–09:37 PST** (WebGPU over Vulkan against CUDA). goinfer `0ee39f022`, aikit v2.4.0 · driver 620.70.06,
Ryzen 9 5900XT, Linux 7.3.4-202.nobara.fc44 · qwen2.5-coder 0.5B / 1.5B and qwen2.5-7b-instruct, Q4_K_M GGUF from `~/models` on NVMe,
`-quant int4` on both arms, ctx 4096, greedy, seed 1 · one exclusive timing-lock session, cells started at load under 1.0, the desktop
compositor holding 117 MiB of the card · both arms on their resident decode path.

| cell | CUDA | WebGPU | WebGPU's share of CUDA's speed |
|---|---|---|---|
| decode 0.5B @128 | 539.8 tok/s | 380.4 tok/s | **0.704** (0.703–0.706) |
| decode 1.5B @128 | 266.4 tok/s | 206.2 tok/s | **0.774** (0.774–0.775) |
| decode 7B @128 | 83.1 tok/s | 77.8 tok/s | **0.937** (0.936–0.939) |
| decode 0.5B @2048 | 461.5 tok/s | 324.3 tok/s | **0.703** (0.701–0.705) |
| decode 1.5B @2048 | 241.1 tok/s | 174.6 tok/s | **0.724** (0.720–0.724) |
| decode 7B @2048 | 76.8 tok/s | 67.3 tok/s | **0.877** (0.875–0.880) |
| TTFT 0.5B, 1,052-token prompt | 43.5 ms | 118.8 ms | **0.366** (0.362–0.371) |
| TTFT 1.5B, 1,052-token prompt | 103.0 ms | 319.2 ms | **0.322** (0.321–0.323) |
| TTFT 7B, 1,052-token prompt | 462.0 ms | 1,317.6 ms | **0.351** (0.350–0.351) |

The TTFT rows are a second session, 2026-12-23 17:52–17:57 PST, on goinfer `7fa33e467` (both arms), after three changes to WebGPU's int4 prefill
merged that day. Same machine, driver, harness, flags and lock; cells started at load under 1.0.

**MacBook Pro M1 Pro (14-core GPU), 16 GB, 2026-12-23 09:18–10:35 PST** (WebGPU over Metal against goinfer's Metal backend). goinfer `0ee39f022`,
aikit v2.4.0, macOS 26.7.3 · qwen2.5-coder 0.5B / 1.5B Q4_K_M GGUF from `~/models` on the internal SSD, `-quant int4` on both arms, ctx 4096,
greedy, seed 1 · exclusive timing lock, desktop apps open, no thermal warning recorded; the first three decode cells on battery, the rest on
AC. The 7B was not run on this machine.

| cell | Metal | WebGPU | WebGPU's share of Metal's speed |
|---|---|---|---|
| decode 0.5B @128 | 281.8 tok/s | 68.1 tok/s | **0.243** (0.204–0.289) |
| decode 1.5B @128 | 129.9 tok/s | 36.7 tok/s | **0.283** (0.282–0.283) |
| decode 0.5B @2048 | 193.9 tok/s | 54.8 tok/s | **0.283** (0.277–0.287) |
| decode 1.5B @2048 | 109.2 tok/s | 34.4 tok/s | **0.315** (0.311–0.324) |
| TTFT 0.5B, 1,052-token prompt | 244.2 ms | 699.2 ms | **0.351** (0.348–0.353) |
| TTFT 1.5B, 1,052-token prompt | 823.9 ms | 2,185.4 ms | **0.378** (0.375–0.378) |

The TTFT rows are a second session here too, 17:55–18:02 PST, on goinfer `7fa33e467` (both arms), on AC, cells started at load under 2.0.

What the numbers say, and what they do not:
- On the RTX card WebGPU decodes at 70 / 77 / 94% of CUDA's rate at depth 128 and 70 / 72 / 88% at depth 2048 (0.5B / 1.5B / 7B). From 128 to 2048 it
  loses 15 / 15 / 13% of its own rate, where CUDA loses 15 / 9 / 8%.
- On the M1 Pro it decodes at 24 / 28% of Metal's rate at depth 128 and 28 / 31% at depth 2048 (0.5B / 1.5B). The 0.5B @128 cell is uneven: two pairs read
  0.28–0.29 and two read 0.20, for a reason not found.
- The first token is still the widest gap to CUDA: about 3 times slower on a 1,052-token prompt at every size. On the M1 Pro it is 2.6 to 2.9 times slower
  than Metal's, a smaller gap than decode's.
- These are not a measured speedup over November's fractions. Both arms moved between builds and sessions
  (`measurements/noise-registry.md`, TE3), and Metal's own rate rose.
- The longest conversation that fits, from each server's banner: with its default f32 KV, WebGPU's cap is 16,384 positions; CUDA and Metal reach the models'
  32,768-position window. `--kv f16` and `--kv i8` raise WebGPU's cap to 32,768 and 65,536. On the 8 GB card the 7B plans 1 conversation on WebGPU
  where CUDA plans 4.
- Not measured: this comparison on any other GPU. goinfer has no native GPU backend for Intel, so an Iris Plus 645 (Mesa 26.2.4, 16 GB shared) has only been
  timed against older WebGPU code: a 1,052-token prefill of the 1.5B at int4 takes 14.5 s where it took 24.3 s, and 5.8 s against 9.0 s on the 0.5B
  (in process, 6 of 6 pairs each, 2026-12-23; `measurements/webgpu-prefill-inorder-2026-12/README.md`). AMD and DX12 have not been run. No WebGPU-versus-peer comparison exists.

### B10 — decode-path decision matrix, re-measured (2026-09-02, goinfer `cd6895c2`)

Replaces `docs/completed/gpu-assessment.md` §1, whose table dates from 2026-06-08. That page is
archived and its numbers are left as the record they are; **this is the current one.** Two
things moved since: the G35/G36 kernel work (a serial `quantize` reduce and an attention kernel
that reduced once per key), and resident prefix reuse, which splits TTFT into two numbers that
mean different things.

**Provenance.** RTX 2070 SUPER, NVIDIA driver `595.91.07`, Nobara 44 · Ryzen 3700X ·
goinfer `cd6895c2`, aikit `v1.31.0` · Qwen2.5-Coder-1.5B: `~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`
and `~/models/qwen15-w4a8-int4.giw`, both on local NVMe · greedy (temperature 0) ·
`backend/webgpu/matrix_bench_test.go` via `decoder.Generate`, so token counts come from the engine, not
from counting SSE frames · warm (a discarded generation compiles the pipelines first) ·
**two full runs, both reported** — no peer is involved, so these are goinfer-vs-goinfer only.
**Every GPU-prefixed row is WebGPU specifically** (`backend/webgpu/matrix_bench_test.go`'s `row()` calls all
pass `Backend: "webgpu"`) — labeled explicitly per R9 (docs/measurements/
cold-user-2026-09-06-nobara-pc.md): cuda/metal have no staged path at all (their own
`Backend.MatmulBT` is CPU-only and neither implements `QuantBackend`), so a bare "GPU" label
would read as if these numbers generalized to those backends, which they do not.

| path | fits / VRAM | decode tok/s | TTFT 256-tok, cold | TTFT, warm |
|---|---|---|---|---|
| CPU int8 | yes (host) | 13.7 / 13.7 | 4773 / 4721 ms | — |
| CPU int4 | yes (host) | 16.6 / 16.4 | 5580 / 5633 ms | — |
| WebGPU staged (int8) | yes / 485 MiB | 20.5 / 22.4 | 5686 / 5374 ms | — |
| **WebGPU residency int8** | yes / 3237 MiB | **118.3 / 113.9** | 1942 / 1938 ms | **7 / 8 ms** |
| **WebGPU residency int4** | yes / 2535 MiB | **137.9 / 137.4** | 1748 / 1713 ms | **7 / 7 ms** |

**Decode is up ~1.25–1.35× on the resident paths** against the June table's 95.1 (int8) and
102.8 (int4) — the G35/G36 kernels, measured here through a different harness than the one that
produced those results, which is the corroboration worth having. The staged and CPU paths are
unchanged within noise, as expected: neither runs the rewritten kernels.

**The two TTFT columns are both real and describe different moments.** Cold is a new
conversation, or one whose prompt diverged from what the resident cache holds. Warm is every
subsequent turn of an agent loop, where prefix reuse prefills only what changed. Quoting cold
alone overstates a loop's cost by ~250× here; quoting warm alone overstates a first request.
Non-resident paths show `—` rather than 0: they cannot reuse at all (it is gated on
`m.resident != nil`), and a 0 would read as "instant" instead of "not applicable".

**Read `tok/s` and `TTFT` as separate questions.** int4 decodes faster than int8 (137 vs 118)
*and* has a lower cold TTFT, but the gap between them is far smaller than the gap either has to
its own warm number — which is the practical point: on a multi-turn workload the prefill term,
not the quant, dominates what a user feels.


---

### B11 — Peer decode, like for like (2026-10-17/18)

> **Its CUDA rows are superseded by the 2026-11-19/20 re-anchor at driver `595.112.07`** ([`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md), cell f): the same configs and fields. Against Ollama, 0.5B / gemma3-1b / phi3-mini: greedy 1.95× / 1.91× / 0.91×, the preset 1.89× / 1.84× / 0.90×, no truncation 2.40× / 2.36× / 0.93×. Against llama.cpp `a37cc46`, a newer build than these rows' `427291b`: greedy 1.37× / 1.33× / 0.88×, the preset 1.32× / 1.32× / 0.88×, no truncation 1.88× (AMBIGUOUS-HIGH) / 1.79× / 0.90×. The Metal rows below stand.

**What changed.** From `bench_peer.py` `e8e8c95d`/`e90e82b9` every arm gets:
- the same seed, in every config, greedy included;
- the same context (4096);
- `temperature`, `top_p` and `top_k` sent explicitly, "off" values included, and `min_p 0` to Ollama and llama-server;
- a matched quant class, or the run is refused.

The earlier sampled rows sent `temperature` only, so each peer applied its own `top_k`/`top_p` defaults
("Sampling changes that move comparability", above). Their notes point here. Everything is depth 128, 3 runs × 8 × 64
tokens, same-session interleaved, and graded by the pre-registered bands in each record.

**Records:**
- Metal: [`measurements/peer-notrunc-2026-10-17.md`](measurements/peer-notrunc-2026-10-17.md), "Results: Metal" and
  "Same-session greedy".
- CUDA, untruncated: the same record, "Results: CUDA".
- CUDA, shared preset: [`measurements/peer-sharedtrunc-cuda-2026-10-17/README.md`](measurements/peer-sharedtrunc-cuda-2026-10-17/README.md).

**Machines and builds:**
- **Metal:** MacBook Pro M1 Pro 16 GB, macOS 26.6.2, goinfer `63038121` (`metal-resident (int4)` in every cell),
  Ollama 0.32.5, mlx-lm 0.31.3 on mlx-community 4-bit.
- **CUDA:** nobara-pc, RTX 2070 SUPER, driver `595.91.07`, goinfer `63038121` (untruncated) and `e8e8c95d` (preset and
  greedy), Ollama 0.32.5, llama-server `427291b`.

**MLX rows run mlx-lm's single-request path.** mlx-lm 0.31.3 sends a request with a seed to its one-request
`stream_generate` loop and one without a seed to its batch engine, whose one-client decode is slower. Every MLX row
below was sent a seed, and its cell records `mlx_path: single-request`.

**phi3-mini's rows in this section are from CUDA.** In this run its Metal cell (`q4k`) voided three times: twice on the fit
guard, and once, with nothing else running, on swap growth during goinfer's own cell (+310.6 MB, against a 0 MB bar). It was
read on Metal on 2026-12-18, with other builds: §B13.

goinfer ÷ peer, median of 3 pairs:

**1. Greedy**

| backend | model | goinfer | ÷ Ollama | ÷ llama.cpp | ÷ MLX (single-request) |
|---|---|---:|---|---|---|
| Metal | qwen2.5-coder-0.5b | 198.5 | 1.37 AHEAD | — | — (no MLX checkpoint) |
| Metal | qwen2.5-coder-1.5b | 93.4 | 1.10 AHEAD | — | **0.67 BEHIND** (92.0 vs 138.2, 2026-10-18) |
| Metal | qwen2.5-7b | 30.0 | 1.20 AHEAD | — | **0.74 BEHIND** (29.7 vs 40.0, 2026-10-18) |
| CUDA | qwen2.5-coder-0.5b | 350.9 | 1.33 AHEAD | **0.94 BEHIND** | — |
| CUDA | gemma3-1b | 200.6 | 1.33 AHEAD | **0.95 BEHIND** | — |
| CUDA | phi3-mini (`q4k`) | 113.8 | **0.90 BEHIND** | **0.89 BEHIND** | — |

The Metal goinfer rates and ÷ Ollama ratios are from the 2026-10-17 run. The ÷ MLX ratios are from the same-session greedy
cell of 2026-10-18, with its own goinfer rates in brackets.

**2. The shared truncated preset** (temperature 0.8, top_k 40, top_p 0.9, every arm: Ollama's own defaults, made explicit)

| backend | model | goinfer | ÷ Ollama | ÷ llama.cpp | ÷ MLX (single-request) |
|---|---|---:|---|---|---|
| Metal | qwen2.5-coder-0.5b | 172.9 | 1.19 AHEAD | — | — |
| Metal | qwen2.5-coder-1.5b | 86.5 | 1.02 LEVEL | — | **0.71 BEHIND** (86.5 vs 122.2) |
| Metal | qwen2.5-7b | 29.3 | 1.17 AHEAD | — | **0.76 BEHIND** (29.3 vs 38.7) |
| CUDA | qwen2.5-coder-0.5b | 343.4 | 1.31 AHEAD | **0.92 BEHIND** | — |
| CUDA | gemma3-1b | 195.7 | 1.27 AHEAD | **0.91 BEHIND** | — |
| CUDA | phi3-mini (`q4k`) | 112.6 | **0.90 BEHIND** | **0.88 BEHIND** | — |

**3. No truncation** (top_p 1, top_k 0; temperature 1.0)

| backend | model | goinfer | ÷ Ollama | ÷ llama.cpp | ÷ MLX (single-request) |
|---|---|---:|---|---|---|
| Metal | qwen2.5-coder-0.5b | 204.0 | 1.50 AHEAD | — | — |
| Metal | qwen2.5-coder-1.5b | 94.2 | 1.15 AHEAD | — | **0.69 BEHIND** (94.2 vs 136.2) |
| Metal | qwen2.5-7b | 30.1 | 1.22 AHEAD | — | **0.75 BEHIND** (30.1 vs 40.1) |
| CUDA | qwen2.5-coder-0.5b | 355.2 | 1.65 AHEAD | 0.98 AMBIGUOUS-LOW | — |
| CUDA | gemma3-1b | 202.2 | 1.64 AHEAD | 0.97 AMBIGUOUS-LOW | — |
| CUDA | phi3-mini (`q4k`) | 113.7 | **0.92 BEHIND** | **0.89 BEHIND** | — |

**Reading.**
- **Against Ollama,** goinfer is ahead in every Qwen and Gemma cell on both GPUs, level once (the Metal 1.5B under the
  preset), and behind on phi3-mini on CUDA at every config. It is behind on phi3-mini on Metal too (2026-12-18, §B13).
- **Against llama.cpp on CUDA,** it is behind by 5–12% at matched 4-bit quants. That is filed as P31 in
- **Against mlx-lm on Metal,** it is behind by 24–33% on mlx-lm's single-request path.
- **The untruncated rows move furthest from the old ones,** and on Ollama's side, not goinfer's. Sampling the whole
  vocabulary costs Ollama about 20%, while goinfer runs within 1% of its own greedy rate.
- **Kept as notes only:**
  - the 2026-10-17 Metal greedy MLX rows (0.85 / 0.83), which ran mlx-lm's batch path;
  - the CUDA rows at phi3-mini `int8int8` (nobara's `peer-sampled-cuda-2026-10-17`), whose quant class did not match.

### B12 — Speech recognition against whisper.cpp and llama.cpp, served (2026-12-17/18; all six cells again 2026-12-18/19)

**On CUDA goinfer is AHEAD of llama.cpp on Qwen3-ASR and BEHIND whisper.cpp on both Whisper models. On the CPU, at each engine's default threads, it is AHEAD of whisper.cpp on large-v3-turbo, level with llama.cpp on Qwen3-ASR within the registered 3%, and BEHIND on Whisper small.** Every run was pre-registered, with the same harness, clips and
peer builds. The rows marked **current** are from after the speed work: build `a7ab2d1e3`, 2026-12-18, on CUDA; on the CPU, 2026-12-19, `02ba5a4e9` for Whisper and `678435ed0` for Qwen3-ASR. Whisper's two CPU cells ran twice that day because its encoder changed after the first run, and the repeat was registered knowing the first readings; older rows stay, marked with their build. The records:

- [`measurements/is-asrm2-2026-12/RESULTS.md`](measurements/is-asrm2-2026-12/RESULTS.md): the current rows.
- [`measurements/is-asrm-2026-12/RESULTS.md`](measurements/is-asrm-2026-12/RESULTS.md): Qwen3-ASR on CUDA with build `34fdbbc0e`, 2026-12-18.
- [`measurements/is-b6-audio-peers-2026-12/RESULTS.md`](measurements/is-b6-audio-peers-2026-12/RESULTS.md): every row of build `1e7eb2e20`, 2026-12-17/18.

**The AHEAD row is not the same arithmetic on both sides:** goinfer decodes int4 weights, its default, against llama.cpp's BF16, the file its converter writes by default. goinfer makes more word errors (58 of 1,150 against 48) and
uses 1.9 times the device memory. A quantized file for llama.cpp was not measured.

RTF is audio seconds ÷ wall seconds, model loaded, one request per clip to each engine's own HTTP server; higher is faster. Each cell
ran goinfer, peer, peer, goinfer in one job. r is goinfer ÷ peer, the median of the two pairs; AHEAD is r ≥ 1.03, BEHIND r ≤ 0.97, and AMBIGUOUS between.

| backend | model, goinfer's precision / the peer's | goinfer RTF | peer RTF | r | WER goinfer / peer | peak RSS MiB | peak device MiB |
|---|---|---|---|---|---|---|---|
| CUDA | Whisper small, float32 / f16. **Current: build `a7ab2d1e3`** | 26.69, 26.62 | whisper.cpp 72.18, 72.36 | 0.369 **BEHIND** | 6.52% / 6.70% | 1277 / 640 | 1622 / 892 |
| CUDA | Whisper small, float32 / f16. Older build `1e7eb2e20` | 17.84, 17.90 | whisper.cpp 72.33, 72.42 | 0.247 **BEHIND** | 6.52% / 6.70% | 1282 / 641 | 1622 / 892 |
| CUDA | Whisper large-v3-turbo, **f16** / f16. **Current: build `a7ab2d1e3`** | 27.88, 27.86 | whisper.cpp 41.06, 40.98 | 0.680 **BEHIND** | 4.35% / 4.00% | 5984 / 646 | 2164 / 1968 |
| CUDA | Whisper large-v3-turbo, float32 / f16. Older build `1e7eb2e20` | 7.10, 7.09 | whisper.cpp 41.04, 41.14 | 0.173 **BEHIND** | 4.35% / 4.00% | 6000 / 645 | 3794 / 1968 |
| CUDA | Qwen3-ASR 0.6B, **int4** decoder with an int8 head / **BF16**, at **`--ctx 4096`, which it needs on this 8 GB card. Current: build `a7ab2d1e3`**, whole encoder and decoder on the GPU | 54.59, 55.04 | llama.cpp 31.88, 31.86 | 1.720 **AHEAD** | 5.04% / 4.17% | 2464 / 2102 | 5182 / 2722 |
| CUDA | Qwen3-ASR 0.6B, int4 decoder with an int8 head / BF16. Older build `34fdbbc0e` (2026-12-18), encoder layers and decoder on the GPU, its front end on the CPU | 8.23, 8.19 | llama.cpp 32.04, 31.95 | 0.257 **BEHIND** | 4.43% / 4.17% | 2718 / 2098 | 5012 / 2722 |
| CUDA | Qwen3-ASR 0.6B, int4 decoder and head / BF16. **Older build `1e7eb2e20` (2026-12-17), before PR #1847 and PR #1891: goinfer's encoder and decoder both ran on the CPU** | 2.44, 2.42 | llama.cpp 31.91, 31.86 | 0.076 **BEHIND** | 5.04% / 4.17% | 2731 / 2100 | 4142 / 2722 |
| CUDA | Voxtral Mini 3B, int4 decoder / BF16. **Older build `1e7eb2e20`: goinfer's encoder on the GPU, layers streamed from host memory; its decoder on the CPU** | 0.330, 0.332 | llama.cpp: HTTP 400 | **NOT GRADED** | 3.91% / — | 8432 / — | 6458 / — |
| CPU | Whisper small, float32 / f16. **Current: build `02ba5a4e9`** | 2.14, 2.12 | whisper.cpp (4 threads) 3.33, 3.31 | 0.641 **BEHIND** | 6.52% / 6.70% | 1268 / 840 | |
| CPU | Whisper small, float32 / f16. Earlier build `678435ed0`, another encoder | 1.81, 1.86 | whisper.cpp (4 threads) 3.36, 3.33 | 0.549 **BEHIND** | 6.52% / 6.70% | 1265 / 840 | |
| CPU | Whisper small, float32 / f16. Older build `1e7eb2e20` | 2.07, 2.07 | whisper.cpp (4 threads) 3.35, 3.32 | 0.621 **BEHIND** | 6.52% / 6.70% | 1245 / 841 | |
| CPU | Whisper large-v3-turbo, float32 / f16. **Current: build `02ba5a4e9`** | 0.966, 0.964 | whisper.cpp (4 threads) 0.651, 0.648 | 1.486 **AHEAD** | 4.35% / 3.91% | 8014 / 1928 | |
| CPU | Whisper large-v3-turbo, float32 / f16. Earlier build `678435ed0`, another encoder | 0.641, 0.663 | whisper.cpp (4 threads) 0.654, 0.651 | 0.999 **AMBIGUOUS** | 4.35% / 3.91% | 7970 / 1924 | |
| CPU | Whisper large-v3-turbo, float32 / f16. Older build `1e7eb2e20` | 0.607, 0.603 | whisper.cpp (4 threads) 0.659, 0.655 | 0.921 **BEHIND** | 4.35% / 3.91% | 7958 / 1926 | |
| CPU | Qwen3-ASR 0.6B, int4 decoder / BF16. **Current: build `678435ed0`** | 3.71, 3.76 | llama.cpp (16 threads) 3.69, 3.86 | 0.991 **AMBIGUOUS** | 5.04% / 4.17% | 2392 / 3604 | |
| CPU | Qwen3-ASR 0.6B, int4 decoder / BF16. Older build `1e7eb2e20` | 2.41, 2.42 | llama.cpp (16 threads) 3.70, 3.82 | 0.643 **BEHIND** | 5.04% / 4.17% | 2353 / 3608 | |
| CPU | Voxtral Mini 3B, int4 decoder / BF16 | 0.235, 0.229 | llama.cpp: HTTP 400 | **NOT GRADED** | 3.74% / — | 9453 / — | |

- **Machine and builds:** RTX 2070 SUPER 8 GB, Ryzen 9 5900XT (16 cores), 62 GB RAM, driver `620.70.06`, Linux 7.3.4; goinfer
  as each row names, `1e7eb2e20` (2026-12-17) where it names none, whisper.cpp v1.9.6 `96ec4d982`, llama.cpp v1.2.0 `7b923e60a`, both peers built from source.
- **Inputs:** the 73 clips of `hf-internal-testing/librispeech_asr_dummy` (481.0 s, 1,150 words), from one corpus. A WER difference
  under a point is a few words (2 to 10 here), and the precisions differ. Checkpoints were read from local NVMe (`~/models`); each peer's
  file was converted from the same HF checkpoint by its own converter.
- **Sampling:** greedy, temperature 0, every arm; seed 1 on the chat arms. Whisper was sent English on both sides. goinfer's chat route
  cannot force a language for Qwen3-ASR or Voxtral.
- **The "CUDA" chat rows of `1e7eb2e20`:** that build prefilled and decoded an audio turn on the CPU whatever the backend, so its Qwen3-ASR and Voxtral rows do
  not measure goinfer's GPU decoder. PR #1891 changed that.
- **Build `34fdbbc0e`, ungraded arms:** Qwen3-ASR with the int4 head (`--embed-int4=true`) ran at the same speed (RTF 8.17, 8.18) with 63 word errors against the int8
  head's 51, on the same 73 clips. Voxtral Mini's one goinfer pass read RTF 3.80, its encoder layers streamed from host memory and its decoder on the GPU; build `a7ab2d1e3` read 4.02, one pass.
- **`--ctx 4096` in every chat row.** At the default context on this 8 GB card Qwen3-ASR's encoder does not fit beside the KV pool and runs on the CPU, which is slower
  and not measured here.
- **goinfer's CPU rows are at its default of 32 threads,** where this CPU loses its clock. With `GOMAXPROCS=8`, one ungraded pass each, the current builds read RTF 3.28 on Whisper small, 1.07 on large-v3-turbo and 7.20 on Qwen3-ASR. The peers were
  not run at other thread counts in that session, so this gives no ratio. whisper.cpp's default is 4 threads, and it is faster with more: on three clips of Whisper small it took 6.4 s at 4 and 3.0 s at 16.
- **Machine state, build `02ba5a4e9`:** 2026-12-19, 15:33 to 16:41 PST, CPU boost on throughout, passes started at a 1-minute load of 3.4 to 8.0, with the CPUs at least 99.8% idle. The CPU reached 90 °C in whisper.cpp's passes and 82 °C in goinfer's. No pass was void.
- **Machine state, build `678435ed0`:** 2026-12-19, 08:28 to 10:00 PST, passes started at a 1-minute load of 3.0 to 7.9, with the CPUs at least 99.5% idle. The CPU reached 90 °C in whisper.cpp's passes and 81 °C in goinfer's. No pass was void.
- **Machine state, build `a7ab2d1e3`:** 2026-12-18, 23:25 to 23:31 PST, passes started at a 1-minute load of 1.3 to 2.2, GPU 58 °C and 1,935 MHz at the first and 65 °C and 1,920 MHz at the last. No pass was void.
- **Machine state, build `34fdbbc0e`:** by day in one session, 2026-12-18, 11:47 to 11:55 PST, passes started at a 1-minute load of 2.1 to 6.7, GPU 59.5 °C and 1,935 MHz before and 66 °C and
  1,920 MHz after. No pass was void.
- **The HTTP 400:** llama.cpp v1.2.0 refuses audio for its own converted Voxtral at default settings ("number of media markers in the
  prompt (0) does not match number of media files (1)"). As registered, no other setting was tried.
- **Machine state, 2026-12-17/18:** run at night in two jobs, not by day as registered. Passes started at a 1-minute load of up to 7.95 against a void
  limit of 8.0, left over from the run's own earlier passes, with the CPUs at least 99.7% idle. The desktop compositor held 117 MiB of
  the GPU. No temperature or CPU clock was recorded.

### B13 — Phi-3 mini on Metal against Ollama and llama.cpp (2026-12-18)

**§B18 has newer readings, on a later build.** On this one goinfer is **BEHIND both peers in all six graded cells**: first token at 512 tokens, and greedy decode at 128 and 3,900. The bands were
registered before the run; the record, its limits and the raw data are in
[`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md), "Phi-3 mini with the peers'
saved prompt KV limited".

Medians. The ratio is the median pair, goinfer ÷ peer for decode and peer ÷ goinfer for first token, so under 1 is behind; the range over
the pairs is in brackets.

| cell | goinfer | Ollama 0.40.22 | ratio | llama.cpp v1.1.1 | ratio |
|---|---:|---:|---|---:|---|
| first token, 512 tokens, ms | 1,866 | 1,307 | 0.70 (0.695–0.709) **BEHIND** | 1,330 | 0.71 (0.708–0.714) **BEHIND** |
| first token, 3,900 tokens, ms | 24,726 | 11,341 | 0.46 (0.453–0.483), **NO GRADED CLAIM** | 11,667 | 0.47 (0.467–0.497), **NO GRADED CLAIM** |
| decode at 128, tok/s | 38.1 | 42.9 | 0.89 (0.889–0.891) **BEHIND** | 42.9 | 0.89 (0.890–0.891) **BEHIND** |
| decode at 3,900, tok/s | 27.2 | 31.7 | 0.86 (0.854–0.859) **BEHIND** | 31.5 | 0.87 (0.861–0.867) **BEHIND** |

> **Note, 2026-12-19, for goinfer's 3,900-token phi3-mini figures above.** Phi-3-mini figures at prompts past 2,047 tokens were measured with full attention, on a file that omits the model's
> 2,047-token window and whose replies break down at that length; they have not been re-measured with the window.

- **Why 3,900 tokens has no graded claim on the first token:** goinfer's own six readings spread 7.0% ((max − min) ÷ mean), over the
  registered 5% cap, so the grader returns AMBIGUOUS-LOW whatever the pairs say. Every pair has goinfer taking about twice as long.
- **Machine and builds:** MacBook Pro M1 Pro 16 GB, macOS 26.7.3, AC power. goinfer is `main` at `eea78d101`, built after v0.27.0; **these
  are not readings of the v0.27.0 release**. At these settings on 2026-12-15 that release's swap guard refused this model with no system
  swap in use: it counted the server's own compressed memory pages as swap. The guard has been rewritten since. Ollama is the
  0.40.22 release; llama.cpp is v1.1.1 (`1579b02`), built from source with Metal.
- **Checkpoint:** `Phi-3-mini-4k-instruct-q4.gguf` from the internal SSD (`~/models`), the same file for all three engines; goinfer at `q4k`,
  `metal-resident (q4k)`.
- **Sampling:** greedy (temperature 0), seed 1, context 4,096, every arm. 3 runs of 4 × 64 tokens a decode cell, 6 requests a first-token
  cell, one server session an engine, one after another.
- **Ollama's and llama.cpp's prompt caches were limited to 1,638 MiB,** the limit goinfer sets itself on this machine, not their 8,192 MiB
  default. At the default their cells were void the night before, on system swap growth. No swap growth in this run.
- **Machine state:** desktop applications closed. The instant idle gate was set at 20% of all CPUs, not the default 10%: goinfer started
  at 3.4% busy, Ollama at 16.0% and llama.cpp at 16.1%, at 1-minute loads of 1.33, 1.92 and 3.68. No thermal warning was recorded.
- **mlx-lm is left out:** both its 3,900-token cells were void (Metal ran out of memory), and its remaining cells come from that same session.

### B14 — x86 CPU against Ollama and llama.cpp: 0.5B, 1.5B and Phi-3 mini (2026-12-19)

goinfer v0.27.0 is **AHEAD in 4 of the 36 cells, BEHIND in 27, and 5 have no graded claim.** The 7B and gpt-oss 20B were run the same evening, in a second job. It is ahead of both peers on the 0.5B's first token at 3,900
tokens, and of llama.cpp on the 0.5B's and the 1.5B's decode at 3,900. It is behind in every Phi-3 mini and gpt-oss 20B cell, and furthest behind on gpt-oss's first token (0.53× / 0.54×). The bands were registered before the run; the record, its limits
and the raw data are in [`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md), the two "Ryzen 9 5900XT, CPU only, clock boost off" sections.

Medians. The ratio is the median pair, goinfer ÷ peer for decode and peer ÷ goinfer for first token, so under 1 is behind; the range over the pairs is in brackets.

| model | cell | goinfer | Ollama 0.40.24 | ratio | llama.cpp v1.2.0 | ratio |
|---|---|---:|---:|---|---:|---|
| 0.5B | first token, 512 tokens, ms | 458 | 518 | 1.14 (1.114–1.172) no graded claim | 550 | 1.20 (1.181–1.237) no graded claim |
| 0.5B | first token, 3,900 tokens, ms | 4,516 | 4,848 | 1.07 (1.062–1.078) **AHEAD** | 4,786 | 1.06 (1.045–1.069) **AHEAD** |
| 1.5B | first token, 512 tokens, ms | 1,400 | 1,106 | 0.79 (0.787–0.810) **BEHIND** | 1,244 | 0.89 (0.884–0.897) **BEHIND** |
| 1.5B | first token, 3,900 tokens, ms | 11,859 | 10,153 | 0.86 (0.848–0.866) **BEHIND** | 10,495 | 0.89 (0.874–0.897) **BEHIND** |
| phi3-mini | first token, 512 tokens, ms | 3,485 | 2,861 | 0.83 (0.809–0.830) **BEHIND** | 2,977 | 0.86 (0.843–0.862) **BEHIND** |
| phi3-mini | first token, 3,900 tokens, ms † | 31,732 | 25,607 | 0.81 (0.790–0.821) **BEHIND** | 26,115 | 0.82 (0.810–0.835) **BEHIND** |
| 0.5B | decode at 128, tok/s | 66.2 | 68.2 | 0.97 (0.970–0.974) no graded claim | 71.1 | 0.93 (0.931–0.934) **BEHIND** |
| 0.5B | decode at 128, tok/s, sampled | 63.7 | 68.0 | 0.94 (0.934–0.936) **BEHIND** | 70.9 | 0.90 (0.896–0.899) **BEHIND** |
| 0.5B | decode at 3,900, tok/s | 46.7 | 52.8 | 0.88 (0.883–0.886) **BEHIND** | 40.3 | 1.16 (1.155–1.161) **AHEAD** |
| 1.5B | decode at 128, tok/s | 23.9 | 28.1 | 0.85 (0.846–0.848) **BEHIND** | 28.0 | 0.85 (0.848–0.852) **BEHIND** |
| 1.5B | decode at 3,900, tok/s | 19.2 | 23.3 | 0.82 (0.819–0.825) **BEHIND** | 18.5 | 1.04 (1.034–1.041) **AHEAD** |
| phi3-mini | decode at 128, tok/s | 10.1 | 12.0 | 0.85 (0.845–0.846) **BEHIND** | 12.0 | 0.85 (0.847–0.848) **BEHIND** |
| phi3-mini | decode at 3,900, tok/s † | 6.2 | 6.9 | 0.90 (0.897–0.899) **BEHIND** | 6.7 | 0.93 (0.927–0.929) **BEHIND** |
| 7B | first token, 512 tokens, ms | 6,607 | 4,760 | 0.72 (0.711–0.725) no graded claim | 5,385 | 0.82 (0.767–0.821) no graded claim |
| gpt-oss 20B | first token, 512 tokens, ms | 6,800 | 3,633 | 0.53 (0.534–0.535) **BEHIND** | 3,644 | 0.54 (0.535–0.537) **BEHIND** |
| 7B | decode at 128, tok/s | 6.3 | 6.6 | 0.96 (0.957–0.960) **BEHIND** | 6.6 | 0.96 (0.956–0.960) **BEHIND** |
| 7B | decode at 128, tok/s, sampled | 6.3 | 6.6 | 0.95 (0.953–0.954) **BEHIND** | 6.6 | 0.95 (0.954–0.960) **BEHIND** |
| gpt-oss 20B | decode at 128, tok/s | 10.8 | 11.6 | 0.94 (0.935–0.940) **BEHIND** | 11.5 | 0.94 (0.941–0.944) **BEHIND** |

† Full attention in all three engines: the file omits the model's 2,047-token window, and replies break down at this length. `main` has applied the window since then; these
two rows are not to be set beside a build that does.

- **Not comparable with the 2026-12-03 figures for this machine.** Those were read with the memory at 3,600 MT/s, on Ollama 0.32.5 and llama.cpp `a37cc46`, with another harness; these with the
  memory at 2,133 MT/s and newer peers. A change between the two is not goinfer's alone.
- **Machine and builds:** Ryzen 9 5900XT (16 cores, 32 threads), clock boost off (read 0 at all 506 readings; no core seen above 3.29 GHz), 64 GB of DDR4 at 2,133 MT/s, Linux 7.3.4. goinfer is the v0.27.0
  release commit (`3e61316ee`, aikit v2.2.1), llama.cpp is v1.2.0 (`7b923e60a`) built from source for the CPU. The GPU was hidden from every engine, and each ran at its default thread count.
- **Checkpoints:** the Qwen2.5-Coder 0.5B and 1.5B `Q4_K_M` files and `Phi-3-mini-4k-instruct-q4.gguf`, from local NVMe (`~/models`), the same weights for every engine; goinfer at `int4`, and
  at `q4k` for Phi-3 mini.
- **Sampling:** greedy at context 4,096, every arm; "sampled" is temperature 0.8, top-k 40, top-p 0.9. 3 runs of 4 × 64 tokens a decode cell, 6 requests a first-token cell, one server session an
  engine, one after another.
- **Why three cells have no graded claim:** on the 0.5B, the decode at 128 against Ollama and both first tokens at 512 fall in the grader's ambiguous bands. goinfer's own first-token readings at 512 spread 5.1%.
- **Phi-3 mini's cells were first marked void by a harness fault,** found after the figures were seen. The registered rule on Linux voids a session when the server itself swaps, and no server did; the harness had
  marked system-wide swap growth. The cells shown are the first run, graded by the registered rule. A second run agrees within 0.011 on every ratio.
- **The 7B and gpt-oss 20B** (`Qwen2.5-7B-Instruct` `Q4_K_M`, `gpt-oss-20b` `MXFP4`) ran under a second amendment committed before their first timed cell, at 512 and 128 tokens only, with the same engines and boost off at
  all 404 readings. The 7B's first token has no graded claim only because goinfer's readings spread 5.7%, over the 5% cap: every pair is behind.
- **Memory, server peak, goinfer / Ollama / llama.cpp:** 4,703 / 5,323 / 8,241 MiB on the 7B and 10,938 / 12,107 / 21,723 MiB on gpt-oss 20B.
- **On the CPU, v0.27.0 does not reuse a conversation on gpt-oss 20B:** each turn reads the whole prompt again. A repeated prompt of about 520 tokens with a line added took 7.0 s, against 0.36 s on Ollama and 0.35 s on
  llama.cpp (reported, not graded). The 7B does reuse it, 0.38 s against 0.31 s on both.

### B15 — Apple Silicon Metal at v0.27.0: 0.5B and 1.5B against Ollama, llama.cpp and mlx-lm (2026-12-15)

**§B18 has newer readings, on a build after v0.27.0.** Against Ollama and llama.cpp, goinfer v0.27.0 is **AHEAD in 13 of 18 cells and LEVEL in one** (the 0.5B's decode at 3,900 against Ollama); the other four, the first token at 512 tokens, have no graded claim.
Against mlx-lm it is **BEHIND on the 1.5B at 3,900 tokens, on decode (0.88×) and first token (0.92×)**, and the other seven cells have no graded claim. The record, its limits and the raw data are in
[`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md), "Apple M1 Pro (16 GB), Metal: 0.5B and 1.5B at v0.27.0".

Medians, with the ratios read as in §B14: under 1 is behind, and the range over the pairs is in brackets.

| model | cell | goinfer | Ollama 0.40.22 | ratio | llama.cpp v1.1.1 | ratio | mlx-lm 0.32.2 | ratio |
|---|---|---:|---:|---|---:|---|---:|---|
| 0.5B | first token, 512 tokens, ms | 130 | 147 | 1.13 (1.013–1.140) no graded claim | 165 | 1.27 (1.127–1.282) no graded claim | 136 | 1.05 (0.929–1.063) no graded claim |
| 0.5B | first token, 3,900 tokens, ms | 1,139 | 1,404 | 1.23 (1.230–1.245) **AHEAD** | 1,427 | 1.25 (1.251–1.254) **AHEAD** | 1,083 | 0.95 (0.927–0.971) no graded claim |
| 1.5B | first token, 512 tokens, ms | 431 | 457 | 1.06 (0.950–1.065) no graded claim | 501 | 1.16 (1.040–1.170) no graded claim | 429 | 0.99 (0.888–1.001) no graded claim |
| 1.5B | first token, 3,900 tokens, ms | 3,708 | 4,050 | 1.09 (1.085–1.102) **AHEAD** | 4,121 | 1.11 (1.104–1.117) **AHEAD** | 3,406 | 0.92 (0.910–0.927) **BEHIND** |
| 0.5B | decode at 128, tok/s | 200.3 | 159.5 | 1.26 (1.227–1.274) **AHEAD** | 148.9 | 1.35 (1.314–1.366) **AHEAD** | 134.8 | 1.45 (1.149–1.538) no graded claim |
| 0.5B | decode at 128, tok/s, sampled | 169.8 | 159.7 | 1.06 (1.047–1.064) **AHEAD** | 149.5 | 1.14 (1.118–1.151) **AHEAD** | 124.2 | 1.37 (1.253–1.419) no graded claim |
| 0.5B | decode at 3,900, tok/s | 146.3 | 145.0 | 1.01 (1.000–1.022) **LEVEL** | 129.2 | 1.13 (1.124–1.172) **AHEAD** | 116.6 | 1.25 (0.934–1.316) no graded claim |
| 1.5B | decode at 128, tok/s | 97.5 | 90.3 | 1.08 (1.075–1.081) **AHEAD** | 84.0 | 1.16 (1.156–1.164) **AHEAD** | 110.5 | 0.88 (0.826–0.898) no graded claim |
| 1.5B | decode at 3,900, tok/s | 83.6 | 80.8 | 1.03 (1.033–1.037) **AHEAD** | 65.2 | 1.28 (1.281–1.285) **AHEAD** | 94.9 | 0.88 (0.867–0.883) **BEHIND** |

- **Machine and builds:** MacBook Pro M1 Pro 16 GB, macOS 26.7.3, AC power, 06:59–07:14 PST. goinfer is the v0.27.0 release commit (`3e61316ee`, aikit v2.2.1) at `int4`, against the `Q4_K_M` files in Ollama and
  llama.cpp; mlx-lm (mlx 0.32.5) reads its own 4-bit conversions. Everything was on the internal SSD, and no session grew swap.
- **Sampling:** greedy at context 4,096, every arm; "sampled" is temperature 0.8, top-k 40, top-p 0.9. 3 runs of 4 completions a decode cell, 6 requests a first-token cell, one server session an engine, one after another.
- **By day, not on a quiet machine:** the idle gate allowed up to 20% busy CPUs, not the usual 10%, and the run started minutes after a reboot.
- **This is the second of two runs that morning.** The first had been graded and seen before it started. A build overlapped the first run's 0.5B session, which voids that run's 0.5B ratios; every 1.5B outcome is the same in both.
- **Why the first token at 512 has no graded claim:** goinfer's first two of six requests were 12–13% slower than the rest, in both runs, over the 5% cap. The cause is not known. Against mlx-lm, its own decode at 128 and on
  the 0.5B spread 9–34%.
- **Phi-3 mini was refused by v0.27.0's own swap guard in this run,** with no swap in use; §B13 has the later readings.

### B16 — CUDA at v0.27.0 against Ollama and llama.cpp (2026-12-13)

goinfer v0.27.0 at `int4`, its default then, is ahead of both peers on decode at depth 128 on the 0.5B, 1.5B and 7B, and behind them, or without a graded claim, in every first-token cell. **§B19 has the newer readings.**
The record, its void cells and the raw data are in [`measurements/peer-refresh-v0.27.0-2026-12/README.md`](measurements/peer-refresh-v0.27.0-2026-12/README.md), the two "RTX 2070 SUPER" sections.

Medians, with the ratios read as in §B14: under 1 is behind, and the range over the pairs is in brackets. Decode figures are means of three runs, as that record prints them.

| model | cell | goinfer | Ollama 0.40.22 | ratio | llama.cpp v1.1.1 | ratio |
|---|---|---:|---:|---|---:|---|
| 0.5B | first token, 512 tokens, ms | 35.8 | 31.9 | 0.89 (0.873–0.960) no graded claim | 34.9 | 0.97 (0.956–1.003) no graded claim |
| 1.5B | first token, 512 tokens, ms | 89.8 | 68.7 | 0.77 (0.752–0.824) no graded claim | 73.0 | 0.81 (0.803–0.841) **BEHIND** |
| 7B | first token, 512 tokens, ms | 407 | 247 | 0.61 (0.602–0.642) no graded claim | 266 | 0.65 (0.651–0.658) **BEHIND** |
| phi3-mini | first token, 512 tokens, ms | 1,251 | 196 | 0.16 (0.156–0.158) **BEHIND** | 197 | 0.16 (0.157–0.158) **BEHIND** |
| Gemma 4 26B-A4B | first token, 512 tokens, ms | 4,630 | 1,217 | 0.26 (0.263–0.265) **BEHIND** | | not measured |
| 0.5B | first token, 3,900 tokens, ms | 290 | 240 | 0.83 (0.823–0.834) **BEHIND** | 237 | 0.82 (0.817–0.823) **BEHIND** |
| 1.5B | first token, 3,900 tokens, ms | 652 | 565 | 0.87 (0.864–0.869) **BEHIND** | 550 | 0.84 (0.842–0.847) **BEHIND** |
| 7B | first token, 3,900 tokens, ms | 2,940 | 2,020 | 0.69 (0.685–0.688) **BEHIND** | 1,982 | 0.68 (0.674–0.677) **BEHIND** |
| 0.5B | decode at 128, tok/s | 540.9 | 385.4 | 1.41 (1.398–1.407) **AHEAD** | 375.6 | 1.44 (1.439–1.441) **AHEAD** |
| 1.5B | decode at 128, tok/s | 265.5 | 232.3 | 1.14 (1.141–1.145) **AHEAD** | 228.7 | 1.16 (1.159–1.161) **AHEAD** |
| 7B | decode at 128, tok/s | 82.5 | 78.8 | 1.05 (1.047–1.048) **AHEAD** | 78.3 | 1.05 (1.054–1.054) **AHEAD** |
| phi3-mini | decode at 128, tok/s | 133.9 | 130.7 | 1.02 (1.023–1.025) **LEVEL** | 130.5 | 1.02 (1.025–1.026) **LEVEL** |
| Gemma 4 26B-A4B | decode at 128, tok/s | 45.9 | 29.2 | 1.57 (1.566–1.577) **AHEAD** | 28.9 | 1.58 (1.577–1.586) **AHEAD** |
| 0.5B | decode at 3,900, tok/s | 425.7 | 365.2 | 1.17 (1.165–1.167) **AHEAD** | 354.8 | 1.20 (1.199–1.201) **AHEAD** |
| 1.5B | decode at 3,900, tok/s | 225.6 | 215.2 | 1.05 (1.047–1.050) **AHEAD** | 212.5 | 1.06 (1.061–1.063) **AHEAD** |
| 7B | decode at 3,900, tok/s | 73.0 | 75.0 | 0.97 (0.974–0.975) **LEVEL** | 74.4 | 0.98 (0.981–0.982) **LEVEL** |
| phi3-mini | decode at 3,900, tok/s | 73.9 | 72.4 | 1.02 (1.020–1.022) **LEVEL** | 69.9 | 1.06 (1.057–1.058) **AHEAD** |

- **Machine and builds:** RTX 2070 SUPER (8 GB), driver 620.70.06, Ryzen 9 5900XT with boost on, 64 GB of DDR4 at 2,133 MT/s, Linux 7.3.4. goinfer is the v0.27.0 release commit (`3e61316ee`). Checkpoints on local NVMe.
- **Quant:** goinfer at `int4` on the Qwen models and the 26B (`.giw`), and `q4k` on phi3-mini, against `Q4_K_M` files. phi3-mini's decode at 3,900 used full attention, past the model's 2,047-token window.
- **Sampling:** greedy, seed 1, context 4,096 (2,048 on the 26B). 3 runs of 4 × 64 tokens a decode cell, 6 requests a first-token cell.
- **Not measured:** phi3-mini's first token at 3,900, and the 26B's first token against llama.cpp (void twice, on swap).
- **A long conversation on Qwen3.6-35B-A3B against llama.cpp v1.1.1:** ahead on the opening message (1.09×), behind on the next three requests (0.83×, 0.73×, 0.68×).

### B17 — Apple Silicon CPU against llama.cpp: 0.5B, 1.5B and Phi-3 mini (2026-12-21)

A build after v0.27.0 is **BEHIND llama.cpp in three decode cells, and the other 15 have no graded claim,** most because a run spread more than 5%. It uses less memory in every cell. The record, with two earlier builds of
the same day, is in [`measurements/arm64-cpu-peer-2026-12-21/README.md`](measurements/arm64-cpu-peer-2026-12-21/README.md); this is its last round.

Medians, with the ratios read as in §B14: under 1 is behind, and the range over the pairs is in brackets.

| model | cell | goinfer | llama.cpp v1.1.1 | ratio |
|---|---|---:|---:|---|
| 0.5B | first token, 128 tokens, ms | 142 | 245 | 1.71 (1.408–1.812) no graded claim |
| 1.5B | first token, 128 tokens, ms | 537 | 424 | 0.80 (0.732–0.928) no graded claim |
| phi3-mini | first token, 128 tokens, ms | 1,332 | 1,139 | 0.84 (0.798–0.887) no graded claim |
| 0.5B | first token, 256 tokens, ms | 294 | 321 | 1.09 (1.006–1.383) no graded claim |
| 1.5B | first token, 256 tokens, ms | 907 | 807 | 0.90 (0.847–1.060) no graded claim |
| phi3-mini | first token, 256 tokens, ms | 2,543 | 2,263 | 0.90 (0.849–0.923) no graded claim |
| 0.5B | first token, 512 tokens, ms | 498 | 612 | 1.22 (1.200–1.518) no graded claim |
| 1.5B | first token, 512 tokens, ms | 1,596 | 1,710 | 1.08 (1.019–1.149) no graded claim |
| phi3-mini | first token, 512 tokens, ms | 4,821 | 4,634 | 0.96 (0.945–0.980) no graded claim |
| 0.5B | first token, 3,900 tokens, ms | 6,135 | 6,209 | 1.01 (0.978–1.165) no graded claim |
| 1.5B | first token, 3,900 tokens, ms | 16,659 | 16,026 | 0.96 (0.945–0.977) no graded claim |
| 0.5B | decode at 128, tok/s | 143.9 | 161.8 | 0.88 (0.864–0.923) **BEHIND** |
| 1.5B | decode at 128, tok/s | 60.9 | 77.3 | 0.79 (0.751–0.810) no graded claim |
| phi3-mini | decode at 128, tok/s | 20.0 | 33.5 | 0.60 (0.591–0.603) **BEHIND** |
| 0.5B | decode at 128, tok/s, sampled | 133.7 | 155.0 | 0.88 (0.860–0.876) **BEHIND** |
| phi3-mini | decode at 128, tok/s, sampled | 20.4 | 34.7 | 0.58 (0.525–0.718) no graded claim |
| 0.5B | decode at 3,900, tok/s | 71.8 | 76.0 | 0.94 (0.925–0.959) no graded claim |
| 1.5B | decode at 3,900, tok/s | 31.8 | 46.4 | 0.67 (0.645–1.017) no graded claim |

- **Machine and builds:** MacBook Pro M1 Pro 16 GB, macOS 26.7.3, AC power, CPU only. goinfer is `c9cd44dee` with aikit v2.3.1; llama.cpp is v1.1.1 (`1579b02`). Checkpoints on the internal SSD.
- **Quant:** goinfer at `int4` on the Qwen models and `q4k` on phi3-mini, against the same `Q4_K_M` files.
- **Sampling:** greedy, seed 1, context 4,096; "sampled" is temperature 0.8, top-k 40, top-p 0.9.
- **Peak memory, goinfer / llama.cpp:** 451 / 811 MiB on the 0.5B, 950 / 2,025 on the 1.5B and 1,858 / 6,286 on phi3-mini.
- **Against Ollama 0.40.22,** only the day's first build (`2b14399f4`) was read: behind on every decode cell with a graded claim (0.39–0.78×). §B18 has phi3-mini against Ollama 0.40.25 on a later build.

### B18 — CUDA and Apple Silicon after v0.27.0, against current peers (2026-12-23)

**These are readings of a build after v0.27.0 (`4169173a6`), not of a release.** On CUDA a `Q4_K` file with no `--quant` now loads at `q4k`, so that is the headline and `--quant int4` is the second arm; both were graded against
the same peer runs. The rules were registered before the run. The record, every row with its memory, and the raw data are in [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md).

Medians, with the ratios read as in §B14: under 1 is behind, and the range over the pairs is in brackets.

**The CUDA rows were read again on 2027-01-01 (§B19);** the ones read here are in [`legacy-benchmarks.md`](legacy-benchmarks.md) § "§B18's CUDA rows". The Apple Silicon rows below are current.

**M1 Pro, Metal (`int4`; phi3-mini at `q4k`):**

| model | cell | goinfer | Ollama 0.40.25 | ratio | llama.cpp v1.2.0 | ratio | mlx-lm 0.32.2 | ratio |
|---|---|---:|---:|---|---:|---|---:|---|
| 0.5B | first token, 512 tokens, ms | 126 | 149 | 1.18 (1.046–1.196) no graded claim | 165 | 1.31 (1.159–1.316) no graded claim | 139 | 1.10 (0.970–1.110) no graded claim |
| 1.5B | first token, 512 tokens, ms | 425 | 470 | 1.10 (0.993–1.121) no graded claim | 503 | 1.18 (1.069–1.289) no graded claim | 435 | 1.02 (0.920–1.034) no graded claim |
| 7B | first token, 512 tokens, ms | 1,957 | 2,280 | 1.16 (1.015–1.184) no graded claim | 2,395 | 1.22 (1.076–1.233) no graded claim | 2,022 | 1.03 (0.911–1.033) no graded claim |
| phi3-mini | first token, 512 tokens, ms | 1,531 | 1,332 | 0.87 (0.856–0.884) **BEHIND** | 1,355 | 0.88 (0.869–0.901) **BEHIND** | 1,149 | 0.75 (0.739–0.800) no graded claim |
| phi3-mini | first token, 1,024 tokens, ms | 3,144 | 2,675 | 0.85 (0.821–0.859) **BEHIND** | 2,749 | 0.88 (0.840–0.923) no graded claim | 2,330 | 0.74 (0.691–0.800) no graded claim |
| 0.5B | first token, 3,900 tokens, ms | 1,114 | 1,418 | 1.27 (1.268–1.280) **AHEAD** | 1,433 | 1.28 (1.277–1.297) **AHEAD** | 1,089 | 0.97 (0.962–1.016) no graded claim |
| 1.5B | first token, 3,900 tokens, ms | 3,610 | 4,152 | 1.15 (1.145–1.158) **AHEAD** | 4,144 | 1.15 (1.145–1.167) **AHEAD** | 3,427 | 0.95 (0.940–0.956) **BEHIND** |
| 7B | first token, 3,900 tokens, ms | 16,453 | 18,711 | 1.14 (1.129–1.161) **AHEAD** | 18,690 | 1.14 (1.127–1.146) **AHEAD** | 15,359 | 0.94 (0.929–0.946) **BEHIND** |
| 0.5B | decode at 128, tok/s | 275.8 | 156.6 | 1.76 (1.589–1.785) no graded claim | 149.8 | 1.85 (1.673–1.858) no graded claim | 174.4 | 1.54 (1.440–1.756) no graded claim |
| 1.5B | decode at 128, tok/s | 131.3 | 85.3 | 1.54 (1.487–1.540) **AHEAD** | 83.5 | 1.57 (1.563–1.573) **AHEAD** | 113.3 | 1.16 (1.148–1.165) **AHEAD** |
| 7B | decode at 128, tok/s | 36.9 | 25.0 | 1.48 (1.450–1.498) **AHEAD** | 24.9 | 1.48 (1.476–1.491) **AHEAD** | 38.0 | 0.97 (0.966–0.981) no graded claim |
| phi3-mini | decode at 128, tok/s | 40.7 | 41.0 | 0.99 (0.965–1.001) no graded claim | 42.2 | 0.97 (0.951–0.969) **BEHIND** | 64.1 | 0.63 (0.626–0.650) **BEHIND** |
| 0.5B | decode at 128, tok/s, sampled | 216.3 | 150.4 | 1.45 (1.350–1.456) **AHEAD** | 146.0 | 1.45 (1.428–1.482) **AHEAD** | 151.9 | 1.42 (1.357–1.484) **AHEAD** |
| 7B | decode at 128, tok/s, sampled | 35.7 | 25.2 | 1.42 (1.406–1.462) **AHEAD** | 25.1 | 1.42 (1.422–1.472) **AHEAD** | 37.1 | 0.97 (0.963–0.989) no graded claim |
| phi3-mini | decode at 128, tok/s, sampled | 39.7 | 41.8 | 0.95 (0.951–0.959) **BEHIND** | 42.1 | 0.94 (0.942–0.944) **BEHIND** | 61.7 | 0.65 (0.644–0.652) **BEHIND** |
| phi3-mini | decode at 1,024, tok/s | 33.7 | 38.7 | 0.87 (0.873–0.873) **BEHIND** | 38.5 | 0.88 (0.870–0.879) **BEHIND** | 53.7 | 0.63 (0.625–0.628) **BEHIND** |
| 0.5B | decode at 3,900, tok/s | 164.5 | 140.3 | 1.17 (1.146–1.194) no graded claim | 125.4 | 1.30 (1.279–1.355) no graded claim | 151.5 | 1.09 (1.056–1.131) no graded claim |
| 1.5B | decode at 3,900, tok/s | 100.1 | 78.9 | 1.27 (1.232–1.287) **AHEAD** | 64.0 | 1.58 (1.535–1.667) no graded claim | 96.9 | 1.03 (1.004–1.045) no graded claim |
| 7B | decode at 3,900, tok/s | 31.6 | 23.6 | 1.34 (1.259–1.352) **AHEAD** | 21.3 | 1.48 (1.412–1.491) **AHEAD** | 34.9 | 0.89 (0.861–0.907) **BEHIND** |

**M1 Pro, CPU only (`q4k`):**

| model | cell | goinfer | Ollama 0.40.25 | ratio | llama.cpp v1.2.0 | ratio |
|---|---|---:|---:|---|---:|---|
| phi3-mini | first token, 512 tokens, ms | 5,022 | 4,116 | 0.82 (0.795–0.851) **BEHIND** | 4,185 | 0.82 (0.811–0.862) **BEHIND** |
| phi3-mini | first token, 1,024 tokens, ms | 10,028 | 8,601 | 0.86 (0.846–0.869) **BEHIND** | 8,738 | 0.87 (0.854–0.880) **BEHIND** |
| phi3-mini | decode at 128, tok/s | 22.6 | 39.3 | 0.57 (0.546–0.576) no graded claim | 39.3 | 0.57 (0.540–0.577) no graded claim |
| phi3-mini | decode at 128, tok/s, sampled | 22.7 | 38.7 | 0.59 (0.583–0.596) **BEHIND** | 38.9 | 0.58 (0.578–0.604) **BEHIND** |
| phi3-mini | decode at 1,024, tok/s | 16.6 | 25.7 | 0.63 (0.562–0.674) no graded claim | 23.0 | 0.72 (0.621–0.729) no graded claim |

- **Machines:** the RTX 2070 SUPER (8 GB, driver 620.70.06) with a Ryzen 9 5900XT, boost on, 64 GB of DDR4 at 2,133 MT/s, Linux 7.3.4; and a MacBook Pro M1 Pro 16 GB, macOS 26.7.3, AC power, desktop apps open. Checkpoints on local SSDs.
- **Builds:** goinfer `4169173a6` with aikit v2.4.0; Ollama 0.40.25; llama.cpp v1.2.0 (`7b923e6`); mlx-lm 0.32.2 with mlx 0.32.5, on its own 4-bit conversions. The others read one `Q4_K_M` file per model, except that goinfer read an int4 `.giw` of the 26B.
- **Sampling:** greedy, seed 1, context 4,096 (2,048 on the 26B); "sampled" is temperature 0.8, top-k 40, top-p 0.9. 3 runs a decode cell, 6 requests a first-token cell, one server session an engine.
- **Memory:** on CUDA goinfer uses more graphics memory than either peer in every cell, at either quant.
- **First tokens at 128 tokens** are in the record only: on CUDA nearly all of them spread too much to grade.
- **phi3-mini stops at 1,024 tokens,** inside the model's 2,047-token window, which goinfer applies and the peers do not.
- **Why so many first tokens have no graded claim:** on CUDA the peers' own readings at 128 and 512 tokens spread 6–21% in most cells, and on Metal goinfer's first two 512-token requests were about 12% slower than the rest. The cap is 5%.
- **In the last request of the conversation** llama.cpp stopped at 60 tokens, and goinfer's text differs from its earlier reference, for a cause not known.
- **Against v0.27.0** (the 1.5B on CUDA, each build at its own default, not graded): decode 1.01×, first token at 512 tokens 1.11×.
- **No x86 row:** that machine's clock fell to about 0.7 GHz whenever a prompt was read on 16 or more threads, so the run was stopped.

### B19 — CUDA against llama.cpp v1.3.0 and Ollama 0.40.26 (2027-01-01)

**These are readings of a build after v0.28.0 (`e0e51e4d0`), not of a release.** llama.cpp v1.3.0 adds an expert cache for models larger than the card. It is off by default and `--moe-cache-fit` turns it
on, so both MoE models were read against llama.cpp both ways. The rules were registered before the run. The record, with §B18's ratio beside each new one and the raw data, is in
[`measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md).

Medians, with the ratios read as in §B14: under 1 is behind, and the range over the pairs is in brackets.

**Qwen3.6-35B-A3B at `int4` in one conversation, context 32,768,** seconds a request, two passes each:

| request | goinfer | llama.cpp v1.3.0 | ratio | llama.cpp v1.3.0 `--moe-cache-fit` | ratio |
|---|---|---|---|---|---|
| a 16,375-token prompt, one token out | 30.96, 31.08 | 55.75, 52.74 | 1.75 **AHEAD** | 12.71, 12.70 | 0.41 **BEHIND** |
| 8,178 tokens added, one token out | 17.29, 17.29 | 27.29, 27.25 | 1.58 **AHEAD** | 7.68, 7.67 | 0.44 **BEHIND** |
| 2,070 tokens added, one token out | 4.91, 4.92 | 7.15, 7.06 | 1.45 **AHEAD** | 2.74, 2.75 | 0.56 **BEHIND** |
| the same prompt again, 64 tokens out | 2.58, 2.57 | 1.95, 1.79 | 0.73 **BEHIND** | 1.60, 1.60 | 0.62 **BEHIND** |

The flag also raises llama.cpp's prompt batch from 512 to 4,096 tokens. An ungraded diagnostic reading puts nearly all of the first request's gain in the batch, not the cache
([`measurements/llamacpp-1.3-batch-vs-cache-2027-01/README.md`](measurements/llamacpp-1.3-batch-vs-cache-2027-01/README.md)).

**Gemma 4 26B-A4B against llama.cpp `--moe-cache-fit`** (its other peers are in the next table): decode at 128 tokens 47.9 against 38.0 tok/s, 1.26 (1.259–1.302), no graded claim because llama.cpp's
runs spread 5.4%; first token at 512 tokens 1,752 against 1,174 ms, 0.67 (0.652–0.684) **BEHIND**.

**At the defaults (`q4k`; the 26B at `int4`):**

| model | cell | goinfer | Ollama 0.40.26 | ratio | llama.cpp v1.3.0 | ratio |
|---|---|---:|---:|---|---:|---|
| 0.5B | first token, 512 tokens, ms | 50.0 | 35.4 | 0.69 (0.611–0.735) no graded claim | 35.0 | 0.70 (0.690–0.733) no graded claim |
| 1.5B | first token, 512 tokens, ms | 80.5 | 68.9 | 0.86 (0.842–0.877) no graded claim | 72.5 | 0.90 (0.887–0.948) no graded claim |
| 7B | first token, 512 tokens, ms | 321 | 252 | 0.79 (0.775–0.809) **BEHIND** | 269 | 0.84 (0.829–0.851) **BEHIND** |
| gemma3-1b | first token, 512 tokens, ms | 93.8 | 61.1 | 0.65 (0.642–0.688) no graded claim | 63.0 | 0.67 (0.659–0.675) **BEHIND** |
| phi3-mini | first token, 512 tokens, ms | 218 | 206 | 0.94 (0.826–1.054) no graded claim | 198 | 0.90 (0.835–0.940) no graded claim |
| Gemma 4 26B-A4B | first token, 512 tokens, ms | 1,754 | 1,235 | 0.70 (0.700–0.708) **BEHIND** | 1,329 | 0.76 (0.746–0.761) **BEHIND** |
| phi3-mini | first token, 1,024 tokens, ms | 428 | 381 | 0.89 (0.846–0.899) no graded claim | 383 | 0.90 (0.835–0.898) no graded claim |
| 0.5B | first token, 3,900 tokens, ms | 423 | 240 | 0.57 (0.562–0.575) **BEHIND** | 237 | 0.56 (0.551–0.564) **BEHIND** |
| 1.5B | first token, 3,900 tokens, ms | 594 | 568 | 0.95 (0.931–0.959) **BEHIND** | 549 | 0.92 (0.901–0.928) **BEHIND** |
| 7B | first token, 3,900 tokens, ms | 2,364 | 2,038 | 0.86 (0.844–0.874) **BEHIND** | 1,990 | 0.84 (0.829–0.843) **BEHIND** |
| gemma3-1b | first token, 3,900 tokens, ms | 663 | 372 | 0.56 (0.557–0.564) **BEHIND** | 365 | 0.55 (0.543–0.554) **BEHIND** |
| 0.5B | decode at 128, tok/s | 429.1 | 406.4 | 1.06 (1.056–1.059) **AHEAD** | 440.4 | 0.98 (0.974–0.977) **LEVEL** |
| 1.5B | decode at 128, tok/s | 268.1 | 239.1 | 1.12 (1.121–1.143) **AHEAD** | 241.1 | 1.11 (1.112–1.116) **AHEAD** |
| 7B | decode at 128, tok/s | 81.8 | 79.1 | 1.03 (1.033–1.042) **AHEAD** | 79.2 | 1.03 (1.032–1.034) **AHEAD** |
| gemma3-1b | decode at 128, tok/s | 243.9 | 231.3 | 1.05 (1.053–1.057) **AHEAD** | 246.8 | 0.99 (0.986–0.988) **LEVEL** |
| phi3-mini | decode at 128, tok/s | 137.3 | 130.9 | 1.05 (1.049–1.050) **AHEAD** | 131.4 | 1.04 (1.045–1.045) **AHEAD** |
| Gemma 4 26B-A4B | decode at 128, tok/s | 48.0 | 30.6 | 1.57 (1.532–1.569) **AHEAD** | 30.7 | 1.56 (1.555–1.593) **AHEAD** |
| 0.5B | decode at 128, tok/s, sampled | 421.3 | 405.8 | 1.04 (1.038–1.040) **AHEAD** | 441.1 | 0.95 (0.954–0.957) **BEHIND** |
| phi3-mini | decode at 128, tok/s, sampled | 136.2 | 130.6 | 1.04 (1.043–1.044) **AHEAD** | 131.0 | 1.04 (1.037–1.041) **AHEAD** |
| phi3-mini | decode at 1,024, tok/s | 108.6 | 108.6 | 1.00 (0.999–1.000) **LEVEL** | 109.3 | 0.99 (0.993–0.994) **LEVEL** |
| 0.5B | decode at 3,900, tok/s | 352.8 | 382.9 | 0.92 (0.919–0.926) **BEHIND** | 409.8 | 0.86 (0.861–0.863) **BEHIND** |
| 1.5B | decode at 3,900, tok/s | 227.8 | 222.1 | 1.03 (1.024–1.031) no graded claim | 222.7 | 1.02 (1.023–1.025) **LEVEL** |
| 7B | decode at 3,900, tok/s | 72.3 | 75.4 | 0.96 (0.959–0.961) **BEHIND** | 75.4 | 0.96 (0.959–0.961) **BEHIND** |
| gemma3-1b | decode at 3,900, tok/s | 197.5 | 226.7 | 0.87 (0.870–0.874) **BEHIND** | 243.1 | 0.81 (0.811–0.816) **BEHIND** |

**With `--quant int4`:**

| model | cell | goinfer | Ollama 0.40.26 | ratio | llama.cpp v1.3.0 | ratio |
|---|---|---:|---:|---|---:|---|
| 0.5B | first token, 512 tokens, ms | 23.9 | 35.4 | 1.45 (1.322–1.515) no graded claim | 35.0 | 1.47 (1.407–1.638) no graded claim |
| 1.5B | first token, 512 tokens, ms | 56.7 | 68.9 | 1.22 (1.211–1.265) no graded claim | 72.5 | 1.27 (1.262–1.350) no graded claim |
| 7B | first token, 512 tokens, ms | 244 | 252 | 1.03 (1.022–1.050) no graded claim | 269 | 1.10 (1.076–1.122) **AHEAD** |
| gemma3-1b | first token, 512 tokens, ms | 47.5 | 61.1 | 1.31 (1.277–1.320) no graded claim | 63.0 | 1.32 (1.295–1.375) no graded claim |
| 0.5B | first token, 3,900 tokens, ms | 234 | 240 | 1.02 (1.012–1.048) no graded claim | 237 | 1.02 (0.993–1.028) **LEVEL** |
| 1.5B | first token, 3,900 tokens, ms | 436 | 568 | 1.30 (1.268–1.309) **AHEAD** | 549 | 1.26 (1.228–1.270) **AHEAD** |
| 7B | first token, 3,900 tokens, ms | 1,850 | 2,038 | 1.10 (1.082–1.117) **AHEAD** | 1,990 | 1.08 (1.062–1.076) **AHEAD** |
| gemma3-1b | first token, 3,900 tokens, ms | 319 | 372 | 1.17 (1.046–1.173) no graded claim | 365 | 1.14 (1.018–1.153) no graded claim |
| 0.5B | decode at 128, tok/s | 539.6 | 406.4 | 1.33 (1.326–1.328) **AHEAD** | 440.4 | 1.23 (1.223–1.225) **AHEAD** |
| 1.5B | decode at 128, tok/s | 264.5 | 239.1 | 1.11 (1.105–1.106) **AHEAD** | 241.1 | 1.10 (1.078–1.097) **AHEAD** |
| 7B | decode at 128, tok/s | 82.2 | 79.1 | 1.04 (1.035–1.040) **AHEAD** | 79.2 | 1.04 (1.027–1.039) no graded claim |
| gemma3-1b | decode at 128, tok/s | 295.0 | 231.3 | 1.27 (1.275–1.278) **AHEAD** | 246.8 | 1.20 (1.193–1.196) **AHEAD** |
| 0.5B | decode at 128, tok/s, sampled | 525.3 | 405.8 | 1.30 (1.293–1.296) **AHEAD** | 441.1 | 1.19 (1.191–1.192) **AHEAD** |
| 0.5B | decode at 3,900, tok/s | 423.6 | 382.9 | 1.10 (1.100–1.109) **AHEAD** | 409.8 | 1.03 (1.030–1.034) **AHEAD** |
| 1.5B | decode at 3,900, tok/s | 224.5 | 222.1 | 1.01 (1.011–1.014) **LEVEL** | 222.7 | 1.01 (1.008–1.011) **LEVEL** |
| 7B | decode at 3,900, tok/s | 72.8 | 75.4 | 0.97 (0.965–0.967) **BEHIND** | 75.4 | 0.97 (0.965–0.966) **BEHIND** |
| gemma3-1b | decode at 3,900, tok/s | 229.8 | 226.7 | 1.01 (1.011–1.015) **LEVEL** | 243.1 | 0.95 (0.945–0.948) **BEHIND** |

- **Machine:** RTX 2070 SUPER (8 GB, driver 620.85.02) with a Ryzen 9 5900XT, boost on, 64 GB of DDR4 at 2,133 MT/s, Linux 7.3.8, a desktop session using 604 MiB of the card. The machine had stopped uncleanly earlier that
  day and its home disk was 99% full; no hardware error was logged.
- **Builds:** goinfer `e0e51e4d0` with aikit v2.4.0; llama.cpp v1.3.0 (`f1abd29`); Ollama 0.40.26. Every engine read one `Q4_K_M` file per model, except that goinfer read an int4 `.giw` of the 26B.
- **Sampling and sample size** are §B18's.
- **Against §B18:** the driver, the kernel and every build differ, so a ratio that moved has no single cause. On the 0.5B's decode at 3,900 tokens the ratio to llama.cpp went from 0.97 (LEVEL) to 0.86 (**BEHIND**).
- **What the fit sets:** a cache of 27% of the 26B's experts and 20% of the 35B's, and a prompt batch of 2,048 and 4,096 tokens. How much of its gain is the cache and how much the batch was not read.
- **One session was void** (goinfer's server swapped on the 26B) and was run again. **No x86 row:** the processor's clock still falls to about 0.8 GHz when a prompt is read on 16 threads, so §B14 stands.
- **Memory:** goinfer uses more graphics memory than either peer in every cell, at either quant.

## Peer matrix 2026-09 — tier 1/2, first pass (2026-09-04/05, IN PROGRESS)

Executes a private task doc's redone matrix via `scripts/bench_peer.py`. **This is a
first pass, not the finished matrix** — W2 (prefill), W4 (agent-turn replay), the fidelity column,
and the pass@1 row are all still unbuilt (see "Not done yet" below), and one re-measurement is
still in flight as this section is written. Raw provenance-stamped JSON for every cell below is at
`docs/measurements/peer-matrix-2026-09/*.json`; this section will be updated in place as the
missing pieces land — treat a stale-looking gap here as "not yet written up", not "not measured".

**Provenance (both boxes).** Nobara: RTX 2070 SUPER, driver `595.91.07`, Nobara Linux 44 · CUDA ·
goinfer built from `abcdd1fe` (product code; harness commits on top only change
`scripts/bench_peer.py`, not the binary) · Ollama `0.32.5` · llama-server `0.4.0-dev (build 1,
commit 427291b)`, built from source with CUDA. Mac: Apple M1 Pro, macOS 25.6.0/Darwin, 16 GB RAM ·
Metal · goinfer built from `abcdd1fe` · Ollama `0.32.5` · llama-server `0.3.0 (build 10621, commit
c1d0e7a00)` · MLX (`mlx-lm` 0.31.3, `mlx` 0.32.2, version not yet in the harness's own provenance
record — a gap to close). All cells: greedy (temperature 0), depth-128 unless stated, n=5 runs per
cell except the depth-8000 cells (n=2, ncomp=2 — a single 8k completion costs minutes, see below),
same-session interleaved with a server restart between cells, idle-gated (box refuses to measure
above 1-min loadavg 1.0).

> **Superseded 2026-09-25 for the nobara rows ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cells a, c and e):** D7 CUDA @128 goinfer 81.4 vs Ollama
> 74.1 vs llama.cpp 80.4 tok/s (VOID on the token gate: Ollama stopped at 52 of 64); S CPU @128 goinfer 19.4 vs 24.2 vs
> 27.2 (VOID: goinfer stopped at 54 of 64; raw 0.80×); M26 @128 goinfer 40.2 vs 22.2 vs 27.6 (AHEAD 1.82×, architecture
> comparison). The Mac Metal rows are superseded by cell g of the same record.

### D7 (Qwen2.5-7B-Instruct, GGUF Q4_K_M) — W1, depth 128

| box | backend | goinfer | Ollama | llama.cpp | MLX |
|---|---|---|---|---|---|
| nobara | CUDA | 73.0 | 74.3 | 80.4 | — |
| Mac | Metal | 21.8 | 25.5 | 26.1 | 37.9 |

### S (Qwen2.5-Coder-1.5B, GGUF Q4_K_M) — W1, depth 128

| box | backend | goinfer | Ollama | llama.cpp | MLX |
|---|---|---|---|---|---|
| Mac | Metal | 72.7 | 84.3 | 86.2 | 109.8 |
| nobara | **CPU** (tier-2 pure-Go lane) | 17.7 | 24.3 | 27.1 | n/a |

`go-llama`/`goccy`, the task doc's other CPU-lane peer, is not installed on either box yet — the
CPU-lane row above is Ollama/llama.cpp/goinfer only.

**Mac/Metal row re-confirmed same-session, 2026-09-18** (R12,
[`r12-mlx-row-2026-09-18.md`](measurements/r12-mlx-row-2026-09-18.md)): goinfer/Ollama/MLX at both
sizes, all deltas inside this box's ~3.5% ordinary session drift (73.8/86.0/109.1 at 1.5B,
21.8/25.3/39.1 at 7B) — the standing above is unchanged, this is confirmation, not revision.

### M35 (Qwen3.6-35B-A3B) and M26 (Gemma-4-26B-A4B) — W1, depth 128, nobara CUDA only

Both are MoE models past this card's 8 GB VRAM, so goinfer runs `-moe-cache-experts` streaming and
llama.cpp needs `--fit`'s auto-offload rather than its `-ngl 99` default (see the fix below).
**Quant note:** neither checkpoint had a real Q4_K_M GGUF in the archive. Both were requantized
locally with `llama-quantize --allow-requantize` — M35 from Q8_0 (near-lossless), **M26 from an
existing Q4_0 (a double quantization — flag this wherever M26's row is quoted for quality, not
just speed)**. goinfer itself does not load either GGUF: it runs its own kind-4 `.giw` bundle for
both (the shipped-default configuration), so goinfer's column and the peer columns are not reading
byte-identical files, only the same nominal quant tier.

| model | goinfer | Ollama | llama.cpp (`-ngl 99`, as shipped) | llama.cpp (fixed) |
|---|---|---|---|---|
| M35 | 23.5 | 23.9 | never loaded (900s timeout) | **32.9** |
| M26 | 24.6 | 22.2 | never loaded (900s timeout) | **27.8** |

**The llama.cpp fix, worth keeping as a finding on its own:** llama-server's own `--fit` is on by
default and auto-places layers across host/GPU — but only for arguments left *unset*. The harness
was passing `-ngl 99` unconditionally, which forces full GPU offload of a 20 GB/16.8 GB model into
an 8 GB card regardless of `--fit`, and both cells ran their full 900s load-wait and never came up.
Dropping `-ngl` for these two model keys on the CUDA backend (CPU-forcing elsewhere untouched) lets
`--fit` place layers automatically — the exact "zero-flag" mode `docs/tasks/task-fit-to-hardware.md`
is about. llama.cpp went from *unable to run these cells at all* to *winning both of them.*

> **D7 @8000, 2026-09-25 ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cell a):** with `BENCH_CTX=8192`, which pins the context on all three engines
> and leaves each peer's flash attention at its shipped default, goinfer reads 67.1 vs Ollama 68.0 (**LEVEL, 0.99×**) vs
> llama.cpp 71.5 tok/s. The D7 row below used `BENCH_DEEP_CTX`, the deep protocol that forces the peers' flash attention
> off, and predates flash-decode, so the two are different protocols and the old row is the historical record.

### W3 — long-context decode at depth 8000

| model | box | goinfer decode tok/s (pre-fix → post-fix) | goinfer wall-clock (pre-fix → post-fix) | Ollama | llama.cpp |
|---|---|---|---|---|---|
| D7 | nobara CUDA | 35.7 | — | 56.7 | 58.7 |
| M35 | nobara CUDA | 21.4 → 21.6 | 1528.8s → 1489.9s (**2.5%, noise-level**) | 23.2 | 30.8 |
| M26 | nobara CUDA | 15.5 → 15.5 → **34.9** (2026-09-23) | 384.3s → 368.4s → **234.4s** (2026-09-23, **1.57×** further, see below) | 19.8 | 22.7 |
| S | Mac Metal, `--cpu-fast-attention` | 16.84 (`true`) / 16.53 (`false`) | — | — | — |

**M35/M26 wall-clock, not the tok/s column, was the real finding — and it's now been re-measured
post-fix.** `tok/s` is decode-only by construction (timed from the first streamed token), so it
never showed prefill cost. The *cell wall-clock* did: goinfer's M35 cell took 1528.8s (~25.5 min)
and M26's took 384.3s (~6.4 min) despite being CUDA-resident, consistent with repaying the full 8k
prefill on every completion via a **sequential (non-batched) MoE prefill path** — while Ollama and
llama.cpp's much shorter wall-clocks on the same cells suggest both reuse the repeated prefix. A
separate, unrelated fix landed on the nobara box the same night this was found (`4ee59e15`/
`654fa481`/`a9c23c67`/`5cc48545` — "MoE models take the batched prefill path (P20 blocker 3)"),
and a same-night correctness fix to it (`9453430e`, see below) — **re-run against a binary built
at `9453430e` specifically, not the earlier commit, so the numbers reflect the guard's final,
correct form:**

- **M35: no real change (2.5%, noise-level).** Expected and correct — M35 is Gated-DeltaNet and
  `9453430e` makes it decline the batched path explicitly, the same path it was already (by
  accident) taking before the fix. This row was never going to move; it's here as confirmation the
  guard behaves as designed, not as a finding.
- **M26: 4.1% faster, a real if modest win.** Consistent with `a9c23c67`'s own attribution finding
  that the host→VRAM expert DMA is ~59.5% of M26's prefill wall-clock and untouched by batching —
  batching only speeds up the row-loop compute around it. The in-process paired measurement found
  8.3–8.5% there; 4.1% end-to-end (which also includes the unaffected decode phase, diluting it
  further) is consistent with that, not a discrepancy.
- **Neither model's decode tok/s moved**, as expected — the fix is prefill-only.

**A latent correctness bug in that same batched-prefill work was caught and fixed same-night,
before any shipped row was actually wrong — worth recording here because it bears directly on
M35's row.** `654fa481` removed an `r.moe` refusal that was, by accident, the only thing keeping
M35 (Gated-DeltaNet) off the batched path at all — batched prefill has no notion of recurrent
state, and a DeltaNet layer's conv/matrix state must advance one token at a time; a batched pass
would silently return plausible-but-wrong logits. `ForwardN` already excluded this deliberately
(`r.prefillReady && r.dnet == nil`); the new `PrefillLast` path never had to, because `r.moe` was
still declining M35 for an unrelated reason. Checked, not assumed: no shipped commit was actually
unsafe, because DeltaNet layers load no q/k/o weights, so an existing empty-string sentinel in
`nonBatchableKind` still caught M35 by coincidence — **an accident of this family's weight layout,
not a guard.** A hybrid whose recurrent layers also carried q/k/o would have sailed through into
the dense attention stack — the same silent-wrong-computation bug class as the LFM2 incident this
repo's `CLAUDE.md` already tracks (reached `main` twice). Fixed in `9453430e`:
`prefillStaticDecline` now refuses `r.dnet != nil` directly, for the true reason, with a
mutation-proven test fixture (a synthetic DeltaNet model carrying valid int4 q/k/o — the one shape
the accidental guard could not have caught, which no real checkpoint here produces). **Net effect
on the numbers above: none** — M35 declined the batched path both before and after, so its M35 row
is unaffected either way; the fix is about correctness-by-construction going forward, not a
retraction of anything measured here.

**S's `--cpu-fast-attention` row is decode-only and does not yet answer the question it was run
for.** The flag is documented as prefill-only, so the ~2% decode gap above is expected and not
the finding — but the harness that produced it reused `bench_peer.py`'s decode-only timing design
without adding TTFT/prefill instrumentation, so the actual prefill-time comparison this row exists
to answer is still open. Cost 3h38m wall-clock to learn that. A corrected re-run with real TTFT
capture is a follow-up, not done here.

**M26 re-run 2026-09-23, closing a named follow-up from `docs/completed/red-october.md`'s R11(b)
("P20: `benchmarks.md` W3 wall-clock column re-run").** `GOINFER_CUDA_MOE_EXPERT_MAJOR` (P20's
expert-major MoE prefill restructuring) shipped default-on 2026-09-21 with a real 2.26–2.66×
per-token win on M26 (`docs/measurements/p20-expert-major-m26-2026-09-21.md`), well past the small
4.1% fix this row's prose above describes — but this table wasn't updated when that landed. Re-run
against the current tree (commit `1f2010ff`, same cell/harness/methodology as above):
**wall-clock 234.4s, was 368.4s — 1.57× faster** (1.64× against the original pre-any-P20-work
384.3s). Decode tok/s also moved, 15.5 → 34.9, though that is NOT attributable to P20 alone — this
session's own separate C′ decode/DMA-overlap work (default-on since 2026-09-22) also touches M26
decode and both are active in this re-run; the two do not simply multiply and are not decomposed
here. Full method, provenance, and the "what this does and does not attribute" caveat:
[`w3-m26-rerun-2026-09-23.md`](measurements/w3-m26-rerun-2026-09-23.md). A peer (Ollama/llama.cpp)
re-run was not performed — their columns are unaffected by a goinfer-only change.

### G20 (gpt-oss-20b, MXFP4) — W1, depth 128, tier 2

The task doc frames this model as "fits the Mac, not the card" — a resident cell on one box, an
offload cell on the other. Measured tonight, that framing held on nobara and did **not** hold on
the Mac.

| box | backend | goinfer | Ollama | llama.cpp |
|---|---|---|---|---|
| nobara | CUDA (`-moe-cache-experts`) | **62.4** | 26.5 | 31.6 |
| Mac | CPU | declined — see below | not attempted | not attempted |

**Mac capability boundary, not a bug.** As of this row's own date (2026-09-04/05), goinfer's
`gpt_oss` architecture had no resident CUDA/Metal/WebGPU backend (`decoder/registry.go`,
`decoder/features.go`), so this cell had to run `-backend cpu` on any box. **Stale since:** gpt-oss
is now resident on all three (CUDA 2026-08-31, WebGPU 2026-09-08 — `docs/hardware-matrix.md`), so
this specific capability gap no longer exists; the swap/kill outcome measured below is unaffected
(it is about the CPU path specifically, which this Mac cell used because residency wasn't there
yet, not because CPU was the only option going forward). On the Mac, a plain CPU decode of the 13.8 GB checkpoint — no
`-stream-weights` paging, the model nominally fits 16 GB RAM on paper — drove swap to 22.6–22.9 GB
on a 23.5 GB swap file. Caught via a single-request smoke test and killed before a real measurement
was taken, rather than letting it run — this same night already had one kernel-panic incident from
a related failure mode (see "M35/M26 on the Mac" below), and this was judged the same class of
risk. Ollama/llama.cpp legs on the Mac were not attempted for the same reason. Nobara's CUDA
result stands on its own: goinfer wins by a wide margin here.

### M35/M26 on the Mac — parked, a real capability boundary, not a partial result

The Mac has 16 GB RAM; goinfer's Metal backend measured-declines full residency for both models
(M35 needs 20.6 GB, M26 14.95 GB, against an 11.2 GB budget — 70% of 16 GB) and falls back
automatically to a CPU-staged, `-stream-weights` decode path. That path was run for real and killed
after **2h10min with zero completions** — RSS stayed at ~3.2 GB against a 20 GB model the whole
time, consistent with re-reading weights from disk per token rather than holding them resident.
This measured, real slowness is very likely what produced a genuine kernel panic
(`panic(...): watchdog timeout: no checkins from watchdogd in 92 seconds`) shortly afterward on
this machine. **M35, M26, and H27 (also too large for this Mac) are off-limits on this box going
forward, on any path** — not a temporary skip, a hardware boundary for this machine as configured.
llama.cpp and Ollama, which don't go through goinfer's residency guard, ran fine on the Mac for
M35/M26 at depth 128 (see the W1 table above) — the boundary is specific to goinfer's own
CPU-staged fallback, not to running these models on this hardware at all.

*2026-10-01 note (D-D01, `docs/audit-metal-2026-09-30.md`):* "on any path" no longer holds as written. M35 has since run
on the CPU's paged path from local disk ([`measurements/moe-pager-mode-darwin-2026-09-23.md`](measurements/moe-pager-mode-darwin-2026-09-23.md)),
and M26 on Metal: the pager arms of 2026-09-20/22 drove the machine into swap
([`measurements/metal-moe-autopager-m26-2026-09-20.md`](measurements/metal-moe-autopager-m26-2026-09-20.md)), and the
aliased-weight runs of 2026-09-24 ran after the fork-collapse fix
([`measurements/m26-alias-fork-collapse-2026-09-24.md`](measurements/m26-alias-fork-collapse-2026-09-24.md)).

**Addendum, 2026-09-20 — the paged GPU-resident path (`MoECacheExperts`, a different mechanism
from the CPU-staged fallback above) also proved unsafe on this machine, at two different slot
counts, though for a different reason.** Full record:
[`metal-moe-autopager-m26-2026-09-20.md`](measurements/metal-moe-autopager-m26-2026-09-20.md).
`DecodePath()` confirmed the correct (paged, not staged) mechanism engaged both times; both times,
system swap spiraled within under a minute regardless — once during load/build at an auto-sized
N=64, once during/after the first decode token at a hand-picked N=32. Both killed manually before
either a kernel panic or a served rate. This machine's real, non-idle headroom for M26-class MoE
paging remains an open, unresolved question, not a cleared one.

**Addendum, 2026-09-23 — M35 now runs on this Mac, bounded, through the CPU expert pager with the
mode named** (S5, `task-never-swap-2026-09.md`; full record and caveats:
[`moe-pager-mode-darwin-2026-09-23.md`](measurements/moe-pager-mode-darwin-2026-09-23.md)). The
2h10min/zero-completion record above is the `-stream-weights` path in **mmap** mode with no enforced
budget; the same model, same budget, in **pool** mode decodes at a measured rate:

| what | value | provenance |
|---|---|---|
| model | Qwen3.6-35B-A3B int4 `.giw` (canonical layout), 10240 experts, 15.6 GB paged | read from local `~/models` (byte-verified against the archive) |
| pager mode / budget | pool (`expert paging (pread)`) / 1.5 GB, fixed at the live-probe figure | `-stream-weights -weight-cache 1.5`, `GOMEMLIMIT=off` |
| decode rate | **2.27 tok/s** (n=3: 2.13, 2.32, 2.37); mmap mode 2.22 (n=3: 2.01, 2.29, 2.36) | greedy, depth ≈ 128, 32 tokens, runs interleaved, 2026-09-23, MacBook 16 GB |
| time to first token | ~29 s (≈110-token sequential prefill) | same runs |
| swap-used growth | 0 MB in all six runs | S3 tripwire + external kill switch armed |
| S4's predicted rate (the load banner's working-set warning) | **2.62–2.68 tok/s** at the 1.5 GB budget: a prior that leaves out compute time, so an upper bound. All six runs fell below it (pool 0.79–0.89× of it); it over-predicted by ~15–20% | `moe-pager-mode-darwin-2026-09-23.md`, "Result 3" |
| build | goinfer `79dddbcc` plus the uncommitted changes later committed as `9f87c659`, `cmd/serve` CPU build, `-ctx 1024` | the same record's provenance line; it names no aikit version, thermal state or load average |

Read it as bounded, not as a benchmark row: one machine, warm-ish page cache, n=3, and the page cache
flatters mmap mode; the 2.27 vs 2.22 difference is inside run-to-run noise. **What it does not
lift:** M26 on Metal (S6's cell) is still off-limits (it ran the next day, 2026-09-24:
[`measurements/m26-alias-fork-collapse-2026-09-24.md`](measurements/m26-alias-fork-collapse-2026-09-24.md); D-D01), the memory-hog arm was not run, and the
headroom on this Mac (2.7 GB live-available during the runs) is the same fragile headroom that
caused the incidents above — the incidents were not disproved, one mode of one path was measured.

### Tier-2 goinfer variants, Mac only

| variant | model | tok/s | vs. int4/on baseline |
|---|---|---|---|
| `--quant int8int8` | S | 72.8 | 72.7 (int4) — no meaningful difference |
| `--quant int8int8` | D7 | 21.9 | 21.8 (int4) — no meaningful difference |

The task doc's own note that "the ordering flipped with the tile" for int8int8 vs int4 did **not**
replicate on this Mac for either S or D7 — both land within noise of the int4 baseline. Worth a
second look on the CUDA side before treating this as settled either way.

### W4 (Qwen2.5-7B-Instruct, GGUF Q4_K_M) — agent-turn transcript replay, nobara CUDA only

First measurement of a private task doc's W4 workload — the doc's own words, "the row
that did not exist before and matters most": a scripted 10-turn tool-calling conversation replayed
as strict prefix extensions, timing per-turn TTFT and how much of each turn's prompt the resident
cache actually reused. Harness and fixtures newly built this session; goinfer also gained a real
HTTP-visible reuse signal alongside them (`usage.prefill_reused_tokens`, a vendor extension on
`/v1/chat/completions` — previously `decoder.Generation.PrefillReused` never left the process).

**Provenance.** `nobara-pc`, RTX 2070 SUPER, driver `595.91.07`, Nobara 44, goinfer `b22e080e`
(dirty — this session's own uncommitted-at-measurement-time tree; the binary was built from it and
is what's reported), `qwen2.5-7b-instruct-q4_k_m.gguf` → int4, CUDA resident, greedy (temperature
0), idle box (loadavg ≤1.2). Harness: `scripts/bench_peer_transcript.py --model 7B --backend cuda`,
fixtures `scripts/w4_transcript_{base,edited_turn6}.json` (12 real tool schemas ported from
`internal/guard/servecheck/check.go`'s `harnessScaleTools`, a synthetic-but-plausible coding-agent
session — bug report → read → grep → read test → edit → run tests → git status → diff → changelog
→ file a task → list dir). Every turn forces a named `tool_choice` so the transcript never leaves
the tool-rendering prompt path (see the harness's own docstring for why that matters for prefix
continuity). Record: `docs/measurements/peer-matrix-2026-09/nobara-w4-transcript-d7_2026-09-09.json`.

**Why TTFT here is from two non-streaming requests per turn, not the streaming method W1-W3 use**:
a grammar-forced tool call streams nothing until the whole generation completes (confirmed by
reading `internal/app/serveapp/tools.go`'s `serveChatToolsWith` — buffered by construction once a call
is constrained from token 1), so "TTFT from first streamed token" is unmeasurable for a forced-tool
turn as such. Each turn instead sends a `max_tokens:1` probe (its wall-clock IS the TTFT, its
`usage.prefill_reused_tokens` IS this turn's reuse reading) followed by the real, longer generation
that supplies the next turn's actual reply.

**base variant** (D7, CUDA):

| turn | tool called | prompt tokens | reused tokens | reused % | probe TTFT (ms) | cache |
|---|---|---|---|---|---|---|
| 1 | read_file | 727 | 0 | 0.0% | 651.2 | cold |
| 2 | grep | 937 | 726 | 77.5% | 251.3 | warm |
| 3 | read_file | 1068 | 936 | 87.6% | 223.1 | warm |
| 4 | edit_file | 1235 | 1067 | 86.4% | 236.1 | warm |
| 5 | run_shell | 1353 | 1234 | 91.2% | 191.2 | warm |
| 6 | git_status | 1442 | 1352 | 93.8% | 197.0 | warm |
| 7 | run_shell | 1506 | 1441 | 95.7% | 191.4 | warm |
| 8 | write_file | 1669 | 1505 | 90.2% | 257.0 | warm |
| 9 | create_task | 1922 | 1668 | 86.8% | 319.5 | warm |
| 10 | list_dir | 2030 | 1921 | 94.6% | 219.8 | warm |

**Turn 1 is cold (0% reused, 651 ms TTFT); every later turn is warm (77–96% reused, 191–320 ms
TTFT) — a real, consistent ~2.5–3.4× TTFT drop the instant reuse engages**, the same qualitative
shape `docs/integrations/claude-code.md`'s one-off manual measurement found on a larger 25-schema
transcript, now backed by a reusable, re-runnable instrument with a real wire-level reuse count
instead of an inferred one. Turn-to-turn reused% isn't monotonic (dips at turns 4, 7, 9) because
each turn's *tool_result* is a different length — reused% is `reused / prompt_tokens`, and a longer
freshly-appended result dilutes the ratio even though the reused *token count* only ever grows.

**edited_turn6 variant**: turns 1–4 and 6–10 are byte-identical to `base`; turn 5's canned
`tool_result` differs (a failing-test output instead of a passing one), so turn 6's *own request* —
built from turn 5's reply plus that diverged result — is genuinely new content in both variants
(prompt tokens 1442 vs 1467). **What this actually tests, found by running it rather than assumed
going in: reuse degrades gracefully under a changed tail, not a full cache miss.** Turn 6 still
reads 92.2% reused (1352/1467) — essentially identical to `base`'s 93.8% — because the resident
cache correctly serves everything through turn 5's real commit and only freshly prefills the
changed/new tail, exactly as it would for any new content. That's a genuine and useful confirmation
(the reuse mechanism doesn't throw away the whole cache on a changed turn), but it is **not** the
"turn 6 reads noticeably colder" signature originally expected when this fixture was designed — a
first attempt at the fixture edited turn *6's own* `tool_result` (which only ever reaches turn 7's
request, since a turn's tool result is appended *after* that turn generates) and produced literally
identical reuse at turn 6 across variants; moving the edit to turn 5 fixed that but still can't
produce a genuine "server already had X resident, this request contradicts it" miss, because each
variant is an independently fresh conversation with nothing resident to contradict — that needs a
same-session, shared-state design (send the natural continuation, then a diverging alternate,
against the *same* live resident state) which this pass did not build. Flagged as a specific
follow-up, not glossed over.

> **The dense rows in this re-run are superseded 2026-09-25 ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cell a)**, which flips 2048 and 3900 from
> behind to ahead. Its M26 @128 row is superseded by cell c (40.2 tok/s on 2026-09-25; 39.3 on the 2026-09-29 re-run).

### Re-run 2026-09-15/16 — CUDA re-anchor after ~100 commits, dense confirmed clean, a real MoE regression found and fixed

Prompted by "a lot of work since the last release" (`v0.18.0`, 2026-09-13) — an overnight re-run of
this matrix's CUDA rows against the current tree, to check nothing regressed since the last
same-harness measurement (`abcdd1fe`, 2026-09-04, the source of the W1/W3 tables above).

**Provenance.** `nobara-pc`, RTX 2070 SUPER, driver `595.91.07`, Nobara 44 · goinfer `529d988a`
(code clean; `git status` reads dirty only from this run's own in-progress output file, not an
uncommitted code change) · Ollama `0.32.5` · llama-server `0.4.0-dev (build 1, commit 427291b)`,
built from source with CUDA · `scripts/bench_peer.py`, `BENCH_BACKENDS=cuda`, greedy, restart
between cells, idle-gated, binaries built fresh from the tested commit (not the stale
`bench-v0.15.0` binaries the harness defaults to). Raw:
`docs/measurements/peer-matrix-2026-09-15/nobara-pc-cuda-sweep.json`.

**Dense models (0.5B/1.5B/7B): confirmed unchanged, within noise, against the existing TL;DR
anchor** — and llama.cpp is now a third data point on every cell (not part of the original
2026-08-25 re-anchor), landing ahead of both other engines everywhere.

| model @ depth | goinfer | Ollama | llama.cpp | goinfer/Ollama tonight | goinfer/Ollama, existing TL;DR |
|---|---|---|---|---|---|
| 0.5B @128  | 341.9 | 268.3 | 378.0 | 1.27× | 1.24× |
| 0.5B @2048 | 259.2 | 271.2 | 367.0 | 0.96× | 0.95× |
| 0.5B @3900 | 206.1 | 259.4 | 453.1 | 0.79× | 0.78× |
| 1.5B @128  | 227.0 | 195.4 | 226.7 | 1.16× | 1.13× |
| 1.5B @2048 | 161.3 | 179.6 | 217.7 | 0.90× | 0.89× |
| 1.5B @3900 | 125.0 | 174.6 | 211.4 | 0.72× | 0.71× |
| 7B @128    |  72.9 |  74.1 |  80.2 | 0.98× | 1.00× |
| 7B @2048   |  58.4 |  70.9 |  76.0 | 0.82× | 0.82× |
| 7B @3900   |  52.0 |  69.6 |  74.3 | 0.75× | 0.71× |

Every cell within 1–3 points of the existing anchor — the M-01→M-58 audit-fix batch (correctness
and crash-prevention work, not throughput levers) moved nothing here either way, as expected.

**M35/M26 (MoE, host↔VRAM expert-cache streaming): a real ~2× drop, found, root-caused, and fixed
before this was written up — not averaged over.**

| model @ depth | goinfer, first measurement tonight | goinfer @ `abcdd1fe` (2026-09-04, same harness/bundle) | Ollama tonight | llama.cpp tonight |
|---|---|---|---|---|
| M35 @128  | 18.9 | 23.5 | 23.8 | 32.8 |
| M26 @128  | 12.9 | 24.6 | 22.2 | 27.1 |
| M35 @8000 | 21.5 | 21.6 (post-P20-fix, see W3 above) | 22.8 | 30.8 |
| M26 @8000 | 13.8 | 15.5 (post-P20-fix, see W3 above) | 19.2 | 22.3 |

(The 8000-depth cells needed `BENCH_DEEP_CTX=8192` set explicitly so goinfer/Ollama/llama-server
all resolve the same context window — the first attempt with no explicit ctx ran Ollama and
llama-server at their 4096-token default against an 8000+-token prompt: two failed loud with 400
Bad Request, and a third (Ollama/M26) returned a number under a context smaller than the prompt,
which could not be trusted as a real depth-8000 measurement and was discarded rather than kept
next to the others.)

Ollama and llama.cpp are stable against their own 2026-09-04 history (Ollama/M26 @128: 22.2 both
times, an exact match — the peer side of the harness behaves identically). **goinfer's numbers are
not**: M26 fell 24.6→12.9 (-48%), M35 fell 23.5→18.9 (-20%), at depth 128.

**Root cause, confirmed by direct comparison, not inferred.** Built the exact `abcdd1fe` commit in
a scratch worktree and loaded M26 with identical flags (`-moe-cache-experts`) to compare against
current `HEAD` directly:

| commit | free VRAM after KV | expert-cache slots granted | context |
|---|---|---|---|
| `abcdd1fe` (2026-09-04) | 3.4 GB | 28 | `backend default` (unstated) |
| `529d988a` (2026-09-15, pre-fix) | 1.5 GB | 10 | 8192 (printed explicitly) |

`git bisect run` against a script that builds each candidate and reads the `C′ cache: … capping to
N` line (28 commits tested, ~10 automated steps) landed on `6c3645d2` — **"feat(cuda):
task-fit-to-hardware.md Phase 2, CUDA-only — fit-by-default context"** (2026-09-09). That commit is
a deliberate, well-verified feature: an unpinned CUDA load's default context grows from the
historical 4096 to up to 8192 when the card can afford it, replacing headroom nobody who didn't
know to pass `-ctx` ever got. Its own rate bar (`TestProdThroughput`, dense, fixed decode depth)
measured 8192 vs 4096 within noise — correctly, for a load with nothing else competing for the
freed VRAM. **What it didn't have in its test matrix: a load where something else IS competing for
that same free VRAM** — `-moe-cache-experts`' host↔VRAM expert-slot cache, which is exactly as
elastic as "whatever's left after KV," and for which §B4.1's own table already documents that
fewer slots costs real decode rate (16 slots → 11.4 tok/s, 30 → 16.1, 40 → 17.6). Doubling the
default context ate 1.9 GB that used to go to the expert cache instead, on a card that was already
oversubscribed by design (that's the entire point of `-moe-cache-experts`). The commit's own
message names this exact class of gap as a known, unclosed risk ("a drafter+target pairing that
fit under the old 4096 default might not under 8192") — for the drafter case specifically; the MoE
expert cache is the same shape of companion allocation, just not the one that pairing was written
about.

**Fixed**: `resolveCtxCapFit` (`backend/cuda/resident.go`) now treats `m.MoECacheExperts()` the same as
`m.FitDisabled()` — an unpinned MoE-cache-experts load keeps the historical 4096 default rather
than growing into VRAM the expert cache needs, restoring the original commit's own stated invariant
("there is no configuration where turning this on makes an existing deployment worse") for the one
class of load it didn't hold for. Unlike the drafter fix (M-22), the expert cache's cost can't be
priced into `ExtraBytes` and left for `Plan` to work around — its whole design is "however much
VRAM is left over," so the fix is to not let ctx grow into that leftover at all when
`-moe-cache-experts` is set, mirroring `FitDisabled`'s existing opt-out exactly.
`TestResolveCtxCapFit_shortcuts` gained two cases; mutation-checked by reverting the fix and
confirming the new case goes red (`resolveCtxCapFit(m, 0, 32768) = 8192, want 4096`), then restoring
it. **Verified end to end**, not just at the unit level: a binary built with the fix reproduces the
old 28-slot/3.4 GB-free banner exactly, and a real measured cell puts M26 @128 back to **23.1
tok/s** (was 12.9 broken, 24.6 the original baseline — within noise of full recovery).

Dense models never called `-moe-cache-experts`, so this fix changes nothing for them — consistent
with the dense re-anchor above showing zero movement.

### Re-run 2026-09-17 — the ctx-fit fix confirmed durable in a full clean sweep; aikit v1.44.0 cleared

Prompted by "get on tip and re-run the same peer benchmarks" after two days of further commits,
including one worth checking directly: `a1640a6a`, bumping aikit to v1.44.0 for "batch/pipeline
forward optimizations." Same harness, same shape as the 2026-09-15/16 re-run above.

**Provenance.** `nobara-pc`, RTX 2070 SUPER, driver `595.91.07`, Nobara 44 · goinfer `1ca68807`
(clean) · Ollama `0.32.5` · llama-server `0.4.0-dev (build 1, commit 427291b)` · `scripts/bench_peer.py`,
`BENCH_BACKENDS=cuda`, greedy, restart between cells, idle-gated, binaries built fresh from the
tested commit. Raw: `docs/measurements/peer-matrix-2026-09-17/nobara-pc-cuda-sweep.json`.

**Everything except M35/M26 @128: flat, as expected.** Every dense cell and both models' depth-8000
cells landed within 0–2% of the 09-15/16 anchor — the peer engines (Ollama, llama.cpp) landing
within **0.0%** on most cells is worth noting on its own: it's the control that says the harness and
box behave consistently run to run, so a real delta elsewhere isn't just noise. aikit v1.44.0 moved
nothing measured here either way.

**M35/M26 @128: goinfer +84.5% and +25.4%.** Real, and expected once traced: the ctx-fit fix above
(`18a6f73d`) predates this sweep but postdates the *committed* 09-15/16 sweep file, which was never
re-generated after the fix — only spot-verified once (23.1 tok/s, the number quoted in that section
above). This is the first full, clean sweep with the fix in it:

| model @128 | 09-15/16 (pre-fix, committed) | 09-17 (post-fix) |
|---|---|---|
| M26, goinfer | 12.9 | **23.8** |
| M35, goinfer | 18.9 | **23.7** |

**A real bug this session found in its OWN wrapper script, not in goinfer — worth recording since
it produced a confusing first read.** The first pass at this re-run showed M26 @128 at **17.6**
tok/s — up from the broken 12.9, but well short of the fix's own already-verified 23.1, and with a
suspiciously tight spread (0.0 across 4 completions) that ruled out ordinary noise. Traced by
building three intermediate commits in scratch worktrees and re-measuring the same cell directly,
isolated from the rest of the sweep: `18a6f73d` (the fix itself) → 23.4 · `5b3f1eba` (right before
the aikit bump) → 23.5 · `a1640a6a` (the aikit bump itself, first attempt) → a noisy 22.0, cleanly
re-measured on an idle box → **23.8**. None of the three showed the drop — the regression wasn't in
any commit between the fix and today's tip. It was `BENCH_DEEP_CTX=8192`, set for the *entire* MoE
step of this run's own wrapper (to avoid the depth-8000 protocol gap the 09-15/16 follow-up pass
had to fix after the fact — see above), leaking into the phase-128 cells it was never meant to
touch: `gen_params()` (`scripts/bench_peer.py`) switches to the deep-context token/completion count
whenever `DEEP_CTX` is truthy *regardless of which depth the cell is actually at*, and the same env
var also forces goinfer's own `-ctx 8192` onto a cell that should have been unpinned — which, per
the fix directly above, changes the expert-cache slot budget exactly the way the original bug did,
just on purpose this time via the wrong knob. Fixed by purging just the 6 contaminated cells
(M35/M26 × 3 engines @128) and re-running them alone, `BENCH_DEEP_CTX` unset, matching the protocol
every other phase-128 cell in this sweep used — landed at 23.8/23.7, consistent with the three
isolated single-commit checks to within noise. **Lesson for next time this harness's wrapper sets
`BENCH_DEEP_CTX`: scope it to a `BENCH_DEPTHS=8000`-restricted invocation, never the whole step.**

### Re-run 2026-09-17 — MacBook (Apple Silicon), Metal + CPU dense matrix

> **Superseded 2026-09-25 for Metal and CPU decode at 0.5B / 1.5B / 7B ([`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md), cells g and i).** phi3-mini was not
> re-measured then; **its Metal figure below (0.94×) is superseded by §B13, 2026-12-18.** The Mac's `p3m` tag was checked the same day and is the same weights as the `~/models` file.

Companion to the nobara re-run directly above — run as part of the same "coordinated re-run across
both boxes" request. **Scope: dense models only** (0.5B, 1.5B, 7B, phi3-mini), goinfer vs Ollama,
Metal and CPU backends, depth 128 only. Excluded, deliberately, not by oversight:

- **M35/M26** — parked on this Mac since the 2026-09-04/05 kernel-panic/swap-thrashing incident
  (see "M35/M26 on the Mac" above); out of scope for this run without a separate go-ahead.
- **G20** — goinfer has no resident Metal backend for gpt-oss (the same `FeatAttnSink` gap noted for
  CUDA at the G20 table above), so a "Metal" label on this box would silently measure the
  CPU-staged fallback rather than the backend named. Not attempted rather than shipped mislabeled.
  *2026-10-01 note (D-D01):* gpt-oss now has a resident Metal backend (`FeatAttnSink` declared, gated by
  `TestGptOssResidentParity`); this run predates it.
- **gemma3-1b** — its GGUF is not present in `~/models` or the archive on this box; excluded rather
  than pulled ad hoc mid-run.
- **MLX** — not verified set up for this session; excluded rather than risk a garbage number from
  an unconfirmed toolchain.
- **Depth curve (Phase B / W3-style rows)** — `scripts/bench_peer.py`'s `main()` hardcodes Phase B
  to `backend="cuda"` with no override (by its own comment: "depth curve, CUDA only... the depth
  axis is about the engine's prefill/attention scaling, not the backend"). Confirmed by reading the
  code, not assumed. The Metal depth axis is a different instrument entirely — the
  `TestZZ_metalDepthBench`-driven curve at §B3 above — so this run used `BENCH_DEPTHS=none` and
  does not claim a Metal depth-curve result.

**Provenance.** Apple M1 Pro, 16 GB RAM, macOS 26.6.2 (`Darwin 25.6.0 arm64`), AC power · goinfer
`f9eae352` (tree dirty only from this section's own in-progress edit to this file at build time —
confirmed via `git status`, no code file was uncommitted) · Ollama `0.32.5`
(`/opt/homebrew/bin/ollama`, the box's real Homebrew install — this Mac has no `~/ollama-0325`
convention directory, unlike the CUDA box; version matches the pin either way) · `scripts/bench_peer.py`,
greedy, restart between cells, same-session interleaved, checkpoints from `~/models` only (0.5B/1.5B/7B
already resident; phi3-mini pulled via `models-pull` for this run), GGUF Q4_K_M for 0.5B/1.5B/7B, q4
GGUF for phi3-mini — same files both engines load. **`BENCH_MAX_LOADAVG=2.0`, per the macOS
Methodology qualifier above** (this is the first row set measured under it): 1-min loadavg at start
was 1.23–1.87 for the Metal chunk, 2.00–2.92 for the CPU chunk (both recorded in each raw JSON's
provenance header, not just asserted here). Run counts follow the qualifier's own guidance —
5 reps on 0.5B/1.5B/phi3-mini, 2 on 7B — except the Metal/0.5B/goinfer cell, still at 2 reps (see
below). Raw: `docs/measurements/peer-matrix-2026-09-17/macbook-metal-sweep.json`,
`docs/measurements/peer-matrix-2026-09-17/macbook-cpu-sweep.json`.

| model | Metal goinfer | Metal Ollama | Metal ratio | CPU goinfer | CPU Ollama | CPU ratio |
|---|---|---|---|---|---|---|
| 0.5B | 157.2 (n=2, spread 12.0) | 145.4 (n=5, spread 0.6) | **1.08×** | 100.1 (n=5, spread 1.2) | 148.5 (n=5, spread 6.5) | 0.67× |
| 1.5B | 73.9 (n=5, spread 0.1) | 85.8 (n=5, spread 0.4) | 0.86× | 49.5 (n=5, spread 0.4) | 75.9 (n=5, spread 1.9) | 0.65× |
| 7B | 21.9 (n=2, spread 0.0) | 25.5 (n=2, spread 0.0) | 0.86× | 17.2 (n=2, spread 0.7) | 20.6 (n=2, spread 0.2) | 0.83× |
| phi3-mini | 39.6 (n=5, spread 1.1) | 41.9 (n=5, spread 0.1) | 0.94× (superseded, §B13) | 24.1 (n=5, spread 0.2) | 29.7 (n=5, spread 3.3) | 0.81× |

(Figures are the median of `n` runs; `spread` is max−min across those runs, both computed directly
from the raw JSON, not hand-transcribed.)

**Metal, dense re-anchor against the 2026-09-04/05 same-harness pass (D7/S tables above): flat,
confirmed.** 1.5B and 7B are the only two sizes with a prior Metal `bench_peer.py` reading to check
against:

| model @ Metal, depth 128 | 09-04/05 (`abcdd1fe`) goinfer | 09-04/05 Ollama | 09-17/18 (`f9eae352`) goinfer | 09-17/18 Ollama |
|---|---|---|---|---|
| 1.5B (S) | 72.7 | 84.3 | 73.9 | 85.8 |
| 7B (D7) | 21.8 | 25.5 | 21.9 | 25.5 |

Both engines land within 1–2% of the six-week-old anchor on both models — the ~100 intervening
commits (Gemma4 dense residency, batched-prefill parity, deep-context attention, the speculative-decode
Theta re-measurement, the aikit v1.45.1 bump) moved nothing on this cell, as expected: none of that
work targets short-context dense Metal decode. 0.5B and phi3-mini have no prior `bench_peer.py`
Metal reading to compare against — §B3's 2026-08-04 0.5B figure (0.96×) used a different instrument
(hand-run, 256-token wall-clock cap, W4A8-labeled) and is not diffed against tonight's number
directly for that reason, same caution §B3 itself already states about not folding its own two
methods together.

**The one goinfer win in this matrix — 0.5B on Metal — is also the least-supported cell and should
be re-measured before being quoted on its own.** Every other cell has goinfer behind Ollama, matching
every other backend/box combination measured for this repo to date. 0.5B/Metal/goinfer is still at
n=2 (spread 12.0, ~7.6% of its median) because it ran before this run's mid-sweep switch to 5 reps
on cheap cells; re-running it alone at n=5 for parity with the rest of the row is a cheap follow-up,
not done here.

**CPU, compared against the 2026-08-24 anchor (§A): both engines got faster in absolute terms, and
the goinfer/Ollama ratio moved in opposite directions per model — flagged, not explained.**

| model @ CPU, depth 128 | 08-24 (`a11c56b`) goinfer int4 | 08-24 Ollama | ratio then | 09-17/18 (`f9eae352`) goinfer | 09-17/18 Ollama | ratio now |
|---|---|---|---|---|---|---|
| 0.5B | 81.9–83.75 | 109.0 | 0.75–0.77× | 100.1 | 148.5 | 0.67× |
| 1.5B | 39.1–40.7 | 68.3 | 0.57–0.60× | 49.5 | 75.9 | 0.65× |

goinfer rose ~20–24% on both sizes and Ollama rose ~11–36% (0.5B moved more than 1.5B) — on the
*same pinned Ollama version*, `0.32.5`, both times, so the peer-side jump is not a version change.
0.5B's ratio fell (0.76×→0.67×) while 1.5B's rose (0.58×→0.65×): a genuine goinfer regression or a
genuine Ollama speedup would be expected to move both sizes the same direction, so this reads more
like per-model noise across ~24 days and many intervening commits than a single systematic cause —
but that is a read, not a bisection. Unlike the CUDA M26/M35 drop above, this was not traced to a
specific commit; it is recorded as an open, unresolved gap rather than either dismissed or chased
further, and the 08-24 anchor's own provenance line does not state a macOS version or a loadavg
figure to compare against tonight's (a real methodology difference: that row claims "quiet box";
tonight's CPU chunk ran up to loadavg 2.92 under the qualifier above). Re-measuring both under
matched conditions is the honest way to settle it and is not done here.

**Retry/methodology note, since this is the first row set measured under the new macOS qualifier.**
An initial attempt at the default `BENCH_MAX_LOADAVG=1.0` exhausted its capped 20-attempt retry
budget without converging, driven by a sustained macOS telemetry-daemon load burst neither this
session nor Francis could root-cause (`duetexpertd`/`logd`) — the direct trigger for raising the
threshold to 2.0 and adding repetitions on the cheap cells rather than continuing to chase a quiet
box (see the Methodology qualifier above). No data was lost by that failed attempt; every cell in
the tables above is from the run that completed under the revised parameters.

### Not done yet

- **W2** (prefill at 512/3900 tokens, TTFT) — not built as its own row in *this* matrix, but both
  boxes now have the underlying measurement, written up where the prefill-gap work already lived:
  CUDA in §B2 (`prefill-l2l3-phase4-peer-2026-09-05.md`, K∈{128,512,1024,2048,3900}, both L2+L3
  landed and this is now the shipped default), Mac Metal in §A (2026-09-09, same K ladder). Folding
  either into this matrix's own W1/W3-style table is still open, tidiness only — the numbers exist
  and are not stale.
- **W4** (the agent-turn transcript replay) — harness + fixture built, one real cell measured
  2026-09-09 (D7, nobara CUDA only — see the "W4 ... agent-turn transcript replay" subsection just
  above this list). Still open: other engines (Ollama/llama.cpp/MLX), other model cells, the
  Mac/Metal box, W7 concurrency (which reuses this same transcript at 4 interleaved conversations),
  and a same-session "genuine cache miss" variant of the edited-turn-6 test (see that subsection's
  own closing note).
- **Fidelity column** (teacher-forced top-1 agreement) and **pass@1** (HumanEval+/MBPP+) — neither
  scorer is built. Every row above is speed-only; no quality claim should be read into any of them.
- **FreeToken** (nobara's platform-specialist peer) — investigated and declined: needs CUDA 13
  (box has 12.6) and only supports RTX 30/40/50-series GPUs (this box is a Turing 2070 SUPER). A
  real hardware mismatch, not an oversight.
- **`go-llama`/`goccy`** (the Go-lane CPU peer) — not installed on either box.
- **W3 at 2k/32k** — only 8k has been run.
- **M35/M26 W3 post-fix re-run** — done, see "Re-run 2026-09-15/16" above.

## Table 4 — Load time, by phase (2026-09-06)

Time from `decoder.Load` entry to a ready model, split by phase, as the banner now reports it.
Instrumentation: `decoder/loadprofile.go`.

**Rig:** `nobara-pc`, Ryzen 3700X, 62.7 GB RAM, **checkpoints on local NVMe** (`/dev/nvme0n1p3`;
`~/models/qwen2.5-coder-…` is a symlink but resolves within `~/models` — checked, because a
symlink into `/srv/models` would void the row). goinfer `e810924f`, aikit v1.37.0. CPU backend,
`--quant int4`. Idle box, three repeats per cell, all three shown rather than a median.

**Cold** = the file's pages evicted with `posix_fadvise(DONTNEED)` and the eviction **verified with
`mincore`** (`119971/119971 → 0`, `584285/584285 → 0`) — an fadvise that silently did nothing would
produce a warm number wearing a cold label. **Warm** = immediately after, cache hot.

| model | source | phase split | cold (3 runs) | warm (3 runs) | cold − warm |
|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B-Instruct Q4_K_M → int4 | 0.46 GB | map 46–57 ms · build 2.71–2.75 s | 2.80 / 2.75 / 2.81 s | 2.72 / 2.66 / 2.72 s | **+0.09 s (+3.3%)** |
| Phi-3-mini-4k-instruct q4 → int4 | 2.23 GB | map 6–10 ms · build 4.95–5.19 s | 5.19 / 5.19 / 5.20 s | 4.96 / 4.96 / 4.99 s | **+0.22 s (+4.4%)** |

**The load is compute-bound, not storage-bound, and that is the result.** `build` — dequantize
every tensor and re-quantize/repack it into the resident precision — is **98–100%** of both loads.
Cold-versus-warm moves the total by 3–4%, because the repack is slow enough that the kernel's
readahead hides most of the NVMe read behind it.

Three cautions, since this is a storage-regime number and those rot in specific ways:

- **`map` is not the file read.** The loader mmaps, so pages fault in during `build`. `map` is
  header/metadata parse alone — which is why the 0.46 GB model spends *more* time there (46–57 ms)
  than the 2.23 GB one (6–10 ms): that phase tracks metadata count, not bytes. Storage cost appears
  as the cold−warm delta, not as its own phase.
- **This says nothing about spinning disks or network mounts.** The 3–4% delta is an NVMe result.
  On the SMR archive or an SMB mount the same load would be storage-dominated, which is the whole
  reason the regime is labelled rather than assumed.
- **No peer comparison is claimed here.** Load time is directly comparable against runtimes that
  read the same GGUF, and it is a plausible place for a single static binary with no daemon to do
  well — but nobody has measured that, and a plausible advantage is not a measured one.

## Measurement notes worth keeping

- **Interleaving is not optional, and skipping it is invisible in the output.** Absolute sampled
  numbers drift between sessions: goinfer's only measurement is 3.6% (the same binary read 112.4 in one session
  and 116.5 in another, while a *different* binary read 116.4 alongside it). A ratio built from two
  engines measured in different sessions silently absorbs that drift — which is what made the original
  phi3-mini row read 1.12× where the same-session pair reads 1.08×. If a cell's two sides were not
  measured back-to-back, the verdict column is not a measurement of the engines.
  The phi3-mini row: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like. Re-measured on 2026-10-17, like for like: §B11 ([`measurements/peer-notrunc-2026-10-17.md`](measurements/peer-notrunc-2026-10-17.md)).
- **A fresh server per cell does not protect you from the PREVIOUS engine.** Interleaved peer
  benchmarking kills engine A and starts engine B, but Ollama keeps a model resident for minutes after
  its last request, so B's first cells can contend with A still unloading. This produced a −52.9%
  phantom regression in §B7.1 that was arm-specific — the tell that it was an artifact, not a result.
  Wait for a verified-idle device (`nvidia-smi` at ~0% and baseline memory) between engines, and treat
  any anomaly in the FIRST cells of a run as suspect until re-run.
- **Early EOS at `temperature 1.0` shortens completions.** In the 2026-08-09 sweep, **4 of 16**
  completions at goinfer's default sampling terminated before the 64-token cap (11/36/45/61 tokens);
  greedy hit the cap all 16 times. Short completions make a per-token rate noisier. This is a
  property of *that configuration* (untruncated sampling reaches EOS sooner), **not a measurement
  fault** — the rate itself is unaffected. Any future sweep at `temperature > 0` without truncation
  should expect it and report run counts.
- **One peer cell is genuinely high-variance.** Ollama v0.32.5 at 1.5B/512 measured 146–182 tok/s
  across ten runs (mean 162.7, stdev 11.2) while goinfer was stable at 184.7 ±1.2 in the same cell,
  interleaved. A two-run sample there read as a near-tie; ten runs read as a ~1.11× goinfer win.
  Do not quote that cell without its run count.

## Maintenance rules (so this page never rots into a lie)

- **Every number carries its date + goinfer commit + peer version + sampling config, inline.**
  No floating "~90 tok/s" without the run that produced it — and no number without its
  **sampling configuration** (greedy, or `temperature`/`top_p` with their values), for goinfer
  *and* the peer. Sampling config is a REQUIRED per-number field, on the same footing as machine,
  driver, peer version, and date: a row's throughput is only interpretable once you know whether
  it was sampled greedily or with temperature+top_p (the two can differ by an order of magnitude
  on the same engine). Any existing row that does not state one is marked **sampling: unrecorded**
  and must **not** be assumed greedy.
- **A host-stack change re-anchors; it never carries forward.** The NVIDIA driver is already a
  required per-row field, and the rule extends to what sits under it: **kernel, libc and distro**.
  When any of them moves, mark every affected row STALE *the same day* — before any re-measurement
  exists — and record what moved from the package manager's own log (`dnf history info <id>`), not
  from memory. A stale row that still reads as current is the failure mode this page exists to
  prevent, and the window between "the stack moved" and "the numbers are back" is exactly where it
  happens. Re-measure with `go run ./cmd/repotool bench-peer`; `bench_compare.sh` does not drive the peer and
  cannot produce a comparison.
- **Re-measure the table with `go run ./cmd/repotool bench-peer` at each tag.** A number more than one minor
  version stale is re-measured or struck — never silently carried forward. (`bench_compare.sh` measures goinfer's own
  kernels in-process and cannot refresh a peer row.)
- **Re-verify the capability matrix against peer release notes at each tag** (cheap —
  it's mostly booleans). Peers move: Ollama dropped its CGO runner for a `llama-server`
  subprocess (PR #16031, merged 2026-05-29); mistral.rs shipped multi-model + an OpenAI
  Responses API. A stale ✓/✗ is as misleading as a stale tok/s.
- **The bar is provenance, not flattery.** If a cell can't be traced to a measurement
  or a peer's own docs, cut it.

---

## Reproduce it

**A row of the tables above** is reproduced with `go run ./cmd/repotool bench-peer`. It drives goinfer and the peer each over their own
HTTP server (goinfer `/v1/chat/completions`, Ollama `/api/chat`), one cell at a time, interleaved, with a server restart
between cells, sampling sent explicitly to both, and the machine's state stamped into the results file. It refuses a box
that is not idle. Decode speed is timed client-side from the first streamed token, so prefill is excluded on both sides.

```bash
# a cell: 0.5B and 1.5B on the CPU, goinfer against Ollama, depth 128, 3 runs
GOINFER_SERVE_CPU=/path/to/serve-cpu OLLAMA_BIN=/path/to/ollama \
  BENCH_BACKENDS=cpu BENCH_DEPTHS=none BENCH_MODELS=0.5B,1.5B BENCH_ENGINES=goinfer,ollama BENCH_RUNS=3 \
  go run ./cmd/repotool bench-peer results.json
```

Its configuration (`cmd/repotool/bench_peer_config.go:bpLoadConfig`) reads every knob (`BENCH_BACKENDS`, `BENCH_MODELS`, `BENCH_ENGINES`, `BENCH_DEPTHS`, `BENCH_CTX`,
`BENCH_QUANT_OVERRIDE`, and one serve binary per backend). The checkpoints are read from local disk, never from the model
archive, and the peer must load the same weights (`go run ./cmd/repotool gguf-same-weights` compares them tensor by tensor). A worked
example with the binaries, the environment and a per-cell idle wait is
[`docs/measurements/peer-claim-2026-09-25-mac/run-mac-cells.sh`](measurements/peer-claim-2026-09-25-mac/run-mac-cells.sh).

**First token, peak memory and the grade.** `go run ./cmd/repotool bench-peer-prefill -backend cuda -models 1.5B -depths 512
-engines goinfer,ollama,llamacpp out.json` times each engine to its first streamed token, a fresh server per engine and the
same prompts, seed, context and sampling fields to each (`cmd/repotool/bench_peer_prefill.go:bppRunArm`). Both modes record
each engine's peak memory in the cell's `mem` field (`cmd/repotool/bench_peer_mem.go:bpMemWatch`): on Linux the sum of `VmHWM`
over the server's process tree, on macOS the tree's peak physical footprint, and on CUDA the peak of its per-process memory
from `nvidia-smi`, sampled once a second. A reading that is not whole is recorded as an error with no figure: a process
seen during the runs that exited before the last read, a failed device sample, or a server that never appeared on the card.
A second Ollama release runs beside the current one as the engine `ollama_old` (`-ollama-old-bin`, `-ollama-old-models`).
Both modes refuse a session whose record cannot give every engine's version and binary hash, and llama.cpp's build options
(`cmd/repotool/bench_peer_ident.go:bpRequireIdentity`; `-allow-missing-identity` is for an untimed smoke cell), and flags go
before the output path. `go run ./cmd/repotool bench-peer-grade <results dir>` grades the result files: one row for each
goinfer cell against each peer, with the speed outcome and the memory label (`cmd/repotool/bench_peer_grade.go:bpgDecode`,
`bpgFirstToken`).

**goinfer against itself** (a before/after on one machine) can use `BENCH_ENGINES=goinfer,goinfer_old` with the same
harness, or `scripts/bench_compare.sh`, which runs in-process Go benchmarks (`BenchmarkDecode`, `BenchmarkPrefillLong`,
cold-start time to first token, resident memory) and stamps each with the commit, date and machine. Its numbers are
kernel throughputs, not end-to-end ones, and must never be set beside a peer's.

```bash
GOINFER_PREQUANT_GGUF=~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
  scripts/bench_compare.sh            # add GOINFER_GPU=1 for the -tags gpu residency row
```

---

## Retired section IDs

Section IDs are cited from code comments and other docs, so they are never reused. The IDs below no
longer have a block on this page; their full text is in
[`legacy-benchmarks.md`](legacy-benchmarks.md), verbatim.

| ID | what it was | status | current counterpart |
|---|---|---|---|
| **§B** | GPU residency vs native CUDA at equal quant (WebGPU int8 vs q8_0; the 60–70%-of-CUDA headline) | **RETIRED** 2026-08-27 — withdrawn, not corrected, not re-measured | none as a peer cell; §B8.1 places goinfer's WebGPU against its own CUDA and Metal (2026-12-23). The earlier 38 / 41 / 63% figure and the November 2026 reading are retired to `legacy-benchmarks.md` |
| **§B2** (historical rows) | peer tables against Ollama 0.5.7 and the 2026-08-04 v0.32.5 box; the batched-prefill chronology; the pre-re-anchor total-request-time crossover | superseded | §B8 (decode), §B2 above (prefill, 2026-09-01) |
| **§B4** (595.58.03 record) | 16.98 tok/s @ 38 slots, 2026-08-02 | measured-but-unsafe; the configuration is no longer grantable | §B4.1 |
| **§B5** | anchored re-measure 2026-08-09 vs Ollama v0.32.6, plus the v0.11.0 release qualification | superseded; the qualification was **RETIRED** rather than re-measured | §B5.1 (sampled, phi3-mini, gemma3-1b), §B8 (greedy) |
| **§B6** | split-KV decode attention, re-gated 2026-08-09 (with B6.1 / B6.2) | superseded — ratios reproduced to ±0.005 | §B6.3 |
| **§B7** | deep context 8k/16k/32k, 2026-08-09, and its control | superseded — goinfer unchanged, the peer moved | §B7.1 |
| **§B9** | tables relocated from the README front page, 2026-08-27 | **STALE** — v0.32.6 on the pre-2026-08-25 stack | §B8 (greedy), §B5.1 (sampled) |
| §A (parts) | the 2026-08-22 Mac decode table and its diagnosis; the v0.5.0-era decode rows; the pre-2026-09-01 CPU-prefill record; the Mellum2 MoE-prefill and SigLIP rows | superseded / stale | §A above |

Two mechanism findings in the legacy §B5 and §B7 blocks were **not** withdrawn with their numbers
and are still cited: the per-segment coefficients showing the depth step is a **kernel switch, not
depth**, and **the deep gap is NOT DRAM bandwidth** (the alternative is falsified, not assumed).

---

## Sources

**goinfer (in-repo):** `docs/completed/gpu-assessment.md` §0.0 (the discarded wrong-model 191 tok/s;
commit `eaf9a6c`, 2026-06-08 — its residency rows are retired, legacy §B) · `docs/ARCHITECTURE.md`
§2 (cold-start / heap / binary tiers; embedded-GGUF vs `.giw`) · `docs/completed/perf-campaign.md`
(M1 Pro CPU decode, measurement conventions) · `decoder/registry.go` (13 `model_type` keys, 11
distinct architectures) · `README.md` (capabilities) · **§B2 (cgo-free CUDA, prefill)** — re-anchored
2026-09-01, goinfer `fb43caf`, driver `595.91.07`, peer Ollama v0.32.5, `scripts/bench_peer_prefill.py`;
record `docs/measurements/cuda-prefill-reanchor-2026-09-01.md` (the 2026-07-16 Ollama 0.5.7 rows and
their provenance are legacy §B2) · **§B8 (CUDA decode anchor)** — 2026-08-26, goinfer `a161bd6`,
`scripts/bench_peer.py` · **§B3 (cgo-free Metal)** — **re-anchored 2026-08-04** on
Apple M1 Pro 16 GB / macOS 26.5.2, goinfer `38e5cd7` (W4A8) via `cmd/serve` `/v1/chat/completions`,
peer **Ollama v0.32.5** (FA-on) via `/api/chat`, both from the identical local q4_K_M GGUF, same
server-to-server wall-clock method; notes in `docs/completed/metal-model-coverage.md`.

**Peers (verified 2026-06-10, against each project's repo/docs):**
llama.cpp — github.com/ggml-org/llama.cpp (README; `tools/server/README.md`;
`grammars/README.md`; `docs/multimodal.md`).
Ollama — github.com/ollama/ollama PR #16031 (CGO runner removed → `llama-server` + MLX,
merged 2026-05-29); docs.ollama.com (modelfile/LoRA, structured outputs, OpenAI API).
mistral.rs — github.com/EricLBuehler/mistral.rs (README; `guides/serve/openai-responses-api.md`;
`guides/serve/multiple-models.md`; v0.8.3, 2026-06-01).
vLLM — github.com/vllm-project/vllm (README, 200+ archs); docs.vllm.ai
(structured outputs / xgrammar); en.wikipedia.org/wiki/VLLM (V1 engine).
gollama.cpp — github.com/dianlight/gollama.cpp (README: purego bindings, dlopen native
llama.cpp; v0.2.2-llamacpp.b6862).
yzma — github.com/hybridgroup/yzma (README: purego+ffi, `llama.Load(libPath)`, VLM
examples; v1.16.1, 2026-06-08).
llama2.go — github.com/nikolaydubina/llama2.go (README; **archived 2024-11-30**, CPU-only).

> *Peer-state note:* the web sweep that populated the peer columns read each project's
> canonical repo files/READMEs (GitHub) and search summaries; a couple of cells were
> marked "unverified" by the sweep and are `—` here rather than guessed. Before a
> release that leans on this page, re-open the flagged primary URLs to confirm wording.
