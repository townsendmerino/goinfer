# goinfer architecture

How goinfer turns a prompt into tokens: the pieces, the path a model takes from a file onto the CPU
or a GPU, and the seams between them. It is written for someone about to change the code, so it
names the types and files that carry each idea. It explains shapes. The tables generated from the
code are the truth for *what runs where*, and this page does not restate them.

> **Rewritten 2026-09-25** against `main` at `1869c724` (after v0.19.0). The 2026-09-12 text had
> fallen behind on the WebGPU binding, Metal's prefill floor, how residency is admitted, the
> speculative drafters and a `.giw` fallback that was never built. It also did not cover the shared
> load path, per-model knobs, memory accounting or the job queue. This page is on `docs/README.md`'s
> list of pages to trust: when reality moves, fix it here.

| generated or kept elsewhere | the truth for |
|---|---|
| [capability-matrix.md](capability-matrix.md) — `go test ./decoder -run CapabilityMatrix -update` | every model family (37 at this rewrite) and what it supports |
| [hardware-matrix.md](hardware-matrix.md) — `go test ./decoder -run HardwareMatrix -update` | which family runs resident on which GPU backend |
| `testdata/parity/` (one record per family), kept by `cmd/gate` and `scripts/refresh_parity_hashes.sh` | each family's strongest validation against Hugging Face |
| [env-vars.md](env-vars.md), checked by `TestEnvVars_docAndCodeAgree` | every environment variable goinfer reads |
| [benchmarks.md](benchmarks.md) | every performance number, with its provenance |
| [api-tiers.md](api-tiers.md) | what v1.0 promises not to break |

**Contents**

- [How the pieces fit](#how-the-pieces-fit)
- [1. The forward pass](#1-the-forward-pass): [the descriptor](#one-decoder-read-from-a-descriptor) ·
  [mixers and own forwards](#where-a-descriptor-is-not-enough) · [one decode step](#one-decode-step) ·
  [prefill](#prefill) · [sampling and constraints](#sampling-and-constraints) ·
  [speculative decoding](#speculative-decoding) · [multimodal](#multimodal) · [LoRA](#lora)
- [2. Load + memory paths](#2-load--memory-paths): [sources](#sources) ·
  [the load path](#one-load-path-internalruntimemodelload) · [`.giw`](#giw-prequantized-mapped-aliased) ·
  [quantization and the CPU kernels](#quantization-and-the-cpu-kernels) · [the KV cache](#the-kv-cache) ·
  [fitting to the machine](#fitting-to-the-machine) · [bigger than RAM](#running-bigger-than-ram)
- [3. The GPU backends](#3-the-gpu-backends): [registration and the runner seam](#registration-and-the-runner-seam) ·
  [admission](#admission-which-models-run-resident) · [CUDA](#cuda) · [Metal](#metal) · [WebGPU](#webgpu) ·
  [across the backends](#across-the-backends)
- [4. Serving](#4-serving): [goinfer-serve](#goinfer-serve) · [goinfer-chat](#goinfer-chat)
- [5. Configuration](#5-configuration)
- [6. Modules, packages, and where cgo is quarantined](#6-modules-packages-and-where-cgo-is-quarantined):
  [modules](#modules) · [binaries](#binaries) · [packages](#packages)
- [The contract](#the-contract)

## How the pieces fit

```mermaid
flowchart TB
  subgraph APPS["front ends"]
    direction LR
    CHAT["goinfer-chat · internal/app/chatapp<br/>REPL · pull · fit"]
    SERVE["goinfer-serve · internal/app/serveapp<br/>OpenAI + Anthropic HTTP · jobs · admin"]
  end
  APPS -- "--model" --> ML["internal/runtime/modelload<br/>resolve hf: / demo: · sidecar .giw · tokenizer<br/>swap-guarded decoder.Load · streaming retry"]
  ML --> MODEL["decoder.Model<br/>Architecture descriptor · quantized weights<br/>knob snapshot · KV cache · resident runner if admitted"]
  APPS -- "Generate · Session · speculative" --> MODEL
  MODEL --> CPU["CPU forward<br/>aikit/linalg integer SIMD kernels"]
  MODEL --> RES["resident forward · decoder.ResidentForward<br/>cuda · metal · webgpu, registered at init"]
  CPU --> STEP["logits → LogitProcessor (constrain) → sampler → token id"]
  RES --> STEP
```

Every dependency points down:

- **Front ends** own the wire format and the flags. `goinfer-chat` is a REPL; `goinfer-serve` is
  the HTTP server (§4). Both reach a model through `internal/runtime/modelload` (§2) and drive it through
  `decoder`'s generation API.
- **`decoder`** owns the numerics. It resolves a checkpoint to an `Architecture` descriptor, loads
  and quantizes the weights, and runs the forward pass, the samplers, speculative decoding and the
  KV cache. Its entry points are `decoder.Load(path, Options)` and `Model.Generate` /
  `Session.Generate`, which return token ids on a channel.
- **Backends** own device code. The CPU path is always present. CUDA, Metal and WebGPU are separate
  Go modules that register into `decoder` at init. When a model is admitted, they run the whole
  token forward on the device (§3). The sampler, `constrain` and the session bookkeeping stay on the
  CPU either way. A resident backend hands back logits, or, on its fast paths, an id it has already
  sampled.

## 1. The forward pass

### One decoder, read from a descriptor

goinfer is descriptor-driven. `decoder/registry.go` maps each Hugging Face `model_type` to an
adapter that turns the checkpoint's config into an `Architecture`. Every adapter's output passes one
chokepoint (`resolveArchitecture` → `validateResolved`). A field an adapter forgot therefore fails
there rather than running as a silent zero. A family's specifics are fields, not code paths:

- **norms**: RMSNorm (optionally `1+w`) or LayerNorm, placed pre-norm, sandwich (Gemma's four),
  parallel, or post-only;
- **attention**:
  - the GQA ratio;
  - QK-norm: per head, over the whole vector, or Llama 4's L2;
  - a sliding window;
  - attention sinks;
  - an output gate;
  - a score softcap;
  - attention temperature;
  - chunked attention;
- **position**: either RoPE or learned position embeddings. RoPE can be full or partial and use one
  or two bases. It supports per-layer tables, NoPE layers, m-RoPE for the VL models, and linear,
  llama3, YaRN or dynamic scaling;
- **FFN**: gated (SwiGLU, GeGLU, gpt-oss's clamped SwiGLU) or not (GELU, ReLU²), dense or MoE;
- **the ends**:
  - embedding scale;
  - a tied or separate LM head;
  - final softcap and logit scale;
  - Gemma 4's per-layer embeddings and per-layer geometry: head width, KV heads, KV sharing.

**Sparse MoE is configuration too.** One `moeMLP` (`internal/runtime/cpuengine/mlp.go`) handles the router, the
experts and the shared expert.

- **Routing** goes through `routeExperts`. It scores with softmax or sigmoid, and supports an optional
  selection bias (`e_score_correction_bias`), DeepSeek's group-limited top-k, `norm_topk_prob` and a
  routed scaling factor.
- **The top k experts** run as gated MLPs.
- **An optional always-on shared expert** is added on top. It is sigmoid-gated (Qwen-MoE) or
  ungated (GLM, DeepSeek, Laguna, Flint).

Granite's fused expert tensors are split per expert at load, so `moeMLP` never sees them. Four
families bring their own MoE FFN inside their own layer loop: gpt-oss, Llama 4, Nemotron 3 Nano and
Gemma 4.

The numeric contract for all of this is the parity gate against Hugging Face (*The contract*,
below), not this page.

### Where a descriptor is not enough

Some families add a sequence-mixing primitive that attention's code path cannot express. The
primitive is chosen per layer (`isLinearLayer`, `isMambaLayer`, `isConvLayer`, Nemotron's per-block
kind). Its state lives in the same `KVCache` (`decoder/kvcache.go`) beside ordinary K/V. The
capability matrix files each family under one class (its `coverage_axis`).

**softmax-GQA** — 28 families, among them Llama, Qwen 2/2.5/3 and their MoE and VL variants, Mistral,
Mixtral, Gemma 3 and 4, Phi, GPT-2, gpt-oss, GLM-4.5/4.6, Laguna and Flint.
- Cached per layer: K and V.
- Code: the generic loop (`decoder/model.go`), or an own loop (below).

**Gated DeltaNet hybrid** — Qwen3.5/3.6-MoE (`qwen3_5_moe`), Qwen3.8 (`qwen3_5`), Qwen3-Next and
Olmo Hybrid (on Metal at int4 only; on WebGPU read only on the M1 Pro's adapter).
- Cached per layer: K/V on the softmax layers, and a recurrent matrix state (`deltaState`) on the
  linear-attention layers.
- Code: `internal/runtime/cpuengine/forward_qwen35.go` and `decoder/deltanet.go`.

**latent KV (MLA)** — DeepSeek-V2, DeepSeek-V3, Kimi K2 and Ling 3.0.
- Cached per layer: one low-rank latent (`KVCache.mlaLatent`). Per-head K/V are rebuilt from it at
  each step, with RoPE on a separate slice.
- Code: `internal/runtime/cpuengine/forward_deepseek.go`. Ling 3.0 (`bailing_hybrid`) alternates MLA with Kimi Delta
  Attention (`internal/runtime/cpuengine/kda.go`, `kdaState`); its layer program is `decoder/arch/program.go:Architecture.LayerOps`.

**Mamba-2 hybrid** — Granite-4.0-H (`granitemoehybrid`) and Nemotron-H (`nemotron_h`).
- Cached per layer: K/V on the attention layers, and a conv window plus SSM state (`mamba2State`) on
  the Mamba layers.
- Code: `decoder/forward_granite.go`, `internal/runtime/cpuengine/forward_nemotron.go` and `internal/runtime/cpuengine/mamba2.go`, which
  is a sequential scan.

LFM2 is filed under softmax-GQA but carries a fifth kind of state: the rolling window of its gated
short convolutions.

**Own-forward families.** The `ownForwards` table in `decoder/arch.go` names the nine families that
run their own layer loop. They are:
- the hybrid and MLA families above;
- four softmax-GQA families whose layers are not uniform: Gemma 4, LFM2, gpt-oss and Llama 4.

Each row (`ownForwardFamily`) carries the bits that every consumer reads, so no consumer keeps its
own list:

- **Being in the table** rules out:
  - CPU batched prefill (`canBatchN`);
  - dense layer streaming;
  - compute-time LoRA;
  - the automatic streaming retry.
- **`Captures`** means hidden-state capture works (`ForwardCapture`), which block drafters need.
- **`Recurrent`** means speculative rollback is refused and prefix reuse is narrowed (see below).
- **`KVInt8` and `KVRings`** say whether `NewCache` may use int8 K/V or sliding-window rings.

`TestOwnForward_tableNamesEveryFamilyForward` fails if a `runLayersXxx` exists that the table does
not name. The list used to be restated per consumer. One copy fell a family behind, and a two-token
LFM2 prompt panicked (audit 2026-09-02, C-01).

**Recurrent state cannot be truncated, so a resident keeps copies of it.** DeltaNet, KDA, Mamba-2 and
short-conv state is overwritten in place at every token: there is no earlier position to cut back to.
A sequence can leave its own history only at a position where a copy of the state was kept. The
residents keep three kinds:
- **State slots.** CUDA and Metal hold one conv window and one state per recurrent layer *for each KV
  slot*, as attention KV is held per slot, so two conversations on a hybrid do not share a state.
- **The checkpoint (KV8a).** One device copy of every recurrent layer's window and state, saved where a
  prompt ends, before the reply (CUDA keeps one per slot where they fit; Metal keeps one). A request
  whose prompt matches the sequence only through the checkpoint restarts from it instead of from zero.
  A load whose memory plan cannot hold the copy keeps none.
- **Host snapshots (CUDA and Metal, KV7's store, below).** A snapshot carries the state with its KV rows, for
  Gated-DeltaNet, Mamba-2 and short-conv (LFM2/LFM3), so a snapshot restores to exactly the row it was taken at and no other.
  A recurrent model's prefill is cut at each snapshot point, rounded down to a 64-row block: the end
  of the prompt less its generation tail (`KVScope.Keep`), the start of its last message
  (`KVScope.MsgBoundary`) and the end of its system-and-tools preamble (`KVScope.Boundary`).

With no copy to restore, a recurrent family reuses a cached prefix only when the new prompt extends
the cached one exactly, and an edited conversation is prefilled again. The same property keeps these
families off rollback-based speculative decoding (`specRollbackSafe`); a CUDA Gated-DeltaNet resident
verifies drafts without rewinding at all, folding only the rows a verify commits
(`backend/cuda/recurrent_spec.go`).

`specRollbackSafe` refuses a sliding-window ring for the same reason: a wrapped ring cannot rewind
exactly.

### The sequence mixer on five axes

The two sections above, as one table. Every axis is a property of a layer, not of a model: one checkpoint
can alternate windowed and full layers, softmax and recurrent mixers, or two KV-head counts.

| Axis | The question | Values in the tree | Where it is decided |
|---|---|---|---|
| Mask | which positions a query may read | causal (the default); a causal sliding window on the local layers (Gemma 3 and 4, gpt-oss's even layers); chunked, from the start of the query's chunk (Llama 4's RoPE layers); bidirectional inside an image block of an otherwise causal sequence (Gemma 4 26B/31B vision) | `decoder/arch/arch.go:Architecture` (its `SlidingWindow` field), `decoder/arch/arch.go:Architecture.AttnChunkStart`, `internal/runtime/cpuengine/cache_vision.go:CacheVision` (its `ImgBlocks` field) |
| KV sharing | how many key/value heads serve the query heads | one count per layer, from one per query head (MHA) to one for all (MQA), GQA between; Gemma 4's global layers take their own count, and its KV-shared layers store none of their own | `decoder/arch/arch.go:Architecture.KVHeadsAt` |
| Position | how a position enters the scores | RoPE (full or partial, one or two bases, per-layer tables, m-RoPE on image positions), NoPE layers, or learned embeddings added at the input | the descriptor's position fields (above) |
| Mixer | what combines the sequence | softmax attention, MLA, Gated DeltaNet, KDA, Mamba-2, short convolution, or none (an FFN-only block) | `internal/runtime/program/mixer.go:Mixer` |
| Cached state | what a layer keeps per sequence | appended K/V rows; a ring the size of the window; one MLA latent per position; a recurrent state overwritten in place (DeltaNet, KDA, Mamba-2, short conv) | `internal/runtime/cpuengine/kvcache.go:CacheAttn`, and [The KV cache](#the-kv-cache) for the residents |

The last axis sets what a cache can do. Appended rows truncate to any position, a wrapped ring rewinds
one position at most, and a recurrent state rewinds only to a kept copy; prefix reuse, speculative
rollback and the KV manager's skip count all follow from that.

Outside the decoder, two more shapes appear. Cross-attention, where the keys and values come from another
sequence and are computed once per request, is in the Whisper decoder (`internal/runtime/whisper`) and the
`internal/clef` head. Fully bidirectional attention with no KV cache is the EmbeddingGemma 2 encoder
(`embeddinggemma2`), whose windowed layers use a symmetric window. No family uses a strided-sparse or a
global-token mask.

### One decode step

Each generated token runs the whole stack once.

```mermaid
flowchart TB
  TOK["tokenizer · byte-level BPE / SentencePiece<br/>(ids exact vs Hugging Face)"] --> EMB["token embedding<br/>(+ embed scale · learned positions · Gemma 4 per-layer embeddings)"]
  IMG["image (serve --vision)<br/>tower in internal/vision → projector in multimodal"] -. "spliced in at the image placeholders" .-> EMB
  EMB --> BLK
  subgraph BLK["decoder block × N  (Architecture descriptor, per layer)"]
    direction TB
    N1["norm · RMSNorm or LayerNorm<br/>pre · sandwich · parallel · post-only"] --> MIX["sequence mixer<br/>softmax attention: RoPE or NoPE · GQA · sliding window · QK-norm · sinks · output gate<br/>OR Gated DeltaNet · KDA · Mamba-2 · short conv (recurrent state)<br/>OR MLA (a cached latent; K/V rebuilt per step)"]
    MIX --> R1(("+ residual"))
    R1 --> N2["norm"] --> FFN["FFN · gated (SwiGLU · GeGLU) or not (GELU · ReLU²)<br/>OR MoE: router top-k + optional shared expert<br/>(experts resident, paged from the .giw, or streamed to VRAM)"]
    FFN --> R2(("+ residual"))
  end
  BLK --> FN["final norm"] --> HEAD["LM head · tied or separate<br/>final softcap · logit scale"]
  HEAD --> LOG["logits · [vocab]"]
  LOG --> PROC["SamplingParams.LogitProcessor<br/>(constrain: grammar mask)"]
  PROC --> SMP["sampler · greedy · temperature · top-k · top-p · min-p<br/>repeat · presence · frequency penalties · logit bias · seed"]
  SMP --> NXT["next token id"]
  NXT -. "append to the cache, feed back" .-> EMB
  SPEC["speculative decoding (opt-in)<br/>draft K tokens → one batched verify → keep the agreeing prefix"] -. "wraps the loop" .-> BLK
```

### Prefill

The prompt runs through the same layers to fill the cache. Only the last position's logits are
computed.

**On the CPU.** `prefillLogits` runs the prompt as one batched `M=K` pass (`forwardLayersN`) when the
family uses the generic loop and no compute-time adapter is bound. Otherwise it runs token by token.

The matmuls give the same result at every `M` (§2). **The attention does not.** From 512 prompt
tokens (`fastAttnMinPrompt`), the CPU uses f32 prompt attention by default (since 2026-08-31),
whereas decode accumulates in f64. This has two consequences:
- A long prompt's K/V is not bit-identical to feeding it one token at a time (cosine ≈ 0.9976 at
  dense 1.5B).
- A session that prefills in two chunks can differ from a one-shot prefill.

To get the exact path back, use `--cpu-exact-prefill` (CPU only) or `--exact-prefill` (every
backend). Speculative verify always uses the exact path.

**On a resident backend.** `residentPrefillSeed` hands a suffix of 8 or more tokens to the backend's
batched prefill (`ResidentPrefillSubsystem.PrefillLast`) when no adapter is bound, or when the backend's pass applies the bound
one (`Caps.PrefillAppliesAdapter`: Metal, on dense models). A shorter suffix runs token by token. Each backend's floor for its fast
prefill kernels is in §3.

`Model.PrefillPath()` states at load which path this model will take, and why. serve prints it in
its banner, so a slow path is visible before the first request rather than discovered under load.

### Sampling and constraints

`SamplingParams` (`internal/runtime/sampling/sampler.go`) is the per-request policy. It covers:
- temperature (0 is greedy), top-k, top-p and min-p;
- the seed;
- repeat, presence and frequency penalties over a window;
- logit bias;
- logprobs;
- extra stop ids.

A temperature-only draw is Gumbel-max over a Philox stream. That is what lets a GPU backend sample on
the device and still agree with the CPU. Greedy, top-K and Gumbel sampling each have an optional
device path. A device path is taken only when a predicate (`ArgmaxEquivalent`, `TopKEligible`,
`SampleEligible`) says the result is the same.

**Constrained decoding** is the `SamplingParams.LogitProcessor` hook: a function that edits each
step's logits after the forward and before the sampler. A disallowed token, an early EOS included,
is therefore unreachable at any model size. `constrain` supplies the hook: a streaming JSON grammar
compiled from a JSON Schema or a Go struct. It can be applied two ways:
- at every step (`Masker`);
- only from the moment the model opens a tool call until the call is complete (`LazyMasker`, with
  `LogitProcessorGate`). Prose around the call then stays free.

serve uses it for `response_format` and for tool calls: a forced tool, or the union of the declared
tools.

### Speculative decoding

A drafter proposes K tokens, and the target scores all K in one batched forward. On the CPU that is
`forwardN`, always with exact attention; on a GPU it is the resident `ForwardN` (§3). The longest
prefix the target agrees with is emitted.

| drafter | how it drafts | where | backends | output |
|---|---|---|---|---|
| n-gram | copies a span that already occurs in the context; the draft depth adapts each round (`AdaptiveDepth`) | chat and serve, `--spec ngram` | CPU and all three resident backends. It declines on a backend whose batched verify is no cheaper than plain decode (`thetaFor`) | greedy: identical to plain decode. Sampled: the target's own distribution (`TestSpecStepLossless`) |
| grammar-fused | a router (`RouterDrafter`) between n-gram and the grammar's forced bytes (`GrammarDrafter`), verified under the same mask | serve, automatically, for a greedy constrained request | as n-gram | greedy only |
| draft model | a smaller model with the same vocabulary | chat, `--draft` | CPU, or verified on the resident target | greedy only |
| DFlash block drafter | a pretrained drafter that reads the target's hidden states and proposes a whole block | serve, `--drafter` | CUDA | greedy only |

Speculation is refused where it could not be exact:
- recurrent families and sliding-window rings (`specRollbackSafe`);
- any other `LogitProcessor`;
- configurations whose decode and verify would run different kernels (`SpecDecodeConflict`).

When a loaded model can never use the speculation asked for, serve and chat say so at startup, with the reason
(`Model.NgramSpecDecline`, `Model.DraftSpecDecline`).

A DSpark drafter (`internal/runtime/blockdraft/dspark.go`) is in the tree with no caller. Two drafter heads were removed
because they did not pay, and their records stay:
- EAGLE-3 on 2026-09-24 (`be9aeea8`; `docs/spec/05-eagle3-head.md`);
- the MTP head adapter on 2026-09-25 (`1869c724`; `docs/spec/09-mtp-heads.md`, whose Gate 1 section
  says how to restore it).

### Multimodal

Vision in, text out, and on serve only (`--vision`).

- **Towers** live in `internal/vision` (moved from aikit, Track AX): SigLIP for Gemma 3, Gemma 4's own ViT, the
  dynamic-resolution ViT for Qwen2.5-VL, the Qwen3.5+ tower, and GLM-OCR's own tower.
- **`multimodal`** holds the goinfer side: projectors, image-token blocks, preprocessing, and image
  hashing.
- **Splicing.** The image's embeddings go into the prompt at its placeholder tokens (`GenerateVL`,
  `GenerateQwenVL` with m-RoPE positions, `GenerateGemma4VL`). The text decoder is unchanged.
- **Qwen3-VL** loads as a text-only decoder, and a `mistral3` checkpoint's tower is ignored.
- **Where towers run.** Each backend's resident towers are its own, registered through `vision.RegisterResident` and
  `vision.RegisterQwenResident`: on CUDA, `backend/cuda/vision_register.go` with `backend/cuda/internal/towers/` (`tower_base.go`, `siglip_vision.go`,
  `qwen25_vision.go`, `grid_vision.go` and `gemma4_vision.go`); on Metal, `backend/metal/internal/towers/` (`vl_towers.go`, `grid_vision.go` and
  `gemma4_vision.go`); SigLIP on WebGPU. aikit's own GPU towers are not imported. The other towers run on the CPU.
- **Where the decode runs after the image.** Resident for Gemma 3, Qwen2.5-VL and Gemma 4 26B/31B (the CPU's
  image-block prefill is uploaded with `UploadKV`; CUDA also prefills the image resident), and for GLM-OCR on CUDA.
  **Not resident:** Qwen3.5+ (a recurrent family refuses every resident branch), Gemma 4 E2B/E4B, and GLM-OCR off CUDA.
  The per-family, per-backend table, with what was run and what was only read, is in
  [`multimodal.md`](multimodal.md)'s status block and `docs/measurements/multimodal-audit-2026-10-02.md`.
- **Hashing.** Each image is hashed (FNV-64a of its bytes), so resident prefix reuse survives an
  image turn.

### LoRA

PEFT adapters apply two ways:

- **Merged at load** (`Options.LoRA`; `--lora` in chat and serve, and per model in serve). The
  adapter is added into the f32 weights before quantization, so decode costs nothing extra.
  Safetensors bases only.
- **Applied at compute time, several per model** (`Model.LoadAdapter`, `Session.UseAdapter`;
  serve's `--adapter serveName=base=dir`). One base is shared, and each request picks its adapter.
  - Bases: generic-loop, dense, gated-MLP safetensors models only.
  - The CPU runs prefill and verify at `M=1` while an adapter is bound.
  - All three GPU backends implement `SetAdapter`.

## 2. Load + memory paths

The same resident weights can be reached several ways. They differ in where the bytes come from and
how much RAM they cost. The forward pass afterwards is identical, and the precision is fixed at
load.

```mermaid
flowchart TB
  subgraph SRC["where the model comes from"]
    direction TB
    BAKED["baked into goinfer-chat<br/>release builds: -tags prequant, an int8int8 .giw"]
    FILE["--model x.gguf · x.giw · a safetensors dir"]
    REF["--model hf:owner/repo · demo:&lt;tier&gt;<br/>fetched by pull, sha256-checked"]
  end
  REF --> FILE
  FILE --> ML["internal/runtime/modelload.Load"]
  ML -- ".gguf, default on darwin and Linux" --> SIDE["sidecar &lt;base&gt;.&lt;quant&gt;.&lt;target&gt;.v&lt;N&gt;.giw<br/>StreamTranscodeGGUF, one layer at a time<br/>self-checked, then renamed into place"]
  SIDE --> MAP["mapGIW → loadSerializedWeights<br/>int4 / int8 payloads and their scales ALIASED from the mapping"]
  ML -- ".giw" --> MAP
  BAKED --> MAP
  ML -- ".gguf with -direct-load, other OSes" --> DIRECT["OpenGGUFMmap → dequant → requant<br/>per layer, in parallel · under the swap guard"]
  ML -- "safetensors dir" --> ST["mmap → quantize tensor by tensor<br/>(+ merged LoRA)"]
  MAP --> W["weights · linalg.WeightMat<br/>int4 (W4A8, default) · int8int8 (W8A8) · int8 · int4mix · f32"]
  DIRECT --> W
  ST --> W
  GUARD["fit guard, inside decoder.Load<br/>pins the context to what fits, or FitDeclineError"] -. "sizes" .-> W
  W --> CPUK["CPU forward<br/>integer SIMD kernels"]
  W --> RESD["OR resident on a GPU (§3)"]
  W --> PAGE["OR --stream-weights<br/>experts or layers paged from the .giw mapping"]
```

### Sources

- **Baked into the binary.** The release `goinfer-chat` builds carry a model in their own image, in
  two tiers: Qwen2.5-Coder 0.5B and 1.5B, sha256-pinned in `.github/workflows/release-assets.yml`.
  - `demo/chat/build-embed.sh` prequantizes the model to a `.giw` (int8int8, canonical layout) and
    builds with `-tags prequant`.
  - `-tags embed` is the alternative: it bakes in the raw GGUF and quantizes at launch.
  - Chat only.
- **`--model`** takes any of:
  - a `.gguf`;
  - a `.giw`;
  - a Hugging Face safetensors directory: bf16, f16 or f32, or a GPTQ, AWQ or FP8 checkpoint, which
    is dequantized and requantized to `--quant`;
  - a reference, `hf:owner/repo[:quant|:file.gguf]` or `demo:<tier>`. `pull` downloads it into a
    cache on first use, checking every file's sha256.

### One load path: `internal/runtime/modelload`

serve, chat and `fit` all load through `modelload`. They used to do it three ways, and the copies
drifted: serve alone retried a fit decline with streaming, and `fit` could not resolve `hf:`
references. `modelload.Load` runs these steps:

1. It resolves a reference.
2. It decides what to load. A `.gguf` becomes its sidecar `.giw` (below), unless the platform or
   `-direct-load` says otherwise — `--embed-int4` bakes into its own sidecar cache key rather than
   forcing a direct load. `--stream-weights` always needs the `.giw`. Where the sidecar has to be
   built, the checks the `.giw` load makes run first on the `.gguf`'s header
   (`decoder.PreflightSidecarLoad`: KV and scratch against available memory, and a CPU MoE's
   working-set floor), so a load those checks refuse is refused before the file is written; a CPU
   load whose mapped weights are larger than available memory says so and goes on. The header's
   working-set rate is an upper bound of the one the load computes on the file, so a MoE close
   under the floor can still be refused after the write, as can a GPU load that falls back to the
   CPU, a safetensors directory (not checked first), and a load whose available memory falls
   during the build. The build then runs under the swap guard (`swapguard.StartBuild`), and a trip
   cancels it.
3. It loads the tokenizer, from the `.giw`'s metadata half, the GGUF itself, or `tokenizer.json`.
4. It calls `decoder.Load`. A direct `.gguf` build and a `.giw` load, streamed or not, run under the swap guard
   (`internal/guard/swapguard`); a streamed `.gguf` and a safetensors directory loaded directly do not. If swap
   grows past `GOINFER_SWAP_GUARD` (512 MB by default), the load aborts (between layers, during a
   `.giw`'s CRC pass, or inside the CUDA resident build) with an error that names the priced memory
   terms.
5. If the fit guard declines a dense model's direct load (`FitDeclineError.DenseStreamable`), it
   retries once with weight streaming. `--fit=off` disables the retry.
6. It refuses an explicit `--quant` that a prequantized `.giw` cannot honour (`CheckGiwQuantMatch`).

A few loads stay outside it: the baked-in model, chat's `--draft` model, serve's `--embed-model` and
`--drafter`, and `cmd/prequant`. The baked-in load prints that the swap guard is not armed for it.
`fit` resolves through `modelload` and then loads by itself,
through a fresh sidecar that chat or serve already built, when one exists. It never transcodes: its
cpu line for a `.gguf` with no sidecar is `decoder.PreflightSidecarLoad`'s answer, the load a
default `--model` makes, and `fit -direct-load` prices the direct build instead.

### `.giw`: prequantized, mapped, aliased

A `.giw` is goinfer's prequantized bundle. It has two layers:
- **The frame** (`internal/runtime/giw`) holds a serialized weight blob plus a metadata-only GGUF that
  carries the tokenizer and config.
- **The weight blob** (`decoder/serialize.go`) is written as format version 12, or 14 for the Metal
  target. Readers accept 3 through 14.

The weight blob is mapped read-only, and parts of it are **aliased** straight out of the mapping: the
int4/int8 payloads, plus their scales (f32 scales since v12, f16 since v14). Nothing is
decompressed, nothing is dequantized and requantized, and nothing is copied to the heap. Only norms
and biases are copied. On darwin the mapping is `MAP_SHARED`, and Metal can wrap the aliased pages
as device buffers without a copy (S6, §3).

**Why it is the headline.** The RAM win scales with model size. It is what lets one program ship
with a model inside it, in two tiers. It is also what makes a bigger-than-RAM model runnable at all,
because `--stream-weights` pages from the same mapping. The v0.5.0-era measurement that established
it is kept as the record (Qwen2.5-Coder-0.5B, M1 Pro, prequant int8; current numbers are in
`benchmarks.md` §A):

| metric | embedded GGUF | prequant `.giw` | win |
|---|---|---|---|
| cold start | 2.30 s | 0.48 s | ~5× |
| resident heap (`phys_footprint`) | 772 MB | 78 MB | ~10× |
| binary size | 475 MB | 617 MB | +30% |

The 1.5B tier had about 3× the weights and nearly the same resident heap (77 → 87 MB), because the
weights are mapped from the image rather than copied to the heap.

**Where `.giw` files come from.**
- **`cmd/prequant`** builds one from a GGUF or a safetensors checkpoint.
- **The sidecar.** A `.gguf` given to chat or serve is transcoded **once** to a sidecar beside it,
  named `<base>.<quant>.<target>.v<N>.giw` (N is the weights format version, so builds at different formats keep separate sidecars).
  - It is the default on darwin (since 2026-09-22) and Linux (since 2026-09-24).
    [measurements/cpu-giw-vs-direct-2026-09-24.md](measurements/cpu-giw-vs-direct-2026-09-24.md)
    found no CPU decode cost, and a load that maps in about 0.01 s instead of requantizing for
    5–16 s.
  - `StreamTranscodeGGUF` writes the sidecar one layer at a time, so a model never has to fit in RAM
    to be prequantized. The result is checked by loading it, then renamed into place.
  - The target in the name is the weight layout (`GIWTargetForBackend`: `canonical`, `cpu-arm64`,
    `cpu-amd64`, `metal`, `cuda`, `webgpu`). A backend that needs a layout the file does not carry
    fails at load.
  - `-direct-load` (or `GOINFER_GGUF_DIRECT`) loads the `.gguf` into the heap instead, as other
    platforms always do.

**Validation** returns a typed `*SerializeError`, never a panic. It checks:
- magic and version range;
- the CRC, verified once per file and remembered in a `<file>.giw.verified` marker
  (`GOINFER_GIW_VERIFY=always` rechecks);
- config and layer count;
- truncation;
- the quant tag against the tensor kinds;
- shapes.

What follows depends on the source:
- A stale or broken **sidecar** fails its freshness check and is rebuilt.
- A **baked-in** bundle, or a `.giw` named with `--model`, refuses to start and says to rebuild it.

This page used to promise an automatic fallback to the GGUF path; that fallback was never built.

### Quantization and the CPU kernels

**The default is `int4`.** `--quant` defaults to `int4` in chat, serve and `fit`. That is W4A8: int4
weights, int8 activations. The embedding and LM head are relaxed to int4 too by default on a model under 1B parameters
(`--embed-int4`; from 1B up the default keeps them at int8, `decoder.EmbedInt4For` — pass `--embed-int4=false` for the W8A8
pin at any size). The
alternatives:
- `int8int8` (W8A8), where accuracy matters more than RAM;
- `int8` (weight-only);
- `int4mix`: the FFN at int4, attention and the router at int8 (GGUF sources only);
- `f32`, the reference.

A bare `decoder.Options{}` means f32. [quantization.md](quantization.md) has the numbers and caveats.

**A `.giw` carries its quant.** On the sidecar path, `--quant` chooses which sidecar is built. An
explicit `--quant` that disagrees with a `.giw` you named is refused rather than silently ignored.
Metal's resident build runs every quantized weight as int4, because it has no int8 GEMV kernel.

**The CPU kernels** are integer SIMD in `aikit/linalg`, written in hand-written assembly: NEON and
SDOT on arm64, AVX-512 VNNI or AVX2 on amd64. `decoder/weightmat.go` dispatches each
`linalg.WeightMat` by its precision:
- `MatmulBTW4A8Into` (int4);
- `MatmulBTW8A8Into` (int8int8);
- `MatmulBTQ8Into` (int8);
- `MatmulBT` (f32);
- the `…Batch` forms, for fused QKV and gate/up projections.

int4 weights are repacked for the host: row4 on arm64, split-half on amd64. The `M=1` and `M>1`
kernels are bit-identical, so a matmul gives the same answer in decode and in prefill.

### The KV cache

`KVCache` holds, per layer, whatever that layer's mixer needs (§1). On the CPU:
- K/V is f32, or int8 with `--kv i8`: one scale per position and KV head, stored as f32. int8 is
  only for generic-loop, non-MoE families.
- A sliding-window layer keeps a ring the size of its window.

A resident backend keeps its own cache on the device, laid out its own way: CUDA and Metal as a pool of
64-row blocks behind a table per KV slot (below), WebGPU as one fixed reservation per KV slot
(`--kv-sessions`):

| | K/V precision | MLA | sliding-window layers | context when not pinned |
|---|---|---|---|---|
| CPU | f32, or int8 (`--kv i8`) | the latent | a ring the size of the window | the model's maximum, unless the fit guard lowers it; allocated per request |
| CUDA | f16 by default for dense llama, mistral, qwen2, qwen3 and phi3, for Phi-3-mini-4k with its window and for Inkling-2-Mini (`--kv f32` for exact; `docs/kv-precision-matrix.md` has every family); f32 for the other sliding-window models | one latent buffer | the window plus 512 positions, compacted as the sequence grows (`backend/cuda/kvwindow.go`; `--windowed-kv=false` for the whole context) | the largest that fits, up to 16384 and never under 4096 |
| Metal | f16, or int8 (`--kv i8`); padded to 8 positions | not resident | the whole context, masked | the largest that fits beside the weights and its slots, up to 16384 and never under 4096 (`-ctx` up to 32768) |
| WebGPU | f32, f16 or int8 (`--kv`) | resident | the whole context, masked | a ceiling of 16k / 32k / 64k by precision |

`--ctx` pins the resident context, and `--fit=off` keeps the flat 4096. A paged-MoE load keeps
4096 on Metal, so that the expert cache gets the memory.

**The KV manager** (`internal/runtime/kvmgr`, wired in `internal/runtime/residency/reuse.go`) owns what the resident
slots hold; the backends own the bytes. Per slot it keeps one sequence: its token ids, its image
spans, the adapter and KV precision it was built under, and which kernel class wrote each row. It
decides which slot a prompt takes and how many leading tokens it may skip (below, "Across the
backends").

- **Blocks.** A sequence is cut into logical blocks of 64 positions. While a backend stores KV per
  slot, block *i* of the sequence in slot *s* is rows *64i* to *64i + 63* of slot *s*
  (`decoder.KVSlotRow`), so nothing in a kernel or an allocation knows about blocks yet.
- **The index.** A sequence's full blocks are published when its generation completes, and under concurrent
  generation (MC3) already when its prompt's prefill ends, since decode writes only past the prompt. Each block gets a
  SHA-256 hash chained from the block before it and from a root (model, namespace, adapter, KV precision), covering
  its tokens, any image span that touches it, and the class of its rows. A block a generation wrote but did not
  finish is never published, and a pass that fell back from the batched kernels names no class.
- **Sharing by copy.** A prompt that another slot's published blocks hold more of than its own slot does copies
  them (`decoder.ResidentKVCopier`: rows `[start, end)` of every layer, from one slot to another) and prefills the
  rest:
  - the hit is whole blocks whose rows are the class the request's own cold prefill would write, so the reply is the
    reply a cold prefill gives;
  - it is cut back until the rest still runs on that class (`kvmgr.ClassMap.CapHit`);
  - a backend that cannot serve a range declines (`decoder.KVCopyDecline`) and the rows are prefilled.

  Metal and WebGPU copy within their slot buffers, CUDA through each slot's window view; the CPU's sessions copy
  through serve's session LRU (`decoder.Session.SharedHit`, `CopyPrefixFrom`).
- **Which slot.** A request takes another sequence's slot in place only when it keeps at least as much of it as it
  overwrites and gives up less than one block of it, or, on a model with sliding-window layers, less than the window
  group's rollback floor (448 rows, the task doc's §5.12). Otherwise it copies into an empty slot, else the least
  recently used one; a copy counts as a use of its source. A request that keeps the slot's whole first prompt is that
  conversation rolling back its own history, and continues in place whatever it gives up
  (`kvmgr.Slots.FirstPrompt`, `kvmgr.PickSlotFor`).
- **A prefix in flight.** A prompt's blocks are published when its whole prefill has finished. Under
  `decoder.Options.KVShareWait` a batched request that shares a long prefix with a prefill still running waits for it, once and
  before it takes a slot, and then copies as above (`internal/runtime/residency/sharewait.go:Host.AwaitPrefill` is the rule).
- **Sharing scope.** The namespace in the root keeps requests in different scopes apart. serve has one scope, and
  turns sharing off (`decoder.Options.KVShareOff`) under `--kv-share off` and when it answers the network without
  an API key; a request then reuses only its own conversation's rows. `docs/server.md` states the timing limit that
  remains.
- **Storage.** On CUDA and Metal a slot is its block table: KV lives in per-group pools of 64-row blocks
  (`backend/cuda/kvpool.go`, `backend/metal/kvpool.go`; the groups are `decoder.Architecture.KVGeometry`'s layer
  groups by row width and retention). Preamble blocks are shared by reference and copied on write, and one
  conversation can use the whole pool, so a single request's context is bounded by the pool, not by a slot. WebGPU keeps
  fixed slots.
- **Host memory (KV7), CUDA and Metal.** One budget, `--kv-host-bytes` (`decoder.Options.KVHostBytes`; by default a tenth of the
  machine's RAM, at most 8 GiB; the fit guard counts it), holds two things in host memory, each only while it is held:
  - *Prefix snapshots* (`decoder.kvSnapStore`): after a cold first prefill of 2,048 ids or more, the KV rows of the
    prompt's full blocks (and, for a recurrent model, its state at each snapshot point) are copied out, keyed like the
    index (namespace, model, adapter, KV precision). A later request that starts with the same ids restores them by device
    copy and prefills only the rest. They are prefill-class rows copied before any decode step, so the reply is the cold
    one. The least recently restored snapshot goes first, and a longer prompt of a held prefix replaces the shorter.
  - *Host demotion* (CUDA only: `backend/cuda/kvdemote.go`, off unless `--kv-host-bytes` names a budget, experimental): when the pool
    takes the blocks of an idle conversation, its rows are copied to host memory first and brought back when it returns,
    bit-identical. It is per slot, not a block-granular host pool, and it is not done for windowed KV or a recurrent model.
- **The sequence contract.** `kvmgr.SequenceState` is the live KV state of one sequence, in a CPU session or a resident slot:
  its tokens, root, image spans, kernel classes, whether it is recurrent and where its checkpoint is (`Checkpoint`), its
  floor, how much of a prefix is still physically servable (`ReusablePrefix`) and whether a cut-back is exact (`Truncate`).
  Prefix scoring, sharing and turn rewinding run on it, so CPU and resident KV share one set of rules.
- **Not yet.** A disk tier and a block-granular host pool (the rest of KV7), and host demotion on Metal. The plan is in
  the KV architecture task doc in the maintainer's notes.

### Fitting to the machine

Two mechanisms, easily confused:

**Where the decisions live.** Every memory decision is a pure function in `internal/runtime/mem`, which
takes its inputs as numbers and its machine state as data. `internal/runtime/mem/probe` is the one package that
reads the OS's account of memory. The decoder reads the checkpoint and the probe, then hands `mem` the
numbers. `TestDecisionCensus` holds the decisions to a committed golden, byte for byte.

**The fit guard** runs inside every `decoder.Load` (`decoder/fitguard.go`, deciding in `mem.SolveHost` and
`mem.SolveGIW`). It exists so that a load refuses instead of swapping. It prices a load against `WeightsMemFraction` (0.70) of available RAM:
- **a direct load**: the weights, KV at the model's maximum context, and the mapped source;
- **a `.giw` load**: only KV and scratch, since the weights are mapped.

In either case it pins the context to what fits, or returns a `*FitDeclineError`. Only
`GOINFER_NO_FIT_GUARD` turns it off.

**`--fit`** (on by default) lets two things you left unpinned grow to the machine:
- the resident context on CUDA and Metal, from 4096 toward 16384;
- modelload's automatic streaming retry.

`--fit=off` keeps the flat defaults.

**The planner** is `Model.Plan(backend, free, req)` (`decoder/fitplan.go`, deciding in
`mem.SolvePlacement`). For a backend and a memory budget it returns a placement (resident, expert-cached, weight-paged or decline) and the terms
it priced. The **`fit` subcommand** (`goinfer-chat fit <model>`) loads the model and prints that
placement for every backend compiled into the binary. `-measure` also times decode on the best one.

**Each memory quantity is computed in one place**, so the planner and the guards cannot disagree
([tasks/task-memory-accounting-2026-09.md](completed/task-memory-accounting-2026-09.md)):

- `Model.ResidentKVBytes(backend, ctx, f16, i8)`: the KV cache as that backend allocates it (the
  table above). Pinned against the real allocations on CUDA and Metal.
- `Model.ResidentHostCopyBytes`: the second copy of the weights that unified memory holds on Metal,
  less whatever is aliased from a `.giw`.
- `Model.ResidentNeedBytes`: weights at a slot count, plus that host copy, plus KV. Metal's guard
  calls it, and `Plan` builds the same number from the same pieces.
- `decoder.WeightsMemFraction`: the single 0.70.
- `RegisterMemoryProbe`: how a backend tells `Plan` and `fit` how much device memory is free.

serve also admits each request's KV and scratch before its prefill (`AdmitPrefillMemory`, deciding in
`mem.AdmitRequest`).

The plan's context cap and KV slot count size the backend's KV pools. `internal/runtime/kvmgr` manages that many
slots, and its block manager has no limit of its own. Planned (MM4, KV11): an arbiter in `internal/runtime/mem`
becomes the one budget for KV blocks, expert slots and the prefix cache, and kvmgr asks it for blocks.

### Running bigger than RAM

`--stream-weights`, in chat and serve. Instead of holding every weight resident, the model pages
weights on demand from the read-only `.giw` mapping, under a `--weight-cache` budget (0 means half
of available RAM). A `.gguf` is transcoded to its sidecar first; a baked-in chat model cannot be
streamed and says so. Streaming is bit-exact, because a fault re-reads the same bytes; the cost is
fault latency.

**MoE expert paging** (`ExpertPager`, `internal/runtime/paging/moepaging.go`) touches only the experts the router
picks. `--moe-pager` chooses between two modes:
- **`mmap`**, the Linux default: one LRU spans every layer. It issues `madvise` WILLNEED as the
  router chooses and DONTNEED on eviction.
- **`pool`**, the darwin default, where DONTNEED does nothing: experts are `pread` into owned
  buffers, with an LRU over slots.

A 35B-A3B runs in about 16–20 GB this way. A load whose predicted rate is under 2 tok/s is refused
without `--accept-slow`.

**Dense streaming** (`LayerPager`, `internal/runtime/paging/layerpaging.go`) keeps a window of layers. It prefetches
one layer ahead and drops what is behind, while the embedding and head stay resident. Own-forward
families are excluded.

Serve runs `--max-concurrent` generations of a streamed model at once. The budget then no longer caps the total: a layer or
expert released under another generation's read faults back uncounted, up to the whole `.giw` ([server.md](server.md), "Concurrent generations on a weight-streaming model").

## 3. The GPU backends

Three backends, each its own Go module (§6), each able to run the whole token forward on the device.
CUDA and Metal are cgo-free. WebGPU is the project's one cgo dependency.

### Registration and the runner seam

**Registration.** A backend module imports `decoder` and registers itself in `init()` with
`decoder.RegisterBackend("cuda" | "metal" | "webgpu", …)`. Some also register:
- a memory probe (CUDA, Metal);
- a resident vision tower (CUDA, WebGPU);
- an embeddings backend for `aikit/encoder` (WebGPU).

The dependency therefore points from the backend into the core, and no GPU library enters the root
module.

**Getting a backend into a binary.** A binary gets a backend by importing it.
`backend/{cuda,metal,webgpu}/cmd/{chat,serve}` each blank-import their own. The root `cmd/serve` and
`demo/chat` refuse to build with a backend tag.

At run time, `--backend` picks one by name. A name the binary was not built with falls back to
the CPU with a note. The default, `auto` (`decoder.AutoBackend`), picks the first compiled-in GPU
backend whose device answers, `cuda` then `metal`, and the CPU otherwise. Metal is picked on Apple
silicon only, and keeps a non-int4 model on the CPU rather than re-quantize it
(`autoMetalPrecision`). `--version` lists what is compiled in, and serve's
`--require-backend` exits instead of falling back.

**Two seams.** `decoder.Backend` (`decoder/backend.go`) is per matmul. The CPU implements it, and
WebGPU implements it on the device for its staged path (below).

`decoder.ResidentForward` (declared in `decoder/resident` as `resident.Forward`, with the four subsystem contracts and the data their signatures carry, and aliased in `decoder/residentalias.go`) is the whole token, built by the backend's
`BuildResident`:

- `Forward(embedding, pos)` returns one token's logits and appends its K/V on the device.
- `ForwardN(embeddings, startPos)` returns K rows of logits: the speculative verify. It must be
  bit-identical to K `Forward` calls.
- `UploadKV` writes K/V computed on the CPU (an image prefill, say) into the device cache.
- `TruncateTo`, `Reset`, `Close`.

Everything optional is reached through four subsystem contracts, not by asking a resident which methods it has.

### The resident's contracts

The four contracts are in `decoder/resident_subsystems.go`:

- `ResidentDecodeSubsystem`: the single-token fast paths (argmax, top-K, device sampling, m-RoPE, KV-only), the
  device-chained greedy and sampled decode, and multi-sequence batched and ragged steps.
- `ResidentPrefillSubsystem`: batched, row-chunked and boundary-marked prefill, block and chunk scratch pricing,
  hidden-state and residual readout, and image, m-RoPE and span prefill.
- `ResidentKVSubsystem`: slot binding, the shared block pool, cross-slot copy, reuse queries, host snapshots and
  demotion, and recurrent checkpoints.
- `ResidentRuntimeSubsystem`: `ResidentCaps` (the context cap among them), cost spans, compute-time LoRA, the MoE
  expert cache, the speculative verify path and its guards, and the block drafter host.

A resident gets them to the decoder by implementing `decoder/residentalias.go:ResidentSubsystemProvider`, whose
`ResidentSubsystems()` returns four pre-built wrappers. Each backend pins that at compile time in its
`subsystems.go`, and each wrapper embeds `NoopResidentDecode`, `NoopResidentPrefill`, `NoopResidentKV` or
`NoopResidentRuntime`, so a capability the backend lacks answers false. The decoder asks `GreedyAvailable()` and the
like, then calls the method; it makes no type assertion on a resident. `SubsystemsOf` returns a provider's subsystems and
the no-op subsystems for anything else, so a resident that implements only `ResidentForward` runs on the plain path. The
exported capability types outside the four, each kept for a stated reason, and the inventory are in
[sub1-resident-interfaces.md](sub1-resident-interfaces.md).

### The model view and the layer walk

`decoder/backend_view.go:BackendModelView` is the read-only seam a resident builder and the placement code use to inspect
a loaded model, in place of the 200-odd methods on `*Model`; `Model.BackendView()` returns it. It carries the dimensions,
the per-family geometry (`MoE`, `MLA`, `Qwen35`, and so on), the norm, RoPE and softcap scalars, and the
`Weights`. Its per-layer half is `decoder/backend_view.go:ResidentLayerView` (head geometry, RoPE schedule, and the
family-specific weights). All three backends' resident builders read it, as do the fit and placement code in `decoder`.

The layer walk is `internal/runtime/program/walk.go:DecodeLayerWalk`. A layer's operation list (`Model.Program()`) goes in,
with the backend's name; the sublayers are partitioned, the backend's claim on each is checked, and a `LayerWalk` comes out:
the mixer kind, the attention walk and an `FFNWalk` carrying how each sublayer takes its input and joins the residual
stream. A backend that walks it follows the model's topology (pre-norm, sandwich, parallel, post-only) instead of
re-deriving it per family. Metal's decode FFN steps and CUDA's decode and prefill read it; WebGPU does not yet.

### Admission: which models run resident

At the end of every load, `withResidency` decides whether to build a resident runner. Since
`507cc06c`, it applies the same gates the published matrix does. They are one pure function of the
load's facts, `Admit` (`decoder/admit.go`), which applies them in this order:

1. **The load's backend and precision.**
   - The backend can build residents at all.
   - Native Q4_K has a resident kernel (CUDA and Metal).
   - `-backend auto` on Metal keeps a model on the CPU unless it is int4, q4k, or int8int8 that runs natively.
2. **Runner shape and precision policy** (`admitRunner`). The architecture must be one the
   uniform-layer runners can express.
   - An own-forward family passes only once it has been bridged. Gemma 4, gpt-oss and the DeltaNet
     hybrids have been; Llama 4 and LFM2 have not.
   - Granite-4.0-H needs `GOINFER_SSM_RESIDENT`.
   - Nemotron-H runs resident by default at int4 only.
3. **Per-32 activations**, on a backend that declares its features: only CUDA implements them.
4. **What the backend implements** (`residentGateReasons`).
   - Every `ResidentFeature` the architecture needs must be in the backend's declared set
     (`residentBackendFeatures`, in `decoder/features.go`). Features include QK-norm, sliding
     window, the softcaps, MoE, MLA, SSM, DeltaNet, KDA and sinks.
   - Then come the MoE router's capacity, per-layer geometry, and Gemma 4's MoE.
   - A decline names its gate: *"metal does not implement [kda mla], which this model needs"*.
5. **The backend's own build** (`BuildResident`) can still decline, above all for memory. It does so
   with a typed reason (`DeclineResident`), which becomes the model's `ResidentDecline()`. Any other
   error is a failure, not a decline.

`hardware-matrix.md` is generated from `decoder.ResidentEligible(arch, backend)`, which is steps 1
and 2 without a model. The page and the runtime therefore agree by construction. The page's
footnotes cover the two model-level differences: Nemotron-H's int4 policy, and WebGPU's Nemotron MoE
block.

**When admission declines.** The decline is recorded (`Model.ResidentDecline()`), and the model runs
on the CPU. On CUDA and Metal that means **all** of it: neither has a partial GPU path, because their
`decoder.Backend` matmuls are CPU calls. WebGPU alone keeps a **staged** path that runs individual
weight matmuls on the device. `Model.DecodePath()` and serve's banner say which of these is running.

### CUDA

The `backend/cuda/` module, built with `-tags cuda` and `CGO_ENABLED=0`.

- **No cgo, and no CUDA toolkit at run time.** The device layer is goinfer's own, `backend/cuda/internal/gpudev`. It reaches the
  driver through `eitamring/gocudrv`, which uses `purego` to `dlopen` `libcuda.so.1`. The kernels
  ship as prebuilt PTX modules embedded in the binary, and the driver JIT-compiles them. NVRTC is
  used only offline, to regenerate the PTX (`backend/cuda/build_ptx.sh`).
- **Prefill** is batched from 8 tokens for int4 projections. An int8int8 model takes the per-token
  path, and `PrefillPath` says so at load.
  - Two fast kernels, fused attention and a tensor-core int4 GEMM, switch on at **512** prompt tokens
    (`fastPrefillFloor`). They failed the fidelity gate at 256.
  - `GOINFER_CUDA_FAST_PREFILL=0` or `--exact-prefill` turns them off.
- **Decode** uses a flash-decode (split-K attention) lane from 2048 keys
  (`GOINFER_CUDA_FLASH_DECODE`). It is not bit-identical to the exact kernel, and it is off for
  expert-streamed models.
- **CUDA graphs** are opt-in (`GOINFER_CUDA_GRAPHS`). They are off for MLA, and admitted only on an
  exclusive-process or MPS GPU after a self-test.
- **MoE** runs fully resident, or with **C′ expert streaming** (`--moe-cache-experts`,
  `--moe-cache-slots`).
  - The experts stay in pinned host memory, and a VRAM slot cache is filled per token.
  - The copies overlap compute, and the result is bit-identical.
  - The slot count is found by search, because the driver rounds each allocation up to 2 MiB.
  - This is how a 26B-A4B MoE decodes on an 8 GB card.
- **Also resident:**
  - MLA;
  - the DeltaNet hybrids, for decode (their prefill runs per token);
  - Gemma 4, dense and MoE;
  - the SigLIP vision tower;
  - compute-time LoRA;
  - the DFlash block drafter, with its argmax on the device.
- **KV** is f16 by default for the dense families above (`--kv auto`), f32 for the rest or on `--kv f32`. Unless `--ctx` pins it, the context is the largest `Plan("cuda")` says fits, up to 16384
  and never under 4096 (4096 flat with `--fit=off`). Sliding-window layers hold their window plus 512 positions.

### Metal

The `backend/metal/` module, darwin only, with no build tag.

- **No cgo.** The Metal device layer (`backend/metal/internal/gpudev`) calls the Objective-C runtime through `purego`, and
  compiles the MSL kernels at run time. Every file is `//go:build darwin`, so a darwin build
  includes the backend without a tag.
- **Prefill** is batched f16-MMA from **64** tokens (`metalFastPrefillFloor`, lowered from 256 on
  2026-09-20). `GOINFER_METAL_FAST_PREFILL=0` or `--exact-prefill` turns it off. It is declined for
  per-layer geometry, Gemma 4's MoE, paged MoE and DeltaNet.
- **Verify:** `ForwardN` encodes the whole batch layer-major into one command buffer
  (`ForwardBatch`, since 2026-09-16). It falls back to one token at a time only for paged MoE.
- **MoE** runs resident, or with expert streaming for Gemma 4's MoE and the generic MoE families.
  A routed MoE whose experts do not fit resident streams them by default, its slot count sized from
  memory up to 64 a layer; `--moe-cache-experts=false` sends it to the CPU instead. Use
  `--moe-cache-slots` to choose the count, or `--moe-cache-experts` to stream a MoE that would fit.
- **Memory is unified**, so the guard counts what a discrete card would not.
  - It checks `ResidentNeedBytes("metal")` (weights, their host copy, and KV) against the smaller
    of 0.70 × RAM and what is available right now.
  - For a `.giw` load the host side is the mapping itself, so there is no host-copy term.
  - S6 goes further and wraps the mapped pages as the device buffers too, without a copy. It has
    been the default since 2026-09-24; `GOINFER_METAL_ALIAS=0` turns it off.
- **KV** is f16, or int8 with `--kv i8`, padded to 8 positions. Unless pinned, the context is the
  largest that fits beside the weights and the KV slots, up to 16384 and never under 4096; `-ctx`
  pins it, up to 32768.

### WebGPU

The `backend/webgpu/` module (`package webgpu`), built with `-tags gpu`, and cgo.

- **The one cgo dependency** is `oliverbestmann/webgpu`, a cgo binding over prebuilt wgpu-native
  libraries, which drive Vulkan, Metal or DX12. It replaced the unmaintained `cogentcore/webgpu` on
  2026-09-12 (`a16a537d`). Because it needs cgo, WebGPU is not in the release binaries.
- **The resident runner** is `webgpu.DecodeRunner`, with WGSL kernels.
  - WebGPU is the only backend that runs a Mamba-2 hybrid resident: Nemotron-H (`FeatSSM`),
    including Nemotron 3 Nano's MoE block.
  - It also runs MLA and the DeltaNet hybrids resident.
  - Its batched prefill covers plain dense W8A8 models only.
  - The verify runs K tokens in one submit.
- **KV** precision comes from `--kv`, and it sets the context ceiling: f32 16k, f16 32k, int8 64k
  (`WebGPUCtxCeiling`). f16 and int8 decline residency for Nemotron-H, the DeltaNet hybrids and MLA.
- **Also:** it runs the SigLIP tower resident, serves embeddings through `aikit/encoder`'s WebGPU
  backend, and is the only backend with a staged path.

### Across the backends

- **Resident prefix reuse.** The KV manager (§2, "The KV cache") remembers which token ids each KV
  slot holds: one conversation per slot. A request that shares a prefix with a slot's sequence
  prefills only the rest (`residentAcquireSlot`, then `residentPrefillSeed` from the reuse point), so
  a continuing agent loop pays for its new suffix only.
  - The match is on token ids, never text, and the last token is always recomputed.
  - A slot is forgotten on any generation that does not complete.
  - It is adapter-aware, and it survives image turns through the image hash.
  - On the recurrent families it covers an exact extension of what the slot holds, or the position of a
    state copy that was kept (the checkpoint, a CUDA snapshot).
  - A continuation keeps its slot. A prompt that shares only a short lead with a slot (a chat
    template's preamble) takes an empty slot, or the least recently used one.
  - Where a backend's long prompts run kernels that are not bit-identical to its short ones (CUDA
    from 512 tokens, in passes of 16 rows or more), a reused lead shorter than 64 tokens is dropped
    and the prompt is prefilled whole, so that one class of kernel writes it.
- **Context caps** differ per backend (the KV table in §2). `ResidentCaps.ContextCap` lets generation refuse
  or clamp a request before it starts, instead of failing after N tokens.
- **Performance numbers** (kernels, time to first token, decode) are in
  [benchmarks.md](benchmarks.md). CUDA rows are anchored to one NVIDIA driver version.

## 4. Serving

### goinfer-serve

The shape is decided ([positioning.md](positioning.md), [roadmap.md](roadmap.md)): **one generation
at a time per model** by default (`--max-concurrent` widens it to a few slots that share a paged KV
pool on CUDA and Metal), with no continuous batching. goinfer's niche is one
user on consumer hardware.

- **Models.** `--model` repeats, as `name=path` plus per-model overrides: `quant`, `lora`, `kv`,
  `ctx`, `stream`, `weight-cache`, `embed-int4`.
  - Requests route on the `model` field, and different models generate in parallel.
  - Models load and unload at run time, through the admin surface or the web UI.
  - The backend is process-wide.
- **A request's path**, in order:
  1. auth (`--api-key`);
  2. the halt gate: a halt, or a swap-guard trip, answers 503;
  3. the in-flight cap (`--max-inflight`);
  4. the body-size cap;
  5. the model's bounded queue (`--max-queue`). When it is full, the answer is 429 with
     `Retry-After`, or 529 on the Anthropic route;
  6. a FIFO admission that grants one generation at a time (`--max-concurrent` widens it). The queue bound, the
     admission order and the session placement below are decisions in `internal/runtime/scheduler`
     ([doc.go](../internal/runtime/scheduler/doc.go), [design notes](code-notes/internal-scheduler.md)), which imports only the
     standard library and is replayed against recorded traces by `TestSchedCensus_admission` and `TestSchedCensus_placement`;
  7. `AdmitPrefillMemory`;
  8. generation.
- **Prefix reuse** depends on where the model runs.
  - **On the CPU**, each model keeps an LRU of `decoder.Session`s, keyed by prompt prefix
    (`--kv-sessions`), so an agent loop that resends a growing conversation prefills only what is
    new. `--session-dir` keeps sessions across restarts, and `--kv-idle-demote` moves idle ones to
    disk snapshots. Snapshots refuse recurrent and MLA caches.
  - **A resident model** skips the sessions and takes the stateless path, because its KV lives on
    the device. The resident cache's own prefix reuse (§3) serves the most recent conversation — on Metal, CUDA and
    WebGPU, one per GPU KV slot (`--kv-sessions`, MC1 of `docs/tasks/parked/task-concurrency-2026-09.md`), bound per generation by
    `residentAcquire`.
  - **A compute-time adapter** routes a request through the session path whatever the backend.
- **One generation core.** `/v1/chat/completions`, `/v1/responses` and `/v1/messages` differ only in
  wire format. They share one generation path (`loadedModel.drive`) and one tool-call turn
  (`runToolTurn`, `internal/app/serveapp/tool_turn.go`): generate, parse the calls with the family's
  parser, then reconcile.
  - Prose before a tool call streams as the model writes it, wherever the family's call opener
    makes that safe (`chat.Template.ToolCallOpener`: ChatML, Mellum2, Gemma 4). It goes through
    `chat.ProseStreamer`.
  - An SSE comment frame every 10 s covers the silence inside a call.
- **Jobs and batches** ([tasks/task-work-queue-2026-09.md](tasks/task-work-queue-2026-09.md)).
  - `/v1/jobs` runs a generation detached from the request, with its own event stream. It is
    journalled to `--job-dir` when that is set.
  - OpenAI's `/v1/files` and `/v1/batches`, and Anthropic's `/v1/messages/batches`, sit on the
    same job store.
  - They go through the same per-model queue, so they leave the serving shape unchanged.
- **Control** is separate from inference. `/admin/*` covers:
  - loading and unloading models;
  - listing and cancelling generations;
  - halt and resume;
  - status.

  It is on the TCP listener only with `--allow-admin`, which requires `--api-key`. With
  `--admin-socket` it is on a mode-0600 Unix socket instead, never both. The same binary is the
  client (`goinfer-serve status | ls | cancel | halt | resume`). A halt can also come from
  `--halt-file` or SIGUSR1/SIGUSR2 ([tasks/task-halt-2026-09.md](tasks/task-halt-2026-09.md)).
- **Also:**
  - `/v1/embeddings` serves an `aikit/encoder` model (`--embed-model`), or uses a causal decoder as
    an embedder.
  - `--web` adds a browser UI that can also fetch and load models.
  - `goinfer-serve check` drives a running server through each feature and prints a verdict per
    feature (`internal/guard/servecheck`).

| surface | routes |
|---|---|
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`, `/v1/files`, `/v1/batches` |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens`, `/v1/messages/batches` |
| goinfer | `/v1/jobs`, `/health`, the web UI, `/admin/*` |

[server.md](server.md) documents each route.

### goinfer-chat

A single-user REPL with no daemon. Optionally, the model is baked into the binary (§2).
- **Generation.** Each turn generates from the whole conversation, because the REPL keeps no
  `Session`. On the CPU, every turn therefore prefills it again.
- **Subcommands:** `pull`, `fit`, `models`, `version`.
- **Shared with serve:** the load path and its flags (`internal/app/loadflags`), templates, constrained
  decoding (`--schema`), and speculative decoding (`--spec ngram`; `--draft` is chat's own).
- **Serve-only flags** are refused, with a pointer to `goinfer-serve`.

## 5. Configuration

A setting lives in one of three layers, and there is a rule about which one:

**`decoder.Options`** is the load-time API. It covers the backend, quant, KV precision, context,
LoRA, streaming and its budget, MoE caching, exact prefill, and knob overrides. Its field set is
Hard-tier in [api-tiers.md](api-tiers.md). It must also stay comparable, which a CI apidiff gate
checks. A map, slice or func field therefore goes behind a pointer, as `Knobs *Knobs` does.

**Flags** are the apps' spelling of `Options`. The model-loading ones (`--backend`, `--quant`, `--kv`, `--ctx`,
`--stream-weights`, `--moe-cache-experts`, `--fit`, …) are registered once, in `internal/app/loadflags`, for both
binaries, which build their `Options` from its `Options()`. They used to be registered twice, and chat fell behind:
it had no `--ctx`, `--stream-weights` or MoE cache flags. Serve layers its per-model overrides on top.

**Knobs** are operator switches. Most are rollbacks for a default-on fast path; a few are tuning
(`GOINFER_CUDA_FAST_PREFILL`, `GOINFER_METAL_FAST_PREFILL_FLOOR`, `GOINFER_MOE_CACHE_SLOTS`, …).
- Each is read **once per model, at load**, into a snapshot (`decoder/knobs.go`).
- `Options.Knobs` overrides the environment for that model.
- Backends read knobs through `Model.Knob(name)`, which panics on an unregistered name.
- In test builds, a tripwire panics if a test changes a knob's variable after loading a model. Use
  `SetKnobForTest` instead.

Knobs used to be read from the environment on every forward. Changing the environment then changed a
model already loaded, and two models in one process could not differ.

**No new production environment reads.** `testdata/env_reads.txt` lists every `GOINFER_*` variable
that production code reads. Each entry is annotated:
- `startup`: read once per process, with the reason;
- `diagnostic`: with the doc that owns it.

`TestEnvVars_docAndCodeAgree` fails on a read the list does not name, and the list only shrinks. A
new operator choice is an `Options` field, and a new diagnostic is a test hook
([env-vars.md § Policy](env-vars.md); record: [completed/task-env-config-2026-09.md](completed/task-env-config-2026-09.md)). [env-vars.md](env-vars.md)
documents every variable, and its operator-facing rows are Hard-tier contract.

## 6. Modules, packages, and where cgo is quarantined

goinfer is the LLM runtime. `aikit`, a separate repository, holds the rest: the tensor kernels, file
parsers, memory mapping, embedding models and vision towers. Everything in the default build is pure
Go with `CGO_ENABLED=0`. The root module's `go.mod` requires only `aikit` and `golang.org/x/text`,
and, since the M-19 split, none of the backend modules.

```mermaid
flowchart TB
  subgraph ROOT["github.com/townsendmerino/goinfer  (pure Go, CGO_ENABLED=0)"]
    direction TB
    APPS["goinfer-chat · goinfer-serve  (demo/chat, cmd/serve → internal/app/chatapp, internal/app/serveapp)<br/>internal/app/{loadflags,fitcmd,pullcmd} · internal/runtime/{modelload,prequant,giw} · internal/guard/{servecheck,swapguard}<br/>cmd/prequant · cmd/gate · apps/examples/embed"]
    DEC["decoder<br/>families · forward · quantized weights · KV cache · samplers<br/>speculative · LoRA · loaders · paging · fit · residency seam"]
    TKN["tokenizer"]
    CHT["chat<br/>templates · tool calling"]
    CON["constrain<br/>logit-mask grammars"]
    MM["multimodal<br/>projectors · preprocessing · image hash"]
    PULL["pull<br/>hf: / demo: references"]
    APPS --> DEC
    APPS --> CHT
    APPS --> CON
    APPS --> MM
    APPS --> PULL
    APPS --> TKN
    DEC --> CON
    CHT --> TKN
  end
  subgraph AIKIT["github.com/townsendmerino/aikit  (pure Go)"]
    AK["embed · linalg · mmap · encoder · vision"]
  end
  subgraph GPUDEV["goinfer backend/{cuda,metal}/internal/gpudev  (cgo-free device layer)"]
    AG["CUDA via gocudrv (purego dlopen) · Metal via purego + Obj-C"]
  end
  subgraph CUDA["goinfer/backend/cuda  (-tags cuda · cgo-free)"]
    CU["resident runner · embedded PTX · C′ expert streaming<br/>cmd/chat · cmd/serve"]
  end
  subgraph METAL["goinfer/backend/metal  (darwin · cgo-free)"]
    MT["resident runner · MSL compiled at run time · expert streaming<br/>cmd/chat · cmd/serve"]
  end
  subgraph GPU["goinfer/backend/webgpu  (-tags gpu · the one cgo module)"]
    WG["oliverbestmann/webgpu → wgpu-native<br/>DecodeRunner · staged path · SSM residency<br/>cmd/chat · cmd/serve"]
  end
  DEC --> AK
  TKN --> AK
  MM --> AK
  APPS --> AK
  CU --> AG
  MT --> AG
  CUDA -. "registers into" .-> DEC
  METAL -. "registers into" .-> DEC
  GPU -. "registers into" .-> DEC
  GPU -. "and into aikit/encoder" .-> AK
```

The arrows into `decoder` are dashed because the dependency is **inverted**. Each backend imports
`decoder` and registers into it at init, so no GPU library enters the root module's graph.

CI proves this on every push (the *cleanliness guard* in `.github/workflows/ci.yml`). The guard
checks two things about the root:
- its compiled package set (`go list -deps ./...`);
- the module graph a consumer resolves (`go list -m all`).

Neither may mention a WebGPU binding, gocudrv, purego, `aikit/gpu`, or a goinfer backend module.

A browser/WASM backend (`GOOS=js` → `navigator.gpu`) is parked in [roadmap.md](roadmap.md) as a demo,
not a binding strategy.

### Modules

Seven Go modules live in the workspace (an eighth `go.mod`, `.github/actions/staticcheck`, pins the CI linter build).
Five are released together with tags, and two (`apps/sdktest` and `apps/site`) are never tagged. The backends are separate
modules so that their dependencies never enter a build that did not ask for them. `demo/agent` is separate so that the MCP SDK
stays out of the root's `go.mod`.

| Module | Contents | Requires beyond the root and `aikit` |
|---|---|---|
| `github.com/townsendmerino/goinfer` | everything in the Packages table below except the three backends | `golang.org/x/text` |
| `github.com/townsendmerino/goinfer/backend/webgpu` | the WebGPU backend (`-tags gpu`), `backend/webgpu/cmd/chat`, `backend/webgpu/cmd/serve` | `oliverbestmann/webgpu` (cgo) |
| `github.com/townsendmerino/goinfer/backend/cuda` | the CUDA backend (`-tags cuda`), `backend/cuda/cmd/chat`, `backend/cuda/cmd/serve` | `eitamring/gocudrv`, `ebitengine/purego` |
| `github.com/townsendmerino/goinfer/backend/metal` | the Metal backend (darwin), `backend/metal/cmd/chat`, `backend/metal/cmd/serve` | `ebitengine/purego`, `golang.org/x/sys` |
| `github.com/townsendmerino/goinfer/demo/agent` | a local RAG coding agent over MCP | the MCP Go SDK; `goinfer/backend/webgpu` for its WebGPU web build |
| `github.com/townsendmerino/goinfer/sdktest` | (`apps/sdktest`, never tagged) official OpenAI and Anthropic SDK tests against the in-process server | the OpenAI and Anthropic Go SDKs |
| `github.com/townsendmerino/goinfer/site` | (`apps/site`, never tagged) the website generator (`goinfer.dev`) | stdlib only |

**Four of the five tagged modules are the ones you build against**; `demo/agent` is a demo.
[api-tiers.md](api-tiers.md) lists all four tagged submodules as Experimental.

**`go.work` is gitignored, but needed for any cross-module change.** Without it, a submodule resolves
the root from the proxy at its last tag. CI builds throwaway workspaces, and `standalone-build.yml`
proves that every module builds without one at each tag.

**You normally name only the root**, because the root alone is all a pure-Go build needs.
`go get github.com/townsendmerino/goinfer` brings no backend, so a `-tags cuda` build needs the cuda
module named explicitly. Name a backend module to build against it, or to pin, vendor or audit it:

```bash
go get github.com/townsendmerino/goinfer/backend/cuda@latest
```

**Releases tag all five modules together.** [RELEASING.md](../RELEASING.md) is the authority: tag the
root, then point each submodule at that tag and tag it. Submodule tags carry the module path as a
prefix (`backend/cuda/vX.Y.Z`, `backend/webgpu/vX.Y.Z`, `backend/metal/vX.Y.Z`, `demo/agent/vX.Y.Z`), which is how the module
proxy resolves a submodule. Bare `vX.Y.Z` tags are the root's. The
[releases page](https://github.com/townsendmerino/goinfer/releases) has what is current.

### Binaries

| binary | main package | notes |
|---|---|---|
| `goinfer-chat` | `demo/chat` (CPU only); `backend/cuda/cmd/chat`, `backend/metal/cmd/chat`, `backend/webgpu/cmd/chat` | the release builds darwin from `backend/metal/cmd/chat`, Linux from `backend/cuda/cmd/chat` and Windows from `demo/chat`, all `CGO_ENABLED=0`, plus the baked-in-model builds (§2) |
| `goinfer-serve` | `cmd/serve` (CPU only); `backend/cuda/cmd/serve`, `backend/metal/cmd/serve`, `backend/webgpu/cmd/serve` | the same split |
| `prequant` | `cmd/prequant` | builds `.giw` bundles |
| `gate` | `cmd/gate` | the gate runner over `go test -json`: `census`, `heavy`, `parity`, `composition`, `selector`, `gpu`, `mutation` |

`apps/examples/embed` is the smallest complete program that uses goinfer as a library.

### Packages

Which package imports which is the [generated appendix](#appendix-which-package-imports-which) at the end of this
file, held against the tree by `TestLayout_arrows` and against this file by `TestArchitecture_importAppendix`.

| Package | Purpose |
|---|---|
| `decoder` | the forward pass for every family; weights (f32 / bf16 / f16, int8 / int4, GPTQ / AWQ / FP8) from safetensors, GGUF or `.giw`; the KV cache and recurrent state; samplers; speculative decoding; LoRA; weight and expert paging; the fit guard and planner; the backend and residency seams |
| `tokenizer` | byte-level BPE and SentencePiece byte-fallback, from `tokenizer.json` or a GGUF; ids exact against Hugging Face |
| `chat` | template detection and byte-exact renderers (`chatml`, `mellum2`, `gemma3`, `gemma4`, `harmony`, `llama3`, `mistral`, `ministral`); per-family tool calling — render, parse, and prose that is safe to stream |
| `constrain` | constrained decoding: a streaming JSON grammar compiled from JSON Schema or a Go struct, applied as a logit mask |
| `multimodal` | projectors, image-token blocks, preprocessing (Qwen dynamic resolution, Gemma 4), image hashing; the towers themselves are in `internal/vision` and `internal/audio`, and `SiglipTower` and `GlmOcrTower` expose two of them |
| `pull` | `hf:` and `demo:` references, and the curated sha256-pinned tiers |
| `internal/app/loadflags` | the model-loading flags both binaries register, and the `decoder.Options` they build (§5) |
| `internal/runtime/modelload` | the one load path (§2) |
| `internal/runtime/prequant`, `internal/runtime/giw` | building `.giw` bundles and the sidecar cache; the bundle frame |
| `engine` | what the serving shell asks of a model (Experimental): the `Engine` interface, its `Request` and `Report`, and `Local`, the engine a loaded model generates on in this process; it imports `decoder` and never the shell |
| `engine/enginetest` | fakes for code that runs on an `engine.Engine` (Experimental): `Scripted`, fixed token ids and no report |
| `internal/runtime/scheduler` | serve's scheduling policy over plain values: the FIFO turn granter, the `--max-queue` bound, and which KV session a prompt extends, copies from or evicts; it imports only the standard library |
| `internal/runtime/kvmgr` | the KV manager: sequences, logical blocks, the index of published blocks, the slot adapter (§2); `decoder` imports it, it imports nothing of goinfer's |
| `internal/app/chatapp`, `internal/app/serveapp` | the logic of the two binaries |
| `internal/app/fitcmd`, `internal/app/pullcmd`, `internal/guard/servecheck`, `internal/guard/swapguard` | `fit`; `pull`; `serve check`; the swap tripwire |
| `internal/runtime/diskfree` | a filesystem's free space, for the checks that refuse a large write up front |
| `backend/webgpu` (`-tags gpu`) | the WebGPU backend |
| `backend/cuda` (`-tags cuda`) | the CUDA backend |
| `backend/metal` (darwin) | the Metal backend |

## The contract

Numerics (the forward pass and quantization) are **parity-gated against a reference forward**
([what that means](what-parity-gated-means.md)) and are the stable surface:
- Every family carries its strongest validation in its parity record, `testdata/parity/<family>.json`,
  surfaced as the Parity column of `capability-matrix.md`.
- That entry goes stale when a file its forward depends on changes (`TestParityManifest_fresh`).
- [what-parity-gated-means.md](what-parity-gated-means.md) says what the gate does and does not
  cover.
- `cmd/gate` is the runner that keeps the ledger.

The loader, the `Architecture` descriptor and the residency seam move as new families and formats
land, and **v1.0 will not freeze them**. `api-tiers.md` (signed off 2026-08-18) names them
Experimental explicitly, so "still moving" is a stated exclusion rather than an unstated risk.

That is also why a `.giw` carries a format version. A stale bundle is a typed error, never a crash:
a sidecar rebuilds itself, and a bundle you named refuses to start and says to rebuild it.

<!-- imports:begin (generated from internal/layout/imports.json; go test -run TestArchitecture_importAppendix ./internal/layout/ -update) -->

## Appendix: which package imports which

Every import from one goinfer package to another, by repository-relative directory, from `internal/layout/imports.json`. `TestLayout_arrows` holds the data against the tree; this table is generated from it, and `TestArchitecture_importAppendix` fails when they differ.

| package | imports | its tests also import |
|---|---|---|
| `.` |  | `chat`, `decoder`, `tokenizer` |
| `apps/examples/chat` | `chat`, `infer` |  |
| `apps/examples/confidence` | `chat`, `constrain`, `decoder`, `tokenizer` |  |
| `apps/examples/embed` | `chat`, `decoder`, `tokenizer` |  |
| `apps/examples/invoice` | `chat`, `constrain`, `decoder`, `multimodal`, `tokenizer` |  |
| `apps/examples/search` | `infer` |  |
| `apps/examples/session` | `infer` |  |
| `apps/examples/structured` | `chat`, `constrain`, `decoder`, `tokenizer` |  |
| `apps/sdktest` |  | `server` |
| `apps/site/cmd/build` | `site/internal/site` |  |
| `apps/site/cmd/speed` | `site/internal/site` |  |
| `backend/cuda` | `backend/cuda/internal/expertloan`, `backend/cuda/internal/fitdecide`, `backend/cuda/internal/gpudev`, `backend/cuda/internal/launchgeom`, `backend/cuda/internal/towers`, `backend/cuda/internal/wpack`, `decoder`, `decoder/arch`, `decoder/fit`, `decoder/resident`, `embeddinggemma2`, `internal/audio`, `internal/cost`, `internal/runtime/adapter`, `internal/runtime/archparts`, `internal/runtime/batchplan`, `internal/runtime/blockdraft`, `internal/runtime/cpuengine`, `internal/runtime/kvmgr`, `internal/runtime/logs`, `internal/runtime/mem`, `internal/runtime/moecache`, `internal/runtime/nativetab`, `internal/runtime/normact`, `internal/runtime/program`, `internal/runtime/qwen4`, `internal/runtime/residency`, `internal/runtime/sampling`, `internal/runtime/whisper`, `internal/vision`, `multimodal` | `chat`, `internal/app/fitcmd`, `internal/app/loadflags`, `internal/app/serveapp/media`, `internal/app/serveapp/towers`, `internal/audioturntest`, `internal/clef`, `internal/diag/sb2census`, `internal/diag/towerid`, `internal/fidelity`, `internal/guard/memgate`, `internal/runtime/giw`, `internal/runtime/mem/probe`, `internal/runtime/modelload`, `internal/runtime/mtp`, `internal/runtime/vad`, `internal/runtime/whisper/whisperclips`, `internal/testassets`, `internal/testgate`, `internal/wrappedupload`, `tokenizer` |
| `backend/cuda/cmd/chat` | `backend/cuda`, `internal/app/chatapp` |  |
| `backend/cuda/cmd/serve` | `backend/cuda`, `internal/app/serveapp` |  |
| `backend/cuda/internal/expertloan` | `backend/cuda/internal/fitdecide` |  |
| `backend/cuda/internal/fitdecide` | `internal/runtime/mem` |  |
| `backend/cuda/internal/towers` | `backend/cuda/internal/gpudev`, `backend/cuda/internal/wpack`, `internal/audio`, `internal/runtime/mem`, `internal/runtime/whisper`, `internal/vision` | `internal/testgate`, `multimodal` |
| `backend/cuda/kernels` |  | `backend/cuda/internal/gpudev`, `backend/cuda/internal/launchgeom`, `backend/cuda/internal/wpack`, `internal/runtime/hybridattn`, `internal/runtime/inkling2`, `internal/runtime/mamba2`, `internal/runtime/mem`, `internal/runtime/nativetab`, `internal/runtime/sampling`, `internal/testgate` |
| `backend/metal` | `backend/metal/internal/gpudev`, `backend/metal/internal/towers`, `backend/metal/kernels`, `decoder`, `decoder/arch`, `decoder/resident`, `embeddinggemma2`, `internal/audio`, `internal/cost`, `internal/runtime/adapter`, `internal/runtime/archparts`, `internal/runtime/batchplan`, `internal/runtime/f16`, `internal/runtime/kvmgr`, `internal/runtime/logs`, `internal/runtime/mem`, `internal/runtime/mem/probe`, `internal/runtime/memprice`, `internal/runtime/moecache`, `internal/runtime/nativetab`, `internal/runtime/normact`, `internal/runtime/program`, `internal/runtime/qwen4`, `internal/runtime/residency`, `internal/runtime/specdecode`, `internal/runtime/whisper`, `internal/vision`, `multimodal` | `chat`, `constrain`, `decoder/fit`, `internal/app/loadflags`, `internal/audioturntest`, `internal/confidence`, `internal/diag/sb2census`, `internal/diag/towerid`, `internal/fidelity`, `internal/guard/memgate`, `internal/guard/swapguard`, `internal/runtime/giw`, `internal/runtime/giwcodec`, `internal/runtime/modelload`, `internal/runtime/mtp`, `internal/runtime/prequant`, `internal/runtime/whisper/whisperclips`, `internal/testassets`, `internal/testgate`, `internal/wrappedupload`, `tokenizer` |
| `backend/metal/cmd/chat` | `backend/metal`, `internal/app/chatapp` |  |
| `backend/metal/cmd/serve` | `backend/metal`, `internal/app/serveapp` |  |
| `backend/metal/internal/towers` | `backend/metal/internal/gpudev`, `backend/metal/kernels`, `embeddinggemma2`, `internal/audio`, `internal/runtime/f16`, `internal/runtime/mem`, `internal/runtime/whisper`, `internal/vision` | `internal/testgate`, `multimodal` |
| `backend/metal/kernels` | `internal/runtime/f16` | `backend/metal/internal/gpudev`, `internal/runtime/hybridattn`, `internal/runtime/mamba2`, `internal/runtime/nativetab`, `internal/runtime/sampling` |
| `backend/webgpu` | `backend/webgpu/internal/kernels`, `backend/webgpu/internal/kvdecl`, `backend/webgpu/internal/towers`, `decoder`, `decoder/arch`, `decoder/resident`, `internal/cost`, `internal/runtime/adapter`, `internal/runtime/archparts`, `internal/runtime/cpuengine`, `internal/runtime/logs`, `internal/runtime/mem`, `internal/runtime/program`, `internal/runtime/qwen4`, `internal/runtime/residency` | `backend/webgpu/internal/wgsl`, `chat`, `decoder/fit`, `internal/audioturntest`, `internal/diag/sb2census`, `internal/diag/towerid`, `internal/fidelity`, `internal/guard/memgate`, `internal/runtime/giw`, `internal/runtime/mem/probe`, `internal/runtime/sampling`, `internal/runtime/whisper`, `internal/testassets`, `internal/testgate`, `internal/vision`, `internal/wrappedupload`, `multimodal`, `tokenizer` |
| `backend/webgpu/cmd/chat` | `backend/webgpu`, `internal/app/chatapp` |  |
| `backend/webgpu/cmd/serve` | `backend/webgpu`, `internal/app/serveapp` |  |
| `backend/webgpu/internal/kernels` | `backend/webgpu/internal/shadermod`, `backend/webgpu/internal/wgsl`, `internal/cost`, `internal/runtime/adapter`, `internal/runtime/mem` | `internal/runtime/hybridattn`, `internal/runtime/sampling`, `internal/testgate` |
| `backend/webgpu/internal/kvdecl` | `internal/runtime/program` |  |
| `backend/webgpu/internal/towers` | `backend/webgpu/internal/kernels`, `internal/runtime/mem`, `internal/vision`, `multimodal` | `internal/testgate` |
| `chat` | `constrain`, `internal/chat/chatcore`, `internal/chat/deepseek`, `internal/chat/gemma4tools`, `internal/chat/glm4`, `internal/chat/harmony`, `internal/chat/inkling2`, `internal/chat/jinja`, `internal/chat/llama4`, `internal/chat/ministral3`, `internal/chat/muse`, `internal/chat/phi4`, `internal/chat/qwen4`, `internal/chat/reasoning`, `internal/chat/toolwire`, `tokenizer` | `internal/codec`, `multimodal` |
| `cmd/gate` | `internal/guard/gatecore`, `internal/guard/gatehygiene`, `internal/guard/gateidentity`, `internal/guard/gatequick`, `internal/guard/gaterelease` | `internal/guard/paritykey` |
| `cmd/hostmem` | `internal/runtime/mem/probe` |  |
| `cmd/prequant` | `decoder`, `internal/runtime/prequant` |  |
| `cmd/repotool` | `internal/runtime/mem/probe` |  |
| `cmd/serve` | `internal/app/serveapp` |  |
| `cmd/testcmdtags` | `internal/guard/testcmdtags` |  |
| `constrain` |  | `tokenizer` |
| `decoder` | `chat`, `constrain`, `decoder/arch`, `decoder/config`, `decoder/fit`, `decoder/interp`, `decoder/resident`, `internal/codec`, `internal/cost`, `internal/runtime/adapter`, `internal/runtime/archparts`, `internal/runtime/blockdraft`, `internal/runtime/cpuengine`, `internal/runtime/diskfree`, `internal/runtime/f16`, `internal/runtime/families`, `internal/runtime/ggufconfig`, `internal/runtime/giw`, `internal/runtime/giwcodec`, `internal/runtime/giwkv`, `internal/runtime/hybridattn`, `internal/runtime/kvmgr`, `internal/runtime/kvsnap`, `internal/runtime/logs`, `internal/runtime/loraload`, `internal/runtime/mem`, `internal/runtime/mem/probe`, `internal/runtime/memprice`, `internal/runtime/normact`, `internal/runtime/paging`, `internal/runtime/program`, `internal/runtime/residency`, `internal/runtime/rope`, `internal/runtime/sampling`, `internal/runtime/sidecar`, `internal/runtime/specdecode`, `internal/runtime/vlprep`, `internal/runtime/wbuild`, `internal/testassets`, `tokenizer` | `decoder/quant`, `internal/audio`, `internal/diag/sb2census`, `internal/fidelity`, `internal/guard/paritykey`, `internal/runtime/inkling2`, `internal/runtime/mtp`, `internal/runtime/qwen4`, `internal/testgate`, `internal/vision`, `multimodal` |
| `decoder/arch` | `decoder/config`, `internal/runtime/archparts`, `internal/runtime/kvmgr`, `internal/runtime/program`, `internal/runtime/rope` |  |
| `decoder/fit` | `internal/runtime/mem` |  |
| `decoder/resident` | `internal/cost`, `internal/runtime/adapter` |  |
| `demo/agent/agent` | `chat`, `constrain`, `decoder`, `multimodal`, `tokenizer` |  |
| `demo/agent/cmd/agent-web` | `backend/webgpu`, `demo/agent/agent`, `demo/agent/internal/embedmodel` |  |
| `demo/agent/cmd/stdlib-agent` | `demo/agent/agent`, `demo/agent/internal/embedmodel` |  |
| `demo/chat` | `internal/app/chatapp` |  |
| `embeddinggemma2` | `internal/audio`, `internal/vision`, `multimodal`, `tokenizer` |  |
| `engine` | `constrain`, `decoder`, `internal/cost`, `internal/runtime/mtp`, `internal/runtime/normact` |  |
| `engine/enginetest` | `engine` |  |
| `infer` | `chat`, `constrain`, `decoder`, `embeddinggemma2`, `internal/decide`, `internal/embedders`, `internal/runtime/modelload`, `pull`, `tokenizer` |  |
| `internal/app/chatapp` | `chat`, `constrain`, `decoder`, `engine`, `internal/app/cliutil`, `internal/app/decidecmd`, `internal/app/fitcmd`, `internal/app/loadflags`, `internal/app/pullcmd`, `internal/app/serveapp/media`, `internal/app/serveapp/towerfit`, `internal/app/serveapp/towerload`, `internal/app/serveapp/towers`, `internal/batchio`, `internal/codec`, `internal/diag/hwreport`, `internal/runtime/giw`, `internal/runtime/modelload`, `internal/runtime/prequant`, `internal/vision`, `multimodal`, `pull`, `tokenizer` | `internal/config`, `internal/runtime/sidecar`, `internal/testassets`, `internal/testgate` |
| `internal/app/decidecmd` | `decoder`, `internal/app/loadflags`, `internal/decide`, `internal/runtime/modelload`, `internal/runtime/prequant` |  |
| `internal/app/fitcmd` | `decoder`, `decoder/fit`, `internal/config`, `internal/runtime/mem`, `internal/runtime/modelload`, `internal/runtime/prequant`, `pull` | `internal/runtime/giw`, `internal/testassets` |
| `internal/app/loadflags` | `decoder`, `internal/app/cliutil`, `internal/config` |  |
| `internal/app/pullcmd` | `decoder`, `internal/app/loadflags`, `internal/config`, `internal/runtime/modelload`, `internal/runtime/sidecar`, `pull` | `internal/runtime/prequant`, `internal/testassets` |
| `internal/app/serveapp` | `chat`, `constrain`, `decoder`, `decoder/fit`, `embeddinggemma2`, `engine`, `internal/app/cliutil`, `internal/app/connect`, `internal/app/fitcmd`, `internal/app/loadflags`, `internal/app/pullcmd`, `internal/app/serveapp/adminsock`, `internal/app/serveapp/anthropicapi`, `internal/app/serveapp/banner`, `internal/app/serveapp/batchapi`, `internal/app/serveapp/carriedids`, `internal/app/serveapp/jobs`, `internal/app/serveapp/media`, `internal/app/serveapp/netguard`, `internal/app/serveapp/responsesapi`, `internal/app/serveapp/sessions`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/app/serveapp/systemone`, `internal/app/serveapp/towerfit`, `internal/app/serveapp/towerload`, `internal/app/serveapp/towers`, `internal/app/serveapp/wirecore`, `internal/audio`, `internal/clairic`, `internal/clef`, `internal/codec`, `internal/cost`, `internal/deberta`, `internal/decide`, `internal/embedders`, `internal/guard/servecheck`, `internal/guard/swapguard`, `internal/modernbert`, `internal/nemotrondecision`, `internal/runtime/mem`, `internal/runtime/modelload`, `internal/runtime/mtp`, `internal/runtime/prequant`, `internal/runtime/sampling`, `internal/runtime/scheduler`, `internal/runtime/vad`, `internal/runtime/whisper`, `multimodal`, `pull`, `tokenizer` | `engine/enginetest`, `internal/app/chatapp`, `internal/app/inproc`, `internal/config`, `internal/runtime/giw`, `internal/runtime/kvmgr`, `internal/runtime/sidecar`, `internal/testassets`, `internal/testgate`, `internal/testpath`, `internal/vision` |
| `internal/app/serveapp/anthropicapi` | `chat`, `internal/app/serveapp/carriedids`, `internal/app/serveapp/jobs`, `internal/app/serveapp/media`, `internal/app/serveapp/netguard`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/app/serveapp/wirecore` |  |
| `internal/app/serveapp/banner` | `decoder`, `internal/runtime/mem` |  |
| `internal/app/serveapp/batchapi` | `internal/app/serveapp/anthropicapi`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/app/serveapp/wirecore`, `internal/batchio` |  |
| `internal/app/serveapp/carriedids` | `chat`, `internal/codec`, `tokenizer` |  |
| `internal/app/serveapp/jobs` | `internal/cost` |  |
| `internal/app/serveapp/media` | `embeddinggemma2` |  |
| `internal/app/serveapp/responsesapi` | `chat`, `internal/app/serveapp/carriedids`, `internal/app/serveapp/jobs`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/app/serveapp/wirecore` |  |
| `internal/app/serveapp/sessions` | `decoder`, `internal/runtime/scheduler` |  |
| `internal/app/serveapp/stores` | `internal/app/serveapp/jobs`, `internal/batchio` |  |
| `internal/app/serveapp/streamframe` | `chat`, `internal/app/serveapp/carriedids`, `internal/codec` |  |
| `internal/app/serveapp/systemone` | `internal/clef`, `internal/decide` |  |
| `internal/app/serveapp/towerfit` | `decoder`, `internal/audio`, `internal/runtime/mem`, `internal/vision`, `multimodal` |  |
| `internal/app/serveapp/towerload` | `decoder`, `embeddinggemma2`, `engine`, `internal/app/serveapp/towerfit`, `internal/app/serveapp/towers`, `internal/vision`, `multimodal`, `tokenizer` |  |
| `internal/app/serveapp/towers` | `chat`, `embeddinggemma2`, `internal/app/serveapp/media`, `internal/app/serveapp/towerfit`, `internal/audio`, `internal/codec`, `internal/runtime/mem`, `internal/vision`, `multimodal`, `tokenizer` |  |
| `internal/app/serveapp/wirecore` | `chat`, `constrain`, `decoder/config`, `engine`, `internal/app/serveapp/carriedids`, `internal/app/serveapp/jobs`, `internal/app/serveapp/media`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/codec`, `tokenizer` |  |
| `internal/audio` | `internal/vision` |  |
| `internal/audioturntest` | `decoder`, `engine` |  |
| `internal/chat/chatcore` | `tokenizer` |  |
| `internal/chat/deepseek` | `internal/chat/chatcore` |  |
| `internal/chat/gemma4tools` | `internal/chat/chatcore` |  |
| `internal/chat/glm4` | `internal/chat/chatcore` |  |
| `internal/chat/harmony` | `internal/chat/chatcore` |  |
| `internal/chat/inkling2` | `internal/chat/chatcore` |  |
| `internal/chat/llama4` | `internal/chat/chatcore` |  |
| `internal/chat/ministral3` | `internal/chat/chatcore` |  |
| `internal/chat/muse` | `internal/chat/chatcore` |  |
| `internal/chat/phi4` | `internal/chat/chatcore` |  |
| `internal/chat/qwen4` | `internal/chat/chatcore`, `internal/chat/toolwire` |  |
| `internal/chat/reasoning` | `internal/chat/chatcore`, `tokenizer` |  |
| `internal/chat/toolwire` | `internal/chat/chatcore` |  |
| `internal/clef` | `decoder`, `tokenizer` | `internal/runtime/modelload` |
| `internal/codec` | `chat`, `multimodal`, `tokenizer` |  |
| `internal/config` |  | `decoder`, `internal/app/loadflags` |
| `internal/deberta` | `tokenizer` |  |
| `internal/decide` | `chat`, `decoder`, `internal/codec`, `internal/confidence`, `tokenizer` |  |
| `internal/diag/hwreport` | `decoder`, `internal/app/fitcmd` |  |
| `internal/diag/towerid` | `embeddinggemma2`, `internal/audio`, `internal/diag/kernelprint`, `internal/vision`, `multimodal` |  |
| `internal/embedders` | `decoder`, `embeddinggemma2`, `tokenizer` |  |
| `internal/guard/gatecore` | `internal/runtime/mem/probe` | `internal/testgate`, `internal/testpath` |
| `internal/guard/gatehygiene` | `internal/guard/gatecore`, `internal/guard/paritykey` | `internal/testpath` |
| `internal/guard/gateidentity` | `internal/guard/gatecore`, `internal/guard/paritykey`, `tokenizer` | `internal/testgate`, `internal/testpath` |
| `internal/guard/gatequick` | `internal/guard/gatecore`, `internal/guard/gatehygiene`, `internal/guard/paritykey` | `internal/testgate`, `internal/testpath` |
| `internal/guard/gaterelease` | `internal/guard/gatecore`, `internal/guard/gatehygiene`, `internal/guard/gatequick`, `internal/guard/paritykey` | `internal/testpath` |
| `internal/guard/memgate` | `decoder`, `decoder/fit`, `internal/runtime/mem` | `internal/diag/sb2census` |
| `internal/guard/modzip` |  | `internal/testpath` |
| `internal/guard/servecheck` | `decoder`, `internal/diag/hwreport` |  |
| `internal/guard/swapguard` | `decoder`, `internal/runtime/logs`, `internal/runtime/mem/probe` |  |
| `internal/modernbert` | `tokenizer` |  |
| `internal/nemotrondecision` | `decoder`, `tokenizer` | `decoder/arch`, `internal/testgate` |
| `internal/runtime/archparts` | `internal/runtime/hybridattn`, `internal/runtime/mamba2` |  |
| `internal/runtime/batchplan` | `decoder/resident` |  |
| `internal/runtime/blockdraft` | `decoder/resident`, `internal/runtime/cpuengine`, `internal/runtime/giwcodec`, `internal/runtime/normact`, `internal/runtime/rope`, `internal/runtime/sampling` | `internal/testassets` |
| `internal/runtime/cpuengine` | `decoder/arch`, `decoder/interp`, `internal/cost`, `internal/runtime/archparts`, `internal/runtime/hybridattn`, `internal/runtime/inkling2`, `internal/runtime/kvmgr`, `internal/runtime/logs`, `internal/runtime/mamba2`, `internal/runtime/normact`, `internal/runtime/program`, `internal/runtime/qwen4`, `internal/runtime/rope`, `internal/runtime/thp`, `internal/runtime/wbuild` | `decoder/config`, `internal/runtime/families` |
| `internal/runtime/families` | `decoder/arch`, `decoder/config`, `internal/runtime/archparts`, `internal/runtime/ggufconfig`, `internal/runtime/program`, `internal/runtime/rope` |  |
| `internal/runtime/ggufconfig` | `decoder/config` |  |
| `internal/runtime/giwcodec` | `decoder/arch`, `decoder/config`, `internal/runtime/archparts`, `internal/runtime/families`, `internal/runtime/program` |  |
| `internal/runtime/giwkv` | `internal/runtime/cpuengine`, `internal/runtime/giwcodec` |  |
| `internal/runtime/inkling2` | `decoder/arch`, `internal/runtime/normact`, `internal/runtime/program` |  |
| `internal/runtime/kvsnap` | `decoder/resident`, `internal/runtime/kvmgr` |  |
| `internal/runtime/loraload` | `decoder/arch`, `internal/runtime/archparts`, `internal/runtime/cpuengine`, `internal/runtime/wbuild` |  |
| `internal/runtime/mamba2` | `internal/runtime/hybridattn` |  |
| `internal/runtime/memprice` | `decoder/arch`, `internal/runtime/archparts`, `internal/runtime/kvmgr`, `internal/runtime/mem`, `internal/runtime/program`, `internal/runtime/rope` |  |
| `internal/runtime/modelload` | `decoder`, `decoder/arch`, `decoder/fit`, `internal/guard/swapguard`, `internal/runtime/families`, `internal/runtime/ggufconfig`, `internal/runtime/giw`, `internal/runtime/logs`, `internal/runtime/mem`, `internal/runtime/prequant`, `internal/runtime/sidecar`, `pull`, `tokenizer` | `decoder/config`, `internal/runtime/archparts`, `internal/testassets`, `internal/testpath` |
| `internal/runtime/mtp` | `decoder/arch`, `decoder/resident`, `internal/runtime/normact`, `internal/runtime/rope` | `internal/runtime/archparts` |
| `internal/runtime/paging` | `decoder/arch`, `internal/runtime/logs`, `internal/runtime/mem`, `internal/runtime/mem/probe` |  |
| `internal/runtime/prequant` | `decoder` |  |
| `internal/runtime/qwen4` | `decoder/arch`, `internal/runtime/archparts`, `internal/runtime/rope` |  |
| `internal/runtime/residency` | `decoder/arch`, `decoder/resident`, `internal/cost`, `internal/runtime/adapter`, `internal/runtime/kvmgr`, `internal/runtime/kvsnap` |  |
| `internal/runtime/rope` |  | `internal/testpath` |
| `internal/runtime/sidecar` | `internal/runtime/giw`, `internal/runtime/giwcodec`, `internal/runtime/logs`, `internal/runtime/wbuild`, `tokenizer` |  |
| `internal/runtime/specdecode` | `constrain`, `decoder/arch`, `decoder/resident`, `internal/runtime/program`, `internal/runtime/sampling` |  |
| `internal/runtime/vad` |  | `internal/runtime/whisper`, `internal/testassets`, `internal/testgate`, `multimodal` |
| `internal/runtime/vlprep` | `decoder/arch`, `decoder/resident`, `internal/runtime/cpuengine`, `internal/runtime/kvmgr`, `internal/runtime/residency`, `internal/runtime/rope` | `internal/runtime/archparts` |
| `internal/runtime/wbuild` | `decoder/arch`, `decoder/config`, `decoder/quant`, `internal/runtime/archparts`, `internal/runtime/families`, `internal/runtime/giwcodec`, `internal/runtime/hybridattn` |  |
| `internal/runtime/whisper` | `internal/audio`, `tokenizer` | `multimodal` |
| `internal/runtime/whisper/whisperclips` | `internal/runtime/whisper`, `multimodal` | `internal/testassets`, `internal/testgate` |
| `internal/vision` | `internal/vision/imgdecode`, `internal/vision/imgproc` |  |
| `internal/wrappedupload` | `decoder` |  |
| `multimodal` | `internal/audio`, `internal/vision`, `internal/vision/imgdecode`, `internal/vision/imgproc`, `tokenizer` |  |
| `pull` | `internal/runtime/diskfree` | `decoder`, `internal/runtime/sidecar`, `tokenizer` |
| `server` | `internal/app/inproc`, `internal/app/serveapp` |  |

### The protected separations

No import, made or recorded, may break one; they are edited by hand in `imports.json`.

| rule | packages | may not import | why |
|---|---|---|---|
| fit-leaf | `decoder/fit`, tests included | any goinfer package; (`decoder/fit` may import `internal/runtime/mem`) | decoder/fit (Tier 3, docs/layout.md) holds the fit guard's and the planner's exchange types so a caller can name them without importing the loader. It sits below decoder, which re-exports them: it imports internal/runtime/mem and no other goinfer package, decoder included. |
| resident-leaf | `decoder/resident`, tests included | any goinfer package; (`decoder/resident` may import `internal/cost`, `internal/runtime/adapter`) | decoder/resident holds the contract a resident backend implements (the four subsystem interfaces, the provider, ResidentForward, the drafter host and the small data their signatures carry) so a reader can hold it without the loader (MZ5 option B, docs/sub1-resident-interfaces.md). It sits below decoder, which aliases every name in decoder/residentalias.go: it imports internal/cost and internal/runtime/adapter and no other goinfer package, decoder included. |
| config-leaf | `decoder/config`, tests included | any goinfer package | decoder/config holds a checkpoint's Config, its validators and its loader, so they test in seconds without compiling decoder. It sits below decoder, which aliases Config: it imports no goinfer package, decoder included. |
| quant-leaf | `decoder/quant`, tests included | any goinfer package | decoder/quant (Tier 3, docs/layout.md) parses safetensors checkpoint quantization configs and reconstructs FP8, GPTQ, AWQ, NVFP4 and MLX quantized weights behind Reconstructor/RowStreamReconstructor. It sits below decoder and imports no goinfer package, decoder included. |
| interp-leaf | `decoder/interp`, tests included | any goinfer package | decoder/interp (Tier 3, docs/layout.md) holds the value types, sparse top-k tap extractors, and linearized norm math for interpretability traces, causal ablations, and direct logit attribution. It sits below decoder and cpuengine and imports no goinfer package, decoder included. |
| ggufconfig-leaf | `internal/runtime/ggufconfig`, tests included | any goinfer package; (`internal/runtime/ggufconfig` may import `decoder/config`) | internal/runtime/ggufconfig reads a GGUF's metadata into a Config, one reader per architecture, so the readers and their fuzz target test without compiling decoder. It sits below decoder, which calls Read: it imports decoder/config and no other goinfer package, decoder included. |
| rope-leaf | `internal/runtime/rope`, tests included | any goinfer package; (`internal/runtime/rope` may import `internal/testpath`) | internal/runtime/rope holds the rotary embedding kernels (NeoX, interleaved, m-RoPE) and the rope_scaling/rope_parameters parsers with their inverse-frequency tables, so they test without compiling decoder. It sits below decoder, which calls it: it imports no goinfer package (its tests, internal/testpath). |
| testassets-leaf | `internal/testassets`, tests included | any goinfer package | internal/testassets resolves heavy test assets through testdata/assets.json, the one predicate for whether an asset is present, and writes the small synthetic fixtures more than one module's tests load. It imports no goinfer package and not testing, so a backend's tests can reach it without importing decoder. |
| normact-leaf | `internal/runtime/normact`, tests included | any goinfer package | internal/runtime/normact holds the CPU forward's row norms and elementwise activations, so they test without compiling decoder. It sits below decoder, which calls it: it imports no goinfer package. |
| giwcodec-leaf | `internal/runtime/giwcodec`, tests included | any goinfer package; (`internal/runtime/giwcodec` may import `decoder/arch`, `decoder/config`, `internal/runtime/archparts`, `internal/runtime/families`, `internal/runtime/program`) | internal/runtime/giwcodec implements the .giw binary weight-bundle format (writer, reader, shape validator, island bf16/f32 helpers, row4 emitter, and target policy) below decoder (SZ13c). It never imports decoder. |
| wbuild-leaf | `internal/runtime/wbuild`, tests included | any goinfer package; (`internal/runtime/wbuild` may import `decoder/arch`, `decoder/config`, `decoder/quant`, `internal/runtime/archparts`, `internal/runtime/families`, `internal/runtime/giwcodec`, `internal/runtime/hybridattn`, `internal/runtime/logs`) | internal/runtime/wbuild implements safetensors and GGUF weight building, quantization/row streaming, and .giw streaming sinks below decoder (SZ13b). It never imports decoder. |
| cpuengine-leaf | `internal/runtime/cpuengine`, tests included | any goinfer package; (`internal/runtime/cpuengine` may import `decoder/arch`, `decoder/config`, `decoder/interp`, `internal/cost`, `internal/runtime/archparts`, `internal/runtime/f16`, `internal/runtime/families`, `internal/runtime/hybridattn`, `internal/runtime/inkling2`, `internal/runtime/qwen4`, `internal/runtime/kvmgr`, `internal/runtime/logs`, `internal/runtime/mamba2`, `internal/runtime/normact`, `internal/runtime/program`, `internal/runtime/rope`, `internal/runtime/thp`, `internal/runtime/wbuild`) | internal/runtime/cpuengine implements the CPU forward pass, KV cache, decode scratch, attention/MLP/recurrent kernels, and matmul dispatch below decoder (SZ15). It never imports decoder. |
| families-leaf | `internal/runtime/families`, tests included | any goinfer package; (`internal/runtime/families` may import `decoder/arch`, `decoder/config`, `internal/runtime/archparts`, `internal/runtime/ggufconfig`, `internal/runtime/program`, `internal/runtime/rope`) | internal/runtime/families holds the per-family architecture adapters (arch_*.go, gemma12.go), model_type registry, and safetensors tensor schemas below decoder (SZ13a). It imports only the arch/config/rope/program/ggufconfig leaves and never decoder. |
| arch-leaf | `decoder/arch`, tests included | any goinfer package; (`decoder/arch` may import `decoder/config`, `internal/runtime/archparts`, `internal/runtime/kvmgr`, `internal/runtime/program`, `internal/runtime/rope`) | decoder/arch holds the resolved Architecture descriptor, Weights, LayerWeights and LoadProfile below decoder (SZ12 option (b)), aliased back from decoder/zz_arch_alias.go. It never imports decoder. |
| archparts-leaf | `internal/runtime/archparts`, tests included | any goinfer package; (`internal/runtime/archparts` may import `internal/runtime/hybridattn`, `internal/runtime/mamba2`) | internal/runtime/archparts holds per-family parameter and weight structs and small internal helpers below decoder/arch (SZ12 option (b)). It imports only internal/runtime/hybridattn and internal/runtime/mamba2 and never decoder or decoder/arch. |
| memprice-leaf | `internal/runtime/memprice`, tests included | any goinfer package; (`internal/runtime/memprice` may import `decoder/arch`, `internal/runtime/archparts`, `internal/runtime/kvmgr`, `internal/runtime/mem`, `internal/runtime/program`, `internal/runtime/rope`) | internal/runtime/memprice holds pure per-backend weight, KV, recurrent-state, scratch, and allocator byte pricing over Architecture, Weights, and program declarations below decoder. It never imports decoder or any backend. |
| kvsnap-leaf | `internal/runtime/kvsnap`, tests included | any goinfer package; (`internal/runtime/kvsnap` may import `decoder/resident`, `internal/runtime/kvmgr`) | internal/runtime/kvsnap manages GPU-to-host prefix KV snapshots, LRU byte budgets (resident.KVHostBudget), candidate matching, and boundary/recurrent cut planning below decoder. It imports only decoder/resident and internal/runtime/kvmgr and never decoder. |
| paging-leaf | `internal/runtime/paging`, tests included | any goinfer package; (`internal/runtime/paging` may import `decoder/arch`, `internal/runtime/logs`, `internal/runtime/mem`, `internal/runtime/mem/probe`) | internal/runtime/paging holds MoE expert paging, the pread expert buffer pool, and dense layer paging below decoder (SZ16). It never imports decoder. |
| blockdraft-leaf | `internal/runtime/blockdraft`, tests included | any goinfer package; (`internal/runtime/blockdraft` may import `decoder/resident`, `internal/runtime/cpuengine`, `internal/runtime/giwcodec`, `internal/runtime/normact`, `internal/runtime/rope`, `internal/runtime/sampling`, `internal/testassets`) | internal/runtime/blockdraft holds the DFlash and DSpark block drafters, weight streaming, and resident byte estimators below decoder (SZ16). It never imports decoder. |
| residency-leaf | `internal/runtime/residency`, tests included | any goinfer package; (`internal/runtime/residency` may import `decoder/arch`, `decoder/resident`, `internal/cost`, `internal/runtime/adapter`, `internal/runtime/kvmgr`, `internal/runtime/kvsnap`) | internal/runtime/residency holds resident subsystem resolution, KV scope, the resident decode batcher, slot reuse/sharing, host snapshot orchestration, and recurrent checkpoints below decoder (SZ16). It never imports decoder. |
| sidecar-leaf | `internal/runtime/sidecar`, tests included | any goinfer package; (`internal/runtime/sidecar` may import `internal/runtime/giw`, `internal/runtime/giwcodec`, `internal/runtime/logs`, `internal/runtime/wbuild`, `tokenizer`) | internal/runtime/sidecar holds .giw sidecar transcoding, GGUF metadata extraction, projected and LoRA sidecars, and readback helpers below decoder (SZ16). It never imports decoder. |
| specdecode-leaf | `internal/runtime/specdecode`, tests included | any goinfer package; (`internal/runtime/specdecode` may import `constrain`, `decoder/arch`, `decoder/resident`, `internal/runtime/program`, `internal/runtime/sampling`) | internal/runtime/specdecode holds speculative decoding drafters, trace collection, adaptive depth, optimistic-forward overlap, and verification loops below decoder (SZ16). It never imports decoder. |
| towers-standalone | `internal/vision`, `internal/audio`, tests included | any goinfer package; (`internal/audio` may import `internal/vision`); (`internal/vision` may import `internal/vision/imgdecode`, `internal/vision/imgproc`); anything outside the standard library but `github.com/townsendmerino/aikit/v2/linalg`, `github.com/townsendmerino/aikit/v2/gguf`, `github.com/townsendmerino/aikit/v2/safetensors`, `github.com/townsendmerino/aikit/v2/tokenizer` | The towers moved from aikit (AX) as model semantics over aikit's kernels: no goinfer package, and from outside the standard library only aikit's linalg and embed. One exception: internal/audio may import internal/vision, whose tower program type the audio towers walk (Francis, 2026-10-29). A second: internal/vision may import internal/vision/imgproc, its own standard-library-only image math leaf, which this rule also covers (maintainer decision, 2026-11-27: the resize, normalization and patch math split out of the tower package without opening it to any other goinfer import). A third: internal/vision may import internal/vision/imgdecode, the image-format leaf every image entry point decodes through (maintainer decision, 2026-12-17: WebP and GIF input), so the tower package itself still imports nothing outside the standard library and aikit. |
| gpudev-standalone | `backend/cuda/internal/gpudev`, `backend/metal/internal/gpudev`, tests included | any goinfer package | The device substrate (AX) sits under every backend package and imports none of them, nor anything else of goinfer's. |
| kernels-free-of-decoder | `backend/cuda/kernels`, `backend/metal/kernels`, `backend/webgpu/internal/kernels`, tests included | `decoder` | Backend kernel tests left the packages that import decoder (SB1 step 1) so a decoder edit stops re-running them. |
| probe-standalone | `internal/runtime/mem/probe`, tests included | any goinfer package | The one reader of the OS's memory account (MM0) imports no goinfer package; that it is the only reader is TestOnlyProbeReadsOSMemory. |
| root-free-of-backends | `module:root`, tests included | `backend/cuda`; `backend/metal`; `backend/webgpu`; `github.com/townsendmerino/aikit/gpu`; `github.com/ebitengine/purego`; `github.com/eitamring/gocudrv`; (the root go.mod requires none of them) | The root module builds without a GPU toolchain or binding: the backends are their own modules, which import the root, never the reverse. |
| scheduler-standard-library | `internal/runtime/scheduler`, tests included | any goinfer package | The scheduling policy (SB6) is decisions over plain values: no goinfer package and nothing outside the standard library, so it can be tested on a virtual clock with nothing loaded. |
| engine-below-the-shell | `engine`, `engine/enginetest`, tests included | `internal/app/serveapp`; `internal/app/chatapp`; `cmd` | The engine package (SB7) is what the serving shell asks of a model; the shell imports it and its fakes, never the reverse, so a fake engine needs no server. |
| serveapp-fakes-test-only | `internal/app/serveapp` | `engine/enginetest` | The engine fakes are test code: the serving shell's production files do not link them. A test supplies its engine through loadedModel.fakeEngine. |
| serveapp-stores-leaf | `internal/app/serveapp/stores`, tests included | any goinfer package; (`internal/app/serveapp/stores` may import `internal/app/serveapp/jobs`, `internal/batchio`) | internal/app/serveapp/stores holds the bounded in-memory serving stores (FileStore, BatchStore, GenerationRegistry, FeatureCache, ResponseStore) below serveapp (SA1). It imports only internal/app/serveapp/jobs and internal/batchio and never decoder or serveapp. |
| serveapp-streamframe-leaf | `internal/app/serveapp/streamframe`, tests included | any goinfer package; (`internal/app/serveapp/streamframe` may import `chat`, `internal/app/serveapp/carriedids`, `internal/codec`) | internal/app/serveapp/streamframe holds SSE transport, thinking-block splitting, reasoning-token budget resolution, /v1/responses reasoning items, and Responses/Anthropic stream state machines below serveapp (SA2). It never imports decoder or serveapp. |
| serveapp-media-leaf | `internal/app/serveapp/media`, tests included | any goinfer package; (`internal/app/serveapp/media` may import `embeddinggemma2`) | internal/app/serveapp/media decodes inline base64 images and audio clips, rewrites conversation media history, and parses /v1/embeddings media items below serveapp (SA3). It imports only embeddinggemma2 and never decoder or serveapp. |
| serveapp-towerfit-leaf | `internal/app/serveapp/towerfit`, tests included | any goinfer package; (`internal/app/serveapp/towerfit` may import `decoder`, `internal/audio`, `internal/runtime/mem`, `internal/vision`, `multimodal`) | internal/app/serveapp/towerfit prices vision towers, routes vision and audio towers across CPU and GPU backends, checks WebGPU unified-memory fit, recovers or falls back on device OOM, and swaps Gemma 4's tower against the expert cache below serveapp (SA3). |
| embedders-leaf | `internal/embedders`, tests included | any goinfer package; (`internal/embedders` may import `decoder`, `embeddinggemma2`, `tokenizer`) | internal/embedders adapts causal decoders into serialized last-token-pooling embedders and resolves EmbeddingGemma 2 device placement, for serveapp and package infer. It never imports either. |
| serveapp-adminsock-leaf | `internal/app/serveapp/adminsock`, tests included | any goinfer package | internal/app/serveapp/adminsock provides the 0600 Unix-domain /admin/* socket listener and CLI subcommands below serveapp (SA4). It imports no goinfer package. |
| serveapp-netguard-leaf | `internal/app/serveapp/netguard`, tests included | any goinfer package | internal/app/serveapp/netguard provides loopback DNS-rebinding and browser cross-origin guards, constant-time API-key auth, request body caps, in-flight admission, and JSON error framing below serveapp (SA4). It imports no goinfer package. |
| serveapp-banner-leaf | `internal/app/serveapp/banner`, tests included | any goinfer package; (`internal/app/serveapp/banner` may import `decoder`, `internal/runtime/mem`) | internal/app/serveapp/banner formats startup status lines for loaded generative models, KV pools, concurrency settings, and server route summaries from resolved Facts below serveapp (SA5). It never imports serveapp. |
| serveapp-towers-leaf | `internal/app/serveapp/towers`, tests included | any goinfer package; (`internal/app/serveapp/towers` may import `chat`, `embeddinggemma2`, `internal/app/serveapp/media`, `internal/app/serveapp/towerfit`, `internal/audio`, `internal/codec`, `internal/runtime/mem`, `internal/vision`, `multimodal`, `tokenizer`) | internal/app/serveapp/towers holds per-family vision and audio tower implementations, device placement fallbacks, and multi-image block splicing and span assembly below serveapp (SA6). It never imports serveapp or decoder. |
| serveapp-towerload-leaf | `internal/app/serveapp/towerload`, tests included | any goinfer package; (`internal/app/serveapp/towerload` may import `decoder`, `embeddinggemma2`, `engine`, `internal/app/serveapp/towerfit`, `internal/app/serveapp/towers`, `internal/vision`, `multimodal`, `tokenizer`) | internal/app/serveapp/towerload attaches a checkpoint's vision or audio tower to the models that take its input, for goinfer-serve and goinfer-chat alike (IS-A6). It never imports serveapp or chatapp, so both binaries load towers through one loader. |
| serveapp-wirecore-leaf | `internal/app/serveapp/wirecore`, tests included | any goinfer package; (`internal/app/serveapp/wirecore` may import `chat`, `constrain`, `decoder/config`, `engine`, `internal/app/serveapp/carriedids`, `internal/app/serveapp/jobs`, `internal/app/serveapp/media`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/codec`, `tokenizer`) | internal/app/serveapp/wirecore holds shared wire-format types, message-to-turn translation, stop and UTF-8 streaming holdback, context-overflow diagnostics, KV-boundary discovery, and tool-choice / grammar wiring below serveapp (SA7). It never imports serveapp or decoder. |
| serveapp-anthropicapi-leaf | `internal/app/serveapp/anthropicapi`, tests included | any goinfer package; (`internal/app/serveapp/anthropicapi` may import `chat`, `internal/app/serveapp/carriedids`, `internal/app/serveapp/jobs`, `internal/app/serveapp/media`, `internal/app/serveapp/netguard`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/app/serveapp/wirecore`) | internal/app/serveapp/anthropicapi holds Anthropic /v1/messages and /v1/messages/count_tokens request/turn/tool-choice/output-config translation, content-block builders, and SSE frame helpers below serveapp (SA8). It never imports serveapp or decoder. |
| serveapp-responsesapi-leaf | `internal/app/serveapp/responsesapi`, tests included | any goinfer package; (`internal/app/serveapp/responsesapi` may import `chat`, `internal/app/serveapp/carriedids`, `internal/app/serveapp/jobs`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/app/serveapp/wirecore`) | internal/app/serveapp/responsesapi holds OpenAI /v1/responses request decoding, input-item and carried-reasoning translation, response-store byte accounting, tool-call item assembly, and response-object formatting below serveapp (SA9). It never imports serveapp or decoder. |
| serveapp-systemone-leaf | `internal/app/serveapp/systemone`, tests included | any goinfer package; (`internal/app/serveapp/systemone` may import `internal/clef`, `internal/decide`) | internal/app/serveapp/systemone holds TypeSafe /v1/systemone and Cloudflare Clef decision request parsing, ordered JSON encoding, and probability response formatting below serveapp (SA10). It imports only internal/clef and internal/decide. |
| serveapp-batchapi-leaf | `internal/app/serveapp/batchapi`, tests included | any goinfer package; (`internal/app/serveapp/batchapi` may import `internal/app/serveapp/anthropicapi`, `internal/app/serveapp/stores`, `internal/app/serveapp/streamframe`, `internal/app/serveapp/wirecore`, `internal/batchio`) | internal/app/serveapp/batchapi holds OpenAI /v1/files, /v1/batches, and Anthropic /v1/messages/batches input parsing, line validation, bounded worker-pool dispatch, and result formatting below serveapp (SA10). It never imports serveapp or decoder. |
| gatecore-leaf | `internal/guard/gatecore`, tests included | any goinfer package; (`internal/guard/gatecore` may import `internal/runtime/mem/probe`, `internal/testgate`, `internal/testpath`) | internal/guard/gatecore holds the go test -json event accumulator, matrix cell runner, run-record codec, /proc memory sampler, git/pre-move path helpers, and pure tally/skip/timeout graders below cmd/gate (GT1). Its production files import only internal/runtime/mem/probe. |
| gatehygiene-leaf | `internal/guard/gatehygiene`, tests included | any goinfer package; (`internal/guard/gatehygiene` may import `internal/guard/gatecore`, `internal/guard/paritykey`, `internal/testpath`) | internal/guard/gatehygiene holds the repository, diff, and baseline-ledger gates (changelog, comments-only, ledger, mutation, shadow) below cmd/gate (GT2). It imports only internal/guard/gatecore and internal/guard/paritykey (its tests, internal/testpath). |
| gateidentity-leaf | `internal/guard/gateidentity`, tests included | any goinfer package; (`internal/guard/gateidentity` may import `internal/guard/gatecore`, `internal/guard/paritykey`, `internal/testgate`, `internal/testpath`, `tokenizer`) | internal/guard/gateidentity holds gate identity's cross-revision worktree builder, logit dumper, .giw byte/logit transcode comparator, asset planner, and pure identity graders below cmd/gate (GT4), isolating cmd/gate's sole tokenizer dependency. |
| gatequick-leaf | `internal/guard/gatequick`, tests included | any goinfer package; (`internal/guard/gatequick` may import `internal/guard/gatecore`, `internal/guard/gatehygiene`, `internal/guard/paritykey`, `internal/testgate`, `internal/testpath`) | internal/guard/gatequick holds gate quick's package dependency graph, changed-file-to-cell selector, parallel cell runner, duration/summary records, and pure quick graders below cmd/gate (GT3). It imports only internal/guard/gatecore, internal/guard/gatehygiene, and internal/guard/paritykey (its tests, internal/testgate and internal/testpath). |
| gaterelease-leaf | `internal/guard/gaterelease`, tests included | any goinfer package; (`internal/guard/gaterelease` may import `internal/guard/gatecore`, `internal/guard/gatehygiene`, `internal/guard/gatequick`, `internal/guard/paritykey`, `internal/testpath`) | internal/guard/gaterelease holds gate release's pre-flight runner, gpu-records, GPU/parity record codecs and qualification graders, and accepted-reds reader below cmd/gate (GT5). It imports only internal/guard/gatecore, internal/guard/gatehygiene, internal/guard/gatequick, and internal/guard/paritykey (its tests, internal/testpath). |
| chatcore-leaf | `internal/chat/chatcore`, tests included | any goinfer package; (`internal/chat/chatcore` may import `tokenizer`) | internal/chat/chatcore holds shared conversation structs, segment builders, history rules, order-preserving JSON helpers, and JSON Schema parameter typing below chat and its dialect leaves (CH1). It imports only tokenizer and the standard library. |
| chat-harmony-leaf | `internal/chat/harmony`, tests included | any goinfer package; (`internal/chat/harmony` may import `internal/chat/chatcore`) | internal/chat/harmony holds gpt-oss Harmony prompt rendering, TypeScript namespace tool declarations, channel-message stream splitting, and recipient tool-call extraction below chat (CH2). It imports only internal/chat/chatcore and the standard library. |
| chat-gemma4tools-leaf | `internal/chat/gemma4tools`, tests included | any goinfer package; (`internal/chat/gemma4tools` may import `internal/chat/chatcore`) | internal/chat/gemma4tools holds Gemma 4's non-JSON tool-calling micro-language renderers, O(N) control-marker sanitizer, schema formatter, and call parser below chat (CH3). It imports only internal/chat/chatcore and the standard library. |
| chat-muse-leaf | `internal/chat/muse`, tests included | any goinfer package; (`internal/chat/muse` may import `internal/chat/chatcore`) | internal/chat/muse holds Muse Glimmer 1.5's channel-message prompt and ATEM tool rendering, reply stream splitter, and call parser below chat. It imports only internal/chat/chatcore and the standard library. |
| chat-inkling2-leaf | `internal/chat/inkling2`, tests included | any goinfer package; (`internal/chat/inkling2` may import `internal/chat/chatcore`) | internal/chat/inkling2 holds Inkling 2's <|message_*|>/<|content_*|> prompt and tool rendering, reasoning effort levels, reply stream splitter, and tool-call parser below chat (CH3). It imports only internal/chat/chatcore and the standard library. |
| chat-toolwire-leaf | `internal/chat/toolwire`, tests included | any goinfer package; (`internal/chat/toolwire` may import `internal/chat/chatcore`) | internal/chat/toolwire holds ChatML/Hermes, Qwen3.5 XML, Mistral, Llama-3, and Flint tool prompt renderers and parsers, schema-validated trailing fenced JSON call extraction, and ProseStreamer/StreamableLen below chat (CH4). It imports only internal/chat/chatcore and the standard library. |
| chat-reasoning-leaf | `internal/chat/reasoning`, tests included | any goinfer package; (`internal/chat/reasoning` may import `internal/chat/chatcore`, `tokenizer`) | internal/chat/reasoning holds checkpoint thinking-mode detection, ThinkSplitter, UTF-8 rune-safe ReplySplitter, and token-level reasoning/call budgets below chat (CH5). It imports only internal/chat/chatcore, tokenizer, and the standard library. |
| vlprep-leaf | `internal/runtime/vlprep`, tests included | any goinfer package; (`internal/runtime/vlprep` may import `decoder/arch`, `decoder/resident`, `internal/runtime/archparts`, `internal/runtime/cpuengine`, `internal/runtime/kvmgr`, `internal/runtime/residency`, `internal/runtime/rope`) | internal/runtime/vlprep holds multimodal sequence preparation below decoder: placeholder span validation, raw-feature splicing, resident block/claim conversion, window/DeepStack/m-RoPE readiness guards, Gemma 4 row builders, CPU multimodal prefill walkers, and prefill KV upload (VL1-VL3). It never imports decoder. |
| moecache-leaf | `internal/runtime/moecache`, tests included | any goinfer package | internal/runtime/moecache holds host-side MoE expert slot LRU residency, provisional admission rollback, stage demand accounting, and expert-major (row, rank) batch grouping shared across GPU backends (GPU1). It imports no goinfer package. |
| batchplan-leaf | `internal/runtime/batchplan`, tests included | any goinfer package; (`internal/runtime/batchplan` may import `decoder/resident`) | internal/runtime/batchplan holds multi-sequence ragged sequence ordering, consecutive-slot row validation, post-RoPE query temperature scaling, and step-width piece slicing shared across GPU backends (GPU2). It imports only decoder/resident and the standard library. |
| vision-imgproc-leaf | `internal/vision/imgproc`, tests included | any goinfer package | internal/vision/imgproc holds the pure image math under internal/vision: bilinear resize with normalization, torchvision's antialiased bicubic and bilinear resizes, aspect-ratio-preserving target sizes, and patch unfolding. It imports no goinfer package and nothing outside the standard library. |
| vision-imgdecode-leaf | `internal/vision/imgdecode`, tests included | any goinfer package; anything outside the standard library but `golang.org/x/image/webp` | internal/vision/imgdecode is the one place an uploaded image is decoded: it registers PNG, JPEG, GIF and WebP and checks a decoded image against its header. It imports no goinfer package, and from outside the standard library only the WebP decoder (maintainer decision, 2026-12-17: the root module may take golang.org/x/image for WebP input). |
| giwkv-leaf | `internal/runtime/giwkv`, tests included | any goinfer package; (`internal/runtime/giwkv` may import `internal/runtime/cpuengine`, `internal/runtime/giwcodec`) | internal/runtime/giwkv implements the .giw-kv session snapshot format below decoder: CPU KV cache and token encode, header and CRC reading, and the geometry, allocation-ceiling and payload-length guards on decode. It imports only internal/runtime/cpuengine, internal/runtime/giwcodec and the standard library, never decoder. |
| webgpu-wgsl-leaf | `backend/webgpu/internal/wgsl`, tests included | any goinfer package | backend/webgpu/internal/wgsl holds the pure WGSL compute shader source strings for the WebGPU backend (WGK2). It is cgo-free and imports no goinfer package. |
| webgpu-shadermod-leaf | `backend/webgpu/internal/shadermod`, tests included | any goinfer package | backend/webgpu/internal/shadermod is a cgo shim over one wgpu-native call. It works on the binding's types alone and imports no goinfer package. |
| webgpu-towers-leaf | `backend/webgpu/internal/towers`, tests included | any goinfer package; (`backend/webgpu/internal/towers` may import `backend/webgpu/internal/kernels`, `internal/runtime/mem`, `internal/testgate`, `internal/vision`, `multimodal`) | backend/webgpu/internal/towers holds the standalone WebGPU vision tower accelerators below backend/webgpu (WGK1). It never imports backend/webgpu or decoder. |
| cuda-towers-leaf | `backend/cuda/internal/towers`, tests included | any goinfer package; (`backend/cuda/internal/towers` may import `backend/cuda/internal/gpudev`, `backend/cuda/internal/wpack`, `internal/audio`, `internal/runtime/mem`, `internal/runtime/whisper`, `internal/testgate`, `internal/vision`, `multimodal`) | backend/cuda/internal/towers holds the standalone CUDA vision and audio tower accelerators below backend/cuda (GTW2). It never imports backend/cuda or decoder. |
| metal-towers-leaf | `backend/metal/internal/towers`, tests included | any goinfer package; (`backend/metal/internal/towers` may import `backend/metal/internal/gpudev`, `backend/metal/kernels`, `embeddinggemma2`, `internal/audio`, `internal/runtime/f16`, `internal/runtime/mem`, `internal/runtime/whisper`, `internal/testgate`, `internal/vision`, `multimodal`) | backend/metal/internal/towers holds the standalone Metal vision, audio and embeddinggemma2 tower accelerators below backend/metal (GTW1). It never imports backend/metal or decoder. |
| loraload-leaf | `internal/runtime/loraload`, tests included | any goinfer package; (`internal/runtime/loraload` may import `decoder/arch`, `internal/runtime/archparts`, `internal/runtime/cpuengine`, `internal/runtime/wbuild`) | internal/runtime/loraload reads PEFT LoRA adapters below decoder: adapter_config.json rank and scale, safetensors lora_A/lora_B pairing, target and shape validation, the in-place f32 merge, and per-layer compute-time delta indexing. It never imports decoder. |

<!-- imports:end -->
