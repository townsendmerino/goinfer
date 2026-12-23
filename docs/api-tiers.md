# API stability tiers — what v1.0 semver-binds

> **STATUS: SIGNED OFF 2026-08-18 (decider: Francis).** This is the v1.0 gate's §3 deliverable —
> the declaration §0 of `release-1.0-gate.md` says is owed. It is written from the **actual
> exported surface at HEAD**, enumerated with `go doc`, not from memory.
>
> **The split takes effect AT the v1.0 tag, not at this sign-off.** Until then goinfer is still
> pre-1.0 and everything can move; what is settled now is *which* surfaces v1.0 will bind, so the
> apidiff baseline has something to check against and the RC's docs have something to cite. The
> three open questions at the bottom are their own gate lines and are NOT decided here.

Two tiers, following aikit's precedent (its README §"Stability tiers"), for one reason: a 1.0 that
promises everything promises nothing, and a 1.0 that promises nothing is not a 1.0. The split says
which parts you can build on and which parts are still moving — and **the Experimental list is
explicit, never "whatever is not listed above"**, so a surface cannot end up outside the promise by
being forgotten.

## Hard — the 1.0 compatibility guarantee

From v1.0 these follow semver: no breaking change before a v2.0.

### `decoder` — load and generate

- `decoder.Load`, `decoder.LoadGGUFBytes`
- `decoder.DefaultOptions`: the binaries' load settings. The function is Hard; the values it returns are the binaries'
  defaults and change with them, as release notes record
- `decoder.Options` — the field SET is Hard, and specifically **`Options.Quant`** (with its
  values `""`, `int8`, `int8int8`, `int4`; new values may be ADDED) and **`Options.LoRA`** (the
  load-time adapter path). **Individual fields that name an Experimental subsystem are
  Experimental** (see below), because the option exists only to reach it.
- `decoder.Model`: `Close`, `Config`, `Dims`, `Quant`, `NewCache`, `NewSession`, `Generate`
- `decoder.Session`: `Generate`, `Reset`, `Tokens`, `Snapshot`, and `Model.LoadSession`
- `decoder.SamplingParams`, `decoder.Generation` (`Err`), `decoder.ErrClosed`, `decoder.KVCache` as an opaque handle
- `decoder.Config` as a READ surface (what a loaded model reports). It is an alias of `decoder/config.Config`, listed in
  `testdata/apidiff/hard_tier_aliases.txt`: every source use is unchanged, but a value's `%T`, its `reflect` `String` and `PkgPath`,
  and so gob's type names, read `config.Config` and `.../decoder/config`, not `decoder.Config`.

### `decoder/config`

- `config.Config`, the type `decoder.Config` aliases: every field and method `decoder.Config` had at the baseline (`Config.*` in
  the list). The promise moved with the type: `scripts/apidiff_check.sh` compares the baseline's `decoder` with `decoder/config`
  and judges `Config`'s own lines there. Users of `decoder.Config` reach no other name in this package.

### `tokenizer`

- `tokenizer.Load`, `LoadGGUF`, `LoadGGUFBytes`, `LoadJSONBytes`
- `tokenizer.Tokenizer`: `Encode`, `EncodeSegments`, `Decode`, `DecodePiece`, `NewStream`, `TokenText`,
  `TokenID`, `Has`, `Special`, `ChatTemplate`
- `tokenizer.Stream`: `Write`, `Flush`
- `tokenizer.Segment`, `tokenizer.SpecialTokens`

### `chat`

- `chat.Detect`, `chat.DetectFor`, `chat.Meta`, `chat.ErrUnknownTemplate`
- `chat.Template`: `Name`, `Render`, `RenderSegments`, `ParseToolCalls`, `StopIDs`, `PrepareTokenizer`
- The named constructors: `ChatML`, `Gemma3`, `Gemma4`, `Harmony`, `Llama3`, `Mellum2`, `Mistral`
- `chat.Turn`, `chat.Tool`, `chat.ToolCall`, `chat.Stops`, `chat.Segment`

**Adding a template constructor is not a breaking change**; changing what an existing one renders
for a given input IS, because callers pin prompts against it.

### `constrain`

- `constrain.Grammar` (interface), `constrain.NewMasker`, `constrain.Masker`'s
  `Process`, `MaskAt`, `Commit`, `Reset`, `CanEnd`, `StopWhenComplete`, `ForcedRun`,
  `ForcedBytesRun`, `GrammarClone`
- `constrain.TokenBytes`, `constrain.SchemaFromStruct`, `constrain.GrammarFromStruct`, `constrain.TemplateFromStruct` (the
  README's structured-output API)
- `constrain.JSONSchema`, the grammar for a JSON Schema document. It holds a string's `format` for `date`, `time`,
  `date-time`, `uuid`, `ipv4` and `email` (any other format is an annotation). Supporting a keyword it refuses today is
  not a breaking change; accepting fewer outputs for a schema it compiles is

### `cmd/serve` — the operator surface

- **HTTP**: `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`,
  `/v1/messages`, `/v1/messages/count_tokens`; `GET /v1/models`, `/health`. Request/response
  shapes follow the upstream OpenAI and Anthropic specs they implement — **their compatibility is
  the promise; our field ORDER and any extension fields are not.**
- **Flags**: `-addr`, `-api-key`, `-tls-cert`, `-tls-key`, `-served-model-name`, `-quant`,
  `-backend`, `-ctx`, `-max-inflight`, `-max-queue`, `-max-body-bytes`, `-kv-sessions`,
  `-session-dir`. (N-39: this list named `-name` and `-ctx-size`, neither of which the binary
  has — a Hard-tier contract naming flags that do not exist.)
  Removing or renaming one of these, or changing its default in a way that changes behaviour, is
  breaking.
- `/admin/models/load` and `/admin/models/unload` are Hard **only in that `-allow-admin` gates
  them**; their bodies are Experimental (see below).

### `docs/env-vars.md` becomes contract, not documentation

The **operator-facing** variables the registry curates (its "Serving", "Residency & MoE" and
equivalent sections — 26 documented rows at the time of writing) are Hard: removing one, or
changing what it does, is breaking. **The ~130 grep-derivable test/diagnostic knobs are
Experimental** and the registry already separates them; that separation is now load-bearing rather
than editorial.

## Experimental — ships in 1.0, explicitly OUTSIDE the guarantee

Real, supported, and used in production paths here — but they may change in any release, minor or
patch. Pin a version if you depend on them. Each graduates when it settles.

- **The library's logger.** `decoder.SetLogger`.
- **Load's error kinds.** `decoder.ErrUnsupportedModel`, `ErrUnknownQuant`, `ErrUnknownBackend`, for `errors.Is`, and
  `ErrBackendDeclined` with the `Options.RequireBackend` that asks for it (a named backend's decline becomes Load's error).
- **Jinja chat templates.** `chat.CompileJinja` and `JinjaConfig`: a `Template` interpreted from a checkpoint's own Jinja
  chat template, for one no named constructor matches.
- **DeepSeek-V3, GLM-4.5, Phi-4 and Llama 4 templates.** `chat.DeepSeekV3`, `chat.Glm45`, `chat.Phi4`, `chat.Phi4Mini` and `chat.Llama4`, the
  native renderers `Detect` picks for those checkpoints' released templates.
- **Per-field confidence.** `constrain.Masker`'s `CaptureConfidence` and `FieldConfidence`, with `ConfidenceOptions` and
  `FieldConfidence`.
- **Tool-call wiring.** `chat.Template`'s `ToolGrammar` (the masker for a turn that may call a tool), `ToolCallWrapper`,
  `CallsGrammar`, `ToolCallOpener`, `ParseToolCallsFor` and `SplitThink`, and
  `constrain.ToolCallsGrammar`, `NamedToolCallsGrammar`, `BareKeyToolCallsGrammar`, `ToolSpec`, `NewLazyMasker` and `LazyMasker`: the parts a
  caller assembles a constrained tool call from (`ParseToolCalls` itself is Hard, above).
- **Fit and placement reports.** `decoder.FitDeclineError`, `ErrWontFitResident` and `ResidentDeclineError`, and
  `Model.EffectiveBackend`, `BackendReport` and `CPUConcurrentSafe`: what a load or a backend decided, and why.
- **Recommended sampling and tokenizer diagnostics.** `decoder.SamplingParamsFor` (converting `Config.Sampling` /
  `RecommendedSampling` to `SamplingParams`, including `RepetitionPenalty` to `RepeatPenalty`),
  `tokenizer.Tokenizer.PreTokenizerDecline`, and `chat.Template.Stops`.
- **The short library path.** The `infer` package: `Open` with its `Option`s (`WithOptions`, `WithModifyOptions`,
  `WithQuant`, `WithBackend`, `WithTemplate`, `WithDirectLoad`, `WithContext`), `Model` (`Chat`, `StreamChat`,
  `NewSession`, `Embed`, `EmbedQuery`, `Rerank`, `RecommendedSampling`, `Decoder`, `Tokenizer`, `Template`, `Close`),
  `Session`, `RerankScore`, `GenerateStruct`, `Options` (including `ReasoningBudget`), `DefaultMaxTokens`, `Reply`,
  `Turn`, `ThinkMode` (`ThinkTemplate`, `ThinkOn`, `ThinkOff`), `User`, `Assistant`, `ErrTruncated` and
  `ErrEmbeddingOnly`. What it composes (`decoder`, `tokenizer`, `chat`, `constrain`) is Hard where listed
  above.
- **Reranking over HTTP.** `POST /v1/rerank`: the prompt behind the scores, and so the scores, may change.
- **Embeddings.** The `embeddinggemma2` package (EmbeddingGemma 2's text, image and audio encoders).
- **Template resolution.** `chat.ResolveTemplate`, `ValidTemplateMode`, `TemplateModes`, `TemplateFamilies` and
  `ErrRawMode`: choosing between the native renderers and the Jinja engine, as `--chat-template` does.
- **The backend/residency seam.** `decoder.Backend`, `RegisterBackend`, `QuantBackend`,
  `QuantBatchBackend`, `ResidencyBackend`, `Prefiller`, `ResidentForward`,
  `ResidentCapped`, `ResidentDrafterHost`, `ResidentBlockDrafter`,
  `ResidentFeature`, `ResidentEligible`, `ResidentBackendFeatures`, and **every `*Resident*`
  method on `Model`**. This is the seam the `backend/webgpu/`, `backend/cuda/` and `backend/metal/` submodules bind to; it
  moves whenever a family is ported.
- **The KV geometry.** `decoder.KVGeometry`, `KVGroup`, `KVState`, `KVRetention` and its values,
  `KVClass`, `KVClassMap`, `KVBlockRows`, `KVSlotRow`, and `Architecture.KVGeometry` /
  `Model.KVGeometry`. They are the KV manager's types under decoder names, for the backends,
  and they move with that program.
- **Family descriptors and weights.** `decoder.Architecture`, `Weights`, `LayerWeights`,
  `MoEConfig`, `ActKind`, `NormKind`, `NormPlacement`, and the `qwen35Params`-class internals they
  carry. A new family routinely adds fields here.
- **The engine package.** `engine.Engine`, `Local` (the engine a loaded model generates on in this process) and its
  `SessionPool`, `Request` with its `Media` (an image or audio turn: `MediaKind` and its five kinds), `Report`, and
  `Stream` (what `Start` returns) with its constructors `NewStream` and `GenerationStream`: what the serving shell asks
  of a model (`docs/completed/task-subsystems-2026-10.md`, SB7). Its request, scope and logprobs are `decoder`'s own types; the shell's
  model handle stays internal. `engine/enginetest` holds its fake, `Scripted`.
- **Speculative decoding and drafters.** `Drafter`, `NgramDrafter`, `GrammarDrafter`,
  `RouterDrafter`, `DFlashDrafter`, `DSparkDrafter`, `ConfidentDrafter`, `AdaptiveDepth`, `BlockSpec`, `BlockSpecOptions`, `BlockDrafterWeights`,
  `DrafterGeometry`, `DrafterLayerWeights`, `SpecStats`, `SpecTrace`, `DraftInfo`,
  `OutcomeRecorder`, and every `Model.Generate*Speculative*` entry point. (`EagleHead` / `EagleState` and the
  EAGLE entry points were removed 2026-09-24 — killed on CPU wall-clock, see `docs/spec/05-eagle3-head.md`.)
- **Multimodal.** `Model.GenerateVL`, `GenerateQwenVL`, and the `multimodal` package.
- **Per-turn telemetry on the wire.** The responses' `timings` object and the opt-in `cost` report (the request's
  `"goinfer": {"cost": true}`), and `decoder.ResidentRuntimeSubsystem.CostSpan` behind it (`docs/server.md`, "Per-turn timings and cost").
  Their fields may be added to or renamed until they settle; no standard field changes.
- **Adapters at compute time.** `Model.LoadAdapter`, `HasAdapter`, `Session.UseAdapter`,
  `Session.ClearAdapter`, and `Options.LoRA`'s multi-adapter behaviour.
- **Diagnostics and capture.** `Model.ForwardCapture`, `ForwardSubCapture`, `HiddenLast`,
  `DecodePath`, `PrefillPath`, `PrefillPathReporter`, `ResidentDecline`, `MmapByteOffset`, and `Generation.ResidentDeclined`
  (why one generation ran on the CPU on a resident model).
- **Serialization plumbing.** `SerializeWeights`, `SerializeWeightsTo`, `StreamTranscodeGGUF`,
  `TranscodeGIW`, `TranscodeGIWTimed`, `TranscodeGIWLoRA`, `TranscodeGIWLoRATimed`, `TranscodePhases`, `GIWAdapterLoRA`,
  `SidecarPath`, `SidecarPathIfFresh`, `SidecarPathIfCurrent`, `SidecarState`, `DefaultToSidecar`,
  `DirSidecarApplies` (the sidecar cache `Load` uses by default; `Options.DirectLoad` itself is in the Hard field set),
  `SerializeError`, `SnapshotError`, `NewModel`, `CheckGiwQuantMatch`, `GiwPath`. (The `.giw`
  FORMAT promise is a separate line — see Open questions.)
- **Load-path checks for the commands.** `SidecarPreflight`, `PreflightSidecarLoad`, `PreflightSidecarLoadAvailable` and
  `EnsureSidecarForLoad`, the checks a sidecar load makes on a source's header before it writes the file. They are exported for
  goinfer's own load path and `fit`, which need the guard state `decoder` keeps unexported; they are not meant for library use.
- **Tuning knobs.** `SetDecodeParallelThreshold`, `DefaultDecodeParallelThreshold`,
  `ErrBlockSpecUnsupported`.
- **`Options` fields that reach the above**: `Backend`, `KVPrecision`, `KVQuant`,
  `MoECacheExperts`, `MoECacheSlots`, `StreamWeights`, `WeightCacheBytes` and their `serve` flag
  twins (`--backend`'s non-cpu values, `--kv` — one KV-precision flag for every backend since 2026-09-25,
  `--kv-quant` its deprecated CPU-only override — `--moe-cache-*`,
  `--stream-weights`, `--drafter`, `--spec`, `--adapter`, `--vision-*`, `--exact-prefill` / `--cpu-exact-prefill`
  (`--metal-fast-prefill` and `--cpu-fast-attention` were removed 2026-09-25 — a no-op and a duplicate),
  `--embed-*`, `--require-backend`, `--allow-admin` bodies). `Options.Quant` and `Options.LoRA` are
  Hard and listed above.
- **Checkpoint fetching.** The `pull` package — `Resolve`, `IsRef`, `ParseRef`, `Ref`, `File`,
  `List`, `Select`, `CheckAccess`, `Download`, `CacheDir`, `CacheRoot`, `Curated`, `CuratedNames`,
  `CuratedTier`, `HumanBytes`, `Search`, `SearchResult` — and the `hf:`/`demo:` reference form accepted by `--model` and
  `goinfer-chat`/`goinfer-serve`. It was `internal/modelpull` until 2026-09-02 and is exported
  because a library caller embedding goinfer needs the same first step the CLIs and the web UI
  take. Experimental because the reference syntax and the curated tier list are both expected to
  move; the CACHE LAYOUT is not a promise either. **A plain path passed to `--model` is returned
  untouched and is Hard as before** — the reference form is additive, and `TestResolve_pathsAreUntouched`
  is what holds that line.
- **The server as a library.** The `server` package — `NewHandler` and `Transport` — serves `goinfer-serve`'s HTTP
  API from a handler in the caller's process. The HTTP API it carries is the Hard contract listed under `cmd/serve`;
  the two Go functions, and which flags `NewHandler` refuses, are what may move.
- **The submodules themselves** — `backend/webgpu/`, `backend/cuda/`, `backend/metal/`, `demo/agent` — are Experimental as
  packages regardless of their tag numbers (see Open questions on posture).

## What this page does NOT decide

1. **Submodule tag posture** — do `backend/webgpu/`, `backend/cuda/`, `backend/metal/`, `demo/agent` tag `v1.0.0` alongside
   the core or stay on their own 0.x series? `release-1.0-gate.md` §3 carries it; aikit kept
   `gpu/` at 0.x. Either is fine, undecided is not — the tag-day script needs to know.
2. **The `.giw` / `.giw-kv` format promise** — read-N−1, reserved-header forward-compat, or
   documented rebuild-on-minor. §3 owes one sentence that both the code comment and the README
   cite. Today they say "rebuild per minor" with a version guard that fails loud.
3. **The apidiff baseline** — §3 requires it clean across at least one minor, in CI, against this
   Hard list. That is what turns this page from a promise into a gate.

## Why the split falls where it does

The Hard list is small on purpose, and it is exactly the surface the demos, `cmd/serve` and the
README examples use: load a model, tokenize, render a chat prompt, generate, optionally constrain.
That surface has been stable in practice for several minors — it is the part where a break would
strand users who never asked for a backend detail.

Everything in the Experimental list moves for a REASON that is still live: a new family adds
descriptor fields, a ported family changes the residency seam, a drafter's economics change its
interface. Freezing those at 1.0 would either stop the work or make the promise a lie within a
minor. Naming them is the honest alternative — and it is naming, not omission, so a reader can tell
the difference between "excluded" and "forgotten".
