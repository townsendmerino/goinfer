# Repository layout

A map of the tree. Paths are relative to the repository root; every row was checked against the tree.

## Moved

- `cuda/` -> `backend/cuda/` (`module github.com/townsendmerino/goinfer/cuda` -> `github.com/townsendmerino/goinfer/backend/cuda`)
- `metal/` -> `backend/metal/` (`module github.com/townsendmerino/goinfer/metal` -> `github.com/townsendmerino/goinfer/backend/metal`)
- `gpu/` -> `backend/webgpu/` (`module github.com/townsendmerino/goinfer/gpu` -> `github.com/townsendmerino/goinfer/backend/webgpu`, `package gpu` -> `package webgpu`)
- `internal/{serveapp,chatapp,cliutil,fitcmd,decidecmd,pullcmd,inproc,connect,loadflags}` -> `internal/app/<pkg>` (package clause unchanged)
- `internal/{swapguard,prezerolint,paritykey,movedpaths,servecheck,memgate}` -> `internal/guard/<pkg>` (package clause unchanged)
- `internal/{hwcensus,hwreport,kernelprint,sb2census,towerid}` -> `internal/diag/<pkg>` (package clause unchanged)
- `internal/{giw,mem,kvmgr,f16,mamba2,whisper,scheduler,adapter,hybridattn,program,modelload,prequant,diskfree,sampling}` -> `internal/runtime/<pkg>` (`internal/mem/probe` -> `internal/runtime/mem/probe`; package clause unchanged)

## Modules and the workspace

Seven modules are developed together; an eighth `go.mod`, `.github/actions/staticcheck/`, only pins the CI linter build
(`go run ./cmd/lint` uses it) and is not part of the workspace.

The `go.mod` in `docs/` and in the testdata directories that hold model files declares nothing to build: it keeps that
directory out of the root module's zip, so `go get` does not download it (`internal/guard/modzip` holds the list). A new
model fixture goes under one of those directories.

| Path | Module path | Published |
|---|---|---|
| `.` | `github.com/townsendmerino/goinfer` | tagged `vX.Y.Z` |
| `backend/webgpu/` | `.../goinfer/backend/webgpu` | tagged `backend/webgpu/vX.Y.Z` (formerly `gpu/vX.Y.Z`) |
| `backend/cuda/` | `.../goinfer/backend/cuda` | tagged `backend/cuda/vX.Y.Z` (formerly `cuda/vX.Y.Z`) |
| `backend/metal/` | `.../goinfer/backend/metal` | tagged `backend/metal/vX.Y.Z` (formerly `metal/vX.Y.Z`) |
| `demo/agent/` | `.../goinfer/demo/agent` | tagged `demo/agent/vX.Y.Z` |
| `apps/sdktest/` | `.../goinfer/sdktest` | never tagged; tests only |
| `apps/site/` | `.../goinfer/site` | never tagged; the website generator |

**`go.work` is gitignored and required for cross-module work.** The submodule `go.mod` files carry no `replace`, so a
submodule built without a workspace resolves the root from the proxy at its last published tag (`RELEASING.md`). Create it
with `scripts/make_work.sh` (copies `go.work.example`, which lists all seven modules, to `go.work` when absent) and it builds
from a clean clone. Without a `go.work` in the repo, Go walks up and uses one in a parent directory, and a `GOWORK` environment variable overrides both; `make_work.sh` warns about the second and fixes the first. A local aikit checkout is an optional extra `use` line, commented in the example.

Untagged, `backend/cuda/` does not build on its own (`backend/cuda/internal/gpudev` needs the `cuda` build tag); see CLAUDE.md for the tags.

## Library packages (root module)

| Path | What it is |
|---|---|
| `decoder/` | the decoder-only transformer runtime: loaders, forward passes, KV cache, fit guards, the `.giw` sidecar |
| `decoder/config/` | checkpoint `Config` JSON loading, family defaults and validation; a leaf importing no goinfer package |
| `decoder/arch/` | resolved `Architecture` descriptor, `Weights`, `LayerWeights`, feature flags, KV geometry and `LoadProfile`; a leaf below `decoder` (rule `arch-leaf` in `internal/layout/imports.json`), aliased from `decoder/zz_arch_alias.go` |
| `internal/runtime/archparts/` | per-family parameter/weight structs and internal shape helpers below `decoder/arch` (rule `archparts-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/families/` | per-family architecture adapters (`arch_*.go`, `gemma12.go`), `model_type` registry (`Resolve`), and safetensors tensor-name schemas below `decoder` (rule `families-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/giwcodec/` | `.giw` binary weight-bundle writer, reader, shape validator, island bf16/f32 helpers, arm64 row4 emitter, and target policy below `decoder` (rule `giwcodec-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/wbuild/` | safetensors and GGUF weight builders, weight quantization, row streaming, arm64 row4 repacking, and `.giw` streaming sinks below `decoder` (rule `wbuild-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/cpuengine/` | CPU transformer forward engine, KV cache internals, decode scratch, attention/MLP/recurrent-mixer kernels, matmul dispatch, and batched prefill/decode walkers below `decoder` (rule `cpuengine-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/memprice/` | pure per-backend weight, KV, recurrent-state, decode-scratch, and allocator byte pricing over `decoder/arch` and `internal/runtime/program` below `decoder` (rule `memprice-leaf` in `internal/layout/imports.json`) |
| `decoder/fit/` | the types the fit guard and the placement planner hand their callers (`Plan`, `PlanRequest`, `Placement`, `FitAnswer`, `FitDeclineError`); a leaf over `internal/runtime/mem` |
| `decoder/resident/` | the contract a resident backend implements: the four subsystem interfaces, `SubsystemProvider`, `Forward` (the base every resident implements), the drafter host and the small data their signatures carry; a leaf over `internal/cost` and `internal/runtime/adapter`, aliased from `decoder` as `decoder.Resident*` |
| `decoder/quant/` | safetensors checkpoint quantization config parsing and weight reconstruction (`Reconstructor`, `RowStreamReconstructor` for FP8, GPTQ, AWQ, NVFP4, MLX); a leaf over `aikit/embed` (its `SafetensorsFile`; it imports no goinfer package, rule `quant-leaf` in `internal/layout/imports.json`) |
| `decoder/interp/` | opt-in forward-pass interpretability trace specifications, captured intermediate records (neuron spikes, head attention weights and entropy, MoE router decisions, sublayer contributions), and pure top-K/entropy/margin extractors; a leaf importing no goinfer package (rule `interp-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/rope/` | rotary position embeddings: the NeoX, interleaved and m-RoPE rotations, the `rope_scaling` and `rope_parameters` parsers and the inverse-frequency tables they resolve to (`Apply`, `At`, `ApplyMRoPE`, `ComputeInvFreq`, `ParseScaling`, `ParseParameters`, `Scaling`); a leaf importing no goinfer package that `decoder` calls (rule `rope-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/ggufconfig/` | a GGUF's metadata read into a `Config`, one reader per `general.architecture` in a file per family, with the file's recommended sampling (`Read`, `ValidateDims`, the metadata ceilings); a leaf over `decoder/config` and `aikit/embed` that `decoder`'s GGUF loader calls (rule `ggufconfig-leaf` in `internal/layout/imports.json`) |
| `internal/testassets/` | the heavy-test-asset resolver over `testdata/assets.json` (`Lookup`): the one predicate for whether an asset is present, imported by test wrappers (`decoder.AssetPathForTest`, decoder's `assetPath`); a leaf importing no goinfer package and not `testing` (rule `testassets-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/normact/` | the CPU forward's row norms (`RMS`, `RMSInto`, `Layer`, `LayerInto`) and elementwise activations (`SiLU`, `ReLU2`, `GELUErf`, `GELUTanh`); a leaf importing no goinfer package that `decoder` calls (rule `normact-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/kvsnap/` | GPU-to-host prefix KV snapshot LRU store, `resident.KVHostBudget` accounting, candidate/covering matching, and boundary/recurrent cut planning below `decoder` (rule `kvsnap-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/paging/` | MoE expert paging, pread expert buffer pool, and dense layer paging below `decoder` (rule `paging-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/blockdraft/` | DFlash and DSpark block drafters, weight streaming, and resident byte estimators below `decoder` (rule `blockdraft-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/residency/` | resident subsystem resolution, KV scope, resident decode batcher, slot reuse/sharing, host snapshot orchestration, and recurrent checkpoints below `decoder` (rule `residency-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/sidecar/` | `.giw` sidecar transcoding, GGUF metadata extraction, projected and LoRA sidecars, and readback helpers below `decoder` (rule `sidecar-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/specdecode/` | speculative decoding drafters, trace collection, adaptive depth, optimistic-forward overlap, and verification loops below `decoder` (rule `specdecode-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/vlprep/` | multimodal sequence preparation below `decoder`: placeholder span validation, raw-feature splicing, resident block/claim conversion, sliding-window / DeepStack / m-RoPE readiness guards, Gemma 4 row builders, CPU multimodal prefill walkers, and prefill KV upload (rule `vlprep-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/giwkv/` | the `.giw-kv` session snapshot format below `decoder`: CPU KV cache and token encode, header and CRC reading, and the geometry, allocation-ceiling and payload-length guards on decode (rule `giwkv-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/loraload/` | PEFT LoRA adapter loading below `decoder`: `adapter_config.json` rank and scale, safetensors `lora_A`/`lora_B` pairing, target and shape validation, the in-place f32 merge, and per-layer compute-time delta indexing (rule `loraload-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/moecache/` | host-side MoE expert slot LRU residency, provisional admission rollback, stage demand accounting, pool-fitted row-run slicing, and expert-major `(row, rank)` batch grouping shared across `backend/cuda` and `backend/metal` (rule `moecache-leaf` in `internal/layout/imports.json`) |
| `internal/runtime/batchplan/` | multi-sequence (`MC3`) ragged sequence ordering, consecutive-slot row validation, post-RoPE query temperature scaling, and step-width piece slicing shared across `backend/cuda` and `backend/metal` (rule `batchplan-leaf` in `internal/layout/imports.json`) |
| `internal/vision/imgproc/` | the pure image math under `internal/vision`: bilinear resize with normalization, torchvision's antialiased bicubic and bilinear resizes, aspect-ratio-preserving target sizes, and patch unfolding; standard library only (rule `vision-imgproc-leaf`; `internal/vision` may import it under `towers-standalone`) |
| `internal/vision/imgdecode/` | the one image decoder every image entry point uses: PNG, JPEG, WebP (`golang.org/x/image/webp`) and a GIF's first frame, read header first so the caller bounds the pixel area before decoding (rule `vision-imgdecode-leaf`; `internal/vision` may import it under `towers-standalone`) |
| `infer/` | the short library path: a model opened with its tokenizer and chat template, a chat turn or a conversation that keeps its KV, a Go struct filled in, embeddings, reranking |
| `internal/embedders/` | a causal decoder as a last-token-pooling embedder, and EmbeddingGemma 2's device placement, for `/v1/embeddings` and `infer` (rule `embedders-leaf` in `internal/layout/imports.json`) |
| `engine/` | what the serving shell asks of a model: a generation from a prepared request |
| `server/` | the HTTP API (OpenAI and Anthropic routes, web UI) as a library handler |
| `internal/app/serveapp/` | HTTP serving shell behind `server/` and `cmd/serve`, backed by leaf subpackages `adminsock`, `anthropicapi`, `banner`, `batchapi`, `carriedids`, `jobs`, `media`, `netguard`, `responsesapi`, `sessions`, `stores`, `streamframe`, `systemone`, `towerfit`, `towers`, and `wirecore` (enforced by `serveapp-*-leaf` rules in `internal/layout/imports.json`) |
| `chat/` | chat templates, thinking scaffolds, and tool-call rendering and parsing, no Jinja engine, backed by leaf subpackages under `internal/chat/` (`chatcore`, `harmony`, `gemma4tools`, `inkling2`, `muse`, `toolwire`, and `reasoning`, enforced by `chatcore-leaf` and `chat-*-leaf` rules in `internal/layout/imports.json`) |
| `constrain/` | constrained decoding: JSON Schema and grammar logit masks |
| `tokenizer/` | the BPE tokenizers the models ship |
| `multimodal/` | vision and audio towers and preprocessing |
| `embeddinggemma2/` | the EmbeddingGemma 2 text encoder |
| `pull/` | resumable checkpoint download from HuggingFace |
| `internal/` | packages private to the root module, grouped under `internal/app/` (CLI/server apps and wiring), `internal/chat/` (dialect leaves and shared codec/reasoning primitives below `chat`), `internal/guard/` (lint/CI/memory/parity guards), `internal/diag/` (hardware census and reports), and `internal/runtime/` (execution, memory, KV, scheduler, model loading, sampling, and runtime kernels), plus top-level domain packages (`audio`, `batchio`, `clef`, `codec`, `confidence`, `config`, `cost`, `decide`, `fidelity`, `layout`, `vision`, `wrappedupload`), and `testgate`, the skip gates tests share (imported by `_test.go` files only); `internal/layout` holds repository-shape checks as tests |

## Tier 3: subpackages of `decoder/`

`decoder/` is one package of ~800 files. Tier 3 splits it one subsystem at a time, `decoder/fit` first (Francis, 2026-11-05;
`docs/releases/v0.25.0-plan.md` §2, ledger row T3-fit in `docs/completed/task-subsystems-2026-10.md`). A subpackage lives
**under** `decoder/`, named for the subsystem.

**The rule for what may import what.** A subpackage never imports `decoder` (that is a cycle: the loader calls it).
`decoder` imports the subpackage and re-exports its public types as aliases (`type Plan = fit.Plan`), so a move changes no
caller until the caller chooses to name the subpackage, and a backend that does so stops depending on the loader (the
`decoderRatchet` in `internal/layout`). Each subpackage has a rule in `internal/layout/imports.json` naming the goinfer
packages it may import; `TestLayout_arrows` enforces it. Aliases are deleted when the last caller has moved.

**The subpackages so far.** `decoder/fit` (the Order below), `decoder/config` (DC1) and `decoder/quant`. `quant` has no Order
of its own: it holds the FP8, GPTQ, AWQ, NVFP4 and MLX config parsing and reconstruction behind `Reconstructor` and
`RowStreamReconstructor`, and the weight builders call it directly, through `internal/runtime/wbuild/gptq.go`'s config parsing. The rules are
`fit-leaf` (may import `internal/runtime/mem`), `config-leaf` and `quant-leaf` (no goinfer package). `quant-leaf` forbids goinfer
packages only, so `quant` importing `aikit/embed` for `SafetensorsFile` is inside it; the rule is right and the layout row
now says so.

**Why `fit` cannot move whole.** The three files (`fitguard.go`, `fitplan.go`, `fitquery.go`) are the loader's front
end, not a leaf. Moving them and reading the compiler's errors names 43 identifiers they need from `decoder`:
`Config`, `Options`, `Model` and `quantMode` (43 uses); `resolveArchitecture`, `ResolveKV`, `kvBytesForCtx`, `buildDemandFor`,
`Admit`, `loadKnob`; the loader's own quantizer (`quantizeWM`, `wmBytes`, `parseQuant`, `mlaProjInt8`, `mambaProjInt8`);
and the checkpoint openers (`openCheckpointMmap`, `OpenGGUFMmap`, `ggufConfig`, `loadConfig`, `mapGIW`, `readGIWHeadReader`).
In the other direction 13 non-test `decoder` files call it (`model.go`, `prefill_budget.go`, `sidecar.go`, `weights.go`,
`metal_fitctx.go`, `residency.go`, ...), and 40 files outside `decoder/` (17 non-test) name its exported API. The decisions are already in `internal/runtime/mem`, which imports no goinfer package.

**Order.**
1. **Types** (done): `Placement`, `PlanRequest`, `Plan`, `FitAnswer`, `FitDeclineError`, `ErrWontFitResident` in `decoder/fit`, aliased
   in `decoder/fitalias.go`. No behavior change; the files outside `decoder/` that name them compile unchanged.
2. **Callers' imports** (done): backends, `internal/app/*`, `modelload` and `memgate` name `fit.X` instead of `decoder.X`.
3. **Price from neutral inputs** (done as far as it can go without a larger move). The checkpoint-byte estimators, the flat KV rate and the
   tensor-name classifiers are in `decoder/fit/weights.go` over tensor names, shapes and `fit.Rates`. The guard's *decisions* were
   never in `decoder`: `fitCheck.check()` hands plain numbers to `mem.HostCheck`, `decideGIWFitAt` to `mem.SolveGIW`, and
   `internal/runtime/mem` imports no goinfer package. What is left in `fitguard.go`, `fitplan.go` and `fitquery.go` is the adapter
   from `Config`, `Options`, `Architecture`, `BuildDemand` and `ResolveKV` to those numbers (`fitCheckFor`, `priceCtxAndKV`,
   `kvPricingFor`, `denseStreamable`, `estimateKVBytes`, `fitRates` and `quantBytesPerElem`, which measure the per-element prices through
   the loader's quantizer, `Model.Plan`, `FitQuery`) plus the stderr line `guardFit` prints. Moving the
   `fitCheck` struct to `fit` would only relocate fields that `mem.HostLoad` already carries, at the price of rewriting about ten
   test files that build it by field name, so it is not planned. The adapter stays in `decoder`: `Config` has moved to
   `decoder/config` (DC1), and moving `Options` and `Architecture` would not free it, since it also needs the registry and the
   backends' demand reports.
4. **The aliases stay.** `decoder.Plan`, `PlanRequest`, `Placement*`, `FitAnswer`, `FitDeclineError` and `ErrWontFitResident` are the library's
   published names (`Model.Plan` returns a `Plan`), and `decoder/fitalias.go` keeps them (Francis, 2026-11-06). `Config` left `decoder` for
   `decoder/config`; `Options` and `Architecture` stay (Francis, 2026-11-06; the record is `docs/completed/task-decoder-config-2026-11.md`).
   Moving `Options` is a new task when a subsystem names a consumer for it; `Architecture` leaves `decoder` as data, through
   `internal/runtime/program`, not as a package move.

## GPU backend modules

| Path | What it is |
|---|---|
| `backend/webgpu/` | the WebGPU backend (opt-in cgo build, tag `gpu`), plus `backend/webgpu/cmd/{chat,serve}` |
| `backend/webgpu/internal/shadermod/` | the one wgpu-native call the Go binding does not wrap: compiling a shader without loop counters (cgo; rule `webgpu-shadermod-leaf` in `internal/layout/imports.json`) |
| `backend/webgpu/internal/towers/` | standalone WebGPU vision tower accelerators below `backend/webgpu` (rule `webgpu-towers-leaf` in `internal/layout/imports.json`) |
| `backend/webgpu/internal/wgsl/` | cgo-free pure WGSL compute shader source tables for `backend/webgpu` (rule `webgpu-wgsl-leaf` in `internal/layout/imports.json`) |
| `backend/cuda/` | the CUDA backend (cgo-free, tag `cuda`), `.cu` kernels and `backend/cuda/cmd/{chat,serve}` |
| `backend/cuda/internal/towers/` | standalone CUDA vision and audio tower accelerators below `backend/cuda` (rule `cuda-towers-leaf` in `internal/layout/imports.json`) |
| `backend/metal/` | the Metal backend (tag `metal`), `backend/metal/cmd/{chat,serve}` |
| `backend/metal/internal/towers/` | standalone Metal vision, audio and `embeddinggemma2` tower accelerators below `backend/metal` (rule `metal-towers-leaf` in `internal/layout/imports.json`) |

## Binaries

| Path | What it is | Module |
|---|---|---|
| `cmd/serve/` | `goinfer-serve`, the server | root |
| `cmd/gate/` | the gate runner (`go run ./cmd/gate`), backed by leaf packages `internal/guard/gate{core,hygiene,quick,identity,release}` (enforced by `gate*-leaf` rules in `internal/layout/imports.json` and `TestGraders_arePure`) | root |
| `cmd/lint/` | CI's staticcheck, pinned and verified | root |
| `cmd/repotool/` | the repository tools (`go run ./cmd/repotool <subcommand>`): the day loop (`touched`), the timing lock and night queue (`timing-lock`, `night`), the citation and book lints, task-doc ledgers, the peer benchmark harness and its grader (`bench-peer`, `bench-peer-prefill`, `bench-peer-grade`), the changelog and site-build steps, the Homebrew and winget files of a release (`packaging`) | root |
| `cmd/testcmdtags/` | checks that a `go test` command line's tags compile the tests it names | root |
| `cmd/hostmem/`, `cmd/prequant/` | prints the memory figure the fit guard uses; builds a `.giw` bundle from a GGUF | root |
| `cmd/claude-guard/` | the Claude Code PreToolUse hook that refuses commands the repo rules forbid | root |
| `demo/chat/` | `goinfer-chat`, the single-shot chat binary (`build-embed.sh` bakes a model in) | root |
| `backend/{webgpu,cuda,metal}/cmd/{chat,serve}/` | the same two programs built with a backend | the backend module |
| `backend/cuda/cmd/nvrtc-compile/` | compiles a `.cu` kernel to PTX through NVRTC (`backend/cuda/build_ptx.sh`) | `backend/cuda` |
| `demo/agent/cmd/` | `agent-web`, `stdlib-agent`, `ken-stub` | `demo/agent` |
| `apps/site/cmd/build/` | the website generator (`site.yml` builds and deploys it) | `site` |
| `apps/examples/{confidence,embed,invoice,structured}/` | runnable library examples, each a `main` package with a test | root |

**Where each binary lives, and why** (decided in PR 3 of the Tier 2 layout move; a move would change the build and install
paths it names):

- The backend `cmd/` directories (`backend/{webgpu,cuda,metal}/cmd/{chat,serve}`) stay inside their backend module. They
  import the backend's packages, and the root cannot require its own submodules without a cycle, so they cannot move to the
  root `cmd/`. The root `cmd/serve` and `demo/chat` are the no-backend builds.
- `demo/agent/cmd/` stays inside `demo/agent`. That module is published (tags `demo/agent/vX.Y.Z`) and keeps its MCP SDK
  out of the root `go.mod`; moving its binaries to the root would pull that dependency in.
- `apps/site/cmd/build/` stays inside `apps/site`. The site is never tagged, and its generator imports its own packages.
- `demo/chat/` stays. It is a root-module `main` package, and `go install github.com/townsendmerino/goinfer/demo/chat@latest`
  is a documented install path (README, the release template, and the readme-smoke check). Moving it changes that path for
  every installer; if it moves later, the install line changes with it.
- `apps/examples/*` stays. Each example is linked from the docs and tested in place.

## Satellites

Not part of the library; nothing in the root imports them. `sdktest/`, `site/` and `examples/` live under `apps/`. `demo/` stays at the root on purpose: `demo/agent` is published (tags `demo/agent/vX.Y.Z`), and a subdirectory module's tag prefix must equal its directory, so moving it would break its tags; `demo/chat` stays beside it.

| Path | What it is | Module |
|---|---|---|
| `demo/agent/` | MCP-SDK agent demo (kept separate so the SDK stays out of the root `go.mod`) | `demo/agent` |
| `demo/demo.tape`, `demo/mellum2-gpu.tape` | VHS recordings for the README demo | none |
| `apps/sdktest/` | the official OpenAI and Anthropic SDKs against the in-process server | `sdktest` |
| `apps/site/` | goinfer.dev source and generator | `site` |
| `apps/examples/{confidence,embed,invoice,structured}/` | runnable library examples, each with a test | root |

## Test assets

| Path | What it is |
|---|---|
| `testdata/` | tiny deterministic checkpoints (committed, see `.gitignore` exceptions), goldens (`*_golden.json[.gz]`), `assets.json` (heavy-test assets), `env_reads.txt`, `gate/`, `decisions/` |
| `decoder/selftestdata/` | the tiny checkpoints embedded for the startup GPU self-test |
| `<pkg>/testdata/` | per-package fixtures (for example `chat/testdata/`) |
| `docs/measurements/`, `docs/completed/` | dated measurement records and archived task docs |

## Documentation

`docs/` holds design docs, `docs/book/` the inference primer, `docs/code-notes/` per-package notes, `docs/measurements/`
records. The queues, task docs, plans and the generated citation index are in a private notes checkout beside the repository (`../goinfer-notes`: `queues/`, `tasks/`, `plans/`; see `docs/README.md`). `changelog.d/` holds unreleased changelog fragments (folded into
`CHANGELOG.md` at release).

## scripts/

59 files: shell glue, the git hooks, a few fixture generators and their prompt data. The repository tools that used to be
Python scripts here are `go run ./cmd/repotool <subcommand>` (the script name with hyphens: `touched`, `timing-lock`,
`night`, `citation-lint`, `bench-peer`, `task-docs`, ...). Files are referenced by path from CI, skills, the night runner
and docs: do not rename or move them. By prefix:

| Prefix or name | What it is |
|---|---|
| `pre-push.sh`, `pre_push_range.sh`, `install-git-hooks.sh` | the pre-push hook and its installer |
| `make_work.sh`, `worktree_fixtures.sh` | creates `go.work` from `go.work.example`; copies the gitignored test fixtures into a fresh worktree |
| `refresh_parity_hashes.sh`, `preflight_family.sh`, `regen_matrices.sh` | the parity-hash refresh, the model-family preflight, and the generated capability tables |
| `bench_compare.sh`, `readbw*.c`, `prompts*.json`, `s896_prompts.json`, `w4_transcript_*.json` | goinfer-versus-goinfer benchmarks, a DRAM read-bandwidth probe, and benchmark prompt data (the peer comparison is `cmd/repotool bench-peer`) |
| `install-night-agent.sh`, `serve_logged.sh`, `swap_killwatch.sh` | the night-queue service installer, a server wrapper that keeps its log, and an out-of-process swap kill switch |
| `ci_docs_only.sh`, `ci_fail_summary.sh`, `ci_skip_count.sh`, `check_asset_vcs.sh`, `check_release_assets.sh`, `apidiff_check.sh`, `readme_smoke.sh` | CI and release checks |
| `build_book_src.sh`, `build_webgpu_serve.sh` | build steps for the book site and the WebGPU server |
| `webui*`, `webui-gate/` | browser gates for the web UI |
| `aikit_surface/` | the rules for the aikit API-surface check |
| `layout/` | the scripts that made the Tier 2 layout moves |
| `*.py` (`chatml_tiny_fixture.py`, `mk_phi3_synth.py`, `gptoss_hf_oracle.py`, `pin_hunyuan_tiny_rope_alpha.py`, `pin_tiny_released_values.py`, `pin_tiny_head_dim.py`, `inkling2/`, ...) | fixture and input generators kept for a committed fixture; new goldens come from refforward (`CLAUDE.md` § Tests) |
| `s10j_served_reference.sh` and other task-named files | one-off graders and probes from a named task |

## Release files

| Path | What it is |
|---|---|
| `RELEASING.md` | the release procedure and the module-tag rules |
| `CHANGELOG.md`, `changelog.d/` | the changelog and its pending fragments |
| `.github/workflows/` | CI (`ci.yml`), site, coverage, vulnerability, release-asset and weekly workflows |
| `.ken-go.json` | the build configurations (GOOS, GOARCH, tags) that ken's Go tools ask gopls under, and the timing-lock wrapper each run goes through; three configurations compile 98.9% of the Go files, the host default 64% |
| `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.md` | licensing |
