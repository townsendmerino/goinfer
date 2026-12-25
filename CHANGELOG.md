# Changelog

All notable changes to goinfer are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The forward-pass and quantization numerics are parity-gated against HuggingFace
and are the stable contract. **Which API surfaces v1.0 will semver-bind is now
declared in [`docs/api-tiers.md`](docs/api-tiers.md)** (signed off 2026-08-18):
the load/generate, tokenizer, chat, constrain and `serve` surfaces are the Hard
tier; the backend/residency seam, family descriptors, drafters, multimodal and
serialization plumbing are named Experimental — explicitly, not by omission.
**That split takes effect at the v1.0 tag.** Until then goinfer is pre-1.0 and
any surface may still change.

## [Unreleased]

Each unreleased change is a file in [`changelog.d/`](changelog.d/), collected into the release's section when it is tagged (`scripts/changelog.py release`).

## [v0.28.0] — 2026-12-25

- **v0.28.0: four new model families, faster prompts on CUDA, faster decoding on Metal and WebGPU, speech on the GPU, video
  as frames, and `infer`, a small package for Go programs.** goinfer loads 72 families, up from 68: 68 are checked against a
  reference on released weights, Kimi K2 runs through DeepSeek-V3's code, and Muse Glimmer, Nanbeige and SenseNova Loop match
  a reference on tiny checkpoints only. On an RTX 2070 SUPER (8 GB), an `int4` prompt under 512 tokens is read about 2.5 to 3
  times faster and a longer one 1.5 to 1.7 times, with the same output; Phi-3 mini at `q4k` reads a 512-token prompt 6.82
  times faster on kernels that change the low bits. On an Apple M1 Pro, dense `int4` models decode 1.18 to 1.29 times faster.
  On WebGPU, a token of Qwen2.5-Coder 1.5B at 2,048 tokens of context takes 8.0 ms instead of 23.1 ms on the RTX 2070 SUPER and
  24.7 ms instead of 49.5 ms on the M1 Pro. Whisper runs whole on CUDA and on Metal; transcription takes MP3 and FLAC, streams,
  gives word times, translates to English and can skip silence. Qwen2.5-VL, Qwen3-VL, Qwen3.5 and later, and Gemma 4 take a
  clip as a list of frames or an animated GIF; goinfer decodes no video file. `infer` opens a model and answers a chat turn or
  fills in a Go struct in a few lines; it is Experimental. aikit moves to v2.4.0, from v2.2.1.
  **Some defaults changed, and a setting restores most of them.** On CUDA: `q4k` models and models with 256-wide attention
  heads read prompts of 512 tokens or more on the fast kernels (`--exact-prefill`); a `Q4_K` `.gguf` of a plain dense family
  loads directly at `q4k` (`--quant int4`); and a mixture-of-experts model whose experts do not fit uses the expert cache
  (`--moe-cache-experts=false`). On Metal, dense `int4` models decode on a new lane (`GOINFER_METAL_DECODE_LANE=w4a8`) and on
  a new attention kernel below 1,024 tokens (`GOINFER_METAL_ATTN_FA=0`). Phi-3-mini-4k and Phi-3-medium-4k now apply the
  2,047-token window they were trained with, also when the file does not declare it. Replies can therefore differ from
  v0.27.0's. Two things got slower: on the M1 Pro's CPU, Phi-3-mini-4k's first token after about 520 prompt tokens takes 4.71 s
  where it took 3.80 s; and on WebGPU, a turn that adds only a few tokens to a cached conversation waits longer, once a request.
- **A new model family, SenseNova Loop (`sensenova_loop`): SenseNova-Loop-9B-Preview.** A dense hybrid of Gated DeltaNet
  and full-attention layers, three to one, whose core layers run in a loop with their own cache state on each visit and
  two or four residual streams mixed by Sinkhorn-normalized hyper-connections. It loads from safetensors and runs on the
  CPU; WebGPU, CUDA and Metal decline it.
  Its logits match a reference forward pass on a tiny random checkpoint (the capability matrix's `full-oracle`); it has not
  been compared with a reference on the released weights.
- **Qwen3.8 checkpoints get their ChatML prompt again.** Since the Qwen 4 chat encoding was added, a Qwen3.8 model
  (safetensors or GGUF) was taken for Qwen 4, because both chat templates contain "Reasoning effort is set to"; its
  prompts carried Qwen 4's effort line and `reasoning_effort: "medium"` was refused with a 400. A template with one of
  Qwen3.8's own effort instructions is now ChatML, with the prompts v0.27.0 wrote; any other template that was detected
  as Qwen 4 still is.
- **A new model family, Nanbeige (`nanbeige`): Nanbeige4.3-3B, a looped Llama-style decoder.** Its 22 layers run twice
  on shared weights, 44 layer visits with a cache slot each, with the final norm applied between the two passes when the
  config asks for it. It loads from safetensors and from a GGUF whose `general.architecture` is `nanbeige`, and a `.giw`
  stores the 22 layers once. It runs on the CPU and resident on Metal; CUDA and WebGPU decline it and the CPU runs it.
  Its logits match a float64 reference forward pass on a tiny random checkpoint (the capability matrix's `full-oracle`).
  On the released weights the check is goinfer against itself: the Q8_0 GGUF and the safetensors gave the same next token at
  95.7% of 326 positions. No reference has been run on the released weights.
- **`server.NewHandler` honours the KV flags.** A handler served in process parsed `--kv-share off`, `--kv-host-bytes`
  and `--kv-disk-bytes` and ignored them, and never ran the background demotion `--kv-idle-demote` asks for. It now
  derives these settings as `goinfer-serve` does and runs the demoter until `Close`. For a program that embeds the
  handler, a GPU-resident model therefore gets the default `--kv-host-bytes auto` budget where it had none: it keeps
  prefix snapshots in host memory, and the fit check at load counts that budget (`--kv-host-bytes 0` keeps the earlier
  behaviour). The handler has no listener to judge, so there only `--kv-share off` turns sharing off.
- **Embedded web UI (`-web`), `goinfer-serve connect`, and `goinfer-serve check` usability fixes.** `connect claude-code`
  now defaults to project-local .claude/settings.local.json (matching `connect opencode`), with `-global` selecting
  `~/.claude/settings.json`; restore records and backups live under the user cache directory instead of leaving
  `.goinfer-backup` and `.goinfer-restore.json` files in working trees (legacy sibling restore files remain readable),
  and `-undo` restores or removes only the keys `connect` touched so later edits to unrelated settings are kept.
  `connect` also accepts flags before `<agent>`, defaults `-api-key` to `GOINFER_API_KEY`, exits `0` on `-h` / `--help`,
  and explains how to load a model when probing an empty server. `goinfer-serve check` now filters `/v1/models` default
  target discovery to generative models so mixed `--model` + `--embed-model` servers never pick an embedding encoder
  ahead of a chat model (`--embed-model`-only servers cleanly skip generative rows), accepts flags after `[url]`, exits
  `0` on `-h` / `--help`, and removes internal shorthand from usage and failure lines. In `-web`, loading a pulled
  multimodal safetensors checkpoint directory now discovers and attaches its vision or audio tower (`vision: true`),
  list/search/pull requests forward any server-configured HuggingFace token, background title generation targets
  `fast_model` with thinking disabled and `X-Goinfer-KV-Read-Only: 1`, `GET /v1/jobs/{id}` returns split
  `reasoning_content` so `resumeJob` preserves `<think>` blocks, Temperature may be left blank for the model default,
  Max tokens defaults to `2048`, streaming stops hijacking scroll position when reading upward, dormant resident models
  show a `dormant` badge, zero-model servers show an empty-state prompt, and tablist ARIA roles plus `#repo` keyboard
  navigation are wired.
- **WebGPU decodes long contexts faster on NVIDIA and Metal; the low bits of their output change.** From 2,048 tokens of
  context, attention spreads each head's cached keys over 32 workgroups instead of one. On Qwen2.5-Coder
  1.5B at int4, a token takes 5.7 ms instead of 7.1 ms at 2,048 (1.25×) and 8.6 ms instead of 14.6 ms at 8,192
  (1.69×) on an RTX 2070 SUPER, and 22.9 ms instead of 24.5 ms (1.07×) and 27.4 ms instead of 35.2 ms (1.28×) on an
  M1 Pro. Same-process interleaved pairs, every pair won, 2026-12-22/23. The new sum rounds differently, so it was
  graded against the float32 model on 144 long prompts: within its 2-point limit on both.
  It uses about 200 KB more GPU memory for each conversation slot on that model. Contexts under 2,048 tokens, `--kv f16`,
  and Intel, AMD and other adapters are unchanged. No optional WebGPU feature is needed.
- **WebGPU int4 prefill is faster on NVIDIA and on Apple GPUs, most of all for long prompts.** Prefill attention serves up to 16
  prompt tokens at a time, so one read of the KV cache does for all of them. A 1,052-token prefill of Qwen2.5-Coder at int4 is
  1.73× as fast on the 0.5B, 1.50× on the 1.5B and 1.32× on the 7B on an RTX 2070 SUPER, and 1.23× and 1.10× on the 0.5B and the
  1.5B on an M1 Pro. Same-process interleaved pairs, every pair won, 2026-12-23. Logits differ slightly from before; both adapters
  passed the accuracy gate against the float32 model on 200 prompts. Adding a few tokens to a long cached conversation is slower:
  one token after 6,144 on the 1.5B takes 17 ms longer on the RTX 2070 SUPER and 88 ms longer on the M1 Pro. `--kv f16`, `--kv i8`,
  sliding-window models such as Gemma, and models that take images or audio are unchanged.
- **WebGPU int4 prompts process faster on Intel GPUs over Vulkan; the low bits of their output change.** Intel now sums
  int4 prefill in index order, as NVIDIA and Metal do, which lets it run the faster matrix product. On an Iris Plus 645
  a 1,052-token prompt takes 14.5 s instead of 24.3 s on Qwen2.5-Coder 1.5B at int4 (1.67×) and 5.8 s instead of 9.0 s
  on the 0.5B (1.55×); same-process interleaved pairs, 6 of 6 each, 2026-12-23. It passed the same accuracy test against
  the float32 model. A turn that adds only a token to a cached conversation is slower, once a request: 472 ms instead of
  119 ms on the 1.5B.
- **WebGPU int4 prefill is faster on Metal and NVIDIA, with identical output.** The tiled int4 matrix product converts
  each operand once, as it is staged into workgroup memory, instead of at every use. A 1,052-token prefill of
  Qwen2.5-Coder 1.5B at int4 takes 2.5 s instead of 4.1 s on an M1 Pro (1.60×), and 524 ms instead of 568 ms on an RTX
  2070 SUPER (1.08×). Same-process interleaved pairs, 10 of 10 on each, 2026-12-23. Intel runs it with index-order sums
  (its own entry). No optional WebGPU feature is needed.
- **WebGPU: two generations at once on one model:** a generation could end early with `gpu: DecodeRunner map failed:` when a second one ran beside it on the same GPU-resident model, and the next generation then aborted the process with `Buffer with '' label is still mapped`. Each GPU readback now waits for its own completion, whichever goroutine's poll collected it. This affected programs that call `Generate` concurrently on one WebGPU model, and `serve` with `--adapter` when the base model and an adapter, or two adapters, answered at the same time.
- **`goinfer-serve` opt-in `--cors-origins`, multi-turn vision prefix reuse, SDK error envelopes and CLI parity.**
  `--cors-origins` enables `OPTIONS` preflights and CORS headers for listed browser origins on `/v1/*` and `/health`
  (or `*` when `--api-key` is configured), while cross-origin browser access stays off by default on loopback and
  `/web/*` remains same-origin only. Text follow-ups after an image turn on `/v1/chat/completions`, `/v1/messages`
  and `/v1/responses` keep the image in its original turn so chronological history and prompt-prefix KV reuse hold.
  `goinfer-serve` now accepts `min_p` on request bodies, applies checkpoint `repetition_penalty` defaults, formats
  middleware and halt `503` responses as SDK-compatible OpenAI and Anthropic error envelopes, guards cross-encoder
  rerankers and cross-modality model names cleanly across endpoints, answers `GET /` with a status summary when
  `--web` is off, forwards ambient `HF_TOKEN` credentials on `hf:` model loads, and adds `models`, `cache` and `fit`
  subcommands alongside `-h` / `--help` on standard output.
- **MoE, Gemma 4 and other families run on the GPU again on CUDA when no `--quant` is given.** A `.gguf` with Q4_K layers had
  started to load at `--quant q4k` whatever the model, and CUDA runs only plain dense families at that setting, so Gemma 4 26B
  and Qwen3.5 9B decoded on the CPU. Families CUDA cannot run at `q4k` (MoE, Gemma 4, Gated DeltaNet and short-convolution
  hybrids, MLA, and LayerNorm, post-norm-only and parallel-block models) now load at int4 through the sidecar `.giw`, as in
  v0.27.0, and a note says why. Plain dense models such as Llama, Qwen2.5, Phi-3 and Gemma 3 keep the direct `q4k` load.
- **Changes output for int4 prompts of 24 to 31 tokens. Metal runs them on the batched prefill pass, up to 1.5x faster.** They ran as
  exact decode rows, which the pass now beats from 24 tokens: 1.07x at 24 tokens and 1.38x at 31 on Qwen2.5-Coder-1.5B int4, 1.18x and
  1.52x on the 0.5B (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each). The pass passed its fidelity gate down to 16
  tokens, and prompts under 24 are unchanged. `q4k` models keep the old bound of 32.
- **Metal prefills long prompts faster.** The last layer computes only the prompt's last block of up to 32 rows once every row's keys and
  values are stored, since only the last row's logits are read, and the prefill attention kernel for head dims 64 to 128 stages its keys
  already transposed. Output is bit-identical, and no buffer grows. A prefill ran 1.03x faster at 512 tokens and 1.06x at 3,900 on
  Qwen2.5-Coder-1.5B int4, and 1.03x and 1.04x on the 0.5B (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each).
- **Metal's n-gram speculation is tuned to the `W4F16` lane, and past 1,024 tokens it now gives plain decode's tokens.** The table that
  decides how many drafted tokens to check still held the older lane's costs, which made a check look dearer than it is. With the
  measured costs, edits of existing code ran 1.26x and 1.39x faster on Qwen2.5-Coder-1.5B int4 and 1.22x and 1.56x on the 0.5B; a plain
  copy ran 1% slower and a short summary 3% and 8% slower (Apple M1 Pro 16 GB, in process, 6 interleaved pairs each).
  Greedy n-gram speculation also held a mode that switched off the fast deep-context attention kernel for every sequence on the
  model, and could make its output differ from plain decode's. It no longer needs that mode: on an edit of 1,871 tokens on the 1.5B it
  went from 0.80x of plain decode's speed to 1.72x.
- **Fixed: with the opt-in MoE batched step on, a repeated prompt of 16 to 31 tokens now matches its first run on Metal.** The first run
  used the batched prefill pass; the repeat, which reuses every position but the last, ran that last token on decode's kernels, so its
  logits could differ. Both take the pass now.
- **Changes output for int8 prompts of 16 to 31 tokens. Metal runs them on the batched prefill pass, 2x to 3.7x faster.** They ran as
  exact decode rows, which the pass beats by 2.41x at 16 tokens and 3.23x at 31 on Qwen2.5-Coder-0.5B `int8int8`, 2.90x and 3.71x on the
  1.5B (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each). Over 80 prompts on each model the pass was also closer to a CPU
  reference with f32 activations, because decode's int8 lane quantizes activations and the pass does not. `q4k` and `int4mix` models keep
  the old bound of 32.
- **Metal prefill on int8 weights runs about 1% faster from 64 to 2,048 tokens.** Every prefill matrix kernel now writes its result
  straight from registers, as the int4 path already did, instead of through a scratch copy. Measured on Qwen2.5-Coder 0.5B and 1.5B
  (Apple M1 Pro 16 GB, in process, at least 9 of 10 interleaved pairs each); `q4k` gains under 1% and int4 is unchanged. Output is
  bit-identical.
- **Changes output. Metal decodes faster below 1,024 tokens of context, with a new attention kernel, `attention_shallow`.** It serves dense
  models with head dim 64 or 128 (Qwen2.5, Qwen3, Llama), in single-token decode, batched steps and speculative verify alike, and it is
  not bit-identical to the kernel it replaces: it sums the same terms in another order, with about half the error against float64. A
  decode token ran 1.05x faster at 16 tokens of context, 1.18x at 512 and 1.31x at 1,000 on Qwen2.5-Coder-1.5B int4, and 1.08x,
  1.27x and 1.44x on the 0.5B (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each). It allocates no new buffer.
  `GOINFER_METAL_ATTN_FA=0` goes back to the old kernel, and turns off `attention_fa` with it.
- **Metal reads a prompt in batches with a LoRA adapter bound (`serve --adapter`), 9x to 40x faster.** It ran such a prompt one
  token at a time. With a rank-16 adapter on all seven projections, 128 tokens on Qwen2.5-Coder-1.5B int4 take 0.14 s instead of
  3.5 s, and on Qwen2.5-0.5B int4 0.05 s instead of 2.1 s (Apple M1 Pro 16 GB, in process, made-up adapter weights); at 16 tokens the
  gain is 9.1x and 11.9x (10 of 10 interleaved pairs each). An adapter adds 1 to 4% to the pass when it targets only the query and
  value projections, and 8 to 33% when it targets all seven, by rank and prompt length. Output can change for prompts of 16 tokens or
  more, as it does between the batched pass and single tokens without an adapter. Decode with an adapter is unchanged, and so are
  `q4k`, MoE and recurrent models, and CUDA and WebGPU, whose adapter prompts still run token by token.
- **Go library usability fixes across `infer`, `decoder`, `tokenizer`, `constrain` and `backend/metal`.**
  `backend/metal` now compiles as a no-op package off `darwin`, so Go programs can blank-import
  `_ "github.com/townsendmerino/goinfer/backend/metal"` without platform build tags; `decoder.Load` with
  `decoder.DefaultOptions()` now resolves `NativeExpertsDefault` before choosing the `.giw` sidecar route, turns
  `EmbedInt4Default` off on Metal, skips parent-directory `generation_config.json` files for bare `.gguf` paths, and
  honours `RequireBackend` when `Backend: "auto"` resolves to `"cpu"`. `tokenizer.Load` sniffs `.giw` bundles and
  extracts only the embedded tokenizer section without reading the weights. `constrain.GrammarFromStruct` now accepts
  JSON `null` for Go pointer fields `*T`. `infer` adds `Model.EmbedQuery`, `Model.RecommendedSampling` (with
  `decoder.SamplingParamsFor`), `Options.ReasoningBudget` (auto-capped by default, and skipping empty-answer truncated
  reasoning turns in `Session.StreamChat`), always-thinking prompt closure in `GenerateStruct`, `WithDirectLoad`,
  `WithContext`, `WithModifyOptions`, and `Turn`, `ThinkMode` and `Assistant` conveniences.
- **Container image, onboarding docs and goinfer.dev site refresh:** `Dockerfile` now sets `CMD ["-web"]` so a zero-argument
  `docker run` with `GOINFER_API_KEY` boots straight into the web UI instead of exiting `2`. Updated `README.md`, `goinfer.dev`
  (`apps/site/`) and `docs/` so `go get github.com/townsendmerino/goinfer/infer@latest` and a self-contained `infer.Open` +
  `infer.GenerateStruct` program lead the library path, removed retired safetensors-pull and Qwen3-VL image gap notices on model
  pages, rendered `goinfer-serve-webgpu-*` as a download section with `checksums-webgpu.txt`, added `docs/integrations/codex.md`
  for `goinfer-serve connect codex`, and synced CUDA default expert-cache, direct `q4k` GGUF loading, Whisper GPU/MP3/FLAC, and
  Muse Glimmer tool-call coverage across the docs and site writeups.
- **CLI, REPL, `pull`/`fit`/`cache`, and short-name `--model` usability.** `--model` (including `--image`/`--audio`) and
  `infer.Open` now accept curated registry short names from `models` (resolving an existing local path on disk first,
  then the cache or `pull`), suggest `hf:<spec>` on missing `owner/repo:quant` arguments, throttle non-TTY download
  progress to newline lines, and attach ambient `HF_TOKEN` credentials in `goinfer-chat`. One-shot `-p` and piped stdin
  runs omit the interactive REPL's coding system prompt unless `--system` is given, piped stdin reads to EOF as a single
  prompt (combining with `-p` when both are given), and the REPL passes `//` comments and file paths through as prompts,
  supports ```` ``` ```` / `"""` fences and trailing `\` continuations, adds `/clear`, `/undo`, `/top-k`, `/top-p` and
  `/thinking`, and rolls back cancelled or errored user turns. `goinfer-chat` prints short help on errors and writes
  `-h`/`--help`/`help` to stdout; `pull`, `fit`, `cache`, `decide`, `decisions-calibrate` and `check` accept flags in
  any order and exit 0 on `-h`; `fit` accepts `--kv` and fails fast on missing paths; `cache rm` removes cached models
  and sidecars while `cache` counts safetensors directory sidecars; `staleNotice` warns on >1 GiB of old sidecars
  outside the pull cache too; and `--stream-weights` builds and pages `.giw` sidecars for safetensors directories.
- **WebGPU int4 prompts process faster on NVIDIA and Metal; the low bits of their output change.** A prefill pass adds a
  row's group sums in index order instead of the decode kernel's order. On Qwen2.5-Coder 1.5B at int4, a 1,052-token
  prompt takes 0.56 s instead of 1.47 s on an RTX 2070 SUPER (2.6×), a 4,096-token one 4.7 s instead of 8.0 s (1.7×),
  and the 1,052-token one 4.0 s instead of 4.5 s on an M1 Pro (1.13×). Same-process interleaved pairs, every pair won,
  2026-12-22. Prefill no longer matches row-by-row decoding bit for bit there, so it was graded against the float32
  model instead, on text and image prompts: within its 2-point limit. A turn that adds fewer than 8 tokens now takes a
  prefill pass too; one added token costs 14 ms instead of 6 ms on the RTX 2070 SUPER and 132 ms instead of 22 ms on the
  M1 Pro, once a request. Intel follows in its own entry; AMD and other adapters are unchanged. No optional WebGPU
  feature is needed.
- **WebGPU int4 prefill is faster on Metal and on Intel, with identical output.** The tiled int4 matrix product computes
  each weight group's dot products in f32, which is exact at that size, and on Intel keeps its partial sums in named
  variables instead of an array. A 512-token prefill of Qwen2.5-Coder 1.5B at int4 takes 2.1 s instead of 3.5 s on an M1
  Pro (1.66×), and a 128-token prefill of the 0.5B takes 2.1 s instead of 3.5 s on an Intel Iris Plus 645 (1.65×).
  Same-process interleaved pairs, 10 of 10 on each, 2026-12-22. Other adapters keep the integer kernel. No optional WebGPU
  feature is needed.
- **WebGPU Inkling 2 residency:** Implemented GPU-resident `FeatInkling2` / `OpInkling2` decode in `backend/webgpu` (attention-residual depth mixing, cross-pass message controllers, L2 head clipping and full-layer log position scaling, static and dynamic causal short convolutions, relative-bias attention with per-token sinks across f32/f16/i8 KV caches, SITU softcapped SwiGLU MoE, and final logit softcapping), enabling Inkling 2 Mini (`inkling2_loop`) to run GPU-resident on WebGPU. With `--kv f16` the cache rounds to the nearest half on every adapter, so its output matches the CPU's f16 cache on an RTX 2070 SUPER as it does on an M1 Pro.
- **WebGPU text decode is faster on NVIDIA, with identical output.** wgpu adds an iteration counter to every shader loop; on
  Vulkan with an NVIDIA card our own shaders now compile without it, and every other runtime check stays on. A decode token
  of Qwen2.5-Coder 1.5B at int4 takes 4.7 ms instead of 5.7 ms at depth 128 (1.20×) and 7.0 ms instead of 8.1 ms at depth
  2,048 (1.15×); the 0.5B gains 1.16× and 1.13×. RTX 2070 SUPER, same-process interleaved runs, 2026-12-22. Prefill changes by
  1% or less. Other adapters keep the counters.
- **WebGPU decode is faster as the context grows, with identical output.** The key-split attention shaders' two inner
  loops are unrolled. On Qwen2.5-Coder 1.5B at int4, a token at depth 2,048 takes 8.0 ms instead of 23.1 ms on an RTX 2070
  SUPER (2.9×) and 24.7 ms instead of 49.5 ms on an M1 Pro (2.0×); at depth 128 it is 1.17× and 1.10× faster. The 0.5B on an
  Intel Iris Plus 645 gains 1.06× at depth 2,048 and nothing at 128. Same-process interleaved pairs, 2026-12-22. The
  batched prefill's attention gets the same change. No optional WebGPU feature is needed.
- **Muse Glimmer 1.5 reasoning budgets and DFlash-2 host drafter support.** `chat.MuseGlimmer()` now implements
  `thinkingEncoding` and builds a channel-transition reasoning budget that watches ` to=self<|message|>` and forces
  `<|eom|><|start|>assistant to=user<|message|>` when `-reasoning-budget` or Anthropic `thinking.budget_tokens` expires.
  `internal/runtime/blockdraft` now parses and executes `DFlash2DraftModel` checkpoints (grouped dynamic causal
  convolutions, sliding-window bidirectional block attention, and low-rank bilinear candidate path selection) on the host
  via `LoadDFlash` / `LoadDFlashDrafter` while keeping resident GPU streaming (`OpenDFlash`) guarded until device kernels
  land.
- **Muse Glimmer 1.5 safetensors checkpoints (`MIXED_PRECISION` NVFP4 and fractional-offset 4-bit QAT) and scaled GGUF
  `NVFP4` dense projections under `--native-dense` now load directly.** `decoder/quant` admits NVIDIA ModelOpt
  `quant_algo: "MIXED_PRECISION"` checkpoints whose `quantized_layers` entries use `NVFP4` or `W4A16_NVFP4` with group
  size 16 (including NVFP4-quantized `embed_tokens` and `lm_head`), and adds per-tensor reconstruction and row streaming
  for fractional-offset 4-bit `.weight_packed` / `.weight_scale` / `.weight_offset` checkpoints (with matching
  `SafetensorsWeightBytes` pricing and `model.language_model.*` prefix detection when `embed_tokens` is stored as
  `.weight_packed`). On GGUF checkpoints loaded with `--native-dense`, dense low-bit projections carrying a 1-element F32
  `.scale` companion tensor (such as GGUF `NVFP4`) now stay native with their output scale applied rather than falling
  back to re-quantization.
- **Metal's `W4F16` decode lane shares each weight read between the rows of a batched step.** A step that serves several clients, a
  prompt under 32 tokens or a speculative verify now reads the weights once for up to 4 rows, where the lane read them once per row.
  Output is bit-identical to single-token decode, and it allocates no new buffer. Against the same lane reading once per row, a step
  ran 1.45x faster at 2 rows, 1.74x at 4 and 1.89x at 8, and a 16-token prompt 2.08x faster (Qwen2.5-Coder-1.5B int4, Apple M1 Pro
  16 GB, in process, 10 of 10 interleaved pairs each).
- **Changes output. Metal decodes dense int4 models faster, on the `W4F16` lane.** Dense layers now multiply 4-bit weights by
  half-precision activations, where they quantized the activations to int8 first (`W4A8`). Decode ran 1.29x faster on
  Qwen2.5-Coder-1.5B, 1.27x on the 0.5B, 1.23x on Hunyuan 0.5B and 1.18x on Qwen3 1.7B (Apple M1 Pro 16 GB, in process, 10 of 10
  interleaved pairs each). All four passed the non-inferiority gate against `W4A8`, with a lower KL divergence from the reference,
  and it allocates no extra memory. MoE, recurrent, sandwich-norm (Gemma), `q4k` and int8 models keep their lanes.
  `GOINFER_METAL_DECODE_LANE=w4a8` goes back.
- **Metal native `Q8_0` and dense `NVFP4`/`MXFP4` GPU kernels:** Added native Metal `Q8_0` decode, batched-step, and MMA prefill kernels (`gemv_q8_0_f32*`, `mc3_gemv_q8_0_f32_rows*`, `gemm_kq_q8_0_*`) with zero-copy `MAP_SHARED` weight aliasing via `weightAlias`, and added dense `NVFP4` and `MXFP4` f32-activation GEMV kernels (`gemv_nvfp4_f32*`, `gemv_mxfp4_f32*` with scalar `outScale`) wired into Metal's `q4k` lane so dense `Q8_0`, `NVFP4`, and `MXFP4` projections execute directly on Apple Silicon GPUs without requantizing to `int4`.
- **Metal `--native-dense` admission for `NVFP4` and `MXFP4` GGUFs:** Allowed `Options.NativeDense` on Metal (explicit `--backend metal` and `--backend auto`) so dense `NVFP4` (including scalar `.scale` companions) and `MXFP4` GGUF projections run natively on Apple Silicon GPUs via Metal's f32-activation `q4k` lane with zero-copy `MAP_SHARED` aliasing and per-head QK-norm support (`llama` and `qwen3` shapes), while cleanly declining unsupported native low-bit kinds (`Q2_0`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) to CPU and keeping explicit refusals for CUDA and WebGPU.
- Metal `--native-dense` now runs all twelve native low-bit GGUF formats (`Q2_0`, `MXFP4`, `NVFP4`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`) natively on GPU with zero-copy `MAP_SHARED` aliasing and mixed-format layer support.
- **Metal native GPU kernels for `IQ1_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, and `IQ4_XS`:** Extended
  `internal/runtime/nativetab` with `MetalBlob()` and `MetalKernels` (preserving CUDA's `Blob()` and `Kernels`
  unchanged) and added Metal MoE expert (`_moe`, `_moe_wacc`) and dense f32-activation (`_f32`, `_f32_resid`,
  `_f32_bias` with scalar `outScale`) GEMV kernels for all five GSQ-RCO low-bit GGUF formats, wired into Metal's
  `NativeExperts` path.
- Added Hugging Face safetensors loading and streaming `.giw` sidecar transcode support for `inkling2_loop` / `inkling2_loop_text` (Inkling 2 Mini), covering BF16/F16/F32 checkpoints, standard ModelOpt NVFP4 (`model.*` and `model.language_model.*` prefixes), padded `lm_head.weight` tables, and Thinking Machines' native `model.llm.*` layout with stacked NVFP4 (`amax`/`outer_scale_denominator`) and MXFP8 experts.
- **CUDA decodes `q4k` models faster, with the same output.** Qwen2.5-Coder-1.5B from a plain `Q4_K` `.gguf` gets back the speed
  it lost against `int4`. The kernels that read `Q4_K` rows unpack two groups' scales at once, and the per-32 kernels launch as
  many blocks as the card runs at a time instead of one for every few rows. On an RTX 2070 SUPER (8 GB), median of ten
  interleaved pairs, each won: Qwen2.5-Coder-1.5B 1.18x at depth 128 (230.3 to 273.0 tok/s) and 1.15x at 3,900,
  Qwen2.5-Coder-0.5B 1.07x and 1.06x, Phi-3-mini-4k 1.02x and 1.01x. A 7B, which waits on memory, does not change. Memory use
  does not change.
- CUDA now supports `--native-dense` (`Options.NativeDense`) across all twelve native low-bit GGUF formats (`Q2_0`, `MXFP4`, `NVFP4` with scalar `.scale`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`), including mixed native + quantized layers under `--quant int8int8`, `int4`, and `q4k`.
- **CUDA reads prompts about four to seven times faster on `q4k` models whose row width Q4_K does not fit, with the same
  output.** A tensor whose width is no multiple of 256, as most are in Qwen2.5-Coder-0.5B and Gemma 3 1B, loads as int8 under
  `q4k`, and the prompt read those rows without a tensor-core matrix product. On an RTX 2070 SUPER (8 GB), median of ten
  interleaved pairs, each won: Qwen2.5-Coder-0.5B 3.81x at 128 tokens and 6.51x at 3,900, Gemma 3 1B 3.70x at 128 and 6.57x at
  512. Memory use does not change.
- **CUDA reads `int4` prompts under 512 tokens about 2.5 to 3 times faster, with the same output.** They ran without a tensor-core
  matrix product; now `int4` rows have one whose every output equals the decode kernel's bit for bit. It also serves
  `--exact-prefill`, speculative verify and recurrent models, from 6 rows. On an RTX 2070 SUPER (8 GB), median of ten interleaved
  pairs, each won: Qwen2.5-Coder-0.5B 2.88x at 128 tokens and 2.93x at 511, Qwen2.5-Coder-1.5B 2.72x and 2.48x, Qwen2.5-7B 2.75x
  and 2.56x. Memory use does not change.
- CUDA native low-bit kernels (`native_moe.cu` / `native_moe.ptx`) and `nativetab` now cover all twelve low-bit GGUF formats (`Q2_0`, `MXFP4`, `NVFP4`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`) for both MoE experts (`--native-experts`) and dense GEMV entries (`_f32`, `_f32_resid`, `_f32_bias`), enabling GSQ-RCO `--native-experts` by default on CUDA and Metal.
- **CUDA reads prompts of 512 tokens or more 1.5 to 1.7 times faster at `int4`, and 1.05 to 1.12 times faster at `q4k`, with the
  same output.** The tensor-core matrix products those prompts run on now load the next step's weights while they multiply the
  current ones. On an RTX 2070 SUPER (8 GB), median of interleaved pairs, each won: at `int4`, Qwen2.5-Coder-1.5B 1.70x at 512
  tokens and 1.54x at 3,900, Qwen2.5-7B 1.66x and 1.61x; at `q4k`, Qwen2.5-Coder-1.5B 1.12x and 1.08x, Phi-3-mini-4k 1.07x and
  1.05x. Model memory does not change.
- **CUDA reads short prompts about three times faster on `q4k` models, and prompts of any length much faster on `int8int8`
  ones, with the same output.** A `q4k` prompt under 512 tokens and every `int8int8` prompt ran without a tensor-core matrix
  product; now `Q4_K`, `Q5_K`, `Q6_K` and int8 rows have one whose every output equals the decode kernel's bit for bit. It also
  serves `--exact-prefill`, speculative verify and recurrent models. On an RTX 2070 SUPER (8 GB), median of ten interleaved
  pairs, each won: Qwen2.5-Coder-1.5B `q4k` 3.03x at 128 tokens and 3.28x at 511, Phi-3-mini-4k `q4k` 2.68x and 2.67x,
  Qwen2.5-Coder-0.5B `int8int8` 9.17x at 128 and 15.13x at 3,900. Memory use does not change.
- **CPU decode is faster on sliding-window models with the f16 KV cache, and int4 decode on amd64 recovers; aikit is v2.3.2.**
  A sliding-window layer over an f16 cache is now read at its stored precision instead of being widened to f32 in full on
  every token, with no extra memory. This undoes the CPU slowdown that Phi-3-mini-4k's 2,047-token window brought: on a
  Ryzen 9 5900XT, `q4k` decode goes from 8.77 to 10.69 tok/s on a short prompt at the default thread count, and at 12
  threads from 4.34 to 8.66 tok/s after 1,825 prompt tokens and from 4.01 to 5.80 tok/s past the window. The pin moves to
  `github.com/townsendmerino/aikit/v2 v2.3.2` in every module that requires it, which keeps v2.3.1's CPU thread schedule
  on Apple silicon only: at 12 threads on the same CPU, Qwen2.5-Coder `int4` decode goes from 72.24 to 76.13 tok/s (0.5B)
  and from 25.42 to 26.25 tok/s (1.5B). Outputs are bit-identical.
- **CPU decode on x86 is faster at long contexts for models with 2, 4 or 8 query heads per key/value head, and long
  exact prompts are faster too; aikit is v2.3.3.** Those heads now read their shared keys and values once instead of
  once each, which 6 and 7 heads per group already did. On a Ryzen 9 5900XT at 12 threads, a token at 3,900 tokens of
  context takes 11% less time on Qwen3 1.7B, 9% less on Llama 3.2 1B and 10% less on Mellum 2.1 12B; at 512 tokens the
  first two take 3% less, and at 160 there is no difference. `GOINFER_ATTN_GROUPED=0` still restores the per-head
  path. The pin moves to `github.com/townsendmerino/aikit/v2 v2.3.3` in every module that requires it, which also
  takes 15-17% off a 2,048-token prompt with exact attention (`--cpu-exact-prefill`) on Qwen2.5-Coder 0.5B and 1.5B.
  aikit's int8 products over 512 or more prompt rows are faster as well, by 18-27% in kernel timings on that CPU.
  Outputs are bit-identical.
- **Bumped `aikit/v2` to `v2.4.0` and extended `--native-experts` and `--native-dense` to `IQ1_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, and `IQ4_XS`:** All 12 native GGUF low-bit block formats now alias the `.gguf` mapping directly on CPU (zero-copy, fit-priced at stored bytes) without re-quantizing to `--quant`. Default `--native-experts` resolution on Inkling 2 keeps CPU-only kinds off GPU backends unless explicitly requested, and CUDA/Metal resident builds cleanly decline unsupported native expert and dense kinds to CPU.
- **Unloading a served model returns freed Go and CUDA-driver host memory to the OS.** When the last registry entry
  holding a model finishes draining (`POST /admin/models/unload`, the web UI, or `--keep-alive`), `goinfer-serve` stops
  any idle timer, drops the entry's tokenizer and session caches, and returns freed Go heap spans to the OS; on Linux
  CUDA, tearing down a device context that loaded kernels also calls glibc `malloc_trim(0)` so per-thread arenas used by
  `libcuda`'s PTX compiler do not accumulate across OS threads. Across a 20-cycle dual-model CUDA unload/reload soak on
  an RTX 2070 SUPER (`Qwen2.5-Coder-1.5B` and `Llama-3.2-1B`), unloaded host anonymous RSS fell from 1.41–1.95 GiB to
  58–146 MiB and peak `VmHWM` fell from 4.14 GiB to 2.57 GiB
  (`docs/measurements/cuda-agent-and-drain-2026-12-20/README.md`).
- **Structured output (`response_format` JSON Schema and JSON object) and `infer.GenerateStruct` suppress reasoning on
  thinking models whose prompts do not open a think block, including Qwen3 and `gpt-oss` (Harmony).** Previously only
  templates whose generation prompt already ended inside an open `<think>` block switched to thinking-off rendering
  under a token-0 grammar, so models that open `<think>` at token 0 (such as Qwen3, GLM-4.5 and Inkling 2) or emit an
  analysis channel first (`gpt-oss` / Harmony) had their opening reasoning tokens masked out by the JSON grammar and
  produced malformed answers. Thinking templates now render their thinking-off prompt form (`<think>\n\n</think>\n\n`,
  `/nothink` or closed thought scaffold), and Harmony opens `<|channel|>final<|message|>` directly for structured
  output while keeping `<|start|>assistant` for grammar-forced tool calls. Verified with `goinfer-serve check` on
  `Qwen3-8B-Q4_K_M.gguf` and `gpt-oss-20b-MXFP4.gguf` (`{"type":"integer"}` → `366` on both).
- **Startup GPU self-test:** fixture probes that decline residency (for example Gated-DeltaNet fixtures during an `int8int8` Metal probe) still record their decline in the self-test report (`check --hardware`) without printing `[resident] BuildResident declined` warnings on stderr ahead of the caller's own model load.
- **68 of the 72 model families are now checked against a reference on released weights, and none is listed as experimental.**
  Of the other four, Kimi K2 runs through DeepSeek-V3's code, and Muse Glimmer, Nanbeige and SenseNova Loop match a reference
  on tiny random checkpoints only. Thirteen of the 68 are checked on a slice of the released model's layers.
  Added full-model `full-forward-oracle` parity gates on released checkpoints for `gpt_bigcode`
  (`bigcode/gpt_bigcode-santacoder`), `qwen` (`Qwen/Qwen-1_8B`), `llama-nsa` (`zen-E/NSA-1B`), and `helium`
  (`kyutai/helium-1-preview-2b`), each matching `refforward` float64 at `cosine=1.000000` and 8/8 greedy continuation
  tokens. Promoted `layer-slice` (a real-weight multi-layer slice covering every distinct mixer, FFN, and MoE block type
  plus embeddings, final norm, and `lm_head` when full-depth co-residency exceeds 62 GiB host capacity) to a T3
  validation method, validating `dots1`, `flint`, `glm`, `glm4_moe`, `hunyuan_v1_moe`, `inkling2_loop`, `llama4_text`,
  `minicpm5_moe`, `mixtral`, `olmoe`, `qwen3_vl_moe`, `qwen4_moe`, and `seed_oss`.
- **`arm64` CPU `Q5_K`/`Q6_K` NEON SDOT kernels, `f16` & `G=7` grouped decode attention, `W4A8` `row4` batching, and P-core decode fan-out.**
  Bumps `github.com/townsendmerino/aikit/v2` to `v2.3.1`, adding bit-identical `arm64` NEON SDOT 4-row decode and `4×2`
  L1d-paneled prefill tile kernels for `Q5_K` and `Q6_K`, `arm64` grouped `acc64` decode attention for `f16` KV caches and
  `G = 7` query-to-KV head groups, zero-allocation `MatmulBTBatchInto` fusion across `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` and
  repacked-only `LayoutRow4` `int4` `(q, k, v)` and `(gate, up)` projections (with `dotW4A8SplitHalf4RowFoldF16` at `M = 1`
  and `256 KiB` L2 activation paneling at `M > 1`), caller-participating `parallelSpawnCols` dynamic column grains, and a
  physical performance-core worker cap for single-token decode matmuls on heterogeneous `darwin/arm64`. On an Apple M1 Pro
  (16 GiB, CPU only) against `llama.cpp v1.1.1` in the same session, `Phi-3-mini-4k` (`--quant q4k`) time to first token
  is `0.902–0.981×` at `K = 256..512` and decode is `20.0–21.0 tok/s` (`0.595–0.597×`) at `0.30×` of `llama.cpp`'s peak memory.
  Against v0.27.0 on the same machine, its first token after about 520 prompt tokens is slower, `0.81×` as fast (3.80 to 4.71 s),
  while decode is `1.03×` as fast and the weights take 2.29 GiB instead of 2.62 GiB
  (`docs/measurements/release-check-v0.27.0-2026-12-22/README.md`). In the same comparison with `llama.cpp`, `Qwen2.5-Coder-0.5B` (`int4`, `f16` KV) decode rises
  from `0.827×` to `0.935×` (`71.8 tok/s`) at depth `3,900` and from `0.798×` to `0.880×` (`143.9 tok/s`) at depth `128`, and
  `Qwen2.5-Coder-1.5B` (`int4`, `f16` KV) time to first token clears `0.90×` across `K = 256..3,900` (`0.904×` at `256`,
  `1.076×` at `512`, `0.957×` at `3,900`) while decode rises from `0.687×` to `0.787×` at `0.47×` of `llama.cpp`'s peak
  physical footprint (`docs/measurements/arm64-cpu-peer-2026-12-21/README.md`).
- **Muse Glimmer runs resident on CUDA and Metal.** Both backends declined the family for its second norm epsilon
  (`missing: post-norm-eps`) and ran it on the CPU. They now use it for the post-attention and post-MLP norms, and divide
  the logits by the model's output multiplier before the final softcap, as the CPU does. CUDA keeps its KV cache in f32
  for this family; Metal's default is f16. Checked against the CPU on tiny fixtures only: no released checkpoint has been
  run on either GPU.
- **Qwen3.5+ MoE image turns decode on the GPU on CUDA.** An image turn on `qwen3_5_moe` (Qwen3.6-35B-A3B) prefilled and
  decoded on the CPU under CUDA. CUDA's resident now runs the turn's m-RoPE prefill, which builds the Gated-DeltaNet state,
  and the decode that follows, with every expert resident or through `--moe-cache-experts`. On an RTX 2070 SUPER (8 GB),
  Qwen3.6-35B-A3B Q4_K_M with the expert cache answered an image question in 3.3 s and an invoice in 6.0 s, against 13.1 s
  and 70.0 s before (one request each, not a timed comparison). Metal and WebGPU still decode these turns on the CPU.
- **Nemotron 3 Nano runs resident on CUDA.** CUDA declined the MoE block of Nemotron 3 Nano and 3.5 Lightning (non-gated
  relu² experts with an ungated shared expert) and ran the model on the CPU. It now runs it on the card, with every expert
  resident or through `--moe-cache-experts`. The fit guard now prices the
  expert cache's pinned host copy of a Nemotron MoE model by its MoE layers and two matrices per expert: it had counted every
  layer with three, and refused Nemotron 3 Nano 30B-A3B on a 62 GiB machine for a 52 GiB copy that is 15 GiB. On an RTX 2070
  SUPER (8 GB), Nemotron 3 Nano 30B-A3B Q4_K_M loads with the expert cache (39 slots a layer, 6.7 GiB of VRAM), and its
  greedy replies to two prompts match the CPU's token for token.
- **A `.gguf` loaded directly on CUDA no longer holds the file in host memory after its weights reach the GPU.** Once the
  resident build has uploaded them, the load drops its own resident pages of the file's quantized tensors; the file stays
  mapped (a CPU fallback reads it back from the page cache) and the page cache is left warm for a reload. On an RTX 2070 SUPER
  the server's resident host memory fell from 1.84 to 0.93 GiB for Qwen2.5-Coder-1.5B Q4_K_M and from 6.31 to 2.24 GiB for
  Qwen2.5-7B-Instruct Q4_K_M, with the same replies and the same GPU memory
  (`docs/measurements/gap-cuda-gguf-rss-2026-12-20/README.md`). The peak during the load is unchanged.
- **A `--spec ngram` that a model cannot use no longer costs anything.** It used to hold a GPU-resident model to one generation at a
  time and to turn the reasoning budget off, even where no request speculated. `serve` now decides once, at load, whether the model uses
  n-gram speculation, and where it does not it batches, plans memory and limits reasoning exactly as without the flag; `goinfer-chat`
  keeps its reasoning budget the same way. Sliding-window models whose decode the backend batches gain the most: the int4 and int8
  dense ones on CUDA (Gemma 2, 3 and 4, Phi-3-mini-4k and others) and the dense Gemma 4 models on Metal. A model that does speculate,
  and one with a `--drafter`, run as before.
- **`serve` and `goinfer-chat` now say when `--spec ngram` will not be used.** A model that cannot speculate printed "speculative:
  n-gram" at startup and then decoded every request plainly. The features line now reads, for example, "speculative: n-gram asked for,
  not used (a sliding attention window cannot be rolled back)". It covers every load that declines: models with a sliding window
  (Phi-3-mini-4k, Gemma 2 and 3, and others) or recurrent state, and loads where checking a draft costs as much as decoding it (a
  model on a WebGPU device, a mixture-of-experts model paged on Metal). `serve` with both `--spec ngram` and `--drafter` says the
  drafter is the one in use, and `goinfer-chat --draft` gets the same message. Only the messages change.
- **Phi-3-mini-4k runs on f16 KV by default on CUDA again; replies can differ from an f32-KV run.** With no `--kv` (or `--kv auto`),
  Phi-3-mini-4k with its 2,047-token window keeps its KV cache in f16. Giving the model its window had moved it to f32. This is a decision of 2026-12-19, made over a quality gate that came out ambiguous, not passed: f16's mean KL is 1.071x
  f32's on a follow-up at 2,560 tokens (1.05x to 1.10x is the ambiguous band), and 0.732x and 0.963x at 1,900 and 3,900. In return an
  RTX 2070 SUPER (8 GB) keeps 4 conversations of 4,096 tokens instead of 2, and decodes 1.08x as fast at 3,890 tokens. `--kv f32` restores the
  previous cache. Every other sliding-window model keeps the default it had, Phi-3-medium-4k's f32 among them; Metal, the CPU and WebGPU are unchanged.
- **A Muse Glimmer GGUF now loads with its query and key rows in the right order.** llama.cpp's converter stores them
  interleaved and goinfer read them as stored, so the layers that rotate positions computed wrong attention: short prompts
  still read as fluent text. Safetensors loads were not affected. Muse Glimmer has not been in a release; a `.giw` sidecar
  that an earlier build of `main` wrote from such a GGUF holds the wrong rows and should be deleted.
- **Muse Glimmer 1.5 is served with its own chat template.** A native `muse_glimmer` renderer writes the released 1.5
  prompt, the reply's `self` channel comes back as `reasoning_content`, its ATEM tool calls come back as tool calls with
  each parameter typed by the tool's schema, and `reasoning_effort` takes `low`, `medium`, `high` or `xhigh` (the
  default). Before this, a Muse Glimmer checkpoint (1.0 or 1.5) was taken for gpt-oss and prompted in gpt-oss's format;
  Muse Glimmer 1.0 now runs its own template through the Jinja engine. Calls are parsed, not grammar-constrained: a
  forced `tool_choice` is checked after generation. Image and video input are not supported.
- **Metal reads the model's own token table instead of copying it.** For a model with a separate output head, the first request put a
  second copy of the int8 token table on the GPU and kept it. It now uses the one already loaded.
- **The memory check prices a Q4_K `.gguf` loaded directly on Metal by what it uses.** It counted the Q4_K weights twice, once as
  weights and once as part of the file they are read from in place, and left out the weights Metal copies into its own buffers.
  Both are corrected, and the memory Metal takes while it reads a long prompt is now counted. The share of available memory a load may take is unchanged. A file with few Q4_K tensors can be priced higher
  than before, because its copies and the prompt memory now count.
- **On the CPU, a conversation past a model's sliding window is no longer read again from the start each turn.** It affects
  gpt-oss, Gemma 2 and 3, Phi-3-mini-4k, Command R7B, OLMo 3, Mellum 2, Flint and Mistral models with a window. Their windowed layers kept only the last window
  of tokens, so a turn that did not repeat the previous reply word for word (gpt-oss's template drops the reply's reasoning every
  turn) read its whole prompt again. The server now keeps the rows needed to go back to the end of the last prompt, whatever the
  reply's length, and reads only what follows; replies are the same as a full read's. A prompt sent again with a line added
  reuses its first part too. Editing an earlier message past the window still reads the prompt again. Each conversation keeps
  at most one more window for this: up to 6 MiB for gpt-oss 20B, 116 MiB for Gemma 3 4B, and 767 MiB for Phi-3-mini-4k with
  a full context. The rows are kept only when they fit in free memory, and are dropped before a request would be refused
  for memory. The start-up `session reuse` line now says how far back the loaded model can go and what that can take.
- **The log-mel front end of Whisper, Voxtral and Qwen3-ASR is over 40 times as fast on a short clip and over 10 times on a full 30 s one**
  (Ryzen 9 5900XT), with the same bits out: it skips silent padding and the mel filters' zero weights, and uses up to eight cores.
- **Whisper large-v3-turbo and large-v3 run in float16 on compute 7.5 cards (RTX 20 series) too.** Under `--backend cuda` the encoder and the decoder keep and compute in float16 when the
  checkpoint's file stores float16, as these two do. On an RTX 2070 SUPER turbo transcribes about 1.9 times faster and takes 1.6 GB less device memory, and large-v3's decoder, which did not fit beside its
  encoder in 8 GB, now runs on the GPU. Word errors are unchanged for turbo, and for large-v3 one of 409 test transcripts differs, with fewer errors. whisper-small and Voxtral stay in float32 on these
  cards, and nothing changes on newer ones. The load line says `f16` or `f32` for each half.
- **The Whisper encoder's norms, biases and attention copies use every CPU core.** They ran on one. On a Ryzen 9 5900XT, large-v3-turbo transcribes 1.5x
  faster on the CPU at the default settings, and Whisper small gains 3%, with the same text out. Voxtral's encoder has the same change.
- **`chunking_strategy` no longer loses speech after a long pause.** With voice activity detection on, two stretches of
  speech a long pause apart were joined into one Whisper window, and when the model stopped after the first, the second was
  never transcribed. Now 2 s or more of cut pause starts a new window. The language is still detected once, and the prompt
  and earlier text still carry over. `seek` in `verbose_json` is now the position in the clip, not in the joined speech.
  Without `chunking_strategy` nothing changes.
- **`chunking_strategy` keeps hard-to-hear speech.** Whisper drops a window it thinks is silent, even where voice activity
  detection had found speech in it. With `chunking_strategy` on, a window with more than 1 s of detected speech is now
  decoded again at the next temperature instead. Without `chunking_strategy` nothing changes.
- **`chunking_strategy` goes on when Whisper stops early.** Whisper can end its text while more speech follows in the same
  30 s window, and the rest of the window was then passed over. With voice activity detection on, more than 3 s of speech
  left in the window now starts the next one where the text stopped. Without `chunking_strategy` nothing changes.
- **`chunking_strategy=auto` uses the settings that were checked, and cutting a clip no longer changes its language.**
  - `auto` now keeps 300 ms on each side of speech (it was 30 ms) and up to 1 s of the silence between two stretches (it kept
    none). `server_vad` is unchanged.
  - With no `language` in the request, it is detected from the whole clip before it is cut, so `chunking_strategy` no longer
    turns an English clip into another language. This is true of `auto` and `server_vad`.
  - `POST /v1/audio/translations` takes `chunking_strategy` too; OpenAI does not document it there.
  - Without `chunking_strategy` nothing changes.
- **The audio and vision encoders' float32 matrix products on CUDA run in tiles twice as wide each way,** about 1.9 times as fast at a
  Whisper encoder's shapes on an RTX 2070 SUPER, with the same bits out.
- **On Linux, the serving swap guard no longer counts swap to zram as disk swap.** On a machine with zram beside a swap
  partition, another process swapping to zram (compressed RAM) made a healthy server refuse every request for about a
  minute. The guard now reads the swap partitions' own I/O counters and use, and its startup line names them. Memory
  pressure (PSI) still trips it, and every threshold is unchanged. A swap file beside zram cannot be told apart, so its
  I/O rates still include zram.
- **The serving swap guard no longer trips on disk swap-in alone.** Swap-in over 32 MiB in 10 s now trips a running server
  only when something is also being written to swap in the same 10 s or the kernel reports memory pressure at WARN or
  above, and only swap-in over that limit at WARN keeps a tripped server shut; a trickle does not. On macOS, other processes reading their own pages back
  after a memory-hungry app exits tripped the guard at normal pressure and held every request at 503. The other trips
  and every threshold are unchanged, and a model load still aborts on swap-in alone. While the guard is tripped,
  `/health` and `/admin/status` now say `halted: true` with the guard's reason in `halt_reason` (and `halt_at`), and
  the 503 gives what tripped it instead of "swap grew past the guard threshold".
- **`serve check` now tests whether a model picks the right tool, not only whether it can call one.** The new `tools, selection` row
  gives four coding jobs (an edit, a file range, a search, a command) that name no tool, among 11 tools, and fails unless each gets
  the right call with arguments that fit its schema. It says what came back instead: a call to a tool that was not offered, a call
  written as a markdown-fenced block, the wrong tool, or no call. The new `tools, forced call` row sends `tool_choice: "required"`
  and reports the model's `forced_tool_call` (`grammar`, `post-check` or `off`). A model that passed the check before can fail it
  now: Qwen2.5-Coder-1.5B `q4_k_m` does, as it did under a real agent.
- **Qwen3-ASR loads its output head at int8 by default on CUDA.** With its encoder on the card, the int4 head cost the CUDA decoder word
  errors that the int8 one does not. `--embed-int4` still picks int4, and no other model or backend changes.
- **Qwen3-ASR's whole audio encoder runs on the GPU with CUDA.** Its convolutions and projector used to run on the CPU and took
  most of the time. On an RTX 2070 SUPER with `--ctx 4096`, 15 short clips now take 2.5 s instead of 9.3 s. It uses about
  156 MB more GPU memory, and falls back to the CPU when that is not free. At the default flags an 8 GB card has no room left
  for the encoder, so it still runs on the CPU there. Transcripts can differ in a few words.
- **Qwen3-ASR's speech encoder uses every CPU core.** Several of its steps ran on one. Transcribing on a Ryzen 9 5900XT took 1.5x less time at the
  default settings and 1.8x less at `GOMAXPROCS=12`, with the same text out.
- **A direct CPU `q4k` load uses a `.gguf`'s Q8_0 projections in place; aikit is v2.3.0.** With `--direct-load --quant q4k`
  the file's own blocks, one scale per 32 weights, are read from its mapping instead of being converted to int8 on the heap.
  On a 16-core Zen 3 CPU with Q8_0 files of Gemma 2 2B and Qwen3 1.7B, private memory fell from 2.7 to 0.75 GB and from 1.8
  to 0.43 GB (the rest is file pages the system can drop; the two together are about 5% larger), output was closer to f32
  (KL divergence over one 384-token passage: 0.0065 to 0.0055 and 0.0054 to 0.0017), and decoding was 7 to 8% slower.
  `--quant int8int8` keeps the int8 form. Loads through the `.giw` cache and on a GPU are unchanged. The pin moves to
  `github.com/townsendmerino/aikit/v2 v2.3.0` in every module that requires it.
- **A CPU q4k load keeps q and k in place for a Llama-family `.gguf` of mixed types too.** One `Q8_0` (or other non-K-quant) `attn_q`
  or `attn_k` used to make the load copy every layer's. Now the `Q4_K`, `Q5_K` and `Q6_K` ones stay slices of the file's mapping,
  and only the odd one is converted, to int8. Logits were bit-identical to the copying load's. `Q8_0` tensors are still converted
  to int8: no CPU kernel reads their blocks directly yet.
- **A Q4_K `.gguf` too large to load directly uses its sidecar again instead of being refused.** On CUDA, and on
  Metal for Phi-3 and Phi-4, such a file loads as stored by default, which needs more memory than loading it through a sidecar `.giw`, so a model that used to load could
  be refused with no mention of the way that worked. When the memory check would refuse the direct load and the sidecar passes it,
  the load now takes the sidecar (building it once if needed) and prints a note. Where the direct load fits, nothing changes.
- **Phi-3-mini-4k and Phi-3-medium-4k GGUFs no longer break down on long prompts.** These models were trained with a 2,047-token
  attention window, and some GGUF files of them do not say so, so goinfer ran them with full attention and a prompt past about 2,250
  tokens could get blank lines or gibberish back. goinfer now applies the released window and prints one line saying it did. A cached
  `.giw` file is corrected too, with no rebuild. A Phi-3 GGUF that does declare a window now has it honored; before, the key was
  ignored. The 128k Phi-3 models, Phi-3.5 and Phi-4 are unchanged. Cost: on Metal a windowed model serves one conversation at a time
  (two at once: 25.3 tokens per second together, was 27.1, on an Apple M1 Pro), and `--spec ngram` falls back to plain decoding for it. Past 2,047
  tokens replies differ from the last release, and conversations it saved for these files start cold
  (`docs/measurements/pf11-phi3-window-2026-12-18`).
- **`--native-dense` keeps a GGUF's low-bit dense tensors as stored, on the CPU.** Attention and MLP tensors in `Q2_0`, `MXFP4`,
  `NVFP4`, `IQ1_S` or `IQ2_*` run from the file's own blocks, mapped in place, instead of being re-quantized to `--quant`. That
  takes less memory and keeps the file's exact weights, but decodes slower, so it is off by default (`Options.NativeDense` in Go).
  Writing a `.giw` from a load that holds native GGUF blocks is now refused; it wrote empty tensors before.
- **On Metal, Whisper's decoder is no longer kept off the GPU by its own encoder's memory.** When free memory, not the
  fixed share of RAM, was the limit, the memory guard counted an audio encoder already on the GPU twice, so the decoder
  could stay on the CPU with room to spare. No memory limit changed.
- **Phi-3-mini reads prompts faster on Metal.** Models with an attention head dim of 96 now run the prompt pass on the
  same fast attention kernel as head dims 64 and 128: on an Apple M1 Pro, Phi-3-mini at `--quant q4k` gives its first
  token after a 512-token prompt in 1.46 s instead of 1.70 s. Output can differ slightly from the last release, because
  the kernel adds in another order; it passed a registered fidelity gate against the old kernel
  (`docs/measurements/pf10-steel-vs-fused-gate-2026-12-18`). `--exact-prefill` still gives the exact path.
- **On Metal, a model whose weights are copied to the GPU no longer has them counted twice when memory is short.** A
  hybrid model (Qwen3-Next, Nemotron-H) keeps its prompt checkpoint when it fits, and a long prompt can be read in larger
  blocks. Loads from a converted sidecar file are unchanged, and so is every memory limit.
- **The memory check counts Metal's own copy of an `int4` model's output head.** A GGUF loaded directly with `--backend metal` at
  `int4` keeps its int8 head in memory and uploads a second one, but the check priced it below that, 7 to 14% under what the load
  held on two small models. A model that only just fitted may now get a shorter context or be refused.
- **An `int8int8` model on Metal reads all its layer weights from its `.giw`, with no second copy.** The attention q/k/v and the
  MLP gate/up, about half the model, were copied into GPU buffers at load. A `.giw` written from now on lays them out so Metal
  reads them in place, as it does at `int4`. An existing Metal `int8int8` `.giw` still loads, with the copy: delete it and the next
  load writes the new one.
- **Metal binds contiguous `Q5_K` `.gguf` projections in place from the page cache.** On Apple Silicon, direct `q4k` `.gguf` loads that carry un-permuted `Q5_K` tensors (such as Phi-3's fused `attn_qkv` and `Q5_K_M` checkpoints) now wrap their super-blocks in no-copy Metal buffers (`newBufferWithBytesNoCopy`) alongside `Q4_K`.
- **Metal binds direct `q4k` `.gguf` projections in place from the page cache.** On Apple Silicon, a direct `q4k` `.gguf` load (`-direct-load -quant q4k`) maps single-file checkpoints `MAP_SHARED` (`VM_INHERIT_NONE`) and wraps 16-byte-aligned `Q4_K` tensors in no-copy Metal buffers (`newBufferWithBytesNoCopy`) instead of copying them into anonymous device buffers.
- **The memory check prices an `int4mix` model's attention at int8, as it loads.** It priced every layer at int4, so it came in 5 to
  19% under what the model holds. An `int4mix` GGUF that only just fitted may now get a shorter context or be refused.
- **Package `infer` holds a conversation, embeds and reranks.** `Model.NewSession` keeps the turns and their KV, so each turn
  runs only its new tokens; `Reply.Reused` says how many were not run again. `Model.Embed` returns unit vectors from a decoder
  trained as an embedder or from an encoder checkpoint, which `infer.Open` now takes. `Model.Rerank` orders documents by a
  query with the scoring behind `POST /v1/rerank`. Experimental. See `docs/use-from-go.md`.
- **GLM-OCR is validated on its released checkpoint.** The text decoder of `zai-org/GLM-OCR` now matches a float64
  reference on the released weights (logit cosine 1.000000, the same 8 greedy tokens), so the capability matrix lists it as
  `full-oracle` instead of `experimental: tiny-oracle`.
- **The memory check prices a GGUF's embedding and output head at the precision they load at.** At `int4` and `int4mix` they are
  held at int8, but the check priced them at int4, so it came in up to 17% under what an `int4` model holds. A model that only just
  fitted may now get a shorter context or be refused. An int4 head (`--embed-int4`) is priced at int4, as it loads.
- **A Q4_K `.gguf` loads directly on CUDA.** With no `--quant`, a `.gguf` whose layers hold Q4_K tensors now loads as stored
  at `--quant q4k` instead of first building an int4 sidecar `.giw`: no extra file on disk (1.1 GB for a 1.5B model) and a
  3x faster start. Decode keeps int4's speed on Qwen2.5-Coder-1.5B (271 against 268 tok/s, served, on an RTX 2070 SUPER, 8 GB).
  It is slower on a model whose row widths are no multiple of 256, which Q4_K blocks do not fit: 0.79x on Qwen2.5-Coder-0.5B
  and 0.83x on Gemma 3 1B. `--quant int4` keeps the sidecar and v0.27.0's speed. On Metal a Phi-3 or Phi-4 `.gguf`, whose
  default already is `q4k`, also loads directly; every other one keeps its int4 sidecar, which decodes faster there.
  The CPU, safetensors directories, `--stream-weights` and an explicit `--quant` are unchanged.
- **Constrained tool calls on Gemma 4, gpt-oss and Llama 4.** On Gemma 4 and gpt-oss a named `tool_choice` was a 400 and
  `required` / `any` was only checked after the reply. Both are now held by a grammar from the first token to a call to an
  offered tool with arguments its schema admits, and `auto` is held from the call's opener; `/v1/models` reports
  `forced_tool_call: grammar`. A forced gpt-oss call is written without an analysis message first. Llama 4's first released
  template, whose calls are JSON, is now rendered natively (`--chat-template llama4`) with constrained calls; the later
  template's `[name(key="value")]` calls are still returned as text. On families with their own call markup (these two,
  DeepSeek-V3, Ministral 3, Phi-4-mini), `auto` with a single tool no longer forces a call. In Go:
  `constrain.BareKeyToolCallsGrammar`, `chat.Llama4`, and more than one wrap for `constrain.NamedToolCallsGrammar`.
- **A `Dockerfile` for the CPU server.** It builds static `goinfer-serve` and `goinfer-chat`, runs as an unprivileged user, keeps
  pulled models in the `/models` volume and reports `/health` to Docker. `docs/server.md`, "Running in a container", has the
  commands.
- **Short prompts on the CPU reach their first token sooner.** Attention on a prompt under 512 tokens now gives work to every
  worker whatever the model's head count, and skips the keys that come after the tokens being read. Replies are bit-identical.
  On an Intel Core i5-8257U (4 cores, 8 threads) the first token came 1.11× sooner at 384 tokens and 1.07× at 256 on
  Qwen2.5-Coder 0.5B (`int4`), and 1.09× and 1.05× on the 1.5B. On phi3-mini (`q4k`), where attention is a smaller share, the
  gain at 128 and 256 tokens is within the noise.
- **A container image with each release:** `ghcr.io/townsendmerino/goinfer:<tag>`, the CPU `goinfer-serve` and `goinfer-chat` for
  linux on amd64 and arm64, built from the repository's `Dockerfile` (`docs/server.md`, "Running in a container").
- **Qwen3-ASR and Voxtral write their transcripts on the GPU.** With the decoder resident (`--backend cuda`), an audio turn on
  `/v1/chat/completions` or `/v1/responses` now prefills and decodes there; before, it ran on the CPU whatever `--backend` said.
  A clip sent again at the same place in the prompt is read from the KV. The server logs which side ran: `audio: decoded N
  tokens on the resident path (prefill resident)`. Metal and WebGPU take the same path, checked on tiny fixtures only. The GPU
  context now bounds a clip plus its transcript, so a long clip under a small `--ctx` can finish with `length`.
- **Word timestamps on `POST /v1/audio/transcriptions`.** `timestamp_granularities[]=word` with `response_format=verbose_json`
  now returns OpenAI's `words: [{word, start, end}]`, timed from the checkpoint's alignment heads as transformers'
  `return_token_timestamps` does (cross-attention, median filter, dynamic time warping, punctuation merged into its word),
  over long-form clips too. Asking for `word` alone leaves out `segments`, as OpenAI's example does; ask for both to get
  both. A word timing costs one extra decoder pass a 30 s window on the CPU; a checkpoint with no `alignment_heads` refuses
  `word`.
- **`POST /v1/audio/translations`: English text from speech in another language.** A Whisper `--model` now answers OpenAI's
  translation route as well as transcriptions, with Whisper's own translate task: the same `json`, `text`, `srt`, `vtt` and
  `verbose_json` formats (`"task": "translate"`), `prompt` and `temperature`. `language`, `stream` and
  `timestamp_granularities[]` are refused by name, as is an English-only checkpoint, which cannot translate. `GET /v1/models`
  lists `audio.translations` among a Whisper model's capabilities.
- **`POST /v1/audio/transcriptions` streams with `stream=true`.** A Whisper model sends OpenAI's server-sent events:
  a `transcript.text.delta` as each 30 s window's text is decoded, then `transcript.text.done` with the whole text. Only
  `response_format` `json` and `text` stream; the others, and `stream` on `/v1/audio/translations`, are refused. A client
  that disconnects stops the decode.
- **The images-and-audio support table has a Whisper row.** The README's and `docs/multimodal.md`'s table now say where
  Whisper's encoder and decoder run on each backend (both on the GPU under `--backend cuda`, the CPU elsewhere), computed
  from the build's Whisper device registrations like the other rows, so the table changes when a backend gains or drops one.
- **Whisper large-v3-turbo is checked against transformers, and a checkpoint's own `language` is used when a request names none.**
  `openai/whisper-large-v3-turbo` transcribes the 73 LibriSpeech test clips byte-equal to transformers in float32 (3.91% word error
  rate on both sides), on the CPU and with the encoder and decoder on CUDA. A checkpoint whose `generation_config.json` sets a
  `language`, as distil-large-v3's sets English, now uses it for a request without `language`, as transformers does, instead of detecting one.
- **Whisper large-v3 and distil-large-v3 are checked against transformers.** `openai/whisper-large-v3` and
  `distil-whisper/distil-large-v3` each transcribe the 73 LibriSpeech test clips byte-equal to transformers in float32 on the
  CPU (4.00% and 5.57% word error rate, the same on both sides).
- **Images: WebP and GIF input.** Every image path (serve's chat image parts and image embeddings, and each vision family's
  preprocessing) now takes WebP and GIF as well as PNG and JPEG; a GIF contributes its first frame only. The pixel-area
  limit is read from the WebP or GIF header and checked before decoding, as it already was for PNG and JPEG. An image in
  any other format is refused with an error naming the four accepted ones. New dependency: `golang.org/x/image` v0.45.0
  (BSD-3-Clause), for the WebP decoder.
- **Video input as frames, and animated GIF as video, for Qwen2.5-VL, Qwen3-VL, Qwen3.5+ and Gemma 4.**
  `/v1/chat/completions` takes a `video` content part, the shape Alibaba's OpenAI-compatible Qwen-VL API documents for a
  clip sent as frames: `{"type": "video", "video": ["data:image/jpeg;base64,...", ...], "fps": 2}` (at most 64 frames
  of one size; `fps` above 0 and at most 60, default 2). Every frame is used, as transformers' video processors do. On
  Qwen2.5-VL the frame groups take the family's m-RoPE time positions; on Qwen3-VL and Qwen3.5+ each frame pair is its
  own timestamped block; on Gemma 4 each frame is its own `MM:SS` image block at 70 soft tokens. An animated GIF in an
  `image_url` part becomes a video too, sampled to 2 fps by its frame delays. goinfer decodes no video file: a
  `video_url` part is a 400 naming the frames shape. Other families refuse the part and keep a GIF's first frame.
  Checked against transformers 5.15 on Qwen2.5-VL-3B, Qwen3-VL-2B, Qwen3.5-0.8B and Gemma 4 E2B: preprocessing, the
  tower on the clip, and the full model's logits.
- **A load says when old `.giw` sidecars are taking up the pull cache.** When goinfer-serve or goinfer-chat has just written a sidecar there
  and those in older formats hold more than 1 GiB, it logs how much, and the `goinfer-chat cache prune-sidecars` commands
  that list and delete them. It deletes nothing itself, since an older build may still use them, and it says nothing about
  models outside the pull cache.
- **`--speech-concurrent N`: several transcriptions per Whisper model.** On the CPU, one Whisper model can run N
  transcriptions and translations at once, each costing about 240 MB more for whisper-small. The default stays 1, today's
  behaviour; a Whisper on a GPU always runs one. Four more requests may wait, and past that a request gets a 429.
- **Voice activity detection before Whisper: `chunking_strategy` on `POST /v1/audio/transcriptions`.** OpenAI's field is
  now accepted: `"auto"`, or `{"type": "server_vad", "threshold", "prefix_padding_ms", "silence_duration_ms"}`, runs
  Silero VAD v5 (MIT, ported to pure Go, its 1 MB of weights embedded) over the clip and transcribes only the speech it
  finds, every time mapped back to the clip's. It removes the text Whisper invents over a long quiet stretch that the
  existing silence guard lets through. Unset, nothing changes: the whole clip is transcribed as before.
- **`POST /v1/rerank` orders documents by how well they answer a query.** It takes the request Cohere, Jina and vLLM share and
  scores each document with the generative model being served: its probability of "yes" against "no", from one prefill per
  document with the query's part shared, and no decode. Experimental. See `docs/server.md`.
- **`goinfer-serve --keep-alive 10m` unloads an idle model and loads it again on the next request.** The model's memory is freed
  once no request has used it for that long; it stays in `/v1/models`, marked `"dormant": true`, and a request for it waits for
  the reload. A chat request's `keep_alive` (`"5m"`, or seconds) sets the time for that model. Off by default. See
  `docs/server.md`.
- **`serve check` says what its tools rows sent, and a new row sends a request built from an agent's source.** The `tools, harness-scale`
  and `tools, harness, Messages` rows' ok lines now say the request was short and named the tool: on 2026-12-12
  Qwen2.5-Coder-1.5B passed them on a server started with `-lenient-tool-calls` and gave opencode v2.5.1 no tool call.
  The new `tools, agent request` row sends a request built from opencode v2.5.1's source (its system prompt and tool
  list, with a task that names no tool; not a recording, and shorter than the request opencode was measured sending) and passes only on a
  well-formed call to a tool that works on the task; no call is a failure. Before sending it the row counts the
  request's tokens and times a short prefill, and where reading the prompt would take longer than the new `serve check`
  flag `-agent-budget` (default 1m) it is skipped with the estimate; `-agent-budget 0` always runs it. `goinfer-chat
  models` now lists the demo tiers, with the 1.5B's recorded tools results.
- **`/v1/responses` takes audio.** An `input_audio` content part goes through the same audio path as chat completions'
  `input_audio`, on Gemma 4 E2B/E4B, Qwen3-ASR and Voxtral, with the same refusals (a model with no audio tower, a
  format other than WAV). Both shapes OpenAI documents are read: `input_audio: {data, format}` and a flat `audio_url`
  base64 `data:` URI with an optional `format`. An `input_audio` by `file_id` is refused, as `input_image` by `file_id`
  is. Before, the part was dropped and the model answered the text alone.
- **A CPU q4k load of a Llama-family `.gguf` no longer copies `attn_q` and `attn_k` either.** With `DirectLoad`
  (`--direct-load`) and the backend named as `cpu`, the two projections stay in the order llama.cpp stores them, as slices
  of the file's mapping, and the model rotates adjacent pairs instead of half-split ones. Logits were bit-identical to the
  copied load's in every comparison made, the opt-in fast attention aside. A `.giw` or a session snapshot written from
  such a model is the same as before. GPU loads still copy the two.
- **A q4k load of a `.gguf` from its path no longer copies its K-quant weights.** With `DirectLoad` (`--direct-load`),
  each projection the file stores as Q4_K (or as Q5_K / Q6_K where they are kept natively) in file order is used in
  place, as a read-only slice of the file's mapping, instead of a heap copy; RoPE-permuted q/k projections are still
  copied. Outputs are bit-identical. The mapping stays open until the model is closed.
- **`goinfer-chat pull` reaches gated and private HuggingFace repos.** `--hf-token` or `--hf-token-file` (else
  `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or the token file `huggingface-cli login` writes) supplies an access token. It
  is sent as `Authorization: Bearer` only over HTTPS to `huggingface.co` and is dropped on every redirect to another
  host or port, such as the download CDN. In Go: `pull.WithHFToken` and `pull.HFToken`.
- **Tool calls for Ministral 3 and Phi-4-mini, and phi-4's own chat template.** A checkpoint carrying Ministral 3's or
  Phi-4-mini's released chat template now takes tools, rendered as the template writes them. Calls are parsed and
  constrained: a `required` or named `tool_choice` holds the call to an offered tool's name and its arguments schema from
  the first token, and `auto` from the call marker. `microsoft/phi-4` is now rendered with its own template instead of as
  ChatML, which put a newline where the model expects `<|im_sep|>` and offered tools the model has no format for; it takes
  no tools. Consecutive user or assistant messages to Ministral 3 are joined with a blank line, as its template does.
- **A Phi-3 or Phi-4 GGUF at int4 on the CPU holds one copy of its attention and gate/up weights.** On a CPU that uses
  the row4 int4 layout, a direct load of such a file kept the q, k, v, gate and up projections twice, in the file order
  and in row4; it now keeps row4 alone, as every other family's load does, with bit-identical output.
- **`--native-experts=true` takes any MoE family's GGUF on the CPU.** A GGUF whose stacked experts are stored as `Q2_0`,
  `MXFP4`, `NVFP4`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS` or `IQ2_S` can keep them as the file's own blocks instead of re-quantized to
  `--quant`; before, only Inkling 2 could. It is opt-in: the default still applies to Inkling 2 alone, and every other load is
  unchanged. CUDA, Metal and WebGPU have no kernels for these experts outside Inkling 2, so such a load says so and runs on
  the CPU.
- **Audio: MP3 and FLAC input; M4A, Ogg and WebM refused by name.** `/v1/audio/transcriptions`, chat `input_audio` parts
  and `/v1/embeddings` audio now take MP3 and FLAC (16- or 24-bit, any channel count) as well as 16-bit PCM WAV, sniffed
  from the bytes. `input_audio`'s `format` may be `wav`, `mp3` or `flac`. A clip's length is read from its headers
  (WAV data chunk, FLAC STREAMINFO, MP3 frame headers) and checked against the route's existing limit before anything is
  decoded. M4A/AAC, Ogg (Opus, Vorbis) and WebM/Matroska are a 400 naming the format with an `ffmpeg` line to convert it.
  `/v1/embeddings` audio is now averaged to mono and resampled to 16 kHz like the other routes, where it refused any WAV
  but 16 kHz mono. New dependencies: `github.com/hajimehoshi/go-mp3` v0.3.4 (Apache-2.0) and `github.com/mewkiz/flac`
  v1.0.14 (Unlicense).
- **serve: the Whisper encoder runs on Metal.** With `--backend metal`, the audio encoder of a Whisper checkpoint, and of
  Voxtral, runs on the GPU in float32 (0.35 GB of weights for whisper-small). `whisper-small` transcribes the 73 LibriSpeech
  clips to the same texts as transformers, 73 of 73. An encoder over the Mac's memory
  budget stays on the CPU, and `--vision-device cpu` keeps it there too.
- **serve: Whisper's decoder runs on Metal.** With `--backend metal`, a Whisper checkpoint's decoder joins its encoder on the
  GPU in float32. A decoder over the Mac's memory budget stays on the CPU, and `--vision-device cpu` keeps both halves there.
- **serve: Qwen3-ASR's audio encoder runs its layer stack on Metal.** With `--backend metal`, the layers run on the GPU in
  float32 (0.69 GB of weights for Qwen3-ASR-0.6B, loaded on the first clip); the convolutional front end and the projector
  stay on the CPU. Against the CPU encoder the worst audio-token cosine is 0.999999996, and a test clip transcribes to the
  same tokens. Layers over the Mac's memory budget stay on the CPU, and `--vision-device cpu` keeps them there too.
- **`infer`: a chat turn or a filled-in Go struct in a few lines.** `infer.Open` loads a model's weights, tokenizer and
  chat template together, from a GGUF, a `.giw`, a safetensors directory or an `hf:` reference, with
  `decoder.DefaultOptions()`. `Model.Chat` and `Model.StreamChat` answer a conversation as `goinfer-serve` encodes it,
  with a thinking model's reasoning kept apart, and `infer.GenerateStruct[T]` returns a `T` whose shape the decoder was
  held to. The package is Experimental (`docs/api-tiers.md`); `apps/examples/chat` and `docs/use-from-go.md` show it.
- **`--help` points at `-h`.** `goinfer-chat --help` and `goinfer-serve --help` now open with a line naming `-h`, the
  short help with the flags a first run needs; a test keeps tracker ids, commit ids and task docs out of
  goinfer-chat's help text.
- **`decoder.DefaultOptions()` and a root `goinfer` package.** `decoder.DefaultOptions()` returns the `decoder.Options`
  `goinfer-serve` and `goinfer-chat` load with when no flag is given (int4 weights, the per-family KV cache, `Backend:
  "auto"` and the rest of `docs/use-from-go.md`'s table), so a library program answers as the server does without
  copying the table; the embed example starts from it. `go get github.com/townsendmerino/goinfer@latest` now resolves a
  documented root package that points at `decoder`, `tokenizer`, `chat`, `constrain` and `server`. `decoder.DefaultOptions`
  and `constrain.JSONSchema` are in the Hard API tier (`docs/api-tiers.md`).
- **DeepSeek-V3 and GLM-4.5 chat templates, with tool calls.** A checkpoint carrying DeepSeek-V3's (or V2.5's) or
  GLM-4.5's released chat template is now recognized and rendered natively, byte for byte as the template renders it.
  DeepSeek-V3's tool calls are parsed and constrained: a `required` or named `tool_choice` holds the call to an offered
  tool's name and its arguments schema from the first token, and `auto` from the call marker. GLM-4.5's XML calls
  (`<tool_call>` with `<arg_key>` / `<arg_value>` pairs) are parsed, its `<think>` reasoning is split off, and
  thinking can be turned off; its calls are not constrained, as its argument values are not JSON.
- **The CUDA backend cross-compiles for `windows/amd64`.** `CGO_ENABLED=0 go build -tags cuda ./cmd/serve ./cmd/chat` in
  `backend/cuda` builds with `GOOS=windows`, loading `nvcuda.dll`, and CI keeps it compiling. It has not been run on a
  Windows machine with an NVIDIA GPU, and the released Windows binaries are unchanged (CPU). `-moe-experts-unpinned` is
  Linux-only where it needs a packed-experts file.
- serve: Qwen3-ASR's audio encoder runs its layer stack on CUDA under `--backend cuda`. The convolutional front end and the projector stay on the CPU. The layers hold 0.69 GB of float32 weights for Qwen3-ASR-0.6B, loaded on the first clip. Measured against the CPU encoder: worst audio-token cosine 0.99999998, and the same tokens when transcribing. If the card cannot hold the layers, the encoder stays on the CPU; `--vision-device cpu` also keeps it there.
- **serve: Gemma 4 E2B and E4B audio runs its conformer blocks on CUDA.** With `--backend cuda`, the audio tower's twelve blocks
  run on the GPU in float32 (1.16 GB of weights, loaded with the tower on the first clip) instead of the CPU, matching the CPU
  tower at soft-token cosine 1.000000000 on the real checkpoints and transcribing a test clip to the same tokens. A card that
  cannot hold the weights keeps the CPU tower, and `--vision-device cpu` keeps it there too.
- **An image conversation on the CPU reuses its prefix.** With no GPU backend, a Qwen image turn (Qwen2.5-VL, Qwen3-VL,
  Qwen3.5) now runs on a cached session that knows which image each placeholder run holds: a resend or a later turn reuses
  the rows through the image instead of re-reading the whole prompt, and runs the vision tower only for an image past them
  (`usage.prefill_reused_tokens` reports it). On the Gated-DeltaNet hybrids (Qwen3.5) the session keeps a copy of the
  recurrent state where the next turn will part from the prompt, or at its end with that row's logits, so a byte-identical
  resend prefills nothing. In `goinfer-serve` a follow-up that leaves the image in an earlier message still reads
  the prompt again from the image on: the server places the image in the newest user turn, so its rows move.
- **More image models reuse their prefix on the CPU.** Gemma 3, Pixtral (Ministral 3) and LFM2-VL image turns now run on a
  cached session too, as the Qwen ones do: a resend or a later turn reuses the rows through each image whose content it
  holds, and runs the vision tower only for an image past them. LFM2-VL also keeps a copy of its conv windows at the
  prompt's end, so a byte-identical resend prefills nothing.
- **Gemma 4 image turns reuse their prefix on the CPU.** E2B/E4B and the bidirectional 26B/31B image turns now run on a cached
  session as the other image models do: a resend or a later turn reuses the rows it holds through each image whose content
  matches, and runs the vision tower only for an image past them.
- **`constrain`: integer bounds, string length and `pattern`, and larger objects and enums.** A JSON Schema may now give
  an integer `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`, and a string `minLength`, `maxLength` and a
  `pattern` (RE2 syntax, matched anywhere unless anchored), on every route that takes a schema and in tool arguments;
  each was a 400 before. `GrammarFromStruct` bounds an `int8`/`int16`/`int32` and `uint8`/`uint16`/`uint32` field to
  its range, so `json.Unmarshal` cannot overflow it. An object may declare 256 properties (was 64) and an enum list
  1,024 values (was 64). A string held to a length or pattern is written as valid UTF-8 with the short escapes only, and
  a pattern whose automaton passes 1,024 states is refused.
- **`constrain`: `allOf`, `not`, and bounds on a `number`.** A JSON Schema may now use `allOf` (its branches, `$ref`s
  included, are merged when the schema is compiled, and branches that contradict each other are refused with the reason),
  `not` around a type, an `enum` or a `const`, and `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum` on a
  `number`, on every route that takes a schema; each was a 400 before. A bounded number is written as a plain decimal of
  at most 15 digits. A `number` with `minimum: 0` beside a `maximum` was compiled with the maximum dropped; both now hold.
  Tool arguments are held as before: these keywords are left to the tool there.
- **`--chat-template` for `goinfer-serve` and `goinfer-chat`, a Jinja fallback, and no Hermes tools on LFM2.** By
  default (`auto`) a checkpoint whose chat template no native renderer recognizes is now prompted through its own Jinja
  template, with goinfer's Jinja engine, instead of falling back to raw completion; the banner says `[chat: jinja]`.
  `--chat-template` (per served model: `chat-template=`) chooses instead: `native`, `jinja` (the checkpoint's own
  template even where a native renderer matches, with `--thinking on`/`off` setting its `enable_thinking`), a family
  name, `@FILE` for a Jinja template file, or `raw`; in Go, `chat.ResolveTemplate` does the same. LFM2 and LFM2.5, whose
  templates have ChatML turns but write tool calls as `<|tool_call_start|>[pythonic calls]<|tool_call_end|>`, no longer
  advertise tools: goinfer renders their turns and no longer prompts, parses or constrains a Hermes JSON call form the
  model was not trained to write.
- **`goinfer-chat --image` works on every vision family, and the new `goinfer-chat --audio` takes a WAV clip.**
  `--image` was GLM-OCR only. It now takes any checkpoint directory goinfer-serve takes images for (Gemma 3, Gemma 4,
  Qwen2.5-VL, Qwen3.5/3.6, Qwen3-VL, GLM-OCR, Pixtral, LFM2-VL). `--audio <file.wav>` answers about a clip on Gemma 4
  E2B/E4B, Qwen3-ASR and Voxtral; with no `-p`, it transcribes. Both go through the same tower loader, prompt assembly
  and generator as the server. GLM-OCR keeps its text-recognition default and `--schema` extraction. A model without the
  tower is refused before it loads, with the families the flag takes. With no `-p`, another vision family is asked to
  describe the image. Unless given, `--temp` defaults to 0 and `--max` to 2048 for both flags.
- **`chat.CompileJinja`: any Hugging Face chat template, in pure Go.** A zero-dependency interpreter for the Jinja2 subset
  chat templates use (`internal/chat/jinja`: whitespace control, `for`/`loop.*`, `if`, `set` and `namespace()`, macros,
  slices, tests, `raise_exception`, `tojson`, `strftime_now`, and the string, list and dict methods templates call)
  renders a checkpoint's own template to a `chat.Template`. It matches Hugging Face byte for byte on every committed chat
  golden, the thinking goldens and the SmolLM3, Olmo 3, DeepSeek-V3 and GLM-4.5 templates. Only the vocabulary's control
  tokens that the template itself writes become special segments, so a marker typed into a message, a system prompt or a
  tool declaration stays text. A template's `raise_exception` refuses the conversation through `CheckTurns`
  (`chat.ErrRefused`). Evaluation has step, depth and output limits.
- **serve: a long conversation's next turn no longer waits on the reply cache.** Matching the turn against cached replies allocated a
  buffer the size of the reply at every start it tried; on a 60K-token tool-calling conversation that grew to tens of seconds of
  allocation and garbage collection before prefill began, with the GPU idle. The buffer now grows with the match.
- **The memory check no longer doubles the price of an int4 model on an arm64 CPU.** A `--backend cpu` load keeps one copy of each
  int4 matrix, but the check priced two, so on Apple Silicon and other arm64 machines it could refuse, or cap the context of, a
  model that fits. It now prices the one copy. Loads for another backend are priced as before.
- **serve: transcription no longer repeats earlier text, or invents it, where a clip goes quiet.** large-v3-turbo could write a line from the
  loud part over and over in place of a speaker 30 dB or more under it, or over a fan. A window that quiet is now decoded without the earlier
  text, and the quietest are dropped when they hold little sound or few words for it. A lone "Thank you." over breathing or a fan can remain.
- **The CUDA startup self-test now reaches the fast prefill kernels.** Its longest prompt was 264 tokens, below the 512-token
  floor from which CUDA's batched prefill runs its fused attention and tensor-core projections, so the self-test checked only
  the exact kernels while a user's long prompts ran the fast ones. A fifth tiny checkpoint, a dense Llama with head dim 64, is
  now probed over a 512-token prompt on every GPU backend, and a test holds the longest probe at the floor. On the CPU side it
  adds about 0.1 s to the self-test's first load.
- **A Qwen 4 reply that writes a tool call as JSON keeps the call, and a call quoted inside an argument is no longer run.** A
  complete `<tool_call>` block holding `{"name": ..., "arguments": {...}}`, the ChatML form, is now read beside Qwen 4's own
  XML form; before, it was dropped. A block now ends where its call does: a file being written that contained `<tool_call>`
  text used to lose the write and give the quoted calls instead. Arguments that are not an object, and text after the JSON, give
  no call.
- **On Linux, a load is aborted for memory pressure only when the stall is sustained.** The load-time guard now judges
  the kernel's pressure stall over the last 30 seconds since it armed, not 10, at the same thresholds. A trip now needs
  3 seconds of full stall within 30 seconds after the guard armed. A burst of a second or two during the build no longer
  aborts the load: the CUDA expert cache's pinned allocation for `gemma-4-26b-a4b` on an 8 GB card caused one with nothing
  swapped. The swap trips are unchanged. This was the maintainer's decision of 2026-12-16.
- **On Linux, memory pressure from before a load started no longer aborts it.** The load-time memory guard read the kernel's
  10-second pressure average. That average still holds the stall from whatever ran just before the guard armed, such as
  the page-cache pre-read of the model's own sidecar. So a load could be aborted at its first reading while nothing swapped:
  measured on `gemma-4-26b-a4b` on an 8 GB CUDA card. The guard now counts only the stall accumulated since it armed, at
  the same thresholds. The swap trips and the serving guard are unchanged. On CUDA, the MoE expert cache now fills its pinned copy by reading each expert
  from the model's `.giw` file with `pread` rather than through its memory mapping. Load time did not change measurably.
  These two changes were the maintainer's decision of 2026-12-16.
- **CUDA turns the expert cache on for a mixture-of-experts model whose experts do not fit the GPU.** With
  `--moe-cache-experts` left at its default, a CUDA load (including `--backend auto`) whose routed experts do not all fit
  in free VRAM now keeps them in host memory and caches the hottest on the GPU, as Metal already did, and says so in one line;
  before, it uploaded every expert until the driver ran out of memory, printed a goroutine stack and fell back to the CPU.
  `fit`'s CUDA row prices the experts and reports the expert cache when the build will use it. With
  `--moe-cache-experts=false`, or experts the cache cannot take, the load declines before any upload with a reason naming
  what to change. An out-of-memory decline no longer prints a stack, and a `--stream-weights` load no longer attempts a
  CUDA resident build. The default change was approved by the maintainer on 2026-12-16.
- **Qwen 4 prompts are rendered by a port of the checkpoint's own chat encoder, `encoding_qwen4.py`.** A Qwen 4 checkpoint,
  safetensors (`tiktoken.model`, detected by its `tokenizer_class`) or GGUF, now gets the reference's prompt and token ids:
  the reasoning-effort system turn, `<think>` handling, tools and tool calls in Qwen's XML form, tool results reordered to
  their calls, and every system or developer message as its own system turn where it stands (served requests included;
  other families still merge leading system messages and turn a later one into a user turn). Tool-call arguments and tool
  definitions are written as the reference writes them, numbers in Python's form and the client's function object kept
  whole (an empty `description`, `strict`); text in a message that spells `<|fim_prefix|>` or another added token stays
  text on the safetensors load, as `tiktoken` keeps it. Where the reference raises, goinfer answers 400: tool-call arguments that are
  not a JSON object or a list of objects, and `reasoning_effort` `medium`, which Qwen 4 does not take. `reasoning_effort`
  `xhigh` and `off` now reach the families that take them from `serve`, `goinfer-chat --reasoning-effort`, `/effort` and
  `--batch`; on Inkling 2 an `xhigh` request now gets effort 0.99, where it used to be dropped and get the default 0.9.
  New public API: `chat.Qwen4`, `chat.Meta.TokenizerClass`, `chat.Tool.Definition`, `chat.RequestEffort`,
  `chat.ErrRefused`, and `Template.CheckTurns`, `CheckReasoningEffort` and `SystemTurnsInPlace`.
- **The swap guard trips on memory pressure and disk swap activity, and reopens by itself.** It used to trip on the
  server's compressed pages on macOS and on `VmSwap` under zram on Linux, both of which grow with no disk swap at all, and
  a server that tripped answered 503 until it was restarted. Serving now refuses new requests on critical kernel pressure
  (PSI on Linux), active disk swap I/O, a nearly full swap device that is still filling, or system swap growing 4 GB, and
  reopens after 30 s with none of those. A macOS load aborts on the same signals; a Linux load on a box with disk swap
  aborts when its own `VmSwap` grows 512 MB or PSI is critical. `GOINFER_SWAP_GUARD=N` sets the swap limit in MB. The
  fit guard's macOS available memory no longer counts active app memory: it is reclaimable memory plus half of inactive
  app memory, less 500 MiB. On Linux it honors cgroup v2 memory limits.
- **Inkling 2 keeps its CPU KV cache in f16 by default.** With no `--kv` (or `--kv auto`), the `inkling2_loop` family's CPU cache
  is now f16, as it already is for the other families whose CPU attention reads an f16 cache; `--kv f16` asks for it explicitly and
  `--kv f32` restores the f32 cache. At the released Inkling-2-Mini configuration the cache holds 192 KiB a position instead of
  384 KiB (0.75 GiB instead of 1.5 GiB at 4,096 positions). The f16 cache is exact against an f32 cache whose rows are rounded to f16
  (0 differing bits, `TestKVF16_F1Exactness`); against an unrounded f32 cache the tiny test fixture's logits move by at most 0.006
  with the same top token at 24 of 24 positions. It has not been fidelity-checked on a real Inkling 2 checkpoint: the tiny fixture
  is the evidence. A maintainer decision of 2026-12-15: half the CPU cache, exact against the f16-rounded reference. CUDA, Metal and
  WebGPU are unchanged.
- **Command R7B keeps the CPU f16 KV cache under `--kv auto`; its fidelity check against an f32 cache parked rather than
  passed.** On ten prompts at 3,900 tokens (int4) its mean KL is 1.087x the f32 cache's, inside the 1.05x to 1.10x band
  where the default is kept, with hard flips and agreement passing; a maintainer decision of 2026-12-15 keeps f16 for its
  halved cache, and `--kv f32` restores the f32 cache. Record: `docs/measurements/cpu-kv-f16-more-families-2026-12-12`.
- **aikit is v2.2.4: int4 prompts on amd64 CPUs and Inkling 2's low-bit experts on CPU run faster.** The pin moves to
  `github.com/townsendmerino/aikit/v2 v2.2.4` in every module that requires it. Outputs are bit-identical and nothing more
  is allocated.
  - **The int4 prompt tile takes eight rows at a time on amd64.** On AVX2 cores without AVX-512 VNNI, the int4 prompt
    (prefill) matmul now runs eight activation rows per unpacked weight row, with its activation panel rounded up to a
    multiple of eight rows. Timed kernel-only on layer 14's gate and down projections of a Qwen2.5 1.5B int4 checkpoint
    (10 pairs a cell, M 32 and 512): 1.056× to 1.117× on gate and 1.075× to 1.242× on down on a Ryzen 9 5900XT at 1, 8
    and 16 workers, and 1.011× to 1.045× on an Intel Core i5-8257U at its default 8 workers (1.045× to 1.100× at one
    worker). No end-to-end time to first token was measured. Record: `docs/measurements/ks3d-amd64-tile8-2026-12-15`.
  - **The native low-bit GGUF formats have AVX2 and NEON kernels.** `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ1_S`, `NVFP4`,
    `MXFP4` and `Q2_0` matmuls, and the `dotLanes8` they feed, replace the scalar path on amd64 (AVX2 + F16C) and arm64
    (NEON). Kernel-only on the seven expert matrices of `Inkling-2-Mini-UD-Q2_K_XL.gguf`, one-row (decode) calls are
    6.31× to 10.84× faster at one worker on a Ryzen 9 5900XT and 3.64× to 6.79× on an Apple M1 Pro; 32-row (prompt) calls
    are 3.27× to 3.86× and 1.69× to 1.89×. Record: `docs/measurements/pt15-inkling2-lowbit-cpu-2026-12-15`. Whole-model, on
    the Ryzen at `GOMAXPROCS=32`, CPU decode of that GGUF with `--native-experts` went from 1,634 ms a token at v0.27.0 to
    220 ms in this release (about 7.4×, one model per process, the two releases timed in turn rather than interleaved),
    now within 5% of the same model re-quantized with `--native-experts=false` (210 ms a token, unchanged). That compares
    the two releases, not these kernels alone. No whole-model run was taken on the M1 Pro. Record:
    `docs/measurements/pt8-inkling2-native-experts-cpu-2026-12-16`, results at commit `f70c19dbb`.
- **Multi-turn agent sessions now retain reusable KV and recurrent prefix anchors across compactions and interior edits.**
  Warm in-place continuations no longer drop planned KV8 message-boundary and keep snapshots (or first-time attention
  snapshots after a short turn 1), a message-boundary anchor that coincides with the previous turn's keep point is
  preserved instead of overwritten, end-of-prompt preamble snapshots within rollback slack are marked as preamble anchors,
  and host-budget eviction drops non-preamble turn snapshots before evicting preamble anchors.
- **CUDA fast prefill gains `Q4_K`/`Q5_K`/`Q6_K` tensor-core GEMMs and `hd=96` attention; the `q4k` lane takes them only
  on `GOINFER_CUDA_FAST_PREFILL=q4k`.** Added `sm_75` `mma.sync.aligned.m8n8k16` tensor-core GEMMs (`gemm_g32_mma.cu`)
  for per-32 activation quantization (`actG32`, the `q4k` lane) and an `hd=96` instantiation of `attn_fused.cu`
  (`attn_fused_hd96`). With the knob unset (or `1`, `attn`, `gemm`) a `q4k` model's prefill stays on the exact kernels,
  bit-identical to sequential decode, as before; the new `--fast-prefill-q4k` flag (chat and serve) or
  `GOINFER_CUDA_FAST_PREFILL=q4k` opts it in above `fastPrefillFloor` (512 tokens), and `--exact-prefill` wins over both. The levers' fidelity evidence on this lane is one checkpoint and no registered gate. `hd=96` int4
  models take `attn_fused_hd96` by default, like `hd=64`/`128`. On an RTX 2070 SUPER (8 GB, driver `620.70.06`),
  `Phi-3-mini-4k-instruct-q4.gguf` (`q4k`, `hd=96`) prefill with the opt-in drops from 1,341 ms to 196.8 ms at 512
  tokens (6.82x, 10/10 matched A B B A pairs faster) and from 37.33 s to 2.19 s at 3900 tokens (17.07x, 2/2 pairs
  faster), with 7/7 prompt-final argmax agreement, min logits cosine 0.999754, and 101/160 (`K=512`, 5 prompts) / 59/64
  (`K=3900`, 2 prompts) 32-token free-running greedy decode agreement against the exact path.
- **CUDA prompt prefill runs the fast tensor-core kernels for `q4k` models by default.** A `q4k` model (per-32
  activations) now prefills a prompt of 512 tokens or more on `attn_fused` and the `Q4_K`/`Q5_K`/`Q6_K` MMA GEMMs
  (`gemm_g32_mma`), as other models already did, instead of the exact path. On an RTX 2070 SUPER,
  `Phi-3-mini-4k-instruct` `q4` prefill measured 6.82x faster at 512 tokens (10/10 matched pairs faster) and 17.07x at
  3,900 tokens, with no added prefill scratch. Its prompt logits are no longer bit-identical to sequential decode: the
  fidelity gate (last-row logits cosine at least 0.999 and the same argmax against the exact path, on every prompt) passed
  at every depth on Phi-3-mini, Qwen2.5-Coder-1.5B-Instruct and Qwen2.5-7B-Instruct (`Q4_K_M`, up to 16,352 tokens on the
  Qwen models). It is on by the maintainer's decision (`docs/measurements/pf7-cuda-q4k-prefill-2026-12-14/README.md`,
  `docs/measurements/pf7-q4k-fidelity-2026-12-14/README.md`). `--exact-prefill` or `GOINFER_CUDA_FAST_PREFILL=0` turns
  it off, and `=attn` / `=gemm` select one lever for these models as for others. `--fast-prefill-q4k` and
  `GOINFER_CUDA_FAST_PREFILL=q4k` are still accepted and now change nothing.
- **CUDA prompt prefill runs the fused tensor-core attention at head dim 256 by default.** Models with 256-wide
  attention heads and no attention softcap (a Gated-DeltaNet hybrid's attention layers included, whose GEMMs stay exact;
  not the Gemma 4 E models) used the exact attention for every prefill pass; above the 512-token floor they now take
  `attn_fused_hd256`, which carries Q and the softmax weights in two f16 halves each. On Qwen3.6-35B-A3B (RTX 2070
  SUPER) a 2,048-token append at 24,576 tokens of context is 1.46x faster and an 8,192-token append onto 16,384 is 1.34x
  faster. Its fidelity gate, scored against the text's own next tokens, read ambiguous (top-1 agreement −0.78 points,
  mean negative log-likelihood +0.64%, neither resolved at 24 prompts), and it is on by the maintainer's decision;
  `GOINFER_CUDA_FAST_PREFILL=0` or `=gemm`, or `serve --exact-prefill`, turns it off. An int8 KV cache keeps the exact
  attention. `GOINFER_CUDA_FAST_PREFILL=hd256` is now the same as the default.
- **CUDA's expert-major prompt prefill for Gemma-4 MoE models is up to 4× faster with bit-identical outputs.**
  Gemma-4's parallel dense-and-MoE FFN prefill now batches the dense branch (using exact register-blocked GEMVs),
  the pure-f32 router (`rmsnorm_nw_rows`, `gemv_f32_f32_rows`, `moe_route_rows`, and flat `scale_wgt_by_expert`), the
  MoE input norm, and the Phase 4 post-norm/residual/scalar join across all rows of a chunk, while ordering expert
  admission for cache locality, overlapping expert DMA with compute, and running grouped expert GEMVs
  (`gemv_w4a8_moe_rows` + `glu_quant_rows`). Every logit is bit-identical to the per-row path, and peak live device
  scratch is unchanged by reusing the pass's idle sandwich and FFN norm buffers. On Gemma-4-26B-A4B int4 on an RTX
  2070 SUPER (8 GB, driver 620.70.06), cold prefill speeds up 3.975× at 512 tokens (~3.94 s → ~0.99 s, 10/10 pairs)
  and 2.853× at 2048 tokens (~17.80 s → ~6.24 s, 10/10 pairs).
- **An interrupted first load no longer leaves a model-sized temporary file behind.** Ctrl-C or SIGTERM while `chat` or
  `serve` converts a `.gguf` into its `.giw` sidecar now stops the conversion and removes its temporary file, where before
  the file stayed on disk until the same load ran again; a second Ctrl-C still exits at once. `cache prune-sidecars` lists
  any such file left by a build that is no longer running, with its size. `fit -profile` now prices the load `fit`'s cpu
  line prices (through the sidecar a `.gguf` builds first, and the direct build with `-direct-load`), so the two agree;
  `fit -measure` without `-ctx` on the CPU loads at the context the load would take instead of being refused at the
  model's whole window.
- **`decoder.EnsureCachedGIW` and the `decoder.SidecarRefusal` alias are removed** (both Experimental). `decoder.Load` builds
  a `.gguf`'s sidecar itself by default; a caller that wants the file without loading it calls `decoder.SidecarPathIfFresh`,
  then `decoder.TranscodeGIW` to `decoder.SidecarPath` when it is not fresh. No behavior changed.
- **CUDA's exact prompt attention is faster on models with six query heads a KV head.** The exact prompt attention that reads each
  KV head once for the query heads sharing it now serves that grouping too, beside two, four and eight. Every output is
  the same float as before. It applies where the other groupings already took these kernels: a causal layer with no
  sliding window, past 12,160 keys on every model, and at every depth on a model the fused attention does not serve (a
  head size other than 64 or 128, or a recurrent model such as Qwen3.8-27B). On those models a prompt under 12,160 keys
  now allocates up to 64 MiB for the attention scores, and the load plan counts it.
- **The Gated-DeltaNet recurrence runs faster when CUDA decodes, with the same output.** It reads its state through shared
  memory, once a token instead of twice. Timed alone on an RTX 5060 Ti, the kernel is 4.0 to 7.1 times as fast at the state
  shapes of Qwen3.5, 3.6 and 3.8, Qwen3-Next and Olmo Hybrid. Whole decode steps were timed on two models, at int4:
  Qwen3.5-0.8B takes 2.84 ms instead of 3.32 (1.17 times as fast) and Qwen3.5-4B 8.51 ms instead of 9.09 (1.07 times).
  A Gated-DeltaNet model whose key head dim is not a multiple of 4, or needs more than 48 KB of shared memory a block, no
  longer runs on CUDA; no model named here is near either limit.
- **`pull` says when the model it fetched would be refused here, and a safetensors directory is checked before its sidecar
  is written.** When the default load of a fetched model would be refused on this machine before it writes its sidecar,
  `pull` prints the refusal and `fit <path>` in place of a run command that would fail. A safetensors directory's load
  now runs the same memory check from its `config.json` that a `.gguf`'s runs from its header, and a refusal there ends
  the load instead of building the sidecar or falling back to the direct load (its expert working set is still priced
  only after the build). A CPU mixture-of-experts model that does not fit is no longer told to retry with
  `-stream-weights`, which does not help it. The sidecar build's log lines start `sidecar:`, not `stream-weights:`, and
  `fit -h` lists its flags, with what `-ctx` plans when it is not given.
- **A default load of a `.gguf` runs its checks before it writes its sidecar, and `fit` prices that load.** On darwin and
  linux a `.gguf` loads through a sidecar `.giw` written beside it on first use. The checks that load makes (KV and
  scratch against available memory, and a CPU MoE's predicted decode rate against the 2 tok/s floor) ran only once the
  model-sized file was on disk; they now run first, on the `.gguf`'s header, so a load they refuse is refused before
  anything is written, with the same refusal. Four loads can still be refused after the write: a GPU load that falls
  back to the CPU, a safetensors directory, a load whose available memory falls during the build, and a CPU MoE
  predicted just under the floor (the header's rate is an upper bound of the one computed on the built file, priced at
  the width each quant stores). A CPU load whose mapped weights are larger than available memory prints
  one warning with both figures before the build starts, then loads. The "transcoding" line states the projected size
  of the file instead of "~model-size". The swap guard watches the sidecar build as it watches the load, at the same
  thresholds, and a trip cancels the build and removes the partial file; `goinfer-chat` with a baked-in model prints
  that the guard is not armed for that load. `--accept-slow` now builds the sidecar of a MoE under the floor: the
  build's self-check used to make the refusal the flag waives. `fit`'s `cpu` line for a `.gguf` with no sidecar is the
  load a default `--model` makes, read from the header without loading (it used to price the direct build, which could
  refuse a model the default load takes, or admit one it refuses); the new `fit -direct-load` prices the direct build.
  `fit`'s first line says when its context is its own default. An existing sidecar of a MoE under the floor is no
  longer taken for one that does not load and rebuilt, and a sidecar built for a GPU backend is no longer held to the
  CPU floor by its self-check. A swap-guard trip while a safetensors directory's sidecar is built
  ends the load; it does not fall back to the direct load. No threshold or default changed.
- **serve: transcription writes no text for silence.** Whisper invents speech on silent audio at a confident score, so neither
  reference threshold skips it. A window whose audio holds no sound is now skipped before the encoder, and no segment is timed after
  the clip's end. `TranscribeOptions.SkipSilence`; off by default, where transcription still follows transformers token for token.
- **`POST /v1/audio/transcriptions` takes `prompt`.** The text goes before the clip's first window and then counts as earlier text, as transformers'
  `prompt_ids` does with `prompt_condition_type="first-segment"`; it used to be refused with a 400.
- **Whisper's encoder runs in float16 on the GPU's tensor cores under `--backend cuda`, when float16 holds the checkpoint's weights exactly.**
  large-v3-turbo is published in it. The weights take half the memory, and the projections' and the attention's activations are rounded to float16.
  Other checkpoints keep float32.
- **Whisper's decoder keeps its weights in float16 on the GPU under `--backend cuda`, when float16 holds them exactly, and the log-mel features are
  computed on every core.** The weights take half the memory. A token's own step gives float32's bits; the cross-attention keys and a long prompt are
  computed from activations rounded to float16, so the logits can differ slightly.
- **Whisper's decoder runs on the GPU under `--backend cuda`.** It was the CPU's, with only the encoder on the card. It stays on the CPU if the
  weights, or the buffers of the largest request, do not fit when the model loads.
- **Hunyuan-V1 Dense and Hunyuan-V1 MoE apply the rotary scaling their released configs set.** Every released
  `hunyuan_v1_dense` and `hunyuan_v1_moe` config carries a `dynamic` rotary scaling with an `alpha` (1000; 100000 in the
  Hunyuan-MT configs) that rescales the RoPE base to `rope_theta * alpha^(head_dim / (head_dim - 2))`. goinfer read the
  object and ignored `alpha`, so a released safetensors checkpoint loaded without an error and answered wrongly from the
  second token on, more so the longer the prompt. On `tencent/Hunyuan-0.5B-Instruct` in f32 on the CPU the logits now
  match Hugging Face `transformers` at every position of a 172-token prompt (worst cosine 1.000000, 172 of 172 next
  tokens; before the fix 0.329864 and 53 of 172), and Hunyuan-V1 Dense is validated on released weights. Hunyuan-V1 MoE
  gets the same fix and is checked on its tiny checkpoint only. A GGUF written by llama.cpp carries the rescaled base in
  `rope.freq_base` and loads as before.

## [v0.27.0] — 2026-12-12

- **v0.27.0: 23 new model families, prompts read much faster on the CPU, large mixture-of-experts models on an 8 GB card and a
  16 GB Mac, and an agent's conversation read once.** goinfer loads 68 families, up from 45: nine of the new ones are validated
  against Hugging Face `transformers` on released weights, and fourteen are experimental, checked on a tiny checkpoint only. On a
  Ryzen 9 5900XT with the clock boost off, the first token after a 512-token prompt to Phi-3 mini at `Q4_K` comes in about 4 s
  where it took about 16. On an RTX 2070 SUPER (8 GB), a cold 16,384-token prompt to Qwen3.6-35B-A3B took 46.5 s where it took
  152.7 s (single runs), and Inkling-2-Mini runs on the GPU. A coding agent's conversation is read once, not again with every
  request: across 30 tool conversations with Qwen3.6-35B-A3B on that card (thinking off), a new question reused 21,126 of 21,126
  earlier tokens, where the chat template's own rule reused 0 of 20,498. More than a dozen cases where a model loaded without an
  error and answered wrongly are fixed, in Gemma 3, the DeepSeek models, tokenizers and GGUF loading among others, so some
  answers differ from v0.26.0's. aikit moves to a new module path, `github.com/townsendmerino/aikit/v2`, at v2.2.1.
  **Three defaults changed, and a flag restores each:** the CPU conversation cache is f16 where the family supports it
  (`--kv f32`); on a Mac, a MoE whose experts do not fit uses the GPU expert cache (`--moe-cache-experts=false`); an
  Inkling 2 GGUF keeps its low-bit experts as the file stores them (`--native-experts=false`). On CUDA, queuing a MoE
  prompt's expert uploads under running kernels is on by default (`GOINFER_MOE_DMA_OVERLAP=0` turns it off). Corrected
  2026-12-13: the two wrong results first tied to it are not shown to come from it, and the evidence points to the test
  machine's memory speed. After upgrading, each cached model converts once more on its first load (`.giw` v19), and each
  saved session starts cold once. goinfer is still slower than llama.cpp on an x86 CPU, on 20 of the 23 rows we compared
  (by less than before; it is ahead on one), and on CUDA where tokens are added to a long conversation with a large MoE.
- **Sharded safetensors checkpoints whose index names the wrong shard for a tensor still load, as in v0.26.0.** A tensor is
  taken from the shard `model.safetensors.index.json` names when that shard holds it, and otherwise from the one other listed
  shard that holds it, as Hugging Face `transformers` does; `ibm-granite/granite-4.2-3b` downloaded from its 2026-09-02
  revision names the wrong shard for 101 of its 363 tensors (corrected upstream on 2026-10-20). A tensor two shards both hold
  is now taken from the one the index names, where v0.26.0 took the copy in the shard whose name sorts last. A named tensor
  that no listed shard holds, or that two shards other than the named one hold, is refused at load. The fix is in aikit v2.2.1.
- **A long image prompt to Qwen3.5-27B or Qwen3.6-27B no longer crashes the CPU engine.** A CPU prefill reads a long prompt
  in passes of 2,048 tokens, so a prompt of 2,049, 4,097 or any 2,048k+1 tokens ends in a one-token pass. When that pass
  used exact attention on a model with 6 or 7 query heads per KV head, it took the grouped attention kernels without their
  scratch and panicked, which took down `goinfer-serve`. Two cases reached it. A Qwen3.5 or Qwen3.6 27B image prompt
  (24 query heads over 4 KV heads; its gated attention is always exact) crashed with default flags on arm64 and x86 when
  the CPU read the prompt; arm64 has had this since v0.24.0. A text prompt under `--exact-prefill` or
  `--cpu-exact-prefill` on Qwen2.5 0.5B, 1.5B or 7B crashed on x86 since amd64's grouped kernels were turned on in this
  release, and on arm64, since v0.24.0, only for the 1.5B with an f32 KV cache. The pass now grows the scratch it needs;
  outputs are bit-identical to an unchunked prefill.
- **Decoding at long context is faster on x86 CPUs: decode attention takes one worker a query head.** Off arm64, a
  decode step's attention was capped at 6 workers, the performance-core count of one Mac; it now takes one worker for
  each query head, up to `GOMAXPROCS`. On a Ryzen 9 5900XT (16 cores), decoding after a 3,900-token prompt is 1.45×
  as fast on Qwen2.5-Coder-0.5B and 1.20× on the 1.5B (the median of five interleaved pairs each). After a 128-token
  prompt it is level: 1.02×, 1.02× and 1.00× on Phi-3-mini. The logits are bit-identical and a decode stream's
  scratch is smaller. arm64 and prompt reading are unchanged. Record:
  `docs/measurements/ks5a-decode-attn-heads-2026-12-01`.
- **A reply that spelled a special token out as text no longer costs the next request its cache.** A model sometimes
  writes `<tool_call>` as ordinary text tokens instead of the special token. The next request re-encodes that reply
  to the special token's id, so the prompt stopped matching the cache at the start of the reply, and the reply was
  read again. `goinfer-serve` now keeps the generated ids of such replies (up to 128 a model) and encodes the echoed
  reply with them, on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`. An entry is keyed by the prompt that
  produced the reply and matched against the echoed text, so an edited reply, or another conversation with the same
  text, does not take it. The model then reads its own spelled-out tokens where it used to read the special token, so
  replies after such a turn can differ from an earlier release's. `canon` in `--log-requests` and `--log-token-ids`
  now reads 0 for a reply that spelled a special token out; it read 1.
- **A prompt sent again unchanged to a recurrent model is not read again.** A retry or a regenerate on a GPU-resident
  model that keeps a recurrent checkpoint (the Gated-DeltaNet and Mamba-2 hybrids, Qwen3.5 and Qwen3.6 among them)
  now restores the checkpoint saved at the end of the prompt and starts decoding from the logits kept beside it;
  nothing is prefilled. Before, it reused nothing: the live state already held the reply and cannot step back, and
  a restore at the prompt's end left no row to start decoding from. Served on an RTX 2070 SUPER (8 GB), re-sending a
  26,623-token prompt to Qwen3.6-35B-A3B took 115.2 s the day before the change and 2.6 s after it (single runs, a
  day apart; `docs/measurements/pf5b-cuda-upload-overlap-2026-12-10`). The cost is one row of logits beside each
  checkpoint (the vocabulary size × 4 bytes). A prompt with images and the batched-decode path are unchanged.
- **An agent's side requests no longer cost its conversation the cache.** A request for a session title or a
  next-message suggestion ran as a turn of its own. On a recurrent model it saved its state as the slot's checkpoint,
  and two of them could push the conversation out of a two-session CPU cache, so the conversation's next request
  read its whole prompt again. A request through the fast alias (`<model>-fast`, `--fast-alias`) or one that sends
  the header `X-Goinfer-KV-Read-Only: 1` is now read-only for the cache, on the chat, completions, responses,
  messages and jobs routes. It reuses what the cache holds, saves no recurrent checkpoint and no prefix snapshot,
  and keeps the slot's checkpoint when it continues the same conversation. On the CPU, when a session is free it
  takes that one with a copy of the prefix it shares, and sessions that hold only side requests are evicted first.
  On a GPU-resident model with a spare slot, a side request that would fork the conversation's slot moves to the
  spare one when the prefix copy is cheap. In the library the switch is `decoder.KVScope.ReadOnly`.
- **Qwen3 and Qwen3.5 conversations keep their cache from turn to turn: a history turn renders the think block the
  model generated after. Outputs change.** These models' own chat templates drop the think block of every assistant
  turn before the last question, so the prompt of a new question no longer matched what the model had just read, and
  a recurrent hybrid (Qwen3.5, Qwen3.6) read the whole conversation again. goinfer now renders each history turn as
  it was generated: with its reasoning when the client sends it back, and with the empty think block where the
  generation prompt writes one (Qwen3.5 and Qwen3.6 in both thinking modes, Qwen3 with thinking off). Qwen3 with
  thinking on gets a block only on a turn that has reasoning, and Mellum2.1 is unchanged. This departs from the
  template the model was trained with, so replies after the first turn can differ from an earlier release's. On
  Qwen3.6-35B-A3B on an RTX 2070 SUPER (8 GB) with thinking off, each new question reused 21,126 of 21,126 tokens
  where the template's rule reused 0 of 20,498. Over 30 three-turn tool conversations an arm, the model answered 55
  of 60 follow-up questions correctly against 53 of 60 under the template's rule, with no malformed tool call in
  either. Record: `docs/measurements/g10-turn-reuse-2026-12-08`.
- **`multimodal.QwenVision` loads a Qwen3.5-family vision tower from a llama.cpp mmproj file, for programs outside
  goinfer.** A program that serves Qwen image turns itself through `decoder.Model.GenerateQwenVLDeepstackSpans` could
  not load the tower before: its encoder lives in an internal package. `multimodal.LoadQwenVisionMMProj(path, device)`
  reads a GGUF mmproj (projector type `qwen3vl_merger`) and runs the tower in float32 on the CPU, or on a registered device
  tower (`cuda`, `metal` or `webgpu`, by name; one that will not start is an error, not a CPU fallback). `Preprocess` turns
  an encoded image into the tower's pixels and its m-RoPE grid with the Qwen3.5 family's preprocessing, which an mmproj does
  not carry; `MergeSize` gives the image-token count per grid; `Features` runs the tower and its merger; `Close` releases a
  device tower. A `QwenVision` is not safe for concurrent use. `goinfer-serve` is unchanged: it loads its towers as before.
- **`--moe-cpu-misses` (CUDA, opt-in): the host CPU computes the routed experts that miss the expert cache.** With
  `--moe-cache-experts`, a routed expert that is not in the VRAM cache is copied from page-locked host memory before the
  card can run it. With `--moe-cpu-misses` the CPU computes that expert from the same bytes while its copy into the
  cache runs behind, and the card adds the CPU's sum to its own. On Qwen3.6-35B-A3B at `int4` on an RTX 2070 SUPER
  (8 GB) with 16 cores, decode went from 22.8 to 18.4 ms a token (median 1.236×, faster in 10 of 10 pairs). Tokens can
  differ from the card's own, and from one run to the next at temperature 0: the CPU rounds its sums differently, and
  which side computes an expert depends on what the cache holds. Over 256 teacher-forced positions the greedy token
  equalled the card's at 244, against 249 for the card's own path with its inputs moved by one unit in the last place.
  The misses use several CPU cores. It serves a plain MoE (not Gemma 4, Inkling 2 or gpt-oss) whose experts are int4 in
  goinfer's own packing, with SiLU and no bias; a load it cannot serve says so and runs without it. That is one model
  on one host: other hosts, other models and served throughput under load were not measured. The library field is
  `decoder.Options.MoECPUMisses`. Record: `docs/measurements/moe-cpu-misses-2026-12`.
- **The module download no longer carries test data.** `testdata/` directories and `docs/` are left out of the root
  module's zip, so `go get` fetches far less and no longer brings test model files that security scanners flag. The
  tiny random-weight checkpoints the GPU backends' self-test embeds (`decoder/selftestdata`) still ship. Running
  goinfer's own tests from the module cache no longer works; run them from a checkout.
  ([#1546](https://github.com/townsendmerino/goinfer/issues/1546))
- **A Mistral Small 4 checkpoint is refused instead of loading as the wrong model.** Mistral Small 4 (119B-A6.5B)
  ships with the outer `model_type: "mistral3"` around a `text_config` whose `model_type` is `"mistral4"`, an MLA
  model with a routed MoE. The loader flattened `text_config` and kept the outer type, so the checkpoint resolved as
  a dense Ministral 3. The load now fails with `decoder.ErrUnsupportedModel`, naming `mistral4`: the family is not
  supported yet. A wrapped `ministral3`, `mistral` or `mistral3` text config loads as before.
- **Metal takes and restores prefix snapshots for recurrent models.** With `--kv-host-bytes` on, a Gated-DeltaNet, Mamba-2
  or short-conv (LFM2/LFM3) model's cold prefill is now cut at the preamble, last-message and Keep points and snapshotted
  there, as on CUDA, so a later request that parts after one of them restores it instead of prefilling from zero. Before,
  Metal took none for these models. Models without recurrent state are unchanged.
- **Metal reads prompts with row-major GEMM kernels; outputs are bit-identical.** The two prefill kernels that
  multiply int4 weights by f16 activations, the plain one and the one fused with SwiGLU, now stage their operand
  tiles row by row instead of in 8×8 blocks. Accumulation order and dequantization are unchanged, so every output is
  the same bit (`TestPF9_GemmRowMajorBitIdentical`). It is a speed change with no committed timing record, so no
  figure is quoted here.
- **Metal: a MoE model whose experts do not fit in memory runs on the GPU by default, through the expert cache.**
  `goinfer-serve` and `goinfer-chat` used to send a routed MoE whose int4 experts do not fit resident on Metal to the
  CPU. With no flag they now load it with the expert cache (`--moe-cache-experts`), its slots sized from free memory
  up to 64 a layer, and print one line saying so (`metal: expert cache: N slots a layer, …`); `goinfer-chat fit`
  prices that load. A MoE that fits stays resident, `--moe-cache-slots N` picks the count, and
  `--moe-cache-experts=false` restores the CPU path. This is a maintainer decision of 2026-11-30, made because the
  cache served Qwen3.6-35B-A3B faster than the CPU pager on a 16 GB M1 Pro and stayed out of swap, where the CPU
  pager tripped the swap guard. A library load keeps the old decline unless it sets
  `decoder.Options.MoECacheExpertsDefault`. CUDA and WebGPU are unchanged (`docs/bigger-than-memory.md`). On the same
  path, the routed experts ahead of a layer's first miss now run while the misses are read; the residual takes its
  additions in the same order, so the output is bit-identical.
- **Hunyuan on Metal gave wrong output.** The Q/K norm ran before the rotary embedding instead of after it on the
  batched step, which runs every Hunyuan prompt (dense by default, MoE under `--moe-step`) and concurrent requests, and
  on a paged Hunyuan MoE (`--moe-cache-slots`). Single-token decode on a fully resident model was right.
- **LFM2 and LFM3 keep one conversation per KV slot on CUDA and Metal, and CUDA reuses their prompt prefixes.** A
  short-conv layer's rolling conv window is now per-slot recurrent state, as a Gated-DeltaNet or Mamba-2 layer's is.
  So an LFM model takes the KV slots `--kv-sessions` asks for instead of one, and each conversation keeps its own slot
  and windows. On CUDA, with `--kv-host-bytes` on, an LFM request now takes and restores prefix snapshots, windows
  included; before, every LFM request there prefilled its prompt from zero. Output was correct before, and a restored
  prefix decodes bit-identical to a cold prefill. Each further slot costs the model's conv windows on top of its KV
  (624 KiB for LFM3-1.7B). LFM models still keep no recurrent checkpoint, so the checkpoint restore of a prompt re-sent
  unchanged does not apply to them.
- **`--kv-disk-bytes` and `--kv-disk-dir`: prefix snapshots evicted from host memory can spill to disk (CUDA and
  Metal).** A GPU-resident model keeps prefix snapshots in host memory under `--kv-host-bytes` and drops the least
  recently used one when that budget is full. With `goinfer-serve --kv-disk-bytes N` (a byte count with an optional K,
  M, G or T; 0, the default, is off) an evicted snapshot is written to disk instead, and a later request that starts
  with the same tokens brings it back into host memory and restores it. `--kv-disk-dir` names the directory (default:
  `goinfer-kvsnap` under the system temporary directory). The library fields are `decoder.Options.KVDiskBytes` and
  `KVDiskDir`.
- **Five families that ran on the CPU on some GPU backend now load resident there.** `docs/hardware-matrix.md` lists
  GPT-2 as resident on CUDA (it already was on Metal), Kimi K2 on Metal (it already was on CUDA and WebGPU; Metal's
  router kernel routed 256 experts and Kimi K2 has 384), and Inkling 2 Mini, LFM2.5 and Spark-X2.5 on both CUDA and
  Metal. At v0.26.0 each of them declined to the CPU on that backend. The table is generated from what each backend
  implements (`decoder.ResidentEligible`), not from device runs. On WebGPU only Kimi K2 of the five is resident.
- **Toolchain go1.27.5** (was go1.27.4). The `go 1.27.0` language line is unchanged.
- **First-run fixes from a cold-user pass over v0.26.0** (Linux, CPU only, 15.5 GB of RAM):
  - `goinfer-chat pull` reads the GGUF's header before the transfer and warns when the disk will hold the download
    but not the `.giw` sidecar the first `--model` load writes beside it.
  - `goinfer-chat fit` takes a short name, a `demo:` or an `hf:` reference and never downloads: it plans the copy
    `pull` left in the cache, and refuses one that is not on disk with the `pull` command to run. Before, a short
    name failed on a missing `config.json`, and `hf:` or `demo:` downloaded the checkpoint first.
  - `tokenizer.Load` on a `.gguf` reads the tokenizer from the file's header. Before, it read the whole file and
    failed with a JSON parse error.
  - The `--stream-weights` refusal for a sidecar that does not fit the disk no longer suggests `--direct-load`,
    which that route ignores; it says to drop `--stream-weights` to load with no sidecar.
  - The swap guard prints each source's baseline at startup, and on Linux says when a source cannot trip because
    less swap is free than its threshold. No threshold changed.
  - The startup banner names `--log-requests`, the one-line-per-request log, which stays off by default.
- **Nine new model families, each validated against Hugging Face `transformers` on a released checkpoint.** Arcee AFM
  (`arcee`, checked on `arcee-ai/AFM-4.5B`), ERNIE 4.5 (`ernie4_5`, `baidu/ERNIE-4.5-0.3B-PT`), EXAONE 4.0 (`exaone4`,
  `LGAI-EXAONE/EXAONE-4.0-1.2B`), GLM-4 (`glm4`, `THUDM/GLM-4-9B-0414`), Granite-MoE (`granitemoe`,
  `ibm-granite/granite-3.1-1b-a400m-instruct`), OLMo 1 (`olmo`, `allenai/OLMo-1B-hf`), Olmo 2 (`olmo2`,
  `allenai/OLMo-2-0425-1B-Instruct`), StableLM-2 (`stablelm`, `stabilityai/stablelm-2-1_6b`) and StarCoder2
  (`starcoder2`, `bigcode/starcoder2-3b`). With goinfer at f32, next-token agreement with the reference is 100% on each
  and the lowest logit cosine is 0.999 or better (1.000 on seven of the nine; the records are under
  `testdata/parity/`). All nine load from safetensors and from GGUF. `docs/hardware-matrix.md` lists each as resident
  on CUDA and Metal, and all but StarCoder2 on WebGPU.
- **Fourteen more model families load as experimental: each matches its reference on a tiny purpose-built checkpoint,
  and none has been validated on a released one.** Aion 1.0 Instruct (`aion_instruct`), dots.llm1 (`dots1`), GLM-4 Chat
  (`glm`), Helium 1 (`helium`), Hunyuan-V1 Dense (`hunyuan_v1_dense`), Hunyuan-V1 MoE (`hunyuan_v1_moe`), LFM3 (`lfm3`,
  `lfm3_vl`), Llama-NSA / MoBA (`llama-nsa`), OLMoE (`olmoe`), Olmicro (`olmicro`), Qwen 1 (`qwen`), Qwen4-MoE
  (`qwen4_moe`, `qwen4_moe_text`), Seed-OSS (`seed_oss`) and StarCoder / GPTBigCode (`gpt_bigcode`: StarCoder 1,
  SantaCoder, SQLCoder). All load from safetensors; Hunyuan-V1 Dense and Seed-OSS also from GGUF.
  `docs/hardware-matrix.md` lists twelve as resident on CUDA and Metal, seven of those on WebGPU too, and Llama-NSA /
  MoBA and Qwen4-MoE as CPU only. Hunyuan-V1 Dense was also run against a released checkpoint,
  `tencent/Hunyuan-0.5B-Instruct`, and does not match it yet. `docs/what-parity-gated-means.md` says what a match on a
  tiny checkpoint does and does not show.
- **CUDA queues a MoE prompt's expert uploads under the expert kernels, on by default; two wrong results on an
  earlier build point to the test machine's memory, not to this change (corrected 2026-12-13).** On a cache miss the
  prefill uploaded the expert and waited for the copy before
  queuing its kernels. It now queues the copy on the upload stream and has the device wait for it, so the copy runs
  under kernels already queued; launch order and arithmetic are unchanged. Expert bytes in pageable memory (a `.giw`
  mapping, or `--moe-experts-unpinned`) are first copied to a pinned buffer. On Qwen3.6-35B-A3B (int4,
  `--ctx 32768`) on an RTX 2070 SUPER (8 GB), a cold 2,048-token prompt goes from 6.05 to 4.84 s (1.25×, faster in 10
  of 10 pairs, the same logits in every cell) and a cold 16,384-token one from 56.1 to 46.5 s. An earlier build that
  carried this change gave one gate cell with different logits and one served response with a different text, on
  2026-12-09. This entry first said that neither was reproduced in 490 cells since, that a code read found the event
  protocol sound and that they were not explained, and the change shipped on a maintainer decision of 2026-12-10 that
  treated them as a fluke. **Corrected 2026-12-13:** on the same machine after the tag, cold 2,048-token prefills of this
  model gave wrong logits 9 times in 3,036 prefills that waited for their uploads (on the v0.27.0 binaries and on debug
  builds of them), so with this change off, and one served conversation with it on read its first prompt wrongly; where a
  slot check ran, a wrong result was one flipped bit in an expert's weights in the card's cache. The machine's memory ran
  at 3,600 MT/s under the firmware's memory profile. At 2,133 MT/s, 2,880 of 2,880 cells and 48 of 48 reference prefills
  were identical on one boot: strong evidence that the memory speed is the cause, not shown on another boot or at another
  speed, and the part at fault is not known. No result implicates this change, the 490 cells are not evidence either way,
  and `GOINFER_MOE_DMA_OVERLAP=0` is not a remedy. They were not a one-off: results of the same kind came back after the
  tag, with the overlap off as well as on. The evidence points to the test machine's memory and not to the change, so the
  overlap stays on by default. Records: `docs/measurements/pt2-cuda-upload-overlap-soak-2026-12` and
  `docs/measurements/pf5b-cuda-upload-overlap-2026-12-10`.
- **CUDA reads a MoE prompt faster through the expert cache: fewer launches, a batched router, and cached experts
  admitted first.** Three bit-identical changes to the prefill a MoE model takes on the expert cache
  (`--moe-cache-experts`), each graded on Qwen3.6-35B-A3B (int4, `--ctx 32768`) on an RTX 2070 SUPER (8 GB) and
  faster in 10 of 10 interleaved pairs at a cold 2,048-token prompt:
  - A slot table uploaded once for each layer of a pass replaces a 4-byte upload for every admitted expert, and the
    router's input norm and the shared expert run batched over the pass's rows: 12.39 → 11.49 s (1.08×), and
    152.7 → 145.4 s at 16,384 tokens (`docs/measurements/pf5a-cuda-moe-prefill-2026-12-09`).
  - The router's projection and top-k run over every row of a pass in one launch each, and a pass admits the experts
    already in the cache first. Admitting by ascending id evicted them before reaching them, so a prompt took no
    cache hits: 11.48 → 7.45 s (1.54×), and 145.4 → 113.3 s at 16,384
    (`docs/measurements/pf5b-cuda-moe-router-admission-2026-12-09`).
  - The grouped expert kernel carries four weight rows a warp instead of one: 6.67 → 6.06 s (1.10×), and
    61.2 → 56.1 s at 16,384 (`docs/measurements/pf5b-cuda-expert-tile-2026-12-09`).
- **Hunyuan on CUDA gave wrong output for any prompt of more than one token.** The batched prefill and the batched decode
  step applied the Q/K norm before RoPE, where `hunyuan_v1_dense` and `hunyuan_v1_moe` apply it after. One-token decode was
  already right. Both batched paths now apply it where the family does and match one-token decode bit for bit.
- **Tests: the CUDA device goldens are anchored to NVIDIA driver 620.70.06** (was 595.112.07). On an RTX 2070 SUPER
  the outputs are bit-identical under the new driver: the tower golden and the attention digests changed in their
  anchor lines only, and no hash moved. The kernel local-memory census now lists a module as not examined when it
  fails to load and targets a newer compute capability than the card (`gemm_w4a8_tc80`, built for `sm_80`, on a
  compute 7.5 card); any other load failure is still an error. The published CUDA benchmark rows stay anchored to
  595.112.07 and were not re-measured.
- **CUDA reads long prompts faster on grouped-query models: exact prompt attention reads each KV head once, for up to
  64 MiB more scratch.** Two new kernels read a KV head's keys, then its values, once for all the query heads that
  share it; the kernels they replace read them once a query head. Every float is the one the old kernels wrote. A
  causal layer with shared KV heads, no sliding window and no image blocks takes them past 12,160 keys on every
  model, and at every depth on a model the fused attention kernel does not serve (a head size other than 64 or 128,
  a recurrent model, a Gemma 4 E-model, a per-32 activation load). On Qwen3.6-35B-A3B (int4, `--ctx 32768`) on an RTX
  2070 SUPER (8 GB), a cold 16,384-token prompt takes 61.2 s, against 113.3 s before the kernels and 89.3 s with them
  past 12,160 keys only; attention's part of it falls from 60.4 s to 8.4 s. The memory: on the models that take them
  at every depth, a prompt under 12,160 keys now allocates a score store of up to 64 MiB that it did not before.
  That is a maintainer decision of 2026-12-09, which takes the prompt speed at that price. The load plan prices the
  store at every context: Gemma-4-26B's margin at context 4,096 goes from 244.8 to 308.8 MiB and keeps its 32
  expert-cache slots, and a load with less than 64 MiB of slack would give up a cache slot. A model with an
  attention softcap (Gemma 2) takes neither these kernels nor the ones they replace: past 12,160 keys, which is
  beyond its trained context, it ran them without the cap and now takes the sequential path. Record:
  `docs/measurements/pf3-cuda-folded-exact-attention-2026-12-09`.
- **`--kv auto` keeps the CPU KV cache in f16 for the families whose CPU attention reads one; their output can
  differ from an f32-cache run.** `goinfer-serve` and `goinfer-chat` with no `--kv` built an f32 KV cache on the CPU
  for every family. They now build f16 for the families whose `--kv auto` cell under "CPU" in
  `docs/kv-precision-matrix.md` reads f16 (the dense, sliding-window, pairwise-RoPE, m-RoPE and routed-MoE families on
  the shared loop), as `auto` already does on Metal and, for the families its gate cleared, on CUDA. A family that runs
  its own forward loop keeps f32. The cache takes half the bytes (Phi-3 mini at 3,963 positions: 1.56 GB of keys and
  values against 3.12 GB). Its fidelity gate against an f32 cache passed at 3,900 keys on Qwen2.5-Coder-0.5B and Phi-3
  mini (`docs/measurements/cpu-kv-f16-2026-11-23`, `docs/measurements/cpu-kv-f16-read-2026-11-23`); those are the two
  models the gate has run on. `--kv f32` restores the f32 cache. A decision of 2026-12-06, to halve the cache at long
  context and to match Metal and CUDA. A library load is unchanged: an empty `decoder.Options.KVQuant` is f32, and
  `"auto"` asks for this pick.
- **aikit is v2.2.1.** The pin moves to the tagged release, `github.com/townsendmerino/aikit/v2 v2.2.1`, from the
  pre-release commit before v2.2.0. v2.2.0 differs from that commit only in aikit's changelog and one design note;
  v2.2.1 adds the sharded safetensors index fix described in this release's entry on checkpoints whose index names the
  wrong shard, and changes nothing else.
- **Long prompts read a little faster on CPU: prefill's row operations use every worker.** In a batched prefill the
  norms, RoPE, the residual adds and the projections' bias adds ran one row after another on one goroutine; they are
  now handed out by rows to the workers the feed-forward activation already uses. The first token after a 512- to
  3,900-token prompt comes 1.03× to 1.08× as fast on a Ryzen 9 5900XT at 12 threads (Qwen2.5-Coder-0.5B and 1.5B,
  Phi-3-mini; 20 of 20 pairs). Outputs are bit-identical on amd64 and arm64. On an Apple M1 Pro the timed window did not
  show a reliable gain: 14 of 20 pairs faster, 1.02× to 1.07× in four cells and the 1.5B at 3,900 tokens slower in a
  window where the machine itself slowed; a recheck of that cell read no difference.
  Record: `docs/measurements/pf8d-prefill-row-fanout-2026-12-09`.
- **Long prompts read faster on CPU: prefill attention keeps every worker busy.** For a prompt of 512 tokens or more,
  attention is handed out in (query head, row tile) units instead of a fixed run of heads a worker, which left workers
  idle whenever the heads did not divide evenly (the 14 heads of Qwen2.5-Coder-0.5B kept 5 of 6 workers busy, or 7 of 12).
  aikit moves to `github.com/townsendmerino/aikit/v2 v2.1.1-0.20261209074132-4305f635f55a`, whose fused attention tile
  folds 32 rows at a time, stops a key block at the last key its rows can see, and has NEON kernels for its softmax
  passes. The first token after a 3,900-token prompt comes 1.54× as fast on the 0.5B on an Apple M1 Pro (9.5 → 6.2 s) and
  1.47× on a Ryzen 9 5900XT at 12 threads (8.3 → 5.7 s); the 1.5B gains 1.16× and 1.08×, and at 512 tokens the 0.5B, the
  1.5B and Phi-3-mini gain 1.05× to 1.25×. Outputs are bit-identical and each prefill allocates less. Record:
  `docs/measurements/pf8c-prefill-attn-units-2026-12-09`.
- **CPU prefill writes the K/V of a layer on several goroutines.** `Cache.AppendRows` stores a prefill's rows in one call and
  copies the rows of a global f32 or f16 layer through the row fan-out, where each row used to be appended in turn on one
  goroutine. The stored rows, capacities, growths and position count are those of row-by-row `Append`, and the logits are
  bit-identical. Phi-3-mini, whose K/V row is 3,072 floats (no grouped-query sharing), spent 42% of its prefill attention's wall
  time at 512 tokens on that one goroutine on a Ryzen 9 5900XT at 12 threads, and its first token comes 1.03 times as fast
  (10 of 10 pairs); the Qwen2.5-Coder models' rows are 12 times narrower and read no change.
- **Long prompts read faster on x86 CPUs: the fused attention tile has AVX2 kernels.** aikit moves to
  `github.com/townsendmerino/aikit/v2 v2.1.1-0.20261210055744-9efbfe3583bc`, which adds AVX2 assembly for the tile's
  score matmul and its two softmax passes on amd64. The tile is 1.34× to 1.46× faster on a Ryzen 9 5900XT and 1.42× to
  1.52× on an Intel Core i5-8257U. The first token after a 3,900-token prompt comes 1.11× as fast on Qwen2.5-Coder-0.5B
  (5.70 → 5.14 s) and 1.06× on the 1.5B (14.13 → 13.38 s) on the Ryzen at 12 threads; at 512 tokens nothing measurable
  changes. Outputs are bit-identical and nothing more is allocated. Record:
  `docs/measurements/pf-avx2-fused-attn-kernels-2026-12-09`.
- **`--native-experts`, on by default: an Inkling 2 GGUF with low-bit experts keeps them as stored, on CPU, CUDA and Metal.**
  `goinfer-serve`, `goinfer-chat` and `fit` now load an Inkling 2 `.gguf` whose expert tensors are `Q2_0`, `MXFP4`, `NVFP4`,
  `IQ1_S`, `IQ2_XXS`, `IQ2_XS` or `IQ2_S` straight from the file, with those tensors as the file's own blocks
  (`decoder.Options.NativeExperts`): no `.giw` sidecar is written for it, and the experts are not rounded a second time to
  `--quant`, so its output differs from a re-quantized load of the same file. `--native-experts=false` restores the re-quantized
  load. Any other source or family, and a `--quant q4k` load, is unaffected: the default turns itself off quietly there, while
  an explicit `--native-experts=true` is refused where it would keep no tensor. A decision of 2026-12-06, made after the
  option's fidelity and speed gates passed. Metal gained the option's kernels in the same step (resident and paged); WebGPU
  still refuses it. A library caller's `Options.NativeExperts` stays off unless set.
- **`/v1/embeddings` takes `"truncate": true`, and `--embed-max-tokens` lowers EmbeddingGemma 2's input limit.** A text input to
  EmbeddingGemma 2 may be up to 8,192 tokens, the prompt and `<bos>`/`<eos>` included; `goinfer-serve --embed-max-tokens N` (3 to
  8192; 0, the default, is the model's own context) lowers that. An input over the limit is still a 400, since a silently cut
  input embeds a different text than the one sent, unless the request sends `"truncate": true` (TEI's and Ollama's field): it is
  then cut to the limit, the prompt and the text's first tokens kept and `<eos>` last, and `usage` counts the tokens embedded. The
  other embedding models cut at their own max length, ignore `truncate`, and refuse the flag at startup.
- **aikit is now v2.1.0, under a new module path: `github.com/townsendmerino/aikit/v2`.** All five modules moved from aikit
  v1.82.0 through v1.92.0 to `aikit/v2` v2.1.0. Nothing changes for the binaries. A Go program that passes aikit types across
  goinfer's API (`decoder.OpenGGUFMmap` returns an aikit `*gguf.GGUFFile`, `decoder.Int4F32` takes a `*linalg.WeightMat`) must
  import them from `aikit/v2`: the compiler treats a v1 type as a different type, and aikit v2.0.0 split `embed` into `gguf`,
  `safetensors` and `tokenizer`, so `embed.GGUFFile` is now `gguf.GGUFFile`. Both major versions can sit in one build. With
  v2.1.0, CPU decode's grouped attention path, until now arm64 only, also runs on amd64 for a model with 6 or 7 query heads per
  KV head (Qwen2.5 0.5B has 7, 1.5B has 6), with f16 or f32 KV, on AVX2+F16C kernels; outputs are bit-identical.
- **`goinfer-serve --stream-weights` now runs `--max-concurrent` generations at once.** A model streaming its weights
  (a dense model's layers, or a MoE's experts in either `--moe-pager` mode) used to answer one request at a time; each
  reply is still byte-identical to serving it alone. Several generations keep more of the model's file mapped than
  `--weight-cache`, up to the whole `.giw`; `--max-concurrent 1` keeps the old cap (`docs/server.md`).
- **`serve`: batch lines wait in order and expire, and the job journal bounds a line.** Batch lines waiting for room in a
  model's queue are now admitted oldest first, and none waits past its batch's completion window (OpenAI's
  `completion_window`, else 24 hours, counted from the batch's creation). A line still waiting then ends expired: in the
  error file with code `batch_expired` (the OpenAI batch ends `"expired"`), or as an `expired` result counted in
  `request_counts.expired` (Anthropic). `-job-dir`'s journal now reads at most 16 MiB of any one line at startup: a longer
  line before the end of the file is refused as corruption, naming the file, the line and the bound, and a longer cut-off
  last line is dropped like any torn last line. A job record that would exceed the bound is journaled without its prompt
  token ids.
- **Fixed: tool-parameter JSON encoding, sampler argmax-equivalence, CLI flag parsing, batch/interactive chat handling, lazy-masker telemetry, agent resource cleanup, and MLX dequant bounds.**
  - `chatcore.TypedParam` now emits `"null"` instead of empty bytes (invalid JSON) when a model outputs `null` for an
    `integer` or `number` parameter.
  - `sampling.Sampler.ArgmaxEquivalent` now checks `penaltiesConfigured()` instead of `penaltiesActive()`, matching
    `GreedyEquivalent`, so backends do not latch argmax-equivalent before `Observe` when repeat/presence/frequency
    penalties are configured.
  - `fitcmd.Run` now accepts flags placed before the checkpoint path (`goinfer fit -profile ... <model>`).
  - `chatapp` `--batch` no longer rejects `"tools": []`, `"tools": null`, or `"tool_calls": []`; interactive/`-p` mode
    now encodes templated prompts through `codec.EncodePrompt` so user text spelling control markers cannot forge turn
    boundaries.
  - `engine.lazyTurn` no longer sets `Report.LazyArmed = true` when phase 1 fails to start and falls back immediately
    to phase 2.
  - `demo/agent` now closes its model in `Session.Close` and cleans up partial resources on error paths in `New` and
    `loadVision`.
  - `decoder/quant` `MLXDequantNVFP4Row` and `MLXDequantMXFP4Row` return an error on a short `dst` buffer instead of
    panicking.
- **`goinfer-chat cache prune-sidecars` now removes an old-format sidecar's companion files with it.** A `.giw` sidecar
  can have files written beside it under its name: its `.verified` marker, a `.lora.json` adapter record (and that
  record's `.lora.json.tmp` write temp), a `.wscales` weight-scales marker, and a `.replaced-*` copy a publish moved
  aside. The dry run now lists them under their sidecar, `-apply` deletes them, and the space reported includes them.
  Companions left behind by an earlier prune or a manual delete, whose old-format sidecar is already gone, are found and
  removed the same way. A companion that cannot be deleted is reported as FAILED and the rest still go; the closing
  summary counts what was removed, what failed, what was not tried because its sidecar could not be removed and what
  was already gone, and counts a file hard-linked under two removed names once. The companions of this build's
  sidecars, of newer or unversioned ones and of hand-named bundles are never touched.
  In the Experimental `pull` package, `StaleSidecar.Marker` is replaced by `StaleSidecar.Companions` (a list of the new
  `Companion` type), and `StaleSidecar.Absent` marks an entry whose sidecar is already gone. `RemoveStaleSidecar` refuses
  a sidecar path that is not clean and a companion path that is not the sidecar's path plus a name tail.
- **Fixed: vision tower post-Close use-after-unmap, multimodal preprocessing/prompt guards, WAV parsing and Whisper/audio edge cases.**
  - Vision towers (`Gemma4Encoder`, `Qwen3VisionEncoder`, `GlmOcrVisionEncoder`, `QwenVisionEncoder`) now reject
    `Weights`, `FinishHidden`, `DeepstackFromHidden`, and `GPUWeights` after `Close` instead of dereferencing unmapped
    memory, panicking, returning empty weights, or re-mapping the checkpoint. `Gemma4Encoder.Close` also clears
    `embedderProjW`.
  - `Gemma4Encoder.FinishHidden` / `averagePool` rejects negative `positionIDs` instead of panicking on a negative
    bucket index; `PixtralPatchify` rejects non-positive `patch`/`channels`/`h`/`w` instead of dividing by zero;
    `Siglip2NaFlexEncoder.Forward` rejects negative grids instead of panicking in resize taps.
  - `embeddinggemma2.Encoder.EnableVision` closes the loaded vision encoder on a hidden-size mismatch error instead of
    leaking its mmap.
  - `multimodal.QwenASRPrompt` encodes `system` and `language` as literal segments (`Special: false`) so untrusted text
    cannot inject special tokens such as `<|im_end|>` or `<|audio_pad|>`.
  - `LoadPixtralPreprocessConfig`, `PixtralPreprocess`, and `LoadLfm2VLPreprocessConfig` reject zero `image_std`
    channels instead of producing `Inf`/`NaN` pixels; `parseWAV` clamps chunk sizes in `uint64` to avoid 32-bit
    overflow.
  - `whisper` `attempt.avgLogprob()` returns `-Inf` (not `NaN`) when no tokens were generated, `sampleFrom` never falls
    back to a masked (`-Inf`) token, and `Gemma4AudioConfig.validate` requires `ContextLeft >= 2`.
- **Fixed: Metal backend q4k batch/hidden-state, error handling, KV pool and resource-cleanup bugs.**
  - `--quant q4k` models on Metal now preserve each token's base buffer offset in `q4kGemv` and dispatch the f32 final
    norm in `ForwardBatch` / `ForwardN`, instead of overwriting row 0 and feeding int8 activations into the f32 LM head.
  - `HiddenLast` on Metal `--quant q4k` models now reads the f32 final-norm output instead of returning all zeros.
  - `ForwardSample` on Metal now stops the pipelined executor, resets recurrent state at position 0, and surfaces
    command-buffer aborts instead of swallowing them; `prefillPass.moeBlock` no longer clears `execErr` before returning.
  - `HiddenLast` and `ResidualAll` now stop the executor and map KV through `kvWrite` (returning `ErrKVPoolFull` on a
    stopped slot instead of panicking), `ForwardBatch` validates embedding lengths before advancing KV, and `kvWrite`
    validates slot standing before retiring window blocks.
  - `resetRecurrentSlot` invalidates a held recurrent checkpoint for the reset slot, `SetAdapter` clears any previously
    bound LoRA adapter on error, and compute-time LoRA on `k_proj` is also applied to the V slot on Gemma 4 `k_eq_v`
    layers.
  - `Encoder.DrainPool` releases its OS thread pin, `Device.NewSharedEvent` tracks the event in the device object
    ledger, and error paths in `newEG2Ops`, `gridVAccel.run`, and `newPrefillPass`/`begin` release opened encoders and
    scratch buffers.
- **Fixed: CUDA drafter/LoRA/pinned-memory bugs and WebGPU LoRA use-after-free/K=V ordering.**
  - CUDA block drafter (`ExtendContext` and `DraftBlock`) now passes `ArgNull()` as the 15th argument (`qTempRows`) to
    `rope_kv_batched` instead of two 4-byte `float32(0)` scalars (16 arguments), avoiding an out-of-bounds read into a
    device pointer.
  - CUDA `AttachDrafter` now declines targets with an int8 KV cache (`kvI8`), matching the existing f16 refusal.
  - CUDA and WebGPU compute-time LoRA on `k_proj` now reaches `V` on `attention_k_eq_v` (Gemma 4 K=V) layers instead of
    copying/normalizing `V` from `K` before the `k_proj` LoRA delta is applied.
  - CUDA `packStackPinned` closes `srcW` before panicking if `srcS` mapped-host allocation fails.
  - WebGPU `DecodeRunner.SetAdapter` resets `r.steps = r.baseSteps` before returning on validation errors (`actG32` or
    layer-count mismatch), avoiding a use-after-free against the previous adapter's released bind groups.
- **Q4_K, Q5_K and Q6_K models read prompts faster on many-core CPUs** (aikit v1.87.0). The step that rounds a prompt's activations to
  int8 ran on one thread while the others waited; it now runs on all of them. On a Ryzen 9 5900XT with its clock boost off, phi3-mini at
  `Q4_K` gives its first token 1.465× as fast after 512 tokens (11.0 → 7.5 s) and 1.149× as fast after 3,900. Qwen2.5-Coder-1.5B at `int4`
  is unchanged, peak memory is flat, and the output is bit-identical. Record: `docs/measurements/ks14-x86-quantizer-rows-2026-12-05`.
- **Q6_K weights read prompts faster on x86** (aikit v1.90.0): the four-row AVX2 prompt tile now covers `Q6_K` too. On a Ryzen 9 5900XT with
  its clock boost off, phi3-mini at `q4k` (half its `ffn_down` is Q6_K) gives its first token 1.045× as fast after 512 tokens (4,335 → 4,160 ms)
  and 1.035× after 3,900. Peak memory is level and the output is bit-identical. Record: `docs/measurements/ks15-q6k-prompt-tile-2026-12-05`.
- **Q4_K and Q5_K models read prompts faster on x86** (aikit v1.88.0): four prompt rows per weight decode, in AVX2. On a Ryzen 9 5900XT
  with its clock boost off, phi3-mini at `q4k` gives its first token 1.707× as fast after 512 tokens as with aikit v1.87.0 (7.46 → 4.35 s)
  and 1.261× as fast after 3,900. Peak memory is level and the output is bit-identical. Record:
  `docs/measurements/ks15-x86-kq-prompt-tiles-2026-12-05`.
- **serve: each model entry gets its own `-session-dir` folder.** Two entries loaded from the same file and quant under
  different served names (an admin or web-UI load of a model already loaded under another name) shared one folder, so
  the second load's `-kv-idle-demote` set-up deleted the first entry's demoted sessions, their demoted blobs could
  overwrite each other, and one entry's checkpoint removed the other's. The folder under `-session-dir` is now named by
  the file, quant and served name together. Checkpoints written by an older build are not read (they are a cache: the
  first start after upgrading prefills cold), and the folders an older build left under `-session-dir` can be deleted.
- **`serve`: wire-format fixes on the OpenAI and Responses routes.** Several change what a request returns:
  - `/v1/responses` with `tools`, where the model answers in prose: the stored turn that `previous_response_id`
    continues from now holds that prose. Before, it held an empty assistant message, so the continuation's prompt lost the reply.
  - `/v1/responses` with `previous_response_id` and `instructions`: the new `instructions` now apply and the earlier
    response's do not, as in OpenAI's API. Before, the new ones were dropped and the first request's were replayed.
    A continuation that sends no `instructions` now runs with none; before, it replayed the first request's. A client
    that sends `instructions` once and then only `previous_response_id` must now send them on every request.
  - `/v1/chat/completions` with `tools` and `logprobs: true` now returns `choices[0].logprobs`, as the text route does.
    With `stream: true` as well, it is now refused with 400, as on the text route. Before, it was admitted and the
    logprobs were dropped.
  - An operator-cancelled streamed chat turn with `tools` now ends with a `finish_reason` chunk, as the text route's does.
  - `stop` of any shape other than a string or an array of strings (for example `"stop": 42` or `["END", 5]`) now answers
    400. Before, it answered 200 and generated as if no stop (or only the string entries) had been given.
  - An empty-string input to a decoder-backed `/v1/embeddings` model now answers 400 instead of 500.
  - A generation that fails midway through a streamed `/v1/responses` turn with tools is now reported as a Responses
    `error` event, as it already was without tools, instead of a Chat Completions error frame.
- **serve: unload, shutdown, model-load, vision-tower, batch, job, halt and admin-socket fixes.** Unloading a base model
  while one of its `--adapter` entries served a request could hang the whole server; it no longer does. Shutdown no
  longer crashes before saving the `-session-dir` checkpoint when `-max-concurrent` is above 16 with batched decoding. A
  model loaded through `/admin/models/load` or the web UI now gets `-kv-idle-demote`, as startup models do, and a load
  that fails after its weights are in memory (for example under `-require-backend`) now frees them. `/health` keeps
  listing a model as draining until every unload of that name has finished. A Qwen2.5-VL vision tower that runs out of
  device memory now carries on on the CPU, as its message says, instead of failing that image and every later one.
  Five of these change what a client sees:
  - **Batch lines wait for a full queue.** A batch line that finds its model's queue full now waits for space instead of
    failing. Before: with the defaults, two 8-line batches submitted while one chat request ran ended with 8 lines failed
    as `rate_limit_error` ("queue full"). Now all 16 run. Cancelling the batch, a halt or shutdown still ends a waiting
    line.
  - **Queued jobs report `interrupted` after a crash.** A `/v1/jobs` job still queued when the server stopped now reads
    `"state": "interrupted"` after a restart, as a running one did. Before, it read `"pending"` forever.
  - **A cut-off last line no longer blocks startup.** A `-job-dir` journal whose last line was cut off by a crash now
    starts: the cut line is dropped with a message. Before, `serve` refused to start with `job journal: corrupt line`.
    A corrupt line anywhere else still refuses startup.
  - **The halt file wins over a resume.** While the `-halt-file` exists, an admin or signal resume is halted again within
    250 ms, as documented. Before, the server kept serving until the file was removed and created again.
  - **`-admin-socket` refuses a path that is in use.** It now refuses a path holding a file that is not a socket, or a
    socket another server still answers on, or one whose dial fails other than refused. Before, it deleted the file, or
    took the live socket over. A socket left by a server that died (its dial is refused) is still replaced.
- The startup GPU self-test now checks q4k loads, with a tiny Q4_K model built into the binary (about 0.65 MB), against the same bars as the other quants: a model whose q4k kernels disagree with the CPU's runs on the CPU, with the reason on its decode path. A load whose self-test compares nothing now says so in a warning.
- **The startup self-test now checks an unquantized resident load.** A model loaded without `--quant` (f32, bf16 or f16
  weights) on `--backend cuda` or `webgpu` was built resident unchecked: every self-test fixture failed to load at quant
  "native" and the probe reported `skipped`. The fixtures now load at their own f32 precision, so the device is compared
  with the CPU at load and a device that disagrees is declined to the CPU, as a quantized load already was. Such a load
  pays the probe once per process. On Metal, which takes no f32 weights resident, the result stays `skipped` and now says why.
- **Weight bundles, GGUF metadata, LoRA adapters and saved sessions are checked more closely; some loads are now refused
  and five GGUF families' output changes.** Refused now, where they used to load wrongly or crash later:
  - an untied checkpoint whose `lm_head.weight` is present but unreadable (a wrong shape, say). It used to load with the
    input embedding standing in as its output head. A checkpoint with no `lm_head` still loads tied.
  - a PEFT adapter that sets `use_dora`, carries a tensor other than `lora_A`/`lora_B` (such as `lora_embedding_A`), or
    sets a non-empty `rank_pattern` or `alpha_pattern`. The error names the setting or tensor; PEFT's defaults still load.
  - a GGUF whose metadata holds a width too large for an integer, or a negative one (it used to panic at the first
    token), and an Inkling 2 loop model whose layer visits pass the layer ceiling.
  - a saved session whose sliding-window layers claim more or fewer positions than the session holds (it used to crash
    or continue from the wrong keys).

  Output changes:
  - a Llama 4 GGUF now attends in 8192-token chunks on its RoPE layers, as the safetensors load and llama.cpp do, so
    its output changes for prompts longer than 8192 tokens.
  - an Inkling 2 GGUF now reads `tokenizer.ggml.eos_token_id`, so a bare `.gguf` stops at EOS instead of running to
    `max_tokens`.
  - a Qwen3.5 / Qwen3.6 GGUF loaded with `int4mix` now quantizes its attention projections to int8, as the memory check
    already assumed, instead of keeping them at f32: output changes slightly and memory drops.
  - a Gemma 3 4B, 12B or 27B GGUF now reads `gemma3.rope.scaling.type` and `.factor` (linear, 8) and scales its global
    layers' RoPE, as llama.cpp and the safetensors load do, so its output changes. The 270m and 1B GGUFs carry no such
    keys and are unchanged.
  - a `.giw` sidecar is rebuilt when a `generation_config.json` beside its GGUF changes, so a new stop id takes effect.

  These changes reach every cached sidecar and saved session: the `.giw` and session formats move up one version in
  this release (the `.giw` v19 entry), so each sidecar is rebuilt once and each saved session starts cold once.

  Sidecar building: two processes building the same `.giw` sidecar no longer write into one temp file, even in two
  containers whose servers share a pid, and a temp file left by a killed build is removed. That cleanup reads process
  ids on its own host only, so a build still running in another container or on another host can have its temp file
  removed; that build then fails at publish and publishes nothing. A rebuild with a different LoRA adapter (or none) can no longer leave the
  previous adapter's record beside the new bundle. A split GGUF's whole size, not its first shard's, decides whether a
  new sidecar may skip its checksum.
- **Fixed: malformed model and drafter configs crashed or produced NaN output; Qwen3 ignored `rope_scaling`; speculative
  decoding emitted a token when asked for none.** A DFlash or DSpark drafter config without `num_attention_heads` now
  returns the loader's "bad dims" error instead of panicking, and an own-head DFlash drafter must state `vocab_size`, with
  every `d2t` entry mapping inside it. A Ministral 3 config with `llama_4_scaling_beta` but no
  `original_max_position_embeddings`, a Llama 4 config with attention-temperature tuning and a negative `floor_scale`, a
  Gemma 4 config whose `num_global_key_value_heads` does not divide the attention heads, an Inkling 2 loop whose passes
  exceed the layer ceiling, any config with a negative dimension, and any config with a head dimension (`head_dim`,
  `global_head_dim`, `qk_rope_head_dim` and the other per-head widths) over 1024 now fail to load with an error naming the
  field; the largest real head dimension is 512, so no released model is refused. A `model_type: "qwen3"` config with,
  for example, the YaRN block Qwen documents for long context (`{"rope_type": "yarn", "factor": 4.0,
  "original_max_position_embeddings": 32768}`) ran plain RoPE before and now applies it, as Qwen3-MoE already did, so such
  a model's output changes; an unknown scaling type is refused instead of ignored, and released Qwen3 configs, which carry
  no `rope_scaling`, are unchanged. Gemma 3 4B, 12B and 27B, whose configs carry `rope_scaling` (linear, factor 8), now scale
  the global layers' RoPE as transformers does, so their output changes: on gemma-3-4b-it the f32 text gate's logit
  cosine against the reference rose from 0.999717 to 1.000000, and an image prompt's against transformers from 0.995619
  to 0.995712, with the same argmax. The sliding-window layers, and gemma-3-270m and 1B, are unchanged. `GenerateSpeculative`, `GenerateNgramSpeculative` and `GenerateGrammarSpeculative` with
  `maxTokens` 0 or below returned the first token and now return none, as `Generate` does; block speculative decoding
  still reads `maxTokens <= 0` as no limit.
- **Tests: two real-weight slice goldens come from refforward.** The Laguna XS.2 and Qwen3-Next four-layer slice goldens
  are now refforward v0.17.0 (float64), not Hugging Face in float32, with the same argmax and greedy continuation. Test
  bars are unchanged.
- **Tests: four more released-checkpoint goldens come from refforward.** The Nemotron-Nano-9B-v2, Qwen3-30B-A3B,
  Qwen3.8-27B and Nemotron-3-Nano-30B text goldens are now refforward (v0.16.0 and v0.17.0, float64), not Hugging Face in
  bfloat16. Each has the same argmax and greedy continuation as the one it replaces. Test bars are unchanged.
- **Tests: the Laguna XS.2 golden comes from refforward.** It is now refforward v0.17.0 (float64), not Hugging Face in
  bfloat16, with the same argmax and greedy continuation. goinfer's logit cosine against it is 0.993895 (0.99884 against
  the old golden); the bar stays 0.99.
- Tests: the Qwen3.5 hidden-state and LoRA goldens now come from refforward v0.18.0 (`refforward hidden`) instead of Hugging Face and PEFT; the bars are unchanged.
- **Tests: three more tiny goldens come from refforward.** The scaled dense Gemma 4, tiny Gemma 4 vision-language text and
  tiny GLM-OCR text goldens are now refforward v0.17.0 (float64), not Hugging Face in float32, with the same argmax and
  greedy continuation. Their Python scripts now build checkpoints only (the GLM-OCR one keeps its two RoPE goldens).
- **Tests: the Gemma 1, CodeGemma and Gemma 2 real-checkpoint goldens come from refforward.** One float64 golden per model
  replaces the shared Hugging Face float32 one, with the same argmax and greedy continuation. Test bars are unchanged.
- **Two Qwen2.5-VL reference goldens were wrong and are corrected** (tiny fixture and Qwen2.5-VL-3B). Their Hugging Face
  runs omitted `mm_token_type_ids`, so the reference used text positions for image tokens. goinfer already matched the
  corrected values. The tiny and 3B image tests now require relative L2 1e-5 instead of cosine 0.99.
- **CUDA's per-32 q4k rows GEMV picks its shape by row count, with prefetching shapes for a speculative verify's 1 to 8
  rows.** A pass of 1 to 4 rows takes a prefetching 4-row tile, or on a weight of at least 2^26 values a persistent kernel that
  keeps the next weights in flight across its work; 5 to 8 rows a prefetching 8-row tile; 9 rows and more a 16-row tile.
  Every shape is bit-identical to decode's `gemv_q4k_g32`. On an RTX 5060 Ti, against the one shape before: at a 17408x5120
  projection, 1 row 173.3 -> 123.7 µs, 4 rows 230.6 -> 135.9, 8 rows 336.5 -> 218.4, 16 rows 714.2 -> 419.6; at 6144x5120,
  4 rows 65.3 -> 41.3.
- **`decoder.Options.NativeExperts` (Experimental; CPU, CUDA and Metal): a GGUF's low-bit MoE experts kept as the file's own blocks.** A
  `.gguf` whose expert tensors are stored as `Q2_0`, `MXFP4`, `NVFP4`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS` or `IQ2_S` (unsloth's
  `UD-Q2_K_XL` quants) can keep them in that form, aliasing the mapping, instead of re-quantizing them to the load's `Quant`,
  which rounds them a second time. Every other tensor loads at `Quant`. A per-expert weight scale is applied to the expert's
  output, as llama.cpp applies it. On the CPU the kernels are aikit's scalar reference (ggml's dequantization, then an f32 dot in
  a fixed order), held bit for bit to it on one real row of each type. On CUDA the expert stacks hold the same bytes, read by
  slot-indexed GEMVs for all seven kinds with f32 activations, and under the C′ expert cache (`MoECacheExperts`) the slots fill
  from the file's mapping. Inkling 2 is the family whose loader reads them. Off unless set (the commands turn it on, see
  `--native-experts`). Load refuses it on WebGPU, with `q4k`, on a source other than a `.gguf`, and on a file in which it would keep no tensor. Read against llama.cpp on
  Inkling-2-Mini's `UD-Q2_K_XL` file (int8 dense tensors, 768 positions, CPU), the mean KL is 0.0015 nats and the top token
  agrees 99.2% of the time; peak host memory with int4 dense tensors is 8.95 GiB, against 16.1 GiB when the experts are
  re-packed. Needs aikit v1.89.0.
- **Concurrent MoE generations through the library no longer wait on each other in mmap paging.** A library caller
  running several generations at once on one MoE model loaded with `StreamWeights` and the default mmap expert pager
  (every platform but macOS) saw each generation's routed MoE FFN take the pager's read lock, so their expert matmuls
  ran one at a time. The lock is needed only by the pool pager (`--moe-pager pool`, the macOS default), which refills an
  expert's buffer in place; a mapped expert's bytes never change. The pager now takes it only in pool mode. The server is
  unchanged: it runs one generation at a time on a weight-streaming model. Output is unchanged.
- **Fixes in KV reuse, MoE expert paging, the decode batcher and q4k pricing.** A resident KV slot no longer reuses rows
  it holds as plain tokens for positions where a new request places an image, which made the reply ignore that image. In
  the pread pool mode for MoE experts, a failed re-read of an expert from disk no longer leaves that expert computing with
  another expert's weights. After a programming error in a batched decode step that a caller recovers, the batcher no
  longer decodes a token for the generation that failed. A q4k model loaded from bytes (`decoder.LoadGGUFBytes`: the
  embedded chat build, `demo/agent`) is now priced as the int8 weights its Metal or CUDA build actually uploads, not as the
  file's Q5_K/Q6_K blocks it can no longer read. Such a load is priced higher, by about 3 MB for each 4096x4096 Q6_K
  projection, so a load at the edge of its device budget that was admitted before may now be declined or get a smaller
  context. On CUDA the same load previously failed its build ("blocks are unreadable"); it now builds with int8 weights.
- **Fixed: tokenization, streamed replies, structured output, prompt rendering and model download edge cases.** Several
  of these change prompt ids or output for inputs that run today:
  - User text holding a non-special added token now encodes as its single id, as Hugging Face's tokenizer and llama.cpp
    do (Gemma 3 user text `<table>` was `[236820 5127 236813]`, now `[168]`; Gemma 3's newline, tab and space runs and
    HTML tags are such tokens). The chat template's own markers (`<start_of_image>`, `<think>`, `<tool_call>` and their
    closers, by family) still stay literal, so user text cannot write one.
  - A tokenizer.json with a Metaspace pre-tokenizer (Mistral's shape) now encodes with its `▁` word prefix and split, as
    Hugging Face does: Mistral v0.1's `Hello world` was `[16230 1526]`, now `[22557 1526]`. A Metaspace shape it cannot
    reproduce is refused at load.
  - A streamed tool request whose reply mentions the tool-call tag without making a call now streams the whole reply,
    as the non-streamed response already returned it: `Use the <tool_call> tag` used to stream `Use the`.
  - Gemma 4 tool-call arguments replayed into a prompt print numbers as the model's template does (`1000000`, not
    `1e+06`); Inkling 2 tool arguments keep `<`, `>` and `&` as written instead of `\u003c`; a JSON Schema enum value
    holding U+2028 or U+2029 now matches the bytes the model writes.
  - `GrammarFromStruct` only accepts documents that decode into the struct: a number or bool field tagged `,string`
    takes a quoted value (`{"n":"5"}`, not `{"n":5}`); a type with its own `UnmarshalJSON` (other than `time.Time` and
    `json.RawMessage`) and a string field tagged `,string` are refused; a type that decodes through `UnmarshalText` is a
    string; an embedded pointer to an unexported struct is skipped.
  - Gemma 4 tool-call arguments keep the digits of integers past 2^53, and a bare `inf` or `nan` no longer empties the
    call's arguments. A JSON Schema `minItems`/`maxItems` of 2^63-1 is refused instead of compiling to no limit;
    `SchemaFromStruct` no longer crashes on a nested type that embeds a pointer to itself; `NewLazyMasker` with no
    trigger no longer panics.
  - `goinfer cache` (and the web UI's cache list) no longer crashes or lists a complete split model as incomplete when a
    shard's name holds characters whose lowercase is longer; a file whose name holds `#`, `?` or `%` now downloads by its
    own name; a pinned `demo:` model is checked against its pinned digest even when Hugging Face declares none.
- **`--moe-experts-unpinned` on Inkling 2 uploads straight from the `.giw` sidecar.** An Inkling-2-Mini load from its sidecar no
  longer writes a packed-experts file beside the model: the expert slots copy from the sidecar's own mapping, and the GPU puts each
  filled slot's int4 words in its nibble order. On an RTX 2070 SUPER (38 slots) against the packed file: load 2.7 s instead of 52 to
  236 s, file-backed memory 13.9 GB instead of 28.0 GB, no 13.8 GB file on disk, the same greedy tokens, and decode 12.35 instead of
  13.12 tok/s (0.94x). A direct load, and every other family, still use the packed file.
- **Inkling-2-Mini runs on f16 KV by default on CUDA; its outputs differ from an f32-KV run.** With no `--kv` (or `--kv auto`), the
  `inkling2_loop` family now keeps its KV cache in f16 on CUDA, a decision of 2026-12-05 made over the family's failed fidelity
  gate. Against f32 KV, teacher-forced over four prompts at about 3,900 tokens, the mean KL is 0.0110 nats (the bar was 0.010;
  median 0.0014) and the top token differs at 10 of 256 positions. In return the KV takes 0.94 GiB instead of 1.69 GiB at 4,096 positions, which
  on an 8 GB card buys 46 expert-cache slots instead of 38 and decodes at 16.0 tok/s instead of 14.9. `--kv f32` restores the
  previous, exact cache. `inkling2` (not looped), Metal, the CPU and WebGPU are unchanged.
- **The `.giw` sidecar format is now v19 and saved sessions are v4: every cached sidecar is rebuilt once, and every
  saved session starts cold once.** A sidecar built by an earlier version holds a resolved config and quantized weights
  from the GGUF readers' older behaviour (a Llama 4 GGUF's attention chunk, an Inkling 2 GGUF's EOS id, a Gemma 3 GGUF's
  RoPE scaling, a Qwen3.5 / Qwen3.6 GGUF's attention projections at `int4mix`), so each cached model transcodes once on
  its first load after upgrading (`<model>.<quant>[.e4h].<target>.v19.giw` beside the old `.v18.giw`;
  `goinfer-chat cache prune-sidecars` lists the old ones under the pull cache, and `-apply` deletes them). A saved session
  (`-session-dir`) from an earlier version is skipped and its conversation is prefilled again, since its keys may have
  been computed under the old positions (Gemma 3 4B and larger, Qwen3 with `rope_scaling`, a Llama 4 GGUF past 8192
  tokens). A sidecar now also records which `generation_config.json` its stop ids were resolved from, so deleting that
  file from beside a GGUF, or replacing it under its old modification time, rebuilds the sidecar, as an edit already did. Recording it adds one string field to the config the
  CPU load plan sizes, so every CPU plan's estimate of the model's in-memory structures grows by 16 bytes; no load
  decision changes.
- **GGUF weight scales under llama.cpp's names are applied, and an unapplied one refuses the load.** llama.cpp names a weight's
  scale `<name without .weight>.scale` (`{1}` for a 2-D weight, `{n_expert}` per expert for a 3-D expert tensor), and the loader
  looked only for `<name>.scale`. A file carrying such scales loaded without an error and gave wrong output: Inkling-2-Mini's
  UD-Q2_K_XL came out about 10⁶ times too large at the first layer (teacher-forced top-1 1.8%), and an NVFP4 GGUF converted by
  llama.cpp loaded without its per-tensor scale. Both names are read now, the per-expert form included. A weight scale that no
  reader applies is a load error naming the tensor, so a family that reads a scaled weight some other way refuses the file
  instead of loading the weight unscaled. Gemma 4's per-expert down scale is still applied once, in the forward. A `.giw` sidecar
  of a source with weight scales is rebuilt once (it carries a `.wscales` marker from now on); no other sidecar is touched. With
  aikit v1.87.0 (GGUF type `Q2_0`), Inkling-2-Mini's UD-Q2_K_XL loads.
- **Fixed: DeepSeek-V2 and V2.5 chose their experts by DeepSeek-V3's rule.** A config with `topk_method:
  "group_limited_greedy"` and more than one expert group (the released DeepSeek-V2, V2-Chat and V2.5 configs: 8 groups, 3
  kept) ranked each group by the sum of its two best experts, as V3 does, instead of by its single best, so a token could
  be sent to experts the model never picks. Such a model now routes as transformers does, which changes its output. Its
  routing runs on the CPU: the CUDA, Metal and WebGPU resident paths implement only V3's group score, so they decline it
  with a reason naming the router and the model continues on the CPU path. DeepSeek-V2-Lite (one group), DeepSeek-V3,
  Kimi K2 and every other model route exactly as before. A GGUF carries no `topk_method`, so a DeepSeek-V2 GGUF is
  unchanged.
- **Resident speculative decoding and self-test fixes.** A greedy `--spec ngram` request on a GPU-resident model with
  concurrency on that could not take the device ran on the CPU, but still checked its drafts on the device, against another
  request's context: it returned wrong tokens and overwrote that request's cache. It now checks them on its own CPU cache.
  Under load, the same mode could read a token's logits after another request's token had overwritten the device's
  output buffer, and so emit that request's token; it now copies them first.
  A block-drafting request refused because the device was busy no longer discards the running request's pending
  recurrent-state update (Gated-DeltaNet models on CUDA), and it no longer switches that request to exact attention while
  it is refused. `/health` and `check --hardware` now keep one self-test result per backend and weight quant (a new
  `quant` key), so a GPU probe that declined one quant is no longer hidden by a later probe at another.
- **Model loading refuses malformed inputs it used to accept, and reads a few config values more carefully.**
  `LoadGGUFBytes` and `NewModelWithOptions` now return an error, as `Load` does, for an unknown backend name (the model
  they returned crashed on its first request), for `RequireBackend` on a backend that built no resident runner (the model
  ran on the CPU instead), and, for `LoadGGUFBytes`, for a LoRA adapter (it was silently not applied). Loading compute-time
  LoRA adapters from several goroutines at once no longer loses some of them. A Gemma 4 config whose
  `num_kv_shared_layers` leaves a layer with no layer to share keys and values with, or whose `partial_rotary_factor` is
  above 1, is refused at load instead of crashing; a Gemma 4 `per_layer_config` with a zero or negative `head_dim` or
  `num_key_value_heads` is refused on every load instead of on some; and a Nemotron-H MoE config with `n_group` above 1 and
  `topk_group` missing or out of range is refused instead of routing every token to no expert. Three config readings
  change what a config resolves to: a top-level `null` no longer clears a value set in the nested `text_config`; a `null`
  inside an `eos_token_id` list is skipped instead of becoming stop token 0; and a non-finite sampling value in
  `generation_config.json` (`Infinity`, `-Infinity`, `NaN`) is treated as absent instead of becoming a recommended
  temperature or penalty of 1.8e308. No config.json or generation_config.json among the checkpoints checked, nor any
  fixture in this repository, resolves differently.
- **Generation and session fixes.** A prompt token id outside the model's embedding table now ends `Generate`,
  `Session.Generate` and the image and audio generate calls with an error instead of crashing the process. A session
  turn whose `LogitProcessor` panics now leaves the session's token record matching its KV, so the next turn no longer
  reuses rows computed for other tokens. A session bound to another LoRA adapter since its KV was built now snapshots
  bound to that adapter and holding no reusable rows, so a restored session runs its next turn cold under the adapter it
  was bound to, as the in-memory session does, instead of continuing the old prefix under the new adapter. `Generate`
  no longer reserves KV memory for positions past the model's context when `maxTokens` is larger than the context.
- **The memory guard refuses a CUDA load it cannot fit instead of shrinking a context that frees no host memory, prices `-backend
  webgpu` on a CPU-only binary at the CPU cache's precision, and `fit` reports what the guard priced.** A CUDA-resident load keeps its
  KV in VRAM, so when its host need (the weights and the build's packing) is over budget it is now refused; before, the guard pinned a
  smaller context and let it through (a tiny model needing 80 MiB of host memory against a 0.86 MiB budget was capped to 2075 tokens
  and admitted). A `-backend webgpu --kv f16` load in a binary built without WebGPU runs on the CPU, whose KV cache is f32, and is now priced
  that way: a 7B Qwen2's KV at its 32768-token window went from 1.75 GiB to 3.5 GiB, so a machine with between 1.75 and 3.5 GiB of room
  for the KV is now capped or refused instead of admitted at the full window (the maintainer approved both guard changes on 2026-12-05). `fit`
  (`FitQuery`, `FitQueryAvailable`) now reports a capped context's need as the guard priced it, the prefix-snapshot store included; a
  `.giw`'s KV as the KV alone (0 on a CUDA resident); and an answer priced against a recorded reading of 0 as memory unknown. Load's
  own decisions are otherwise unchanged. `Model.AdmitPrefillMemory` prices a request whose prompt plus max tokens overflows at the
  saturated size instead of zero, and refuses it.
- **CPU engine fixes.** Two streams decoding a Llama 4, Nemotron 3 Nano or gpt-oss `.giw` at once under `--stream-weights`
  with the owned-buffer expert pager (`--moe-pager pool`, the macOS default) could compute with each other's expert weights
  and return wrong tokens; these MoE layers now hold the pager's lock while they read, as the other MoE families do. An f16
  KV cache (`--kv-quant f16`) on a model whose KV row is padded no longer drops its up-front reservation and grows during the
  first prefill, and on a host with transparent huge pages set to `always` the padded KV reservation now stays on ordinary
  pages like the unpadded one. A model whose last layer stores no KV (Gemma 4 E-models, hybrids) now returns the memory a KV
  growth frees to the OS, as the others do. With `--backend webgpu` on an x86 host and the model not fully resident, an int4
  model ran each layer's gate and up projections on the CPU and only the down projection on the GPU; all three now go to
  the GPU, so logits in that configuration can change in the last bits (CPU-only runs are unchanged). Whisper's
  temperature-fallback sampling now keeps every token tied with the 50th-highest score, as transformers does, where it
  used to drop the higher-numbered one, so a seeded transcript can differ on such a step; greedy transcription is
  unchanged.
- **Added: `chat.DetectFor` and `Template.PrepareTokenizer`, so a library caller encodes a prompt as the server does.**
  `chat.DetectFor(tk)` detects the tokenizer's chat template and prepares the tokenizer for it; for a template you
  name (`chat.GlmOCR()`), call its `PrepareTokenizer(tk)` once. `tk.EncodeSegments(tmpl.RenderSegments(...))` then
  gives the server's token ids: user text matches the tokenizer's non-special added tokens (Gemma 3's newline and tab
  runs and HTML tags), and the template's own markers stay literal in it. A tokenizer paired through `chat.Detect`
  alone keeps the older encoding, which splits those tokens (Gemma 3 user text `<table>`: `[236820 5127 236813]`
  there, `[168]` here). The `structured`, `confidence`, `embed` and `invoice` examples now take this path; `embed`
  also encodes through `RenderSegments` and `EncodeSegments` instead of `Render` and `Encode`, so text in its prompt
  can no longer forge a template marker.
- **Bailing Hybrid (Ling 3.0) is now validated on a released checkpoint.** A new gate compares an int8 load of
  Ling-3.0-tiny with a float64 reference (refforward) on one short prompt, on the CPU: same next token, logit cosine
  0.992951, and the same six-token greedy continuation. No GPU run.
- **Q4_K models read prompts faster on Apple silicon** (aikit v1.87.0): four prompt rows a weight decode. On an M1 Pro, phi3-mini at
  `q4k` gives its first token 5.75× as fast after 512 tokens and 3.77× after 3,900, bit-identical.
  Record: `docs/measurements/ks6-arm64-prompt-tiles-2026-12-04`.
- **Q4_K, Q5_K and Q6_K models run faster on x86 CPUs** (aikit v1.86.1). The AVX2 code that rounds activations to int8 stalled
  in its setup, and these formats call it once per 32 values. On a Ryzen 9 5900XT with its clock boost off, phi3-mini at
  `Q4_K` gives its first token 1.66× as fast after 128 tokens (3.07 → 1.87 s), 1.37× after 512 (16.2 → 11.8 s) and 1.22×
  after 3,900, and decodes 1.08× as fast. Qwen2.5-Coder-1.5B at `int4` is unchanged, peak memory is flat, and the output
  is bit-identical. Record: `docs/measurements/ks12-x86-quantizer-stall-2026-12-03`.
- **Long prompts read faster on x86 CPUs: attention may use 16 workers instead of 6.** The limit was the performance-core
  count of one Mac, applied to every CPU; it is now up to 16, no more than `GOMAXPROCS`, and arm64 keeps 6. On a Ryzen 9
  5900XT with its clock boost off, the first token after a 3,900-token prompt comes 2.04× as fast on Qwen2.5-Coder-0.5B
  (20.1 → 9.9 s), 1.36× on the 1.5B and 1.45× on phi3-mini, for 21 to 39 MiB more peak memory. At 512 tokens it is
  1.25×, 1.07× and 1.03× for 18 to 53 MiB. Both stay inside the 256 MiB the load-time memory check already reserves. The
  output is bit-identical. Record: `docs/measurements/ks12-x86-prefill-attn-cap-2026-12-04`.
- **Reference goldens: 15 more released-checkpoint text goldens are now refforward float64 output** instead of Hugging Face
  float32, and their Python pin scripts are removed. Test results are unchanged.
- **Tests: three more released-checkpoint goldens come from refforward.** The Gemma 4 E2B, Granite 4.0 H Tiny and
  Qwen1.5-MoE-A2.7B goldens are now refforward v0.15.0 (float64), not Hugging Face in bfloat16, and their three `pin_*.py`
  scripts are deleted. Test bars are unchanged.
- **Tests: the Moonlight-16B golden comes from refforward, on a new prompt.** The old prompt's second greedy token was an
  exact tie in bfloat16, so the continuation check rested on tie-breaking. The new prompt has no near-tie at any step.
  Test bars are unchanged.
- **Reference goldens: the two released Gemma 4 vision tower goldens are now refforward float64 output** instead of Hugging
  Face float32, and their Python pin scripts are removed.
- **Smaller DeepSeek-family loads: most MLA projections are int8 again.** A quantized load of a `deepseek_v2`, `deepseek_v3`,
  `kimi_k2` or `bailing_hybrid` model now holds MLA's q (or q-LoRA pair) and o projections as int8; kv-A and kv-B stay f32.
  Outputs change slightly. On DeepSeek-V2-Lite and Moonlight-16B the resident weights are about 848 MB smaller
  (`docs/measurements/mla-int8-2026-12-04`).
- **Inkling-2-Mini runs from its `.giw` sidecar on CUDA, with or without `--moe-cache-experts`.** A `.gguf` of the `inkling2` /
  `inkling2_loop` family takes the default sidecar route like the other families (each physical layer stored once, the looped
  visits sharing it), and the CUDA resident and its expert cache load from it bit-identically to `-direct-load`. On the RTX 2070
  SUPER the int4 sidecar of `Inkling-2-Mini-Q8_0.gguf` is 15.2 GB, built once in 30 s at a 3.2 GB peak; a load then takes 11 s
  instead of 33 s, and the process's own memory (anonymous plus pinned) falls from 29.4 GB to 13.9 GB, or to 0.5 GB with
  `--moe-experts-unpinned` (decode 13.1 tok/s instead of 14.9).
- **`--kv f16` works for Inkling 2 on CUDA.** The `inkling2` / `inkling2_loop` resident
  stores K and V as f16 when asked, halving the KV bytes per position. On `Inkling-2-Mini-Q8_0.gguf` at 4,096 positions the card
  is charged 0.94 GiB instead of 1.69 GiB, enough for 46 expert-cache slots where f32 KV leaves room for 38. Decode at 38 slots
  is 0.7% slower (14.85 vs 14.95 tok/s); at 46 slots it is 16.0 tok/s. The family's fidelity gate did not pass at 4k context
  (mean KL 0.011 nats against f32 KV, over its 0.010 bar); f16 is nonetheless Inkling-2-Mini's default since the entry above.
- **Fixed: DeepSeek V2/V3-style models with YaRN used the wrong attention scale.** Where a config sets `mscale_all_dim`,
  DeepSeek's modeling code multiplies the attention softmax scale by `yarn_get_mscale(factor, mscale_all_dim)²` (about 1.59×
  for DeepSeek-V2-Lite); goinfer used the plain `qk_head_dim^-0.5`. The factor is now applied on every backend, so these
  models' output changes. Configs without YaRN are unaffected.
- **Faster CPU decode at depth on arm64: the softmax's exponentials run four at a time with NEON.** aikit v1.86.0 gives
  `attn.SoftmaxExpAcc64` an arm64 kernel that repeats `math.Exp`'s own steps. Outputs are bit-identical and peak memory is unchanged.
  On an Apple M1 Pro at depth 3,900, `int4`, decode is 1.076× on Qwen2.5-Coder-0.5B and 1.040× on the 1.5B (10 of 10 interleaved
  pairs each, `docs/measurements/cpu-softmax-exp-2026-12-01`). Phi-3 and prefill were not measured.
- **Faster int4 CPU prefill on amd64: prompts go through a wider tile, in pieces that fit the L2 cache.** aikit v1.86.0 unpacks each
  int4 weight row once per panel of prompt rows. Outputs are bit-identical and decode speed is unchanged. On an AMD Ryzen 9 5900XT at
  12 workers and 512 prompt tokens, time to first token is 1.422× faster on Qwen2.5-Coder-0.5B and 1.649× on the 1.5B (10 of 10
  interleaved pairs each, `docs/measurements/ks9-amd64-w4a8-tile-2026-12-03`). Together with the activation fan-out, at the default 32
  workers and a steady 3.3 GHz clock (CPU boost off), first token is 2.0× faster on the 0.5B and 2.1× to 2.6× on the 1.5B at 128 and 512
  tokens (4 of 4 pairs each, `docs/measurements/ks9-x86-default-width-2026-12-03`).
  **If your CPU cannot hold its clock with every thread busy, set `GOMAXPROCS` lower.** On that same machine with boost on, 32 busy threads
  pull the clock down to about 1 GHz, and at the default width short prompts became slower than before (up to 2.6× the time to first
  token at 128 tokens). `GOMAXPROCS=12` made first token 1.7× to 2.8× faster than the default there. On a CPU that holds its clock, leave
  it alone: 12 workers took 1.2× to 1.3× as long as 32. Peak memory in the first seconds after a load can read up to about 37 MiB higher, because a
  faster prompt overlaps with memory the loader has not yet returned. The aikit pin moves from v1.85.0 to v1.86.0.
- **Faster CPU prefill on amd64: batched gated activations fan out across six workers.** Elementwise gated MLP activations
  (`SwiGLU`, `GeGLU`) and large-vocabulary logit softcaps of at least 65,536 elements now fan out in place on `amd64` instead of
  running on one goroutine, while single-token MLP decode stays serial. Outputs are bit-identical and scratch memory is
  unchanged. On an AMD Ryzen 9 5900XT at 12 workers (`int4`, `K = 512`), time to first token is 1.326× faster on
  Qwen2.5-Coder-0.5B and 1.287× faster on Qwen2.5-Coder-1.5B (10 of 10 interleaved pairs each; 1.178× at `K = 3,900` and
  1.113× on Phi-3-mini-4k `q4k`, `docs/measurements/ks9-amd64-act-fanout-2026-12-03`). The entry above has the figures at the
  default worker count.
- **Faster CPU decode on arm64 for SwiGLU models: the activation runs four elements at a time.** The float64 `x / (1 + e^-x)` that
  Llama, Qwen, Mistral and Phi-3 models apply in every layer now goes through aikit's `elem.SwiGLUAcc64`, which repeats
  `math.Exp`'s own steps with NEON. Outputs are bit-identical. On an Apple M1 Pro at depth 128, `int4`, decode is 1.071× on
  Qwen2.5-Coder-0.5B and 1.050× on the 1.5B (10 of 10 interleaved pairs each,
  `docs/measurements/ks6-arm64-swiglu-2026-12-02`). amd64 runs the same scalar code as before. The aikit pin moves from v1.84.0
  to v1.85.0.
- **Phi-3 mini at `q4k` decodes about 4× faster on an arm64 CPU.** Two matrix products that ran as plain Go loops on arm64
  now use the CPU's int8 dot-product instructions: the Q4_K weights of a `q4k` load, and int8 weights under per-32
  activation scales, which that load also uses for the file's Q5_K and Q6_K tensors. Outputs are bit-identical. Measured on
  an Apple M1 Pro at depth 128, Phi-3-mini-4k Q4_K_M went from 276 to 68 ms per token (median of 10 interleaved pairs, aikit
  v1.82.0 against these kernels), and its time to first token on a 128-token prompt from 33 s to 6 s
  (`docs/measurements/ks6-arm64-q4k-2026-12-02`). An arm64 core without those instructions runs as before. The aikit pin
  moves from v1.83.0 to v1.84.0.
- **Faster CPU decode at depth: the softmax's exponentials run four at a time on amd64.** The decode softmax's
  `math.Exp`, once per score, now runs through aikit's `attn.SoftmaxExpAcc64`, which repeats `math.Exp`'s own steps for four
  scores at once with AVX2. Outputs are bit-identical. Measured at depth 3,900 on a Ryzen 9 5900XT beside the per-head decode
  workers: 1.054× tokens per second on Qwen2.5-Coder-0.5B, 1.027× on the 1.5B and no clear change on Phi-3 mini (1.005×), with
  memory unchanged (`docs/measurements/cpu-softmax-exp-2026-12-01`). The aikit pin moves from v1.82.0 to v1.83.0.
- **Image conversations on the Gated-DeltaNet hybrids (Qwen3.5+) resume instead of starting over.** Where the resident keeps a
  recurrent checkpoint (CUDA), an image turn that goes on from the last one restores the state the last one saved, the same
  images in the same places by content hash, and prefills only the new rows. The state is saved where the next turn will part
  from the prompt: the scope's Keep, less the final-pass minimum, so a thinking template's next turn, which does not render the
  generation tail back, still restores it; a cut that would fall inside an image goes to the image's start. A turn with no new image does not
  call the features closure at all, so a text turn later in the conversation no longer re-reads it all or re-runs the tower; a
  turn that adds an image after that point calls it once, before the resident is claimed (the closure returns every image's
  rows, so a caller that caches features per image keeps the held ones cheap), and still resumes.
  `multimodal.QwenVision.SetMaxPixels` caps the area an image is resized to before the tower.
- **CUDA: a faster prefill GEMM on sm_80 and newer.** `gemm_w4a8_tc80` takes the int4 fast-prefill projections in place of
  `gemm_w4a8_mma` wherever its module loads (m16n8k32, weights staged in shared memory, ldmatrix, token tiles sized to the
  pass). It is bit-identical to `gemm_w4a8_mma`, so prefill output does not change; on an older device `gemm_w4a8_mma` stays.
  Neither module is compiled when the fast GEMM is off, and `gemm_w4a8_mma` is not compiled where the new kernel binds.
- **Tokenizer packs.** `tokenizer.BuildPack` turns a Gemma-family (SentencePiece-style BPE) `tokenizer.json` into a
  deterministic binary pack, and `tokenizer.LoadPack` loads it in tens of milliseconds instead of parsing the JSON, with
  identical token ids. Byte-level tokenizers are refused.

## [v0.26.0] — 2026-11-29

- **Structured output: three fixes at the edges.** A recursive `json_schema` in which some schema lies more than 64
  levels from the root by every path (two definitions of 40 levels each that refer to each other, entered through the
  first) is now a 400: the grammar never reached that schema, so a keyword it does not enforce there went unreported.
  `constrain.TemplateFromSchema` writes `[]`, not `{}`, where a recursive array leads back into itself through a `$ref`
  or a union. And `goinfer_confidence` no longer reports the first item of an array whose items have one option (a
  `const`, or an `enum` of one value): it was reported as an enum at confidence 1.0, against the rule that a value the
  schema forces is not reported.
- **Structured output takes `$ref`, nullable values and unions.** A `json_schema` (`response_format`, `/v1/responses`'
  `text.format`, `/v1/messages`' `output_config.format`, and `constrain.JSONSchema` in Go) now compiles `$defs` or
  `definitions` with a `$ref` into the same document, recursive ones included; `type` given as a list; and `anyOf` and
  `oneOf`, between alternatives a value's first character tells apart or between objects, with a `discriminator` or
  without. Those are the shapes Pydantic gives a nested model, an `Optional` field, a recursive model and a discriminated
  union, each of which was a 400 before. What the grammar cannot enforce is still an error that names it: `allOf`, `not`,
  `pattern`, `maxLength`, `maximum`, a `$ref` out of the document, a union it cannot split (two arrays with different
  `items`), and a `oneOf` whose alternatives are not shown to exclude each other. A schema that compiled before accepts
  the documents it did, with one exception: a `type` list beside `properties` was read as an object alone and is now read
  as written. **Tool calls are held tighter:** in a tool's parameters these keywords left a value free to be any JSON
  value and are now followed (`oneOf` as `anyOf`), so a parameter declared `["array", "null"]` takes an array or `null`
  and nothing else. `constrain.TemplateFromSchema` follows `$ref` and unions too, so a GLM-OCR extraction schema may use
  them. `docs/server.md` lists the subset under "What a `json_schema` may contain".
- **`GET /health` no longer says `"status": "ok"` while the server refuses work.** `status` is `halted` while the
  generation routes answer 503 `{"error":"halted"}`: after an admin halt, or while the swap guard is tripped. A tripped
  swap guard now shows in `/health` and `/admin/status` as `swap_guard_tripped`; before, only the log and the 503s said
  so. `/health` still answers 200 in every state, so a probe reads `status`, not the status code.
- **Fix: on a Linux host whose transparent huge pages are set to `always`, a large CPU load no longer swaps when its KV cache is
  reserved.** The CPU KV reservation is now taken on ordinary pages, while the weights keep their huge pages. A burst of huge-page
  faults for a multi-GiB reservation beside 25 GiB of resident weights woke the kernel's high-order reclaim, which swapped the
  process even with tens of GiB free: Inkling-2-Mini through `goinfer-chat` at its default context crossed 512 MB of its own swap
  in 7 of 8 runs, and in 0 of 8 with the change, at the same decode speed (paired ratio 0.994–1.003 over four rounds). Hosts in
  `madvise` or `never` mode are unchanged.
- **aikit pin is v1.82.0** in every goinfer module that requires it (the root, `backend/cuda`, `backend/metal`, `backend/webgpu` and
  `demo/agent`), from v1.78.0. v1.79.0 adds `MatmulQKAcc64F16` and `MatmulAVAcc64F16` (the 16-key QK kernel and its stride guard).
  v1.80.0 reworks the `linalg` surface: names moved or were removed, so a program that imports `aikit/linalg` beside goinfer builds
  against the new names; goinfer's recorded kernel fingerprints did not change. v1.81.0 adds `GGUFFile.ReleaseTensors` and
  `TensorBytes`, and v1.82.0 makes `ReleaseTensors` drop each converted tensor's bytes from the page cache, so a direct `.gguf` build
  of a file larger than free memory no longer fills the page cache with the source while it allocates the converted weights.
- **Mellum 2.1** (JetBrains/Mellum2.1-12B-A2.5B-Instruct and -Thinking, and their GGUFs) runs as Mellum 2 does: same
  architecture, tokenizer and chat template. The `-MTP` variants load as the plain model; their multi-token-prediction block
  is not used.
- **Fix: Mellum `.gguf` files now decode correctly.** goinfer un-permuted a Mellum GGUF's q/k projections as if llama.cpp had
  converted it llama-style, but llama.cpp converts Mellum as a NEOX-rope architecture and leaves them in Hugging Face order. Every
  Mellum GGUF therefore gave fluent-looking but wrong output, in every release that read them: JetBrains' own Mellum 2.1 files
  (Q4_K_M, Q8_0) and the community Mellum 2 files alike. The safetensors checkpoints were never affected. Fixing it bumps the
  `.giw` sidecar format to v18, so each cached model of any family transcodes once on its first load after upgrading
  (`<model>.<quant>[.e4h].<target>.v18.giw` beside the old `.v17.giw`, which you can delete to free its disk space).
- **New family (experimental, CPU only): Inkling-2-Mini (`inkling2_loop`), text only, from llama.cpp's GGUF.** Thinking Machines'
  26B mixture-of-experts runs its 24 layers as 48 layer visits a token (layers 6 to 17 three times), with attention-residual blocks,
  a relative-position bias and a per-token sink in attention, short convolutions, SITU experts and cross-pass message controllers.
  Its forward matches transformers at every visit on a tiny checkpoint converted by llama.cpp's own converter (cosine 1.00000).
  The tokenizer (`tokenizer.ggml.pre` `inkling2`) and the chat template (its effort levels, the thinking message and JSON tool
  calls) are new too, each held to the release's own files. Load the `.gguf` directly (`-direct-load`); there is no `.giw` sidecar
  for this family yet. No GPU backend runs it.
- **Changes behavior: on Metal, Phi-3 mini (head dimension 96) decodes on the split-KV flash-decode lane by default, at a context of at
  most 4,096,** the rule CUDA took the same day. `--flash-decode-hd96` now applies on Metal: its hd-96 kernel runs once a layer attends
  1,024 keys or more. Its readings, on Phi-3-mini-4k at q4k on an M1 Pro:
  - served decode 1.29× faster at depth 3,900 (28.5 against 22.1 tok/s), and level at 128;
  - about 3.6 MB of attention scratch when the lane is set (401 KB partial buffer, up to 3.2 MB for the batched step), priced in the fit
    check; the longest context that fits does not change;
  - outputs differ from the exact path's, inside the lane's fidelity gate: agreement equal to exact's (99.84%), no hard flips.

  A longer context keeps the exact path unless `--flash-decode-hd96` is given. `--flash-decode-hd96=false` turns the lane off. Decided
  by Francis, 2026-11-23.
- **Changes behavior: on CUDA, Phi-3 mini (head dimension 96) decodes on the flash-decode lane by default, at a context of at most
  4,096.** `--flash-decode-hd96` (new) is on by default for such a load and runs the lane's new hd-96 kernels once a layer attends
  2,048 keys or more. Its readings, on Phi-3-mini-4k at q4k:
  - served decode 1.15× faster at depth 3,900 (67.9 against 59.1 tok/s), and level at 128;
  - no change in device or host memory, or in the longest context that fits;
  - outputs differ from the exact path's, inside the lane's fidelity gate: agreement 0.78 pt below exact, no hard flips.

  A longer context keeps the exact path unless `--flash-decode-hd96` is given, because the gates read only a 4,096 context.
  `--flash-decode-hd96=false` turns the lane off. Decided by Francis, 2026-11-22 and 2026-11-23.
- **CUDA: a `--quant q4k` load prefills in batched passes, bit-identical to the one-token-at-a-time route it replaces.** Phi-3 and
  Phi-4's default CUDA load used to read every prompt token through a full decode forward ("prefill path: sequential"). Row-batched
  twins of the per-32 kernels now run the q4k lane's `Q4_K`, `Q5_K`, `Q6_K` and `int8` projections over a pass of up to 2,048 rows,
  with output unchanged to the bit. On Phi-3 mini (RTX 2070 SUPER) time to first token falls 2.81× at 128 prompt tokens (953 to
  340 ms) and 1.57× at 3,900 (44.7 to 28.5 s). A pass holds up to 290 MiB of scratch on the card while it runs; the standing memory
  and the longest context that fits are unchanged.
- **Fix: on CUDA, `serve` now runs a `--quant q4k` `.gguf`'s `Q5_K` and `Q6_K` tensors natively, as v0.25.0 said it did.** v0.25.0's
  native `Q5_K`/`Q6_K` reached CUDA only on a direct load. `serve` loads a q4k `.gguf` through its `.giw` sidecar, and the CUDA sidecar
  still widened those tensors to `int8`. So from a file's second load on, serve decoded them from `int8` copies. On Phi-3 mini the fix
  makes served decode 1.10× faster at depth 128 (126.3 against 114.6 tok/s) and holds 375 MB less of the card (342 MiB less for the
  whole server). The CUDA sidecar now carries
  the native blocks, under a new name: `<model>.q4k.k56.cuda.v17.giw` beside the `.gguf`. Served outputs change to the direct load's,
  bit for bit. A sidecar written before this fix, `<model>.q4k.cuda.v17.giw` in the same directory (with `.e4h` after `q4k` for an
  `--embed-int4` load), is no longer read: the first load after upgrading writes the new file beside it. You can delete the old file to
  free its disk space, about the model's size.

## [v0.25.0] — 2026-11-22

- **Prebuilt WebGPU binaries.** Each release now carries `goinfer-serve-webgpu-linux-amd64`, `-linux-arm64` and
  `-windows-amd64.exe`, with their own `checksums-webgpu.txt` and build-provenance attestation, built with cgo and
  wgpu-native linked in. The static assets and `checksums.txt` are unchanged, and a WebGPU build failure cannot hold them
  back (#1177).
- **A server keeps serving when a background task fails.** The web UI load, the SSE heartbeat and the unload drain now
  run under the panic guard. A GPU allocation failure is now its own error type, so the broad recovers decline it cleanly
  while a programming bug still surfaces instead of being swallowed (#1120, #1130).
- **`Model.Shape` returns the model's dimensions as a struct**, beside the existing positional `Dims` (#1202).
- **`--moe-experts-unpinned` (chat and serve, off by default): a CUDA expert cache without the pinned host copy.** With
  `--moe-cache-experts`, the expert slots upload from the pageable pages of a packed-experts file written beside the model
  instead of from a pinned copy in host memory: about 12 GiB less host memory on Gemma 4 26B, and slower by design (0.82x
  decode at short context, 0.75x at long). The memory refusal names it when the pinned copy is what does not fit (#792).
- **New family, experimental: Flint (`flint`, Cognichip Flint 36B-A3B).** Hybrid sliding-window and NoPE full attention
  with per-head attention sinks, a dense prefix and a sigmoid-routed MoE with an ungated shared expert; text, from
  safetensors or GGUF, resident on CUDA, Metal and WebGPU. It has passed the tiny-model reference check only, not a real
  checkpoint yet. Pre-quantized NVFP4 and MLX (affine, nvfp4, mxfp4) safetensors checkpoints now load, reconstructed at
  load time and then quantized as `--quant` says.
- **Faster: Phi-3's prompt processing on Metal runs through the f16 matrix-multiply prefill.** The q4k lane used to
  process a prompt one step at a time. On an M1 Pro, Phi-3 mini 4k q4 now prefills 6.04x as fast at 512 tokens and 4.73x
  at 3,900 (111.9 s to 23.7 s), inside its registered fidelity gate (agreement and KL level, no hard flips) (#1162).
- **Fixed: Metal's int8 prefill read past the end of a row when K was not a multiple of 32.** The native-int8 batched
  prefill GEMMs summed a few weights and activations from the next row, and at the last row read leftover scratch, so the
  result could depend on what ran before. It took `-quant int8int8` on Metal, a batched prefill and such a projection
  width; no released checkpoint we checked has one. A K that is a multiple of 32 gives the same bits as before (#1206).
- **Faster: Qwen2.5 0.5B's attention projections use every core on the CPU.** The int4 parallel threshold now sits below
  their size, so the q, k, v and o projections fan out: about 2.6% per token, bit-identical, 10 of 10 timed pairs faster
  (#1121).
- **Faster: a Q4_K_M file's Q5_K and Q6_K tensors run as the file stores them on the CPU.** At `--quant q4k`, including
  the default sidecar, they were widened to int8; they now run on new kernels from aikit v1.78.0. Phi-3 mini decodes
  1.10x as fast on a Ryzen (10 of 10 timed pairs), inside its registered fidelity gate. Each token allocates more than
  before: about 266 KB against 201 KB (#1170).
- **Faster: gpt-oss decodes 1.64x as fast on the CPU.** Each token's chosen experts now run their gate and up projections
  as one batched W4A8 call instead of one call per expert. Outputs are bit-identical; the speed rule's ten timed pairs on a
  Ryzen were all faster (#1129).
- **`--embed-int4`'s default now depends on model size: a model of 1B parameters or more keeps the int8 output head.**
  Below 1B the default is still the int4 head, and on Metal still off. The load counts the parameters from the file's
  tensor directory before it picks the sidecar `.giw`, so a 1B+ `.gguf` opens (and builds once, if missing) the plain-head
  sidecar rather than the `e4h` one; a prebuilt `.giw` keeps the head its transcode baked. An explicit `--embed-int4`
  or `--embed-int4=false`, or serve's per-model `embed-int4=` key, wins at any size. Costs about 100 MB more VRAM on a
  1.5B and 240 MB on a 7B on CUDA. Library callers: `decoder.Options.EmbedInt4Default`, `decoder.EmbedInt4For`,
  `decoder.PeekParamCount`, `Model.EmbedInt4`. Issue #1160.
- **`--flash-decode-softcap` (chat and serve, off by default) lets a Gemma 2 model decode on CUDA's flash-decode lane.**
  The lane runs in its capped variant; its outputs differ from the exact split-KV lane Gemma 2 decodes on by default, and
  the registered fidelity gate (Gemma 2 2B, 3,900 keys) passes. A model without an attention softcap, and any other
  backend, ignore it.
- **Faster: min-p sampling scans the vocabulary on all cores.** With `min_p` set, the candidate scan over the logits is split across cores
  and gives the same candidates in the same order: 2.7x faster at a 262k vocabulary (about 110 us a token), 1.9x at 152k and 1.05x at 32k
  (M1 Pro; `docs/measurements/p42-r15-2026-11-09/README.md`).
- **Fixed: Metal's batched `ForwardN` ran each Gated-DeltaNet layer on the resident's own residual, not the row's.** A batch of N tokens through a
  DeltaNet model (Qwen3.5, Qwen3-Next) read the wrong input in those layers, so its logits differed from N sequential steps. Each row now
  runs on its own residual, bit-identical to the sequential steps (N of 2, 4 and 8, from position 0 and 4).
- **Fixed: `serve check`'s long-prompt row no longer fails on reasoning models.** The row asks for 8 tokens and counted only content, so a model
  that thinks first read "stream produced no tokens". Reasoning tokens now count, and the row says how many of them there were.
- **A JSON Schema string's `format` is now enforced for `date`, `time`, `date-time`, `uuid`, `ipv4` and `email`.**
  Constrained output (`response_format` `json_schema`, `constrain.JSONSchema`, `GrammarFromStruct`) can no longer write
  `"2026-13-01"` for a date or a malformed address for an email: the grammar holds the value to RFC 3339's full-date,
  full-time and date-time, RFC 4122's UUID text, a dotted-quad IPv4 and a dot-atom email. Any other `format` stays an
  annotation, as JSON Schema 2020-12 defines it. Before, every `format` was accepted and ignored.
- **A generation that leaves the resident path says why.** `decoder.Generation.ResidentDeclined` names the reason a
  generation ran on the CPU on a model with a resident runner: its prompt passed the resident's context, another generation
  held the resident, or an adapter failed to bind. The first prompt past the resident's context also logs a warning, since
  it is correct but far slower to the first token. Experimental.
- **`decoder.Options.RequireBackend` makes a backend's decline a load error.** When `Backend` names a backend other than
  the CPU and the load builds no resident runner on it (not linked, no device, or the model declined), `Load` returns an
  error that `errors.Is` matches against the new `decoder.ErrBackendDeclined`, with the reason, instead of running on the
  CPU: `serve -require-backend`'s resident half, for library callers. Experimental tier.
- **Changes behavior: on CUDA, a context the fit guard chose is trimmed to fit, as an unrequested one is.** A load without `--ctx` whose
  guard-chosen context missed free VRAM by a few MB fell back to the CPU; it now runs resident at the largest context that fits, never
  below 4096, and with several KV slots gives up positions before slots. An explicit `--ctx` is unchanged: never trimmed, refused with
  the numbers when it does not fit.
- **`--kv f16` and `--kv i8` on the CPU for MoE models on the generic loop** (Mixtral, Qwen3-MoE, GLM-4-MoE, Qwen3-VL-MoE, Laguna). They used to
  refuse the load. f16 is bit for bit the f32 path with each stored row rounded to f16. MoE families with their own forward loop (gpt-oss,
  Llama 4, Gemma 4, Qwen3.5, the MLA models) still refuse, now naming that loop as the reason.
- **CPU batched decode reads f16 and int8 KV caches.** With `--cpu-batch`, concurrent CPU generations on an `--kv f16` or
  `--kv i8` cache now join their decode tokens into one batched forward, with replies bit-identical to decoding each alone.
  Before, those tokens decoded one sequence at a time, and `--cpu-batch on` with such a cache refused the load.
- **`chat.Template.ToolGrammar(tools, tokens, stopIDs)` builds the masker for a turn that may call a tool.** It masks
  nothing until the template's call opener (or, for Llama 3, a call object's name key), then holds the call to the offered
  tools' schemas: what `serve` does for `tool_choice: "auto"`, which now calls it. `ParseToolCalls` documents that a call's
  `ID` is the one the model wrote, usually none, and that its content keeps a leading reasoning block. Experimental.
- **`chat.Template.StopIDs(tok)` returns the token ids that end a generation.** The tokenizer's end-of-sequence and
  end-of-turn ids where it has them, then each of the template's stop strings that is a single token, each id once: what
  `decoder.SamplingParams.StopIDs` and `constrain.NewMasker` take, without the loop every caller wrote. Hard tier.
- **`--version` names the binary without `.exe` on Windows.** The first line of `goinfer-serve --version` and `goinfer-chat
  --version` read `goinfer-serve.exe v0.24.1` on Windows and `goinfer-serve v0.24.1` elsewhere; it is now `goinfer-serve <version>`
  on every platform, followed by ` (<commit>)` when the version does not already carry it, so a client that compares the version
  reads one form.
- **On Metal, a Phi-3 or Phi-4 `.gguf` loads at `--quant q4k` by default and runs resident, under `-backend auto` too.** Metal's
  q4k lane keeps the file's Q4_K blocks exactly and quantizes no activation. Before, the default for these families on Metal was
  int8int8 with per-32 activation scales, which Metal declines, so the model decoded on the CPU. `-backend auto` now picks Metal
  for any q4k model, as it does for int4. Against Ollama on the same file (Phi-3 mini 4k q4, M1 Pro, depth 128, greedy) the q4k
  cell reads 42.4 tok/s to 41.7, LEVEL (`docs/measurements/peer-vetted-2026-10-07-macbook.md`). The load holds more of the
  process's memory than the CPU path did. Metal keeps the weights and two KV slots resident: at `-ctx 2048`, after a 64-token
  completion, the footprint is 4.0 GB (2.4 GB of weights, 1.5 GB of KV). The CPU path read its weights from a mapping macOS can
  reclaim, and its footprint was 0.2 GB. An explicit `--quant` is kept, other families are unchanged, and WebGPU still loads
  these families at int8int8 with per-32 scales on the CPU. The load prints a note saying it took q4k.
- **On Metal, a tool or thinking-budget turn keeps the run-ahead chain while its gate is closed.** A turn with a gated logit processor (the
  lazy tool-call union, a thinking budget) used to leave Metal's greedy chain for the whole turn; the chain now runs on the prose part and
  stops at the step the gate opens, where the full-logits path takes over until the gate closes. Tokens are identical to before. On an
  M1 Pro the prose part of such a turn decodes 1.135x (Qwen2.5-Coder 1.5B) and 1.019x (Qwen2.5 7B) as fast, and a whole tool-call turn
  1.052x and 1.023x (`docs/measurements/hl-2026-11/README.md`). A turn whose gate opens and closes many times pays one wasted forward per
  opening and is not measured. Greedy and `top_k = 1` turns on a single slot only; MC3, CUDA and sampled turns are unchanged.
- **`fit` prices a Metal load through the sidecar it builds.** A `.gguf` or a safetensors directory with no fresh metal sidecar is
  loaded on Metal by building that sidecar first, and `fit`'s Metal line now prices it as the sidecar holds it: canonical int4,
  without the CPU's row4 repack, and a host copy the bundle maps. It priced the source itself before, which on an int4 model could
  double the weights and add a heap copy of them. A directory's existing sidecar is now read too. The line says when it prices a
  sidecar the load has not built yet.
- **`fit` and the serve banner price every KV slot Metal keeps.** A load without `--kv-sessions` keeps two KV slots on Metal where
  they fit. `goinfer-chat fit`'s Metal line now prices both, and says how many it keeps; before, it priced one at a pinned `-ctx` and
  at the default context. The banner's `fit:` line, on a resident with two or more slots, now gives the KV the pool holds and the room
  left after all of it. On the Phi-3 mini q4 at `-ctx 2048`, that is 1.5 GB, against the 0.8 GB of one conversation it printed.
- **Changes behavior: under `--backend webgpu` on a Mac the vision towers run on the GPU by default.** Gemma 3's, Gemma 4's, Qwen2.5-VL's,
  Qwen3.5+'s, Qwen3-VL's and GLM-OCR's towers were opt-in (`--vision-device gpu`) and are now the default, in float32; their speed gates read
  0.355 to 0.488 of the CPU towers' encode time on an M1 Pro (five interleaved pairs each). `--vision-device cpu` keeps the towers on the CPU and
  `--vision-quant int8` still picks Gemma 3's int8 tower. The tower is priced and an over-budget one refuses the load (see the pricing entry).
  Two cases keep the CPU unless `--vision-device gpu` asks for the device (for Gemma 3 on a discrete GPU, an explicit `--vision-quant` asks too): a discrete GPU, whose memory WebGPU cannot query and so cannot be priced, and a Qwen3.5+ `.gguf`
  mmproj tower, which has no `config.json` to price. A note on stderr says so when a tower is kept on the CPU. Where the device was asked for on a discrete GPU, a tower that cannot start is warned about at startup and runs on the CPU unless `--require-backend`
  asks for a refusal; an image that needs more device memory than the decoder left makes the Qwen2.5-VL, Qwen3.5+, Qwen3-VL and GLM-OCR towers fall back to the CPU for good, and fails that one request
  for Gemma 3 and Gemma 4, with a hint to lower `-ctx` or `-kv-sessions`, resize the image or use `--vision-device cpu`.
- **Under `--backend webgpu` a vision tower on the device is now priced.** On a Mac the tower counts against RAM when
  `--kv-sessions` and the context are sized (a single-slot build's context gives way, down to 4096, to fit it), and a tower that then needs more than the memory available refuses the load with its
  size instead of overcommitting (a CPU tower would hold the same RAM, so it is not a fallback; `--vision-device cpu` runs it anyway). The refusal advises `--vision-quant int8` only for Gemma 3.
  A discrete GPU has no free-memory figure under WebGPU, so there nothing changes. A Qwen3.5+ `.gguf` mmproj tower on the device is not priced.
- **An image with an aspect ratio past 200 is refused on Qwen VL and GLM-OCR models, as Hugging Face's processor refuses it.** The
  resize floored the short side to one patch cell without shrinking the long side to match, so a thin image of a few kilobytes
  resized to many times the model's pixel budget: a 1 x 1,048,576 PNG became about 3 GB of pixel values under the Qwen3.5 config.
  Such a request now fails with an error naming the image's size.
- **`/v1/embeddings` on a GPU-resident decoder model no longer evicts a parked chat's cached prefix.** An embeddings request
  (and `PromptHidden`, `PromptHiddenAll`) wrote the resident KV slot the last chat used, so that conversation's next turn
  prefilled from scratch. It now runs in an empty slot, else the least recently used one; with one slot the old cost remains.
- **`goinfer-chat cache prune-sidecars` reclaims `.giw` sidecars in a format this build no longer reads.** A dry run by
  default: it lists each older-version sidecar under the pull cache (or `-dir <dir>`) and the space it holds; `-apply`
  deletes them and their `.verified` markers. The current version, a newer one, a legacy unversioned name and a transcode
  in progress are never touched.
- **A Qwen VL or GLM-OCR `preprocessor_config.json` with sizes no released model has is refused when the model loads.** It used to
  load, and then each image request either panicked (a `temporal_patch_size` past what a slice can hold), returned empty pixel values
  with no error (a `patch_size` times `merge_size` that wraps to zero), or allocated until the process was killed. `temporal_patch_size`
  may be at most 2 and the pixel budget (`max_pixels`, or `size.longest_edge`) at most 16,777,216, the largest any released
  Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen3.6 or GLM-OCR config sets, and `patch_size * merge_size` at most 1024 (released configs use 28
  and 32). Qwen2.5-VL's loader, which had no limits, now checks the same ones, and refuses an `image_std` with a zero, as the Qwen3
  loader already did; that config divided by zero on every image. A size it sets to zero or below is refused, where it used to
  mean the default; a size it leaves out still takes the default.
- **`decoder.Load`'s refusals can be told apart with `errors.Is`:** `ErrUnsupportedModel`, `ErrUnknownQuant` and `ErrUnknownBackend`. Their
  text is unchanged. A preprocess config that exists but cannot be read is now an error, where the Qwen, LFM2-VL and Pixtral loaders used to
  fall back to default image sizes without a word.
- **Library messages can go to your logger.** `decoder.SetLogger` sends what the library and the GPU backends write (load decisions, declines,
  KV pool activity) to a `*slog.Logger`, at debug, info or warn. Nothing changes by default: each is still the same line on stderr. The `DECODE
  TIMING`, `DECODE SPLIT` and `DELTANET TIMING` diagnostics move from stdout to stderr, so they no longer mix with generated text in a pipe. One
  failure no longer prints twice on Metal's context guard or on CUDA's speculative recurrent rows.
- **Changes behavior: `--max-file-store-bytes` caps the memory that uploaded files and batch results hold, 1 GiB by default.** `POST /v1/files` could keep 256 files
  of 64 MiB each with nothing to delete them, about 16 GiB of RAM. Past the limit the oldest files go first and the newest upload, or the newest batch's output and error files, are always kept, so download a batch's results
  before uploading much more; a dropped file's id answers 404 and says why. `0` restores the old behavior, with only the 256-file limit.

## [v0.24.0] — 2026-11-04

- **v0.24.0: more models on the GPU, more conversations in the same memory.** On the model side, Gemma 4 E-models on Metal use a
  4-bit per-layer embedding sidecar (`.ple4`, 981 MB smaller on E2B), `--quant q4k` keeps `Q5_K` and `Q6_K` projection weights native on
  Metal and CUDA and writes a `.giw` sidecar on the first load of every `q4k` `.gguf`, Gemma 2 runs resident on Metal and CUDA, and
  Olmo Hybrid runs resident on CUDA, Metal (`int4` only) and WebGPU (read only on the M1 Pro's adapter). On the memory side, CUDA and
  Metal replace fixed per-slot KV reservations with a 64-position paged KV block pool and default-on copy-on-write prefix sharing
  (`--kv-share`), CUDA hybrid models hold two conversations warm on per-slot recurrent state, and `--kv-host-bytes` adds host-memory
  prefix snapshots with experimental opt-in CUDA host demotion.
- **Large uploads no longer leave temp files behind, and an over-long audio clip is refused before it is decoded.** `POST
  /v1/audio/transcriptions` left a temp file the size of the upload for every form over 32 MiB, and `POST /v1/files` did the
  same through `server.NewHandler`. A clip over its limit is now refused from its WAV header, on the chat routes' audio too: a
  256 MiB clip at 4 kHz allocated about 2.5 GiB before its refusal. An over-limit chunked body on `/v1/files`,
  `/v1/audio/transcriptions` or `/v1/systemone` now answers 413, not 400.
- **Tokenizing a prompt takes about half the time and allocates far less, with identical token ids.** On an M1 Pro, in process:
  1.96–1.98× on byte-level tokenizers and 1.79× on Gemma's SentencePiece path, with 25–44× fewer allocations.
- **On Metal, `serve` now batches Gemma 4 dense and, with `--kv-sessions` 2 or more, Qwen3.5-family and Nemotron-H models by default.**
  `--gemma4-step` and `--recurrent-step` are on where a load holds two or more sessions: 1.38× decode throughput measured in-process on Gemma 4
  E2B and 1.58× on Qwen3.5 0.8B at 4 concurrent sequences, with bit-identical output, for about 10 MB of step scratch. Plain `serve` keeps a
  recurrent model at one session, so it does not batch those without `--kv-sessions`, and `serve` runs a model with a vision tower attached
  one generation at a time, as before, which includes Qwen3.5 checkpoints that ship one. `goinfer-chat` stays off, since one session has
  nothing to batch. Either flag overrides, on or `=false`.
- **Changes behavior. `Q5_K` and `Q6_K` run natively on Metal and CUDA under `--quant q4k`.** On Metal and CUDA, a `.gguf` loaded with
  `--quant q4k` keeps its `Q5_K` and `Q6_K` projection tensors in their native 256-weight super-block formats instead of widening them to
  `int8` copies (on Metal the LM head stays `int8`; on CUDA the head runs native too). Outputs change because the projections are read
  from their `Q5_K`/`Q6_K` super-blocks rather than re-quantized `int8` rows. On `Phi-3-mini-4k-instruct-q4.gguf`, device weight memory
  drops by 357 MB on Metal and 374.7 MB on CUDA.
- **The `q4k` `.giw` sidecar is written on the first load of every `q4k` `.gguf`.** Loading a `.gguf` at `--quant q4k` (including Phi-3's
  default on CUDA) now writes a `.q4k.<target>.v17.giw` sidecar on first load and maps the sidecar on subsequent loads, storing `Q4_K`
  and native `Q5_K`/`Q6_K` tensors directly in the bundle so the GGUF is not parsed into the Go heap on each start (`--direct-load` or
  `GOINFER_GGUF_DIRECT` skips the sidecar).
- **Metal multi-sequence batched decode flags (`--moe-step`, `--recurrent-step`, `--gemma4-step`).** `--moe-step` (on by default on
  Metal) batches concurrent MoE decode requests and short prompts under 16 tokens into one step (`1.49×` two-client aggregate throughput
  on Huihui-MoE-5B, bit-identical). `--recurrent-step` batches concurrent Qwen3.5-family and Nemotron-H decode requests on per-slot
  recurrent state (`1.58×` on Qwen3.5 0.8B, bit-identical). `--gemma4-step` batches concurrent Gemma 4 dense decode requests
  (`1.38×` on Gemma 4 E2B, bit-identical). In `goinfer-serve`, the two step flags are on when `--kv-sessions` is 2 or more and off at
  one session; `goinfer-chat` leaves them off. Either flag can be set explicitly (`--recurrent-step=false` overrides the default).
- **Paged KV on Metal.** Metal's resident KV cache now uses a 64-position block pool with per-slot block tables and copy-on-write prefix
  sharing (`--kv-share`), bit-identical to contiguous slot storage across all 29 gated families. Decode is within 1% on the 1.5B
  (`0.990`–`1.009×` across depths 128 to 8,000) and the 7B (`0.997`–`1.018×`), and `gemma3-1b` is about 3–4% slower at long context
  (`0.975` / `0.970×` at depth 2,048 and `0.963` / `0.956×` at depth 3,900, accepted by Francis).
- **Internal packages regrouped under `internal/app/`, `internal/guard/`, `internal/diag/`, and `internal/runtime/`.** As part of the
  Tier 2 repository layout move, root-module internal packages moved from `github.com/townsendmerino/goinfer/internal/<pkg>` to four
  subtrees (`package` clauses unchanged):
  - `internal/{serveapp,chatapp,cliutil,fitcmd,decidecmd,pullcmd,inproc,connect,loadflags}` -> `internal/app/<pkg>`
  - `internal/{swapguard,prezerolint,paritykey,movedpaths,servecheck,memgate}` -> `internal/guard/<pkg>`
  - `internal/{hwcensus,hwreport,kernelprint,sb2census,towerid}` -> `internal/diag/<pkg>`
  - `internal/{giw,mem,kvmgr,f16,mamba2,whisper,scheduler,adapter,hybridattn,program,modelload,prequant,diskfree,sampling}` -> `internal/runtime/<pkg>` (`internal/mem/probe` -> `internal/runtime/mem/probe`)
  - Go enforces `internal/` visibility at the `github.com/townsendmerino/goinfer` module root, so external callers outside the repository could not import these paths; in-tree submodules (`backend/cuda`, `backend/metal`, `backend/webgpu`) updated their imports to the new paths.
- **Prefix sharing is on by default (`--kv-share`).** `--kv-share` (`on|off`, default `on`) indexes completed full-attention 64-token
  KV blocks by token-span hash (scoped by model, adapter, and KV precision) so a new conversation that shares a system preamble or prefix
  with another slot reuses those blocks instead of re-prefilling them (by reference with copy on write on paged CUDA and Metal caches, or
  by device-to-device copy on non-paged caches). When `goinfer-serve` listens on a non-loopback address without `--api-key`, `--kv-share`
  is forced off so unauthenticated callers do not share cached prefixes across slots.
- **Metal and CUDA KV precision (`docs/kv-precision-matrix.md`).** On Metal, `--kv f32` is delivered on every family, and `--kv i8`
  is delivered on batched prefill and multi-sequence decode (`--moe-step`, `--recurrent-step`, `--gemma4-step`), Gemma 4 E-models
  included. `--kv auto` stays `f16` on standard families and `f32` on `deepseek_v2` and `deepseek_v3` MLA, which store one compressed
  latent vector per position and refuse explicit `f16` or `i8`. On CUDA, `--kv f16` is delivered on request for the families the
  CUDA policy lists (`llama`, `mistral`, `qwen2`, `qwen3`, `phi3`, the MoE families `qwen2_moe`, `qwen3_moe`, `qwen3_vl_moe`, `mixtral`
  and `gpt-oss`, the sliding-window `gemma2` and `gemma3`, `cohere`, `cohere2`, `qwen2_5_vl`, `qwen3_vl`, the Gated-DeltaNet
  `qwen3_5`, `qwen3_5_moe` and `qwen3_next`, `gemma4` (including the E-models), and MLA `deepseek_v2`, `deepseek_v3` and `kimi_k2`).
  Other families refuse an explicit `f16` at load, among them Mamba-2 hybrids (`nemotron_h`), Olmo Hybrid, `glm4_moe` and `mellum`.
  Every CUDA `--kv i8` load refuses (no int8 KV on CUDA yet). `--kv auto` on CUDA selects `f16` for `llama`, `mistral`, `qwen2`,
  `qwen3`, `phi3`, `qwen2_5_vl`, `qwen3_vl`, `qwen2_moe`, `qwen3_moe`, `qwen3_vl_moe` and `mixtral`; sliding-window, pairwise RoPE,
  hybrid and MLA families stay `f32` under auto.
- **Host KV prefix snapshots (`--kv-host-bytes`) and experimental opt-in CUDA host demotion.** `--kv-host-bytes` (`auto` by default:
  10% of RAM up to 8 GiB; `0` disables it) snapshots a cold long prefill's KV blocks to pinned host memory on CUDA and Metal so a later
  conversation with the same prefix restores them from host RAM instead of re-prefilling. Passing an explicit byte size (such as
  `--kv-host-bytes 1G`) also opts into **experimental** CUDA host demotion (`Options.KVDemote`): when an active conversation borrows an
  idle slot's blocks, the idle slot's KV rows are copied to pinned host memory before release and promoted back to VRAM when that
  conversation returns, bit-identical (off under `auto` and `--kv-share off`).
- **Gemma 4 E-models on Metal at `int4` use a `.ple4` sidecar.** When a Gemma 4 E-model (E2B or E4B) is transcoded to its Metal `int4`
  sidecar (`.int4.ple4.metal.v17.giw`), its per-layer token embedding table (`per_layer_model_projection` / `ple_embed_tokens`) is stored
  at 4-bit instead of 8-bit, and `StreamTranscodeGGUF` streams the transcode one layer at a time so the full GGUF is not held in the Go
  heap. On Gemma 4 E2B on the M1 Pro, the sidecar is 981 MB smaller (`3,649.0 -> 2,668.0 MB`) with 94.25% top-1 agreement (`410/435`
  positions, mean KL `0.03257` nats) against the `int8` per-layer table.
- **Gemma 2 runs resident on Metal and CUDA.** Metal and CUDA now apply `attn_logit_softcapping` in decode, batched prefill, and
  multi-sequence steps, so Gemma 2 (`gemma2`, 2B/9B/27B) runs resident on both GPU backends (and on the CPU under WebGPU, which does not
  implement attention-logit softcapping).
- **Block-drafter speculation on recurrent Qwen3.5 hybrids on CUDA and `--drafter-width`.** `--drafter` on CUDA now admits recurrent
  Qwen3.5 hybrids by checkpointing and restoring the target's `DeltaNet` conv and recurrent state around each verify step (`1.61×`
  decode on Qwen3.5-4B with a DFlash block drafter, `1.32×` on Qwen3.6-35B-A3B under expert caching, greedy bit-identical).
  `--drafter-width` sets the verify width for `--drafter` (default `0`, meaning 8; values below 4 are refused).
- **Paged KV on CUDA.** CUDA's resident KV cache is now a pool of 64-position blocks per layer group (full-attention and sliding-window)
  behind per-slot block tables, bit-identical to contiguous slot storage. Each slot keeps its guaranteed share while one long
  conversation can borrow free and idle blocks across the pool (2.71× the single-conversation context on Qwen2.5-7B on an 8 GB card at
  the default 4 slots). Prefix sharing (`--kv-share`) shares full-group blocks by reference with copy on write instead of copying rows
  between slots, `/v1/models` and the startup banner report the pool (`kv_share`), responses add `usage.prefill_reuse` (`own`, `shared`,
  `host`, `disk`, `promoted_blocks`), and `goinfer-serve check` verifies shared-preamble reuse. Four-client batched decode reads `0.973×`
  against contiguous slots (about 2% slower, accepted by Francis).
- **On CUDA a hybrid model can hold two conversations, and CUDA and Metal save end-of-prompt recurrent checkpoints.** On CUDA, each KV
  slot now allocates its own recurrent state (`DeltaNet` conv and recurrent state, and `Mamba-2` conv and SSM state), so a hybrid model
  with `--kv-sessions 2` or more holds two concurrent conversations warm instead of evicting the other client's state on every turn (on
  Qwen3.5-9B with two alternating clients, follow-up median TTFT drops from `6.93 s` to `0.05 s`, for `+562 MiB` on the card). On both
  CUDA and Metal, a hybrid model also checkpoints its recurrent state at the end of the prompt (and at the generation tail on CUDA), so
  a follow-up turn that strips or edits the assistant's reasoning or reply restores from the checkpoint instead of re-prefilling from
  token 0.
- **Exact token carry (`--carry-ids`, `--ids-key-file`), token-ID logging (`--log-token-ids`), and the fast model alias (`--fast-alias`).**
  `--carry-ids` (on by default) carries signed generated token IDs in `/v1/responses` reasoning items (`encrypted_content`) and
  `/v1/messages` thinking blocks (`signature`) so an agent turn that echoes prior assistant output reuses the exact generated token IDs
  instead of re-tokenizing text; `--ids-key-file` persists the signing key across restarts, and `--log-token-ids` appends per-generation
  JSON lines with prompt length, SHA-256, reuse/slot positions, and generated token IDs for measurement runs. `--fast-alias` (on by
  default) registers `<model>-fast` on the same weights and KV slot with thinking disabled (`chat_template_kwargs.enable_thinking: false`)
  for lightweight agent side requests such as title generation, and `goinfer-serve connect` points Claude Code and opencode's small-model
  settings at it.
- **Olmo 3, Olmo Hybrid and SmolLM3 run resident on WebGPU.** WebGPU now implements post-only norms, whole-vector QK-norm, layers
  without position encoding, and Gated-DeltaNet's widened write gate and its own output-norm epsilon. Each holds against the CPU on tiny
  fixtures at int4, int8 and f32, and at `--kv f16` and `--kv i8`. Olmo's prompts run the per-token path. For Olmo Hybrid, Metal is int4
  only, and WebGPU has been read only on the M1 Pro's adapter (not on Vulkan), with no real-checkpoint reading on WebGPU yet.
- **Every release asset carries a build attestation.** The release workflow attests each attached file (the binaries,
  the model-in-binary builds, the license and notice files) with GitHub's build provenance, signed keyless through
  Sigstore. `gh attestation verify <file> --repo townsendmerino/goinfer` confirms a download was built by this repo's
  release workflow from its tag. `checksums.txt` is unchanged.
- **BREAKING (import-path change) — GPU backend modules moved under `backend/`.** The three GPU backend modules have moved under
  `backend/` (Tier 2 repository layout reorganization), and the WebGPU package clause is now `package webgpu` instead of `package gpu`.
  Any downstream caller that imports a GPU backend or installs its `cmd/serve` or `cmd/chat` binary must change its `go.mod` and import
  paths from the old module path to the new one:
  - `github.com/townsendmerino/goinfer/cuda` (and subpaths such as `cuda/cmd/serve`, `cuda/cmd/chat`) -> `github.com/townsendmerino/goinfer/backend/cuda` (`backend/cuda/cmd/serve`, `backend/cuda/cmd/chat`)
  - `github.com/townsendmerino/goinfer/metal` (and subpaths such as `metal/cmd/serve`, `metal/cmd/chat`) -> `github.com/townsendmerino/goinfer/backend/metal` (`backend/metal/cmd/serve`, `backend/metal/cmd/chat`)
  - `github.com/townsendmerino/goinfer/gpu` (and subpaths such as `gpu/cmd/serve`, `gpu/cmd/chat`) -> `github.com/townsendmerino/goinfer/backend/webgpu` (`backend/webgpu/cmd/serve`, `backend/webgpu/cmd/chat`; `package gpu` -> `package webgpu`)
  - Until the backend modules are tagged at v0.24.0, `demo/agent` still requires `github.com/townsendmerino/goinfer/gpu v0.23.0` (the last published tag); builds inside `go.work` use `backend/webgpu`, and the two-step release tag bumps `demo/agent` to `backend/webgpu v0.24.0`.
- **Gemma 3 on Metal prefills with the split attention kernel.** It is the default at head dim 256, and outputs change. Checked on Gemma 3 1B
  against the CPU at int4: 91.7% top-1 agreement over 96 positions, where the exact kernel it replaces reads 94.8%, and every miss is a
  near-tie. Its speed on Gemma 3 has not been measured; on Gemma 4 E2B it made a 4,096-token prefill 4.61× faster.
- **The plan prices three more things as the backends allocate them.** A Gated DeltaNet layer's small f32 weights count, a Gemma 4
  E-model's KV-shared layers no longer count as owning a cache on the CPU and WebGPU, and Mamba-2 projections held as f32 count as the
  int8 a resident backend uploads. A planned context can move slightly either way on those families.
- **`goinfer fit` and the context plan count a hybrid model's recurrent state.** Gated DeltaNet, Mamba-2, KDA and short-conv layers
  hold a window and a state per KV slot. The plan now prices them on their own line and names them in its reason, so a hybrid's planned
  context can come out slightly lower. A model without such layers plans exactly as before.
- **Metal charges the batched step's scratch on every build, and a recurrent model's slot 0 state in its memory guard.** A dense
  build of two or more KV slots used to build the step's scratch uncharged. It now fits it against the memory guard like every other
  build. Serve's default slot count gives up a slot to leave room for it, where that makes the step fit. A slot count asked for with `--kv-sessions` keeps its
  slots, and a miss then turns the batched step off, with a line saying so, rather than refusing the load. `Model.ResidentNeedBytes`
  counts one slot's recurrent state, so Metal's guard and `Plan` price a one-slot recurrent load the same.
- **Metal frees the batched step's startup probes.** The check that `simd_sum` matches the batched kernels' addition tree left its
  544 KiB of buffers allocated for the life of every resident with a batched step. They are now freed when the check ends.
- **A `--quant q4k` load the fit guard refuses stays refused.** It used to retry with weight streaming, which pages nothing
  at q4k, so the retry loaded the model with no memory bound. The refusal no longer recommends `-stream-weights` for it either.
  This reaches `-direct-load`, and platforms with no default sidecar; the default sidecar route does not take that retry.
- **`pull` refuses a download that will not fit, before fetching anything.** It compares what is left to fetch (a
  resumed download counts only its tail) with the disk's free space and names both, instead of failing partway through
  a multi-gigabyte file. Where free space cannot be read, the pull proceeds.
- **Olmo Hybrid runs resident on CUDA and Metal (`int4` only on Metal).** CUDA's and Metal's Gated DeltaNet kernels now apply
  Olmo Hybrid's `linear_allow_neg_eigval` (the write gate widened to `[0, 2)`) and its own output-norm epsilon (`1e-5` beside a
  `1e-6` layer norm), gated against the CPU on `olmo_hybrid-tiny` and the real 7B checkpoint on CUDA. Metal runs Olmo Hybrid at
  `int4` only (an `int8int8` or `int8` load declines to the CPU), and WebGPU has been read only on the M1 Pro's adapter.
- **Nemotron-H 4B Instruct renders its own chat template.** `serve` and `chat` now write its turn markers and stop at
  `<SPECIAL_11>`, byte for byte with HuggingFace's render, instead of a raw prompt whose reply ran on past the answer.
  Nemotron-Nano-9B-v2 has a different template and still renders raw.
- **Weight streaming is refused at a quant it cannot page.** Weight paging reads only int8 and int4 weights. At `--quant f32`
  a `.gguf` the fit guard refuses stays refused rather than retrying, and an explicit `-stream-weights` is refused by name, as at
  q4k. A tight or refused load at those quants is told what can help instead (a smaller model, `--quant int4`, a smaller `-ctx`).
- **An f32 `.giw` loads its weight matrices from the mapping, as every other quant does.** They were copied onto the heap, in
  memory the fit guard treats as file-backed and so did not price. New bundles use a new encoding, and an older f32 sidecar is
  rebuilt on its next load, once. An older f32 `.giw` you named yourself is refused, by a load and by `goinfer fit`, naming the `cmd/prequant` command that rebuilds it. Output is bit-identical.
  `-stream-weights` on a `.giw` whose weights no pager reads is refused by name.
- **Per-turn `timings` on every response, and a `cost` report on request (experimental).** Chat completions,
  completions, responses, messages, batches and jobs carry a `timings` object beside `usage`: `queue_wait_ms`,
  `prefill_ms`, `decode_ms` and `ttft_ms`, read at the server's stage boundaries, each absent rather than 0 when its
  boundary was not crossed. A stream carries it in its final usage event. A request body with `"goinfer": {"cost": true}`
  also gets `cost`, the turn's per-phase and per-operation counts (calls, bytes, kernel launches, syncs, allocations,
  time), counted on the CPU and on CUDA's resident `Generate` (with `--max-concurrent 1`; the default MC3 is not counted);
  other paths answer `cost: {}`. Both are vendor extensions,
  experimental until v1.0 (`docs/server.md`, "Per-turn timings and cost").
- **Whisper's audio encoder runs as a program** (SB9 step M, no change in output). The Whisper encoder, which Voxtral
  shares, now runs each layer by walking one description of its operations (`audio.WhisperProgram`, on the vision
  tower's program type), on the CPU and on CUDA. Every tower output is bit-identical to its golden, and a defect planted
  in the program turns exactly the Whisper and Voxtral cases red.
- **SigLIP's vision block is one program on every backend** (SB9 step M, no change in output). The CPU, CUDA and WebGPU
  SigLIP towers, and SigLIP2 NaFlex on the CPU, now run each block by walking one description of its operations
  (`vision.SiglipProgram`) instead of a loop of their own. Every tower output is bit-identical to its golden, and a defect
  planted in the program turns the SigLIP towers red on each of those backends.
- **Qwen3-ASR's encoder layer is a program** (SB9 step M, no change in output). The Qwen3-ASR encoder runs each layer by
  walking one description of its operations (`audio.QwenASRProgram`) on the CPU, its only backend, with the exact (erf)
  GELU Whisper's program added. The CPU tower golden is unchanged, and each defect planted in the program turns exactly
  the Qwen3-ASR case red.
- **Qwen2.5-VL's vision block is a program too** (SB9 step M, no change in output). On the CPU, CUDA and WebGPU, the
  Qwen2.5-VL tower now runs each block by walking one description of its operations (`vision.Qwen25Program`). Each block
  still attends over its own windows or, in the full-attention blocks, over the whole frame. Every tower output is
  bit-identical to its golden, and a defect planted in the program turns exactly the Qwen2.5-VL cases red.
- **Pixtral's vision block is a program too** (SB9 step M, no change in output). The Pixtral tower runs each block by
  walking one description of its operations (`vision.PixtralProgram`) on the CPU, its only backend. The CPU tower golden
  is unchanged, and each defect planted in the program turns exactly the Pixtral case red.
- **SB9 step M block 1 on Metal (`metal`, `docs/tasks/task-subsystems-2026-10.md` §8)**: Metal's SigLIP tower walks
  `vision.SiglipProgram` (`gridVAccel.walkBlock`, through the tower's existing LayerNorm, linear, attention and GELU-tanh
  operations) in place of the grid towers' shared block loop, which keeps Qwen3, GLM-OCR and Qwen2.5-VL
  (`gridVAccel.loopBlock`). The Metal tower golden is unchanged, and `TestTowerGolden_metal` now runs
  `towerid.CheckProgramPlants`: each of the three program plants turns the `siglip` cases red on Metal (its golden has no
  `siglip2-naflex` case). `CheckProgramPlants` now fails a golden with no case of a family that walks the program, and
  `walkBlock` refuses an op routed to registers its operation does not use or whose widths do not match its weight.
- **Qwen2.5-VL's vision block is a program on Metal too** (SB9 step M block 4, no change in output). Metal's Qwen2.5-VL
  tower walks `vision.Qwen25Program` through `gridVAccel.walkBlock`, and the last hand-ordered grid block loop on Metal is
  gone. The Metal tower golden is unchanged, and each defect planted in the program turns exactly the Qwen2.5-VL cases
  red on Metal.
- **SB9 step M block 2 on Metal (`metal`, `docs/tasks/task-subsystems-2026-10.md` §8)**: Metal's Qwen3-VL (with DeepStack)
  and GLM-OCR towers walk `vision.Qwen3Program` and `vision.GlmOcrProgram` through `gridVAccel.walkBlock`, which gains the
  RMSNorm form, the per-head norm, the fused qkv (the three split linears), RoPE and the SiLU product. The shared block
  loop keeps Qwen2.5-VL alone. The Metal tower golden is unchanged, and all four program plants turn exactly each
  program's families red on Metal.
  `walkBlock` calls the shared `vision.TowerOp.CheckRegs` before every op, as the other walkers do.
- **The Qwen3-VL and GLM-OCR vision blocks are programs too** (SB9 step M, no change in output). On the CPU, CUDA and WebGPU,
  these towers now run each block by walking one description of its operations (`vision.Qwen3Program`,
  `vision.GlmOcrProgram`), as SigLIP's already did. All three CPU towers share one walker. Every tower output is
  bit-identical to its golden, and a defect planted in one program turns exactly that program's towers red.
- **SB9 step M block 3, Gemma 4 vision (`internal/vision`, `metal`, `docs/tasks/task-subsystems-2026-10.md` §8)**:
  `vision.Gemma4Program` describes Gemma 4 vision's sandwich-norm block, and the CPU tower (`Gemma4Encoder.Forward`)
  and the Metal tower (`g4vAccel.Hidden`) walk it in place of their own layer loops. The vocabulary gains the residual
  add, the GELU-tanh product, axial RoPE, the unscaled RMSNorm form and the post-attention and post-MLP norm weights,
  and the CPU walker applies a tower's linear clamps (Gemma 4's ClippableLinear). The CPU and Metal tower goldens are
  unchanged, and the four program plants turn exactly `gemma4-vision` red on both. CUDA and WebGPU walk it next
  (nobara-mm01).
- **Gemma 4's vision block runs as a program on CUDA and WebGPU too** (SB9 step M, no change in output). The CUDA and
  WebGPU Gemma 4 vision towers now walk `vision.Gemma4Program` each block, as the CPU and Metal do. Every tower output
  is bit-identical to its golden, and a defect planted in the program turns exactly the Gemma 4 vision cases red.
- **Gemma 4 audio's conformer block is a program** (SB9 step M shape 4, no change in output). The CPU and Metal Gemma 4
  audio towers walk one description of the conformer block (`audio.Gemma4AudioProgram`): the two half-step
  feed-forwards, local attention with relative-position keys and a softcap, and the GLU and depthwise-conv module. The
  tower program vocabulary gains SiLU, the GLU, the causal depthwise conv, local attention, the scaled residual add and a
  2·hidden register. Both towers' goldens are unchanged, and each defect planted in the program turns exactly the Gemma 4
  audio cases red on the CPU and on Metal.
- **CUDA's int8 SigLIP tower: exact attention fixed, and the tower walks SigLIP's program** (SB9 step M). The int8 tower
  (`-vision-quant int8`, or the fallback when the float32 tower does not attach) failed to launch its exact attention
  kernel. That path is taken for any SigLIP whose head_dim is not 72, and under `GOINFER_CUDA_VISION_ATTN=exact`; it now
  runs. The tower now walks `vision.SiglipProgram` like every other SigLIP tower. Gemma 3's output is bit-identical on
  every attention arm, and the tower has a golden of its own on CUDA.
- **`internal/audio` may import `internal/vision`** (SB13, Francis 2026-10-29). `towers-standalone` in
  `internal/layout/imports.json` gains its one exception, so the audio towers can walk the tower program type. A rule's
  new `allow_goinfer` field names the exception exactly. `TestLayout_towersStandalone` holds every other goinfer
  import from either tower forbidden.
- **SB1 step 1, Metal batch 7 (`internal/mamba2`, `metal/kernels`, `docs/tasks/task-subsystems-2026-10.md` §8)**: the
  Mamba-2 mixer between its projections (causal conv, selective scan, grouped gated RMSNorm) moves out of `decoder` into
  `internal/mamba2`, with `decoder`'s `mamba2Step` calling `mamba2.Mix` so there is a single implementation (`decoder`
  bit-identical on its Mamba-2, Granite and Nemotron tests and on hashed tiny-fixture logits). `TestMambaGNorm_groups` and
  `TestActQuant_relu2` move to `metal/kernels`; the two Mamba chain tests stay in `metal`, which still loads the fixtures
  through `decoder` for their inputs.
- **`engine.Scripted` moves to `engine/enginetest`** (SB7b), the Go convention for fakes (as `net/http/httptest`).
  Its behavior is unchanged. The package is Experimental; nothing a client sees changes.
- **`engine.Engine.Start` returns one `*engine.Stream`** (SB7b), with `Tokens()`, `Report()` and `Close()`, in place
  of a channel and two functions. `Report()` is nil-safe and `Close()` runs once however often it is called.
  `NewStream` and `GenerationStream` (over a `*decoder.Generation`) build one; `ReportOf` and `Reporter` are gone.
  The package is Experimental; nothing a client sees changes.
- **The `engine` package exports less** (SB7b). `engine.Model`, `BlockDrafter` and the helpers `HandleOf`,
  `DrafterOf`, `Call`, `IsNil`, `AsDecoder`, `ReportNow` and `LogprobsOf` are gone: the serving shell's model handle is
  internal again. `Decoder.Model` is a `*decoder.Model` and `Decoder.Drafter` a `*decoder.BlockSpec`, and `engine`'s
  copies of `SampleInfo`, `TokenLogprob` and `KVScope` give way to `decoder`'s (`Report.Logprobs`, `Request.Scope`).
  The package is Experimental; nothing a client sees changes.
- **`engine.Decoder` is now `engine.Local`** (SB7b), with its fields `Spec` → `Speculative` and `Adapter` →
  `AdapterBound`, and `engine.Request.PlainConstrained` is now `NoSpeculation`, so each name says what it does. The
  behavior is unchanged. The package is Experimental; nothing a client sees changes.
- **Image and audio turns run through `engine.Engine`** (SB7b). `engine.Request.Media` carries an image or audio
  input (`engine.Media`: its `MediaKind`, the placeholder spans, the lazy features and Qwen's grid arguments), and
  `engine.Local` starts it on the decoder generator its kind names. `engine.Report` gains the image-prefill fields
  `ImgPrefillResident`, `ImgPrefillDecline` and `DecodeResident`. The serving shell's vision and audio routes start
  on the engine instead of calling the model, so a fake engine can serve them. No behavior changes.
- **`TestNemotronResidentCUDA_tier1` defaults `NEMOTRON_TIER1` to `"4b"` when unset, so `gate gpu` runs the 4B whole-model
  tier-1 cell without an extra environment variable.** When `NEMOTRON_TIER1` is unset and the Qwen2.5-Coder 1.5B control or
  Nemotron-H-4B-Instruct-128K checkpoint is absent on disk, the test skips naming the checkpoint path so `gate gpu` grades
  the `nemotron-h` heavy group as a named all-skip group and the 2c skip census lists it. Setting `NEMOTRON_TIER1`
  explicitly (`4b`, `9bslice`, `9b`) still fails with `VOID` when a requested checkpoint is missing or when a token names
  an unknown cell. Approved by Francis on 2026-10-29.
- **Closing a model with an int8 SigLIP image tower on CUDA now releases the tower's device** (SB12). Before, closing the
  encoder freed the tower's buffers but left its compiled kernels, stream and CUDA context open, both on a normal close and
  when the tower failed to set up. A server that loads and unloads such a model no longer holds them after each unload.
- **Per-tower goldens for WebGPU on macOS** (SB9, tests only). The WebGPU backend's 15 tower cases on an Apple M1 Pro are now
  compared bit for bit with a committed golden. On CI, whose runners have a virtual GPU with no golden of its own, a
  different adapter skips with a named reason; on any real machine it still fails until the golden is re-recorded.
- **Per-tower goldens on Metal and the darwin CPU** (SB9, step S, tests only). The Metal backend's 17 tower cases (7
  families) and the arm64 CPU's 22 are now compared bit for bit with committed goldens on their fixed inputs. The Metal
  golden names the GPU and the macOS build, since Metal's compiler and driver ship with the OS, and a golden from another
  build fails until it is deliberately re-recorded. A planted one-ulp change in any tower turns exactly that tower red. On
  the M1 Pro every Metal tower agrees with the CPU at cosine 0.99999997 or better. No tower's output changed.
- **The CUDA test suite names any device a test leaves open** (SB12, tests only). Every device a CUDA test creates is
  counted until it is released. The VRAM ledger test fails at its start, naming the open devices, when an earlier test
  left one open, because an open device shares its small-buffer pool with later ones and makes the measured memory read
  short. The suite fails at the end on any device never released. Seven tests that leaked a device now release it.
- **Metal cost counters attribute the first counted token** (SB11, tests only). Counting one token after uncounted decode
  now attributes every dispatch to its pipeline. Before, the buffer the previous token had already encoded was reported as
  unattributed. Nothing extra is recorded while counting is off, and decode outputs are unchanged.
- **Metal cost counters count at the commit** (SB11, tests only). The device now counts a command buffer's dispatches
  when the buffer is committed, so a token that commits a buffer encoded before counting began reports those dispatches as
  unattributed instead of missing them. A buffer allocated and released within a token is still counted as one allocation.
  Decode outputs are unchanged.
- **Cost counters on Metal** (SB11, tests only; nothing new on the wire). The Metal device now counts every dispatch encoded,
  command buffer committed and host wait, and a counted token attributes each dispatch to the pipeline that ran it, with its
  allocations from the memory ledger. On llama-tiny a decode token is 46 dispatches over 11 pipelines, one command buffer and
  one wait, with no allocation, checked exactly against a committed golden; a planted extra command buffer turns it red.
  Logits are unchanged with the counters on.
- **SB1 step 1, Metal batch 6 (`internal/program`, `metal/kernels`, `docs/tasks/task-subsystems-2026-10.md` §8 and §9)**:
  the Gated DeltaNet and Qwen 3.5 query/gate CPU reference functions (`GatedDeltaNetStep`, `DeltaNetCore`,
  `DeltaNetRecurrence`, `L2NormScaledInto`, `L2NormScaled`, `NegExpAFromLog`, `SetDeltaCapHook`, `SplitQGate`,
  `QGateContext`) move out of `decoder` into `internal/program`, with `decoder` and `decoder/testhooks.go` calling
  `internal/program` so there is a single implementation (`decoder` bit-identical across its DeltaNet and Qwen 3.5 parity
  tests). `metal/deltanet_test.go` and `metal/qgate_kernels_test.go` move to `metal/kernels` against `internal/program`,
  dropping their `decoder` import and `goinfer_testhooks` tag (5 PASS before and after; `metal` ratchet direct 245 → 243,
  reach 330 → 328).
- **`internal/hybridattn` (`internal/hybridattn/deltanet.go`, `decoder`, `metal/kernels`, `internal/layout/imports.json`, `docs/ARCHITECTURE.md`)**:
  Renamed `internal/program` to `internal/hybridattn` (`package hybridattn`) for the shared Gated DeltaNet and Qwen 3.5 q-gate operations used by `decoder` and the kernel tests, reserving `internal/program` for the §9 operation-list package.
- **`decoder`, `internal/hybridattn` (fix #418 regression)**: `gatedDeltaNetStep` now always passes its `proj` callback
  (`st.hq.prepare` / `matvecWMPre` / `matvecWM`) instead of guarding it on `be != nil`, restoring CPU projections when
  `be == nil` on quantized (`int8`, `int4`, `q4k`) or 16-bit (`bf16`, `f16`) `WeightMat`s. `GatedDeltaNetStep`'s nil-`proj`
  fallback now checks `wm.F32()`'s boolean and panics with a clear message when handed a non-`f32` `WeightMat` rather than
  computing on a nil slice (`TestGatedDeltaNetStep_nilBackendNonF32`).
- **`engine.Decoder` treats a typed-nil block drafter as none** (SB7b), as `engine.Call` treats a typed-nil model.
- **`serve`'s text generation runs through `engine.Engine`** (SB7b). The shell builds an `engine.Request` and starts
  it on the model's engine. No behavior changes: the wire census reproduces byte for byte.
- **`engine.Scripted`, a fake engine** (SB7b). It streams fixed token ids within each request's budget and keeps no
  report, so a serving shell can be tested with no model. `serve`'s own scripted test seam now uses it.
- **New package `engine` (Experimental)** (SB7b). It holds what the serving shell asks of a model: the `Engine`
  interface, its `Request` and `Report`, the `Model` handle and the block drafter, plus small helpers. `serve` uses its
  types; nothing a client sees changes.
- **`engine.Decoder`, the engine a loaded model generates on** (SB7b). It covers the GPU-resident paths and the CPU
  session path with its speculative variants, and it moves out of `serve` into the `engine` package behind a
  `SessionPool` the caller keeps. No behavior changes: the wire census reproduces byte for byte.
- **Two CUDA tests no longer leave their device open, which had made `TestLedger_closesAgainstDevice` fail in full-package
  runs.** CUDA packs small buffers into a pool shared by every device in the process. `TestKernelLocalMemoryCensus` and
  the tests built on `actGroupHarness` never released their device, so a later model's small buffers landed in pages
  already counted, and its measured device memory read below the ledger's charge (4,194,304 against 4,479,240 bytes on
  llama-tiny). Both now release what they create, and the ledger test passes in the gate's order with its exact bound
  unchanged. New: `TestSmallAllocPool_sharedAcrossDevices` records the pool sharing.
- **CUDA MoE prefill parity on the real 26B is green again** (tests only). `TestPrefillMoE_real26B` compared the batched
  prefill, which is W4A8, with a sequential leg that decoded on float activations, the Gemma 4 MoE default. The two are
  different arithmetics by design, so every logit differed. The shared parity helper now selects the W4A8 decode itself.
  On the real Gemma-4-26B the batched prefill is bit-identical to the sequential W4A8 path (0 of 262,144 logits differ).
- **`TestAttnFusedTile_defaultBitIdenticalWholeModel` derives its expected chunk count from `prefillPassRows()`** (tests
  only). It divided the prompt length by a literal `512` from before KS-B8 widened the default CUDA prefill pass to up to
  `2048` rows when scratch fits. On Qwen2.5-Coder-1.5B (`2048`-row pass, 28 layers) the default path launches the 128-row
  tile 28 times at `M = 1300` (1 chunk) and 56 times at `M = 3900` (2 chunks), with 0 of 151,936 logits differing from the
  forced 64x64 path.
- **`TestBuildDemand_matchesDecoderDefault` holds CUDA's rounding report to 0 only where that is the true figure.** It
  compared every checkpoint in `testdata`, so a real model placed there by the night gate (llama3.2-1b, qwen2.5-0.5b and
  six more), whose buffers are far over the 2 MiB quantum, failed it although CUDA prices it correctly. It now compares the
  checkpoints whose every weight is under the quantum (the committed fixtures, as before) and logs the rest. Pricing is
  unchanged.
- **Three more Metal kernel tests run without the decoder** (SB1, metal batch 5). `moe_test.go`, `profile_test.go` and
  `sa_qv_fusion_test.go` moved from package `metal` to `metal/kernels`, whose tests do not build `decoder`, so a decoder
  edit no longer rebuilds them; the layout ratchet's metal figure falls from 333 to 330. No test or kernel changed.
- **`gate gpu` fails the WebGPU group when its adapter probe never answers.** A probe that fails to build, crashes, or
  exits non-zero before reporting now counts as a failure of the WebGPU group, and the gate's verdict goes red. Before,
  the gate read it as "no WebGPU adapter" and skipped the group, which let a broken `-tags gpu` test build pass for
  missing hardware. Set `GOINFER_GATE_SKIP_WEBGPU` to skip the group on purpose. A probe that runs and finds no adapter
  still skips the group as before. This is a verdict change, approved by Francis on 2026-10-28.
- **A census of what `serve` sends a client** (SB7). `TestWireCensus` replays 38 requests through the in-process server
  and checks each response's status, headers and body byte for byte against goldens, SSE streams included. The requests
  cover chat, completions, responses, messages, tool calls, errors and a mid-stream cancel. A layout test holds
  `internal/serveapp`'s test files that import `decoder` at 40, to fall as the shell moves onto a fake engine. No
  behavior changes.
- **`scripts/touched.py` runs every package's tests every time again** (`-count=1`). The test-cache classification that let
  Go replay 14 packages' results is removed: it saved about 9 s on a 133 s re-run, and each review round found a new way a
  hidden input could slip past it and replay a stale pass.
- **A census of today's scheduling decisions** (SB6). `TestSchedCensus_admission` replays 11 request traces on a virtual
  clock through `serve`'s admission (turn order, the `-max-queue` bound, cancellation, halts, `-max-concurrent`), and
  `TestSchedCensus_placement` replays 10 conversation traces through the KV session LRU (reuse, eviction, KV sharing,
  tiered demotion), against goldens. No behavior changes.
- **`serve`'s `-max-queue` bound and admission order moved to `internal/scheduler`** (SB6, M2). This covers claiming a queue slot,
  waiting for a turn, re-checking for a halt once the turn is granted, and giving both back. No behavior changes: the
  scheduling census reproduces byte for byte.
- **`internal/scheduler` is documented as a subsystem** (SB6). It gets a `doc.go` contract whose invariants each name their
  test, design notes in `docs/code-notes/internal-scheduler.md`, and a place in `docs/ARCHITECTURE.md`'s request path and
  package table.
- **Per-tower goldens** (SB9, step S, tests only). Every image and audio tower's output on its fixed inputs is now compared
  bit for bit with a committed golden on the CPU, CUDA and WebGPU. Each golden names what its bits depend on (the CPU's
  kernel set, the GPU and its driver, the WebGPU adapter), and a device golden from another driver fails until it is
  deliberately re-recorded. A planted one-ulp change in any tower turns exactly that tower red. On nobara every GPU tower
  agrees with the CPU at cosine 1.0. No tower's output changed.
- **Metal's pre-allocation decisions are censused** (`metal/sb2_census_test.go`). On every tiny fixture and option cell the
  decoder admits, and on each recorded M1 Pro profile, the census holds the answer of the feature check, the explicit-context
  cap, the fit choice and the memory guard to a golden. A change to what Metal admits or how much context it picks now goes
  red in the change that makes it.
- **Cost counters on WebGPU** (SB11, step 3). The `Context` counts the dispatches its decode runners record, the command
  buffers they submit and their blocking polls (always on, a few atomic adds a token). When a counter is attached, a
  runner records each submitted dispatch against its pipeline, and the token's waits, submits, new leases and wall time
  against the phase. Off, the cost is at most 0.1442% of a WebGPU decode token (measured). Nothing new is sent by the
  server.
- **Cost counters on CUDA** (SB11, step 2). The device counts its kernel launches and host waits (one atomic add each, always
  on), and the resident decode, when a counter is attached, records each launch against its kernel, a token's waits as
  `sync` and its new leases as `alloc`, and the token's wall time as the phase's. Bytes and time per kernel are listed
  unmeasured, since a launch is asynchronous.
  Off, the cost is at most 0.0847% of a CUDA decode token (measured). Nothing new is sent by the server.
- **Cost counters on the CPU** (SB11, step 1). `internal/cost` is the schema: per phase (prefill, decode) and per operation,
  calls, bytes read and written, launches, syncs, allocations and time, with X1's phase names and a field a backend does not
  count listed as unmeasured rather than reported as 0. The CPU's program walkers count each operation when a stream carries a
  counter. Off, the hook is a nil check (at most 0.0035% of a CPU decode token, measured). Nothing new is sent by the server.
- **The plain decode loop runs over a target of hooks** (SB5). `generateInto`'s loop is now `plainDecodeLoop`, which a
  scripted fake drives as well as the CPU, CUDA and WebGPU paths, so its contract is checked on every push without a
  model: the stop id, the processor and its gate, logprobs, the cancel and KV-pool exits, and the commit callback. No
  token stream changed: llama-tiny's 35 CUDA and 32 WebGPU decode streams, one per fast path, are byte for byte what
  they were.
- **The serving shell holds each loaded model through a handle interface** (SB7, H1), and its liveness and unload tests run
  on a fake model. Four more `internal/serveapp` test files no longer import `decoder`, so the count is now 33. No
  behavior changes: the wire and scheduling censuses reproduce byte for byte.
- **The Metal ledger cell reconciles the ledger itself** (MM3c, tests only; corrects the earlier per-buffer check, which
  compared the device with Metal's allocation size rather than with what the ledger recorded). Every buffer allocation and
  release is now traced. The ledger's own record, by line and tier, must equal the live buffers' charges. Each large buffer
  must match the device to the byte. Everything the device counts must be accounted for by traced allocations and frees.
  Plants for a ledger over-charge, a ledger under-charge and a buffer allocated around the constructors each fail the cell.
- **The Metal ledger cell reconciles every large buffer to the byte** (MM3c, tests only; Francis's decision of
  2026-10-27). Its baseline is read at the resident's device creation again. In this cell only, a test hook reads
  Metal's allocated-memory count around each buffer allocation. Every buffer of 16 KB or more must move it by exactly
  its ledger charge. Smaller buffers, which Metal counts by shared chunk, are measured and reported. This replaces the
  earlier baseline move, which had let up to 1.6 MB of over-charging pass. A planted 4 KB over-charge on one large buffer
  must fail the cell. Production allocation is unchanged.
- **The Metal ledger cell reads its baseline before the load** (MM3c, tests only). Metal counts small buffers by the
  shared chunk it packs them into. The cell read its baseline after a chunk was already open, so 3,692 B of llama-tiny's
  small buffers were charged by the ledger but never counted by the device, and the cell failed. The ledger charges what
  Metal allocated (`allocatedSize` equals the length on every buffer). The band is unchanged, and the cell passes on an
  M1 Pro. A diagnostic probe of small-buffer counting and a per-buffer padding log come with it.
- **The CUDA ledger test reads its own process's device memory** (MM3, tests only). `TestLedger_closesAgainstDevice` measured
  the device's free VRAM, which moves when another package's device tests allocate beside it. The CUDA device suite runs
  them side by side, and so it read the test red. The test now grades on the driver's per-process figure. Its bounds are
  unchanged.
- **`serve`'s admission and KV session placement moved to `internal/scheduler`** (SB6, M1). This covers the FIFO turn granter
  and the choices of which resident session a prompt extends, which session donates rows by copy, and which is evicted.
  `internal/scheduler` imports only the standard library, a rule the layout test enforces. No behavior changes: the
  scheduling census reproduces byte for byte.
- **The serving shell keeps image spans as its own type** (SB7), converting them once at the vision generators;
  `internal/serveapp` test files importing `decoder` are now 31. No behavior changes.
- **`serve`'s generation goes through an engine seam** (SB7, E1). The token stream comes from an engine: the decoder, with
  its resident, speculative and session paths, or the scripted seam that tests use. It is no longer chosen inline in the
  shared generation path. No behavior changes: the wire census reproduces byte for byte.
- **The serving shell carries a request's sampling as `internal/sampling`'s type** (SB7, E3), converting it only where it
  calls the decoder. No behavior changes: the wire census reproduces byte for byte.
- **The serving shell reads a generation's account through its own report type** (SB7, E2), not the decoder's
  `Generation`. One more `internal/serveapp` test file no longer imports `decoder`. No behavior changes: the wire
  census reproduces byte for byte.
- **The serving shell tolerates an engine with no report function** (SB7), and the block drafter is an interface, so
  `internal/serveapp` test files importing `decoder` are now 32. No behavior changes.
- **The serving shell's engine interface names no decoder type** (SB7, E3b). A generation's logprobs reach the shell as
  `internal/sampling`'s type. The wire census gains a logprobs case with an alternative. No behavior changes.
- **The serving shell keeps a request's KV sharing scope as its own type** (SB7, E4). Two more `internal/serveapp`
  test files no longer import `decoder`, so the count is now 37. No behavior changes.
- **CI: a PR's decoder tail no longer waits on the decision census, and a test summary no longer reports a second error.**
  MM1's two census tests run in their own -race steps in `test-decoder-a` and `test-decoder-d`, so `test-decoder-tail`
  takes about 8 minutes again instead of 19 to 24 (#325). Every `go test` summary step now runs only when its test step
  ran, so a failed earlier step reads as one error instead of two. No test was dropped and no required check renamed.
- **Sampled n-gram speculation is checked lossless in distribution** (SB5). On a fake model, `decoder`'s
  `TestNgramSpecLoop_sampledIsLosslessOnTheFake` compares 30,000 seeded speculative runs against plain sampling's
  distribution, computed exactly. It holds the total variation under 0.03, both when drafts are accepted and when they
  are rejected. No token stream changes.
- **`gate quick -replay` and `gate identity -replay` refuse a record that has lost what its run had** (SB12, Gemini's
  review of #373). A quick test job with no stream and no error, an identity dump whose logits file is missing or of the
  wrong size, and a dump present at the run but gone from the record each exit 2 instead of grading. A live identity run
  now reads a corrupt logits file as no result rather than as identical. A `-full` quick run's record line is replayed.
- **Engine policies get a `Forward` interface, a scripted fake model and a census of their token streams** (SB5).
  `decoder`'s `TestPolicyStreams_census` holds 38 token streams of greedy, n-gram, draft-model, grammar, session and
  sampled decoding on tiny fixtures, each exact policy's stream equal to plain decoding's. Grammar-constrained,
  draft-model and n-gram speculation and the session reuse policy each run as one function, shown exact on a fake model
  whose logits are scripted from the token history (every depth of rejection, argmax-only verifies, a context cap, ring
  and recurrent KV caches). No token stream changes.
- **`gate parity -replay` uses the gate lists the sweep ran with** (SB12, Gemini's review). A parity run record now
  carries `neverConfirmed`, `assetNeverBuilt` and `realckptNotRequired` as they were, so editing those lists does not
  change an old record's verdict. Each cell's counts are printed from its stream, and the summary-record line from the
  record. `gate quick -replay` keeps wall-clock times only, and grades a job that failed before it ran by its error.
- **`gate gpu`'s verdict is a pure function of its tally, and its record holds that tally by name** (SB12, step 7).
  `gradeGPU` (`cmd/gate/grade_gpu.go`) decides NO_GATE, VACUOUS, EMPTY, FAIL, INCONCLUSIVE or PASS from the check groups'
  tally and the host, dirty lines and time the runner gathers first. Each `docs/measurements/gpu-gate` record now also
  holds the groups' names, the vacuous and empty cells and the skip notes, so it can be regraded in full. No verdict
  changes.
- **`gate identity` writes a run record, and `gate identity -replay FILE` regrades a run made with `-keep`** (SB12,
  step 6). `identity_run.json` in the run directory holds what identity printed before its verdict, every cell, and
  the times, host, HEAD and date its report reads. A replay judges each cell again from the kept dumps and prints
  exactly what the run printed. The run records of `census`, `heavy`, `parity` and `quick` now refuse a cell with no
  stream, or a stream that cannot be read, instead of grading it as empty. No verdict changes.
- **`gate quick` writes a run record, and `gate quick -replay FILE` regrades it** (SB12, step 5). `quick_run.json` in
  the run directory holds what quick printed before its verdict, each job's stream or lint output and exit code, the
  hidden failures' log tails, and the run's start and end. The verdict is computed by `gradeQuick`
  (`cmd/gate/grade_quick.go`), and a replay prints exactly what the run printed. No verdict changes.
- **`gate heavy -stream` refuses (exit 2) and names `gate heavy -replay FILE`** (SB12; Francis's decision of
  2026-10-27). A bare `go test -json` stream has no cell exit codes or durations, so it cannot reproduce a heavy run's
  verdict, and before this change it reported RED with nothing counted. Grade a run's record with `-replay`.
  `gate census -stream` is unchanged.
- **SB12's grader goldens check more** (Gemini's review of SB12 step 1). A planted case exercises every verdict of the
  `.giw` byte-identity judge, including a nondeterministic second transcode. A golden case fails when a git lookup it
  recorded is no longer asked for. The census of where each gate decides now also catches a reversed comparison, a
  duplicate row, and a named function that does not exist.
- **`gate parity` writes a run record, and `gate parity -replay FILE` regrades it** (SB12, step 4). The record carries
  the cells' streams and everything else the verdict reads: the checkset after `GATE_RUN`, each gate's ledger class,
  the ledger reconcile text, an `EMIT_MANIFEST` merge's result, and what the sweep printed before the verdict. The
  verdict is computed by `gradeParity` (`cmd/gate/grade_parity.go`), and a replay prints exactly what the sweep printed.
  No verdict changes.
- **A release refuses an untagged aikit** (AX6). `go run ./cmd/gate release vX.Y.Z` now reports its module-pins row
  OWED when any module requires an aikit pseudo-version (with or without build metadata such as `+incompatible`),
  naming each module and version. Between weekly aikit tags `main` may require one; a goinfer
  release still requires a tagged aikit (owner decision SD3, RELEASING.md).
- **`gate census` and `gate heavy` write a run record, and `-replay FILE` regrades it** (SB12, step 3). Each run leaves
  `gate_<name>_run.json` beside its streams in `-logdir`: the gate's policy, the provenance, and each cell's exit code,
  duration and stream. `-replay` prints and exits exactly as the run did (shown byte for byte on mbp2). The grading
  (`gradeTallyRun`, `reportCensus`, `reportTally`) lives in `grade_*.go` files that read no machine state. No verdict
  changes.
- **Four more backend kernel tests no longer re-run on a decoder change** (SB1). `TestGemvRN_bitIdentical` and
  `TestGemvRNBandwidth` move to `cuda/kernels`. `TestMoEExpertGEMV_indexing`, `TestMoERoute_parity`,
  `TestMoERoute_pastOldCap` and `TestGumbelDeviceAgreesWithHost` move to `gpu/internal/kernels`. The Gumbel test now calls
  `internal/sampling`'s reference directly instead of through decoder's test wrapper, so it is held to the same code. The
  tests themselves are unchanged. These were the last cuda and gpu kernel tests that could move without moving production
  code first.
- **The record-reading gates decide in pure graders** (SB12, step 2). The deciding functions of `gate release`'s gpu,
  parity, quick-full and CI rows, of `gate gpu-records` and of `gate identity -giw bytes` moved unchanged into
  `cmd/gate/grade_records.go`. `TestGraders_arePure` holds every `grade_*.go` file to no exec, environment, clock or file
  access and no call outside a grader file. No verdict changes; every golden reproduces.
- **Replies are read through `internal/codec` too** (SB8, C3). Splitting a reply into reasoning and answer, settling a
  finished turn's tool calls (the inline parse, a gpt-oss router's calls, and a call read from the reasoning of a turn
  with no answer) and reconciling streamed prose moved from `goinfer-serve` into the codec; `goinfer-serve` and
  `goinfer-chat` call it. No reply is read differently: the census's reply and parse tables hold it, run through the codec.
- **`fit` and `serve check` now judge resident eligibility the way the load does.** `Model.Plan` used to judge eligibility from the
  architecture alone. It now asks the load's own admission, with the model's own options. Plan's answer changes in five cases:
  - Nemotron 3 Nano is now planned resident on webgpu. Plan used to call it "not eligible", although the load builds it there.
  - A dense Nemotron-H at int8 or f32 now declines on every GPU backend unless `GOINFER_SSM_RESIDENT` is set, as the load does,
    and Metal's context fit treats it as CPU-only.
  - Per-32 activations (`ActQuantGroup` 32) now decline on metal and webgpu, as the load does.
  - Phi-3 at per-32 W8A8 on cuda is now planned resident, as the load builds it.
  - A MoE model whose routed experts are neither int8 nor int4 (an f32 load, say) now declines on webgpu. WebGPU itself now
    declines it before uploading anything, naming the expert precision, instead of failing partway through the upload. Either
    way it runs on the CPU, as before.

  A declined backend's reason quotes the admission's own sentence. How a model is placed and priced is unchanged.
- **`cmd/gate`'s graders are pinned by goldens on recorded inputs** (SB12, step 1). `TestGraderGoldens` regrades
  `testdata/gate/goldens/`: recorded `go test -json` streams and the committed gpu, parity, quick-full and `.giw`
  byte-identity records, with every git lookup the grader makes recorded in the case, so it runs on a shallow checkout.
  `TestGraderCensus_everySubcommand` holds the census of where each gate decides
  (`docs/measurements/sb12-2026-10.md`) to the subcommands `gate` dispatches. No gate's verdict changes. Found: `gate
  heavy -stream` has never counted a replayed stream (it reports RED with nothing counted).
- **`goinfer-serve`, `goinfer-chat` and the decide tool encode prompts through `internal/codec`** (SB8, C2). The text,
  tool, overflow and vision routes, goinfer-chat's text, batch and image paths, and the decide tool's chat encoding call
  the codec, where each composed template detection, rendering, the image splice and encoding itself. Same calls, same
  order: no prompt or token changes. The census's run through the codec is what holds that.
- **Each loader's output now has a per-tensor identity** (SB4). `decoder`'s `TestLoaderIdentity_table` hashes every
  tensor a load hands the model (its path, layout, shape and bytes) for each committed tiny fixture, safetensors and
  GGUF, in each quant mode that loads, and holds them to `testdata/loader_identity.json`; a `.giw` round trip must give
  the same identities. A loader refactor that leaves every tensor identical leaves the table unchanged, and a loader
  change names the fixtures it moved. No load changes because of it; the parity key does not read it yet.
- **The conversation codec has one home, `internal/codec`** (SB8, C1). It holds the path from a conversation to the
  token IDs a model reads: template detection from a tokenizer, a prompt's segments with or without tools, the image and
  audio block splice, and the encoding. `chat`'s codec census now also runs through it, against the same goldens. No
  caller uses it yet, and no prompt, token or public API changes: `chat` and `tokenizer` are as they were.
- **Each GPU backend's own resident admission is pinned by a census** (SB2). `cuda`'s `TestBackendAdmissionCensus_cuda` and
  `gpu`'s `TestBackendAdmissionCensus_webgpu` take every tiny fixture and option cell that the decoder admits to a backend.
  For each, they record what that backend's build decides from the model alone: CUDA's plan-only build, and WebGPU's static
  gates. No device is opened. WebGPU's static gates now live in one function that `BuildResident` calls first. Its answers
  are unchanged: the real build gives the same answer on every censused cell before and after the move. No model's
  admission changes.
- **Every chat template's prompts, token IDs and parsed tool calls are pinned by a census** (SB8). `chat`'s
  `TestCodecCensus` records what the serving routes render for 55 template sources, per think mode, tool format and
  Harmony effort: nine fixed conversations (tool calls and results, a replayed reasoning turn, a user message carrying
  control-token text, among them), plus an image or audio placeholder where the family has one, so 9 to 11 per source.
  Token IDs are recorded for the sources that come with a tokenizer (the tracked tokenizers and local models), not for a
  bare template or a constructor. `TestToolCallParseCensus` records what each family's parser reads from 43 model
  outputs, malformed ones included, and checks the parsing contract directly. No prompt, token or parsed call changes
  in this release because of it; it is the before-picture the conversation codec's move to one package must reproduce
  byte for byte.
- **gpu: the WebGPU kernel layer moved to `gpu/internal/kernels`** (SB1; goes out in gpu v0.24.0). `gpu`'s twelve exported
  types (`Context`, `DecodeRunner`, `DeviceBuffer`, `GEMVRunner`, `AttnWeights`, `LayerW`, `ModelW`, `ResidentMatrix`,
  `ResidentW8A8`, `ResidentW4A8`, `ResidentStackedW8A8`, `VisionEncoder`) are aliases of that package's types and its
  three functions (`New`, `GPUEverAvailable`, `LiveBufferBytes`) forward to it, so a program written against `gpu`
  compiles unchanged and the WebGPU backend still registers through `import _ ".../gpu"`. What changes: apidiff reports
  the twelve types' identity (and `New`'s signature, which names `*Context`) as incompatible, and `%T` and reflection
  print `kernels.Context` and so on. No new public package: the kernel layer is internal, and no name became exported on
  a public type. Every kernel's code is the same (`docs/measurements/sb1-gpu-split-2026-10-27/`).
- **`decoder.ResidentAdapterProj` and `decoder.ResidentAdapterLayer` are aliases now** of the same plain-data types in
  `internal/adapter`, so a backend's kernel layer can take a LoRA delta without importing `decoder` (SB1). Every caller
  compiles unchanged; apidiff reports the two Experimental-tier names (and `ResidentAdapter.SetAdapter`, which names one)
  as a type-identity change, and `%T` and reflection print `adapter.ResidentAdapterLayer`.
- **The vision and audio towers are goinfer's own code** (`internal/vision`, `internal/audio`: aikit v1.75.0's, unchanged).
  `multimodal` and `embeddinggemma2`'s Experimental functions that take a tower (`RegisterGemma4Tower`, `Qwen3TowerFeatures`,
  `RegisterWhisperDevice`, `NewAudioAccelerator` and the rest) now take goinfer's tower types instead of aikit's, which a program
  outside goinfer cannot name; `multimodal.LoadSiglipTower` and `multimodal.LoadGlmOcrTower` load the two towers the examples
  use. Every tower's output is bit-identical on the CPU, Metal and WebGPU (`docs/measurements/ax2-2026-10/`).
- **Changes behavior on macOS. The fit guard's available memory is the kernel's own free percentage** (`kern.memorystatus_level`, the
  figure `memory_pressure` prints) times physical memory, less 500 MiB (owner's decision, 2026-10-24). It counts app memory as
  available, since the kernel can compress it. On a 16 GB Mac with the Claude desktop app open it read 12.8 GiB where the free,
  file-backed and purgeable pages (B41's reading) read 5.9. A timed run's validity keeps B41's reading, `cmd/hostmem -reclaimable`:
  the night runner's start check, the benchmark harness's and the void rule, since compression under a timed run changes what it
  measures. Linux keeps `MemAvailable` for both.
- **Changes behavior for library callers on macOS and Linux. `decoder.Load` of a `.gguf` or a safetensors directory opens its
  sidecar `.giw`**, transcoding it once beside the source, as `serve` and `chat` already did (MEM1,
  `docs/tasks/task-memory-campaign-2026-10.md`). The weights are a mapping of that file, not a heap copy: the 0.5B at int4 holds
  1 MiB of Go heap after a load, against 647 MiB before. A `.gguf` whose sidecar cannot be written is refused, naming the new
  `Options.DirectLoad`, which restores the direct load. Test binaries keep the direct load. The transcode and the sidecar cache
  moved from `internal/prequant` into `decoder` (`EnsureCachedGIW`, `TranscodeGIW`, `SidecarPath`, ...; Experimental tier).
- **Changes behavior on macOS. The fit guard's available memory counts cached files as available** (B41). It is now the free,
  file-backed and purgeable pages (speculative read-ahead counted once, as file-backed), read through `host_statistics64` without an exec, where it was free + inactive +
  speculative + purgeable pages from `vm_stat`, which counted the active file cache as used: right after a large model ran, a load
  could be refused for memory the kernel would hand back at once. Inactive app memory no longer counts as available, so with many
  apps open it can read lower than before. Linux keeps `MemAvailable`. The night runner and the benchmark harness read the same
  number through a new `cmd/hostmem`, which also reads a process's own memory (`-pid`, `task_info` `TASK_VM_INFO`).
- **The Metal memory guard also refuses a load whose Metal allocation exceeds the GPU's `recommendedMaxWorkingSetSize`**, by name.
- **`logit_bias` on the serve API.** `/v1/chat/completions`, `/v1/completions` and `/v1/responses` take OpenAI's `logit_bias`
  (token id to a value in [-100,100], added to the logit), and `/v1/messages` takes the same field as an extension. Before, the
  field was ignored. The sampler already applied a bias, and its on-device fast paths already stand aside for one. A malformed
  bias is a 400.
- **Changes behavior. An explicit `--kv f32`, `f16` or `i8` is delivered or the load refuses and says why.** Before, some
  combinations ran another precision silently. They now refuse when the backend cannot deliver what was asked: `--kv i8` on CUDA
  (it ran f32), `--kv f16` or `i8` on Metal for MLA (`deepseek_v2` and `deepseek_v3`, whose latent cache stays f32 on Metal),
  `--kv f16` with `--drafter` on CUDA, and `--kv f16` or `i8` on the CPU
  for MoE, MLA, Gated-DeltaNet, Mamba, LFM2 and Gemma 3n (they ran f32) or with CPU batched decode switched on. `--kv f32` on Metal
  is now delivered across every family instead of running f16. One resolver, `decoder.ResolveKV`, answers for every backend's build,
  the fit guard, the banner (which prints each cache's precision with the one requested) and the request log (a new `kv=` field).
  `docs/kv-precision-matrix.md` lists every backend, family and request; `TestKVPrecisionDelivered` checks it.
- **CUDA: an MoE prefill with an expert cache runs each expert's rows in one launch per stage, not one launch set per (row, rank) pair.** The expert-major prefill ran three kernel launches for every pair a chunk routes (about 12,000 per layer per 512 rows), and on Mellum2.1 the expert FFN was 96.7% of a 4096-token cold prefill. Two new kernels (`gemv_w4a8_moe_rows`, `glu_quant_rows`) take an expert's pairs together, each pair keeping the accumulation order and rounding of the per-pair kernel, so the result is the same bits (checked on all 1,179,648 residual elements of 512 rows of the real model, in process). Mellum2.1 on an 8 GB card, served with `--moe-cache-experts -ctx 32768` (53 expert slots per layer): a 16,308-token cold prefill takes 45 s instead of 162 s (44.8 s and 44.9 s against 161.2 s and 162.2 s to the first token, 3.60x, two binaries, order before/after/after/before, `docs/measurements/mellum21-served-16k-2026-10-19/README.md`). `GOINFER_CUDA_MOE_EXPERT_MAJOR=0` still returns to the per-row path. `docs/measurements/mellum21-prefill-ffn-share-2026-10-19/README.md`.
- A CUDA expert-cache load (`--moe-cache-experts`) packs each routed-expert stack straight into its page-locked host buffer, instead of building it on the Go heap first and registering that. The heap held a second, non-live copy of the stack during the build: on Qwen3.6-35B-A3B the process reached 19.9 GB of anonymous memory 57% through the load and the swap guard stopped it at layer 23; with the stack packed in place the same load completes in 29.5 s with 0.4 GB of anonymous memory, no swap, and the user slice 9.5 GB under its `MemoryHigh`. The pinned bytes are identical. `docs/measurements/c3-35b-sampled-load-2026-10-19/README.md`.
- A prompt past 12,160 attended keys no longer falls to the sequential prefill on CUDA for a model whose attention the fused kernel does not serve (head dim other than 64 and 128: Gemma 2, 3 and 4, Phi-3, Qwen3.5): row-batched kernels run the exact attention, bit-identical to the single-block kernel and to the per-token path, for text and for an image-block pass.
- The `.giw` fit guard prices the page-locked host copy of the routed experts that a CUDA expert cache (`--moe-cache-experts`) builds, 18.1 GB for Qwen3.6-35B-A3B, and refuses a load whose box cannot hold it. `FitQuery` reports it as `PinnedExpertBytes`.
- The load-time swap watch now guards a `.giw` load, not only a direct `.gguf` build: the `.giw` loader and the CUDA resident build stop with a named error when the server's own swap grows past the threshold during the load. The serving swap watch re-baselines after a model loaded through the admin endpoint or the web UI, so swap that load left behind no longer shuts the server to requests for good.

- A CUDA build packs each dense projection's weights in row blocks on a few cores and uploads them as they finish, instead of holding a packed copy of the model on the host. Peak host memory of a 7B load falls from about 4.1 GiB to 0.1 GiB through the sidecar and from 8.7 to 4.2 GiB on the direct `.gguf` path, and the load is faster (0.68x to 0.77x of the previous load time, same-session A B B A). The fit guard prices one packed layer plus the staging blocks.

- The host fit guard prices a CUDA-resident load's KV as VRAM, not host memory, and prices the build's packed copy of the model where there is no source file. A 7B at a 32K context is no longer priced at 11.9 GiB of host against 8.5 GiB measured; the guard's total is within 2% of the measured peak on the 7B and 8% on phi3.

- **A `tool_choice` of `required` (OpenAI) or `any` (Anthropic) on a family with no JSON call form is an error when the reply
  holds no call,** instead of prose. Those families (Gemma 4, gpt-oss, a model under `-tool-format template`) are parsed, not
  constrained, so the check runs once the reply is parsed, and no prose streams before it. Each model's `/v1/models` and `/health`
  entry reports how a forced call is enforced: `forced_tool_call` is `grammar`, `post-check` or `off` (`GOINFER_TOOL_UNION=0`).
- **On Metal, a prompt past 4,096 tokens stays on the batched prefill for a model whose attention head dim the fused kernel does
  not take (Gemma 4 E2B and E4B: 256 and 512).** The exact attention kernel held 4,096 scores, and a longer prompt fell back to
  a pass about 4× slower (E2B at 8,192 tokens: 34 tok/s against 144 at 4,096). Past 4,096 keys it now tiles its scores. A prompt
  that fits runs the same kernel as before. When an E-model prompt does leave the batched pass, stderr says so once per
  request, and the `-log-requests` line carries the reason (`prefill_fallback_reason`).
- **`POST /admin/models/fit` says whether a load would fit, without loading.** It takes the load's body and returns the
  load's own memory check, priced now (`fits`, the context priced, need, budget, weight and KV bytes, the refusal), the
  file the load would open, and the decode path where that is known before the weights are opened. A `.gguf` whose sidecar
  `.giw` is not built yet answers `unknown`, naming the build (`docs/server.md`, "Admin: would this load fit?").
  For a `.giw` on Metal it also opens the bundle without building a resident and asks Metal's own checks before its build,
  so `decode_path` says `metal-resident (int4)` with the context the resident would hold (`resident_ctx`), or the CPU path
  with the decline the load would report. CUDA, a `.gguf` on a GPU backend, and a Metal int8 load still answer `unknown`.
- **The swap guard watches the server's own swap on Linux.** The 512 MB default now applies to `VmSwap` summed over the server's pid and its descendants, so another process's swap growth (an idle CLI, an editor) no longer halts a run; system-wide swap is a second trip at a fixed 4096 MB backstop. Where `VmSwap` is not readable, and on macOS, the guard stays system-wide at the threshold, and the startup banner names the reader. `GOINFER_SWAP_GUARD` is unchanged.
- **A request that leaves a sampling field out now gets the model's recommended value, where the checkpoint carries one.**
  Before, every omitted field fell to temperature 1.0 over the whole vocabulary. The values come from a Hugging Face
  directory's `generation_config.json` or a GGUF's `general.sampling.*` keys; a bare `.gguf` never reads a
  `generation_config.json` from its folder. A field the request sends always wins, a greedy request is unchanged, and
  `repetition_penalty` is named on the load banner and not applied (`docs/server.md`, "Sampling defaults"). Default output
  changes for the checkpoints that carry values, among those checked: Qwen2.5 0.5B Instruct, Qwen3 0.6B, Qwen3-VL 2B and
  Qwen2.5-VL 3B, Gemma 3 4B (the Hugging Face directory), Gemma 4 E2B and E4B (GGUF and directory), LFM2.5 2.6B, GLM-OCR and
  Spark 2.5 1.7B. Unchanged, because they carry none: the Qwen2.5 and Qwen2.5-Coder GGUFs, Phi-3 mini, Gemma 2 2B, Gemma 3
  4B's GGUF, DeepSeek-V2-Lite, InternLM2, Ministral 3, LFM2.5-VL and Qwen3.5 0.8B. A client that wants the old default
  sends `temperature: 1, top_p: 1, top_k: 0`. `goinfer-chat --batch` follows the same rule, under its explicit flags.
- **Tool calls are constrained for real agent tool lists.** A tool whose parameter schema used a keyword the grammar does not
  check (opencode's own `bash` and `read` use `maximum` and `exclusiveMinimum`), or an untyped property, used to drop the
  call constraint for every tool in the request, silently, so a malformed call could come back as text. Tool parameters
  now compile leniently: unchecked assertions are left to the tool, and an untyped or composite value may be any JSON value.
  A tool list that still cannot be constrained is reported on stderr. `response_format: json_schema` is unchanged.
- **Constrained decoding skips most of the vocabulary at structural positions.** Before walking the grammar for a token, the
  masker checks its first byte, and where few bytes are legal its second, against what the grammar accepts next. The mask is
  unchanged. With opencode's 19 tools, the tokens before a call's tool name cost about 0.5 s per call on nobara; that cost
  is now a few milliseconds.
- **On `/v1/messages`, `input_tokens` now counts only the tokens prefilled for that request; reused tokens are reported as
  `cache_read_input_tokens`, matching Anthropic's definitions.** The prompt is their sum. Before, `input_tokens` was the
  whole prompt and no reuse was reported, so a cold request reads as before. A client that took `input_tokens` as the prompt
  size adds `cache_read_input_tokens`, as Claude Code already does. A stream's `message_delta` carries the split, and its
  `message_start` the whole prompt (`docs/server.md`, "usage on /v1/messages").
- **`--kv f16` now gives the CPU an f16 KV cache** (half the KV bytes; each stored row rounded to f16) for the generic families
  without MoE. Other families stay f32 and the banner says why. `--kv auto` and the library default stay f32, the reference.
  A CPU load given `--kv f16` was priced at f16 over an f32 cache before; it is now priced at what it builds.
- **DeepSeek-V2 and V3 resident on Metal.** Multi-head latent attention runs on the GPU in its absorbed form, with the latent
  rows as the KV cache. Gated on tiny models, a kernel check of both rope layouts against float64, and a two-layer slice of
  DeepSeek-V2-Lite against the CPU. Kimi K2 stays on the CPU: its 384-expert router is past Metal's 256.
- **.giw files rebuild again (v17).** Each cached sidecar is transcoded once from its source on first load; a bundle named
  with `--model` or built into a binary must be rebuilt with `cmd/prequant`. From v17 every tensor carries its encoding,
  so a new encoding no longer needs a format bump (`docs/giw-bundles.md`, "From v17").
- **Quantized Nemotron-H CPU loads now hold the Mamba projections at int8** (about 12 GB less on the 9B), from a .gguf or
  a .giw; an f32 load keeps them f32. The GPU backends upload the same codes as before.
- **Nemotron-H resident on Metal, at int4.** The Mamba-2 mixer and the squared-ReLU MLP run on the GPU; an int8
  Nemotron-H stays on the CPU rather than re-quantize. Gated on tiny models, a three-layer slice of the real
  Nemotron-Nano-9B-v2, and the whole 9B against the CPU (min logit cosine 0.929, argmax 27 of 32).
- **Nemotron-H resident on CUDA, at int4.** The same operations on the 8 GB card: the 4B whole (min logit cosine 0.994,
  argmax 30 of 32 against the CPU), a three-layer slice of the 9B, and the whole 9B (0.954, 28 of 32; 47 tokens a second,
  at a 4,096-position context). An int8 Nemotron-H and Nemotron-3-Nano's MoE blocks stay on the CPU; Granite-4.0-H does too.
- **Faster q4k prefill on Metal.** A model loaded at `--quant q4k` (Phi-3) prefills eight rows a step on the batched
  step's kernels instead of one token at a time, with bit-identical results: 1.99x on Phi-3 mini at 200 tokens.
- **The memory-fit guard prices `--quant q4k` at what the load keeps** (Q4_K blocks and int8), not as int4 with its
  repacks: Phi-3 mini's weights are priced at 2.8 GB, where they were 4.3 GB.
- **aikit pin is v1.76.0** in every goinfer module that requires it (the root, `backend/cuda`, `backend/metal`, `backend/webgpu` and
  `demo/agent`); the v1.70.2 bump of 2026-10-15 carried `DequantizeRowInt8` and `WeightMat.Row` length checks that panic on a short
  destination in every build (no goinfer caller passes one), and an encoder scratch slab shared between attention and MLP for `/v1/embeddings`
  (about half the scratch, bit-identical).

## [v0.23.0] — 2026-10-15

### Highlights

- **Coding agents against a local model.** `goinfer-serve connect claude-code | codex | opencode` writes the agent's
  configuration against a running server, sized to the context the server really holds, and says whether the agent's
  first request fits. For Claude Code it fills every model slot (subagents no longer 404), sizes the output cap to the
  window, and turns off the per-conversation header that defeats prefix sharing.
- **A long first request is fast on CUDA.** A prompt past 12,160 tokens prefills in batched passes instead of the
  per-token path: Claude Code's 17,869-token first request reaches its first token in 25 s instead of 272 s on an
  RTX 2070 SUPER. Shorter prompts are bit-identical to before.
- **Codex keeps its prompt warm.** `/v1/responses` returns reasoning items and reads them back, and CUDA windowed KV keeps
  a rollback floor, so follow-up turns reuse their prefix (cold requests 66% to 23% in a Codex x Mellum2.1 run).
- **Fixed: concurrent sampled output on CUDA** for models with a final-logit softcap or a logit scale (dense Gemma 4,
  Command-R, Granite): each transform was applied twice when two or more conversations decoded together, since v0.20.0.
- **Agent turns that went wrong:** Claude Code 2.1.268 on `/v1/messages`, Codex replies cut at 512 tokens, tool calls
  written inside the reasoning, empty answers with no reason, dropped extra system messages, and a single tool trapping
  a client in a loop.
- **Speech to text** (`/v1/audio/transcriptions`, pure-Go Whisper; `input_audio` for Qwen3-ASR and Voxtral Mini), much
  faster Qwen3.5 image turns, and EmbeddingGemma 2 images and audio.
- **Security:** DNS-rebinding refusal on a loopback server, tool-turn forgery closed, one bad request no longer crashes
  the process, and a strict content policy for the web UI.
- **Changes to check before upgrading:** `.giw` is format v16 only (rebuild hand-built or embedded bundles with
  `cmd/prequant`); CUDA's KV cache is f16 by default (`--kv f32` for the exact cache); `--windowed-kv` is on by default
  on CUDA; the Mac's default context grows toward 16,384; the context-overflow message has new wording
  (`context_length_exceeded` unchanged); some Gemma 4 and Qwen3.5 image replies differ at temperature 0.
- **aikit v1.70.1** in all five modules.

### Changed — on CUDA, the exact prefill attention also runs past 12,160 attended keys (Gemma 3, Gemma 4 and any exact pass)

A layer the fused attention does not serve (head dimension 256 or 512, an E-model, a pass of 15 rows or fewer) kept the exact
kernel's shared-memory bound and sent a prompt past 12,160 keys to the per-token path. Such a layer now takes **three row-batched
kernels** (`cuda/prefill_splitkv.cu`: decode's split-KV attention with the query row on the grid), which hold the scores in a device
buffer and are bit-identical to the exact kernel row by row. At 12,400 tokens Gemma-4-E4B reaches its first token 3.31 times sooner than on
the per-token path, bit-identical to it (`docs/measurements/kv3-tiled-exact-2026-10-13.md`); Gemma-3-4B's reading is below.

- **Below the bound nothing changes:** the same kernels as before, and the same digests at 300, 3,900 and 12,000 tokens.
- **Past it, an exact pass equals the per-token path bit for bit:** logits and every K and V row at 12,400 and 16,384 tokens on the tiny
  fixture, f32 and f16 KV.
- **Still falling back past the bound, by name:** an image-block pass. (An MLA model does not batch its prefill at any length.)
- Admission adds the pass's score scratch (at most 64 MiB) to a request's price when a layer takes these kernels.
- **A prompt that takes these kernels runs every pass on the exact kernels**, the 4-bit tensor-core GEMM included, so it equals the
  per-token path bit for bit. With that GEMM on, Gemma-3-4B at 12,400 tokens read cosine 0.9865 against the per-token path, under the
  0.99 bar; the owner chose exactness. It costs speed: 31.9 s against 23.2 s for that prompt in the test rig. Gemma-3-4B's first token came
  5.68 times sooner than on the per-token path with the GEMM on; the exact pass is being re-read. Below 12,160 keys, and where the fused attention serves a layer, the fast kernels run as before.

### Changed — on CUDA, a prompt past 12,160 attended keys prefills in batched passes where the fused attention serves it

A prompt longer than 12,160 tokens used to fall off the batched prefill onto the per-token path, about 66 tokens a second on a 4B model
(a Claude Code first request of 17,755 tokens: 268.7 s to the first token). The guard behind it, `checkPrefillShmem`, held every layer
to the exact attention kernel's shared-memory bound (one score per attended key, 48 KiB), including the layers the **fused prefill
attention** serves, whose shared memory does not grow with the span. It now asks which kernel serves the layer, and the pass runs
fused past the bound.

- **Where it applies:** an ordinary last-row prefill of at least 16 rows on a layer with head dimension 64 or 128 (Qwen2.5 and Qwen3, Llama,
  Mistral, gpt-oss; f32 or f16 KV). Passes the fused kernel does not serve keep the bound and still fall back, by name: head dimension 256
  or 96 (Gemma, Phi-3), MLA, Gated-DeltaNet and E-model families, the all-logits and embedding tails, an image block.
- **Below the bound nothing changes**: prompts of 300, 3,900 and 12,000 tokens give bit-identical logits and K/V to the build before
  (`docs/measurements/kv3-cuda-2026-10-13.md` §2). Past it, the batched pass agrees with the per-token path: cosine 0.9998 or better on
  18 random-token prompts of 12,400 to 16,384 tokens on the tiny fixture, and 0.996 on a 12,500-token prompt on the 1.5B.
- **A prefill never ends in a pass of fewer than 16 rows** (the pass before the last gives it 64 rows, so every pass still starts on a multiple of 64). A shorter last
  pass ran the exact kernels while every row before it ran the fused ones, so a prompt's bits depended on where its last chunk fell
  (KV0's invariance record); the 4,100-token prompt, which ended in a 4-row pass, now gives the bits of the same prompt in one pass.
  A `GOINFER_PREFILL_CHUNK` under 32 rows, too narrow to keep 16 rows on both sides, keeps its short last pass.

### Changed — on CUDA, admission prices a long prompt by one chunk of its prefill, not by the whole prompt

A request on a CUDA resident was priced at the CPU batched sweep's whole-prompt scratch (3.21 GB for 20,954 tokens on a 7B) against the
host's available memory, though the resident prefills in passes of 512 rows. The resident now reports its chunk and its per-pass
scratch (the sum of the pass's device buffers after the allocator's rounding, held to the pass by a test), and admission prices the
request at one chunk plus the host embeddings of the prompt: 0.19 GB against 1.65 GB for the same request on the 1.5B. This is the
CUDA half of the Metal change under "on Metal, a long prompt prefills in blocks". **WebGPU does the same** (0.18 GB against 1.65 GB; its figure is an upper bound
within 6% of what the pass creates).

### Added — a new conversation copies the prompt it shares with an earlier one instead of prefilling it (`--kv-share`)

On a GPU-resident model, and on the CPU's session cache, a conversation that opens with the same tokens as another, such
as a coding agent's system prompt and tool list, now copies those rows from the other conversation's KV and prefills
only what differs. On Metal and CUDA the source can still be generating.
- **Identical replies.** Only whole 64-token blocks whose rows the new request's own cold prefill would compute are
  copied, so the reply is the one a cold prefill gives.
- **Claude Code needs its attribution header off to share anything:** `goinfer-serve connect claude-code` sets it.
- **A conversation no longer loses its history to another.** A request now takes another conversation's KV slot in
  place only when it keeps at least as much as it overwrites and gives up less than one 64-token block (on a model with
  sliding-window layers, less than 448 tokens). Otherwise it copies into a free slot. A conversation rolling back its
  own history (an edited or dropped reply) still continues in its own slot, whatever the size.
- **`--kv-share off`** turns sharing off: a request reuses only its own conversation's rows. It is off whatever the
  flag says when the server answers the network without `--api-key`.
- **Known limit:** where sharing is off, a client that already knows all but the last 63 tokens of another
  conversation can still tell from its time to first token how far its guess matched (`docs/server.md`).
- **Library:** a backend opts in with `decoder.ResidentKVCopier` and `decoder.ResidentReusableKVSlot`; `decoder.Options.KVShareOff`,
  `decoder.WithKVScope` (a per-request sharing namespace), and `Generation.PrefillShared`, `KVCopy` and `KVCopyDeclined`
  report a copy. The backends' modules gain the copy, so the next release needs `RELEASING.md`'s two-step tag.
- Gates and readings: `docs/measurements/kv2-2026-10-14.md`.

### Added — `goinfer-serve connect <agent>` writes a coding agent's configuration with the window the server serves

Against a running server, `connect claude-code`, `connect opencode` or `connect codex` reads the model list and prints that agent's
configuration: the base URL, the model, and **the context window the server really holds**, which is the setting people get wrong.

- **It says whether the agent fits.** Each agent's first request was measured (Claude Code 20,199 tokens, opencode 7,165, Codex 5,850): the
  output says viable, marginal or not viable for this window, and names the `-ctx` that would fit.
- **`connect claude-code` sizes Claude Code's output cap to the window and warns when it comes out small.** Claude Code compacts when its
  context plus its output cap reaches the window it is told (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`, which `connect` sets to the window the server
  enforces). `connect` now writes `CLAUDE_CODE_MAX_OUTPUT_TOKENS` as what the window leaves beside its first request (20,199 tokens) and a
  2,048-token margin, at most 8,192: 6,425 at 28,672, 8,192 from 30,439 up. Under 4,096 it warns and names `-ctx 26343`, or says the model
  cannot hold the first request when its own maximum (`max_positions`, below) is smaller. At 28,672 with a 7,168-token cap Claude Code
  compacted after every file read and stopped on "Autocompact is thrashing". A model id Claude Code may read as a Claude model, for which it
  does not apply that variable, is warned about too. No documented Claude Code setting makes it compact later at a window this small
  (`CLAUDE_CODE_AUTO_COMPACT_WINDOW` accepts 100,000 and up, `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` can only lower the trigger).
- **`/v1/models` publishes `max_positions`**, the model's own maximum context, beside `context_window`.
- **`-write` patches the agent's own file in place**, keeping every other setting and the order they were in: `~/.claude/settings.json`,
  `./opencode.json` (or the per-user file with `-global`), `~/.codex/config.toml`. It refuses a window the agent cannot fit unless `-force`.
- **`-undo` restores the file byte for byte**, or removes it if `connect` created it, and refuses if you have edited it since.
- **`connect claude-code` names the served model in every model slot Claude Code reads**: `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_MODEL`, `ANTHROPIC_DEFAULT_FABLE_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL` and the deprecated `ANTHROPIC_SMALL_FAST_MODEL` (the list in Claude Code's own documentation, https://code.claude.com/docs/en/model-config), and sets `CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1` so a subagent whose definition names its own model runs on the served one too (Claude Code 2.1.257 and later). It set only the main and Haiku slots before, so a subagent that asked for `sonnet` went out as `claude-sonnet-5-5` and the server answered 404.
- **`connect claude-code` also sets `CLAUDE_CODE_ATTRIBUTION_HEADER=0`.** Claude Code opens its system prompt with a hash of the conversation's first message, at token 22, so two conversations share 22 tokens instead of the roughly 18,000 of preamble that follows. With the header off, three different first prompts shared 18,213 of about 20,154 tokens (KV0, `docs/measurements/kv0-traffic-2026-10-13.md`). The server does not rewrite the line; it is the client's setting, named in `docs/integrations/claude-code.md`.
- It never starts the agent. A JSON file with comments is not patched (the comments would be lost): the settings are printed to paste.
- **Not yet confirmed by running each agent on a written file**; the shapes are the ones the census runs used. Codex's file is patched as text.

### Added — the server as a library: `server.NewHandler` and `server.Transport` (Experimental)

`goinfer-serve`'s HTTP API can now be served from a handler inside your own Go program, with no listener, port or daemon. `server.NewHandler`
takes the binary's own flags and returns an `http.Handler`; `server.Transport` turns it into an `http.RoundTripper`. Any client that accepts an
`*http.Client` then talks to a local model in process, with everything the server does: the three API dialects, structured output, tool calling.

```go
h, closer, err := server.NewHandler("-model", "model.gguf")
defer closer.Close()
client := &http.Client{Transport: server.Transport(h)}   // give this to an SDK, base URL http://goinfer/v1
```

- Streams arrive event by event; cancelling the request's context stops the generation; `Close` cancels what is in flight and unloads the models.
- The flags that configure the binary's listener and process (`-addr`, the TLS pair, `-web`, the admin surfaces, `-halt-file`) are refused.
  `-api-key` is honoured when given; `GOINFER_API_KEY` is not read.
- A GPU backend is linked as the binaries link it: import its module and pass `-backend`.
- **Run against the official OpenAI and Anthropic Go SDKs** on a tiny model (module `sdktest/`, in CI): chat, streaming, a forced tool call,
  schema-constrained output, the Responses API, and a context overflow arriving as each SDK's typed error. Not yet run against the agent
  frameworks (Genkit, Eino, LangChainGo, ADK-Go). Outside the compatibility guarantee ([docs/api-tiers.md](docs/api-tiers.md)).

### Changed — a prompt that overflows the context is refused in the words each coding agent acts on

A coding agent that is told its conversation is too long compacts it and retries. That is right when the history is what overflowed, and a loop
when the system prompt and tool definitions alone do not fit (opencode once compacted 34 times in a row against an 8,192 window). Every overflow
used to carry the same text, which Pi and opencode both read as "compact". The server now measures the request's fixed part and answers one of
two ways, on all three API dialects:

- **The conversation is too long** (compacting would fit): the wording each dialect's agents recognise.
  - `/v1/chat/completions`: 400 with `error.code: "context_length_exceeded"` and "This model's maximum context length is M tokens. However, your
    messages resulted in N tokens".
  - `/v1/messages`: 400 `invalid_request_error`, "prompt is too long: N tokens > M maximum".
  - `/v1/responses`: the Chat Completions body, or with `stream: true` a `response.failed` event whose error code is `context_length_exceeded`.
- **The system prompt and tools leave no room for a reply:** a 400 with no overflow code, saying so with the three sizes and, when the window is
  the server's, the `-ctx` that would fit. It is worded to match none of Pi's or opencode's overflow patterns, so those agents stop and show it.

"Room for a reply" is the request's `max_tokens`, at least 1,024 and at most a quarter of the window. Both messages still name `-ctx` when the
limit is the server's context and not the model's. **A client that matched the old text** ("prompt is N tokens; context window is M") must match
the new one; `context_length_exceeded` is still in the curable message. Not yet driven by a real agent past its window: that is the harness
matrix's job (`docs/tasks/task-integration-harness-2026-10.md`, "I1" and "I3").

### Changed — on Metal, a long prompt prefills in blocks, and a request is admitted by the block

Changes resource use. Metal's batched prefill allocated its scratch for the whole prompt at once: about 144 KB a token on a 7B, so a 21,000-token
request needed 3 GB beside the weights and the KV, and was refused with a 413 on a 16 GB Mac whose context held it. A prompt longer than the
model's block now prefills in passes of that many rows (the rows whose scratch fits 512 MiB: about 3,700 on a 7B, 8,000 on Qwen2.5-Coder-1.5B),
and the per-request memory check prices one pass instead of the prompt.

- **Replies do not change.** On Qwen2.5-Coder-1.5B a 6,500-token prompt in four passes gives the one-pass logits bit for bit, as do the tiny
  dense, MoE and Gated-DeltaNet fixtures.
- **Prefill time does not change** by a measurable amount: a 12,288-token prompt in six passes took 1.002 of one pass's time (17.5 s; M1 Pro,
  in process, five alternating pairs).
- **A long prefill can now be cancelled between passes.** One pass could not be interrupted.
- **Not split, and priced as before:** a model on the exact attention kernel (a head dimension over 128), Gemma 4 E-models and paged MoE, `--kv i8`
  and `--exact-prefill`. CUDA and WebGPU are unchanged.

`docs/tasks/task-integration-harness-2026-10.md`, "I8".

### Changed — on Metal, the default context grows to hold a coding agent's session when memory allows

Changes resource use. Without `-ctx`, a Metal load held 4096 positions in each of its 2 KV slots, and a coding agent's first request (about 11,000
tokens) got a 400. It now asks for **16384**, as CUDA does, and takes what the Mac's memory budget holds beside the weights and both slots: never
under 4096, and less than 16384 only when it does not fit (the context gives way before the slots do).

- **What it costs.** KV is allocated up front in every slot, at f16 (or int8 with `--kv i8`). Qwen2.5-Coder-1.5B at int4 on an M1 Pro (16 GB):
  4096 → **16384** positions, 2 slots, 0.2 → **0.9 GB** of KV; a request of 11,492 tokens that was refused is now answered, with no swap growth.
  Qwen2.5-7B on the same Mac with nothing else running: 4096 → **16384**, 2 slots, 0.45 → **1.8 GB**; the same request answered in 54 s, no
  swap growth. Decode at a depth of 128 is unchanged: 93.4 tok/s on the 1.5B and 30.7 on the 7B either way (new over old 1.0003 and 1.0007,
  six interleaved blocks a model).
- **What stays at 4096:** `--fit=off`; a load that pages MoE experts (`-moe-cache-experts`, `-moe-cache-slots`), whose pager uses the memory a
  longer context would take; a machine whose memory cannot be read. An explicit `-ctx` is honoured exactly as before, up to 32768.
- **The budget is the live one** (the smaller of 0.70 of RAM and the memory available now), so a busy Mac gets less: with about 3 GB available a
  7B does not go resident at any context, as before.
- **Startup says what it chose.** The `context:` line gives the reason in place of "backend default", for example
  `16384 tokens (fit: 2 slots, 0.9 GB KV; ...)` or `4096 tokens (paged MoE keeps the default; ...)`. On any GPU backend a resident context under
  16384 adds a `harness:` line: whether an agent's first request fits, and what `--ctx 16384` would cost in KV across the load's slots.
- **The refusal of a prompt that does not fit** names both sizes and the `-ctx` to pass when the window is the server's and not the model's; its
  wording is the entry below.
- **`goinfer-chat fit`** plans an unpinned Metal line at the context a load takes, from the same function.

`docs/tasks/task-minimax-code-compat-2026-09.md` M2.

### Fixed — under `--backend cuda`, concurrent sampled conversations on a dense Gemma 4 or a logit-scaled model got the wrong distribution

**Who was affected:** `--backend cuda` serving dense Gemma 4, Command-R or Granite (any model with a final-logit softcap or
a logit scale) to two or more conversations at once, with a sampling temperature above zero. **Since:** batched
multi-request decode on CUDA (`7a44a58e`, 2026-09-27), so v0.20.0, v0.21.0 and v0.22.0 all carry it.

When several conversations decode together in one batched step, a conversation that samples (on these models every
sampled token is drawn on the host, since the on-device draw does not apply the transforms) received logits with the
final-logit softcap or the logit scale applied twice. That squeezed a dense Gemma 4's logits further toward the cap and,
on a Command-R, Granite or other logit-scaled model, multiplied them by the scale a second time, which raises the
effective temperature by its inverse (16 on Command-R, whose `logit_scale` is `0.0625`). Greedy decoding and a
conversation decoding alone were not affected; both transforms keep the argmax. Each is now applied once, and a step row's
logits equal the single-sequence `Forward`'s bit for bit (`TestCUDAStepBatch_matchesForward`).

### Fixed — under `--backend cuda` with windowed KV, a follow-up turn that dropped the last reply re-prefilled the whole prompt

**Who was affected:** `--backend cuda` serving a model with sliding-window layers (Mellum, Gemma 2, 3 and 4, Mistral, Command-R7B,
gpt-oss, Phi-3) past its window, to a multi-turn client whose next request does not contain the previous reply as generated: Codex,
which sends no reasoning back, or any client that edits near the end of the prompt. **Since:** `--windowed-kv` became the default
(unreleased).

A windowed layer keeps 512 positions beyond its window, and the compaction that makes room moved its start as far forward as it could,
so how far back a follow-up could still reuse the cache cycled between 0 and 512 positions depending on where the last reply happened to
end. A follow-up that diverged further back prefilled the whole prompt. In the 2026-10-13 I3 night, 35 of Codex's 59 requests on
Mellum2.1 (16K context) did that, about 65 s each: some 2,430 s, three quarters of that cell's wall time.

A compaction now moves the start only far enough to keep 448 positions behind the newest one, so a follow-up that diverges up to 448
tokens before the end of what the cache holds reuses its prefix wherever the last reply ended. The planned memory is unchanged: the
context, the KV slots and the expert cache each model gets are the same as before. When VRAM is left over after all of those (and after
the vision-tower, decode and prefill reserves), the load also gets up to 576 more positions, a rollback of up to 1,024, and the serve log
says so; an expert-cache load never does. So whether a long reply's follow-up is warm can depend on the memory state at load. Replayed on
the I3 requests, the follow-ups inside a run that re-prefilled drop from 30 of 54 to 16 at 448, and to 5 at 1,024. Output is unchanged
(the reused and cold prefills, and decode across the more frequent compactions, are bit-identical: `TestWindowedKV_rollbackReuse`,
`TestWindowedKV_stepIdentity64`). Compacting every 64 positions instead of every 512 copies more per token (about 0.1% of a token by
arithmetic on Mellum2.1; a decode-speed guard is registered). Details:
[`docs/measurements/prefix-reuse-windowed-kv-2026-10-14.md`](docs/measurements/prefix-reuse-windowed-kv-2026-10-14.md). The CPU backend's
window rings keep no rollback at all and are not changed (same record).

### Fixed — Claude Code 2.1.268 could not complete a turn against `/v1/messages`

Claude Code now sends a `system` message inside the conversation on every turn (the Messages API's mid-conversation system
messages). `/v1/messages` rejected any role but `user` and `assistant`, so every turn got a 400
(`role must be "user" or "assistant", got "system"`). Such a message is now accepted after the first message and kept
where it was sent, as text of the user side; the top-level `system` prompt is unchanged by it, so the prompt's prefix stays
stable from turn to turn. A `system` message in first place, and every other unknown role, are still a 400.

Traced with the real client ([the record](docs/measurements/integration-harness-2026-10/claude-code-census-2026-10-12.md)):
its first request, with its 24 built-in tools, is **19,692 tokens**, so it needs `-ctx 32768`, not the 16384 the recipe
named; `claude --bare` sends 1,063. [docs/integrations/claude-code.md](docs/integrations/claude-code.md) has the variables.

### Added — `/v1/responses` returns the reasoning as a reasoning item and reads it back, so a Codex turn stays warm

A thinking model's reasoning is now a `reasoning` output item (in `content` and, unchanged, in `encrypted_content`). A
reasoning item sent back in `input` is rendered as that turn's replayed reasoning, where the model's own template
puts it. Before, the route dropped the reasoning. Codex resent each assistant turn without the reasoning still held in
the KV, so every turn rolled back to the end of the previous prompt, and on CUDA windowed-KV models (Mellum2.1) it
re-prefilled from cold. Live, Codex 0.162.1 x Mellum2.1 on an RTX 2070 SUPER: the turns after the first reused
6,504 of 6,554 and 6,873 of 6,949 prompt tokens, with time to first token 0.6 s and 0.9 s against 65 s for the cold first
turn (docs/measurements/integration-harness-2026-10/reasoning-items-live-2026-10-14.md). The reused count is reported in
`usage.input_tokens_details.cached_tokens`.

### Fixed — a thinking model's tool call written inside its reasoning was lost, and an empty answer gave no reason

A thinking model can write its tool call inside its reasoning block and end its turn there. The splitter routed the call
to the reasoning and the call parser reads only the answer, so the turn came back with no call and no answer: on
`/v1/responses`, which returns no reasoning, an empty message marked `completed`. Seen in the I3 night of 2026-10-13
(Codex x Mellum2.1 `read`, and opencode x Qwen3-4B `read` on `/v1/chat/completions`, whose reasoning ended on the call).

- **A turn with no answer text takes its tool call from its reasoning**, on all three routes, and says so with
  `goinfer_tool_calls_from_reasoning: true`. A call drafted in the reasoning of a turn that went on to answer in prose is
  still not taken.
- **An empty answer always says why.** A turn that ends with no answer text and no tool call is `status: "incomplete"`
  with `incomplete_details: {"reason", "detail"}` on `/v1/responses`, and carries `goinfer_empty_answer: {"reason",
  "detail"}` on `/v1/chat/completions` (in the choice, or the finish chunk) and `/v1/messages` (in the message, or the
  `message_delta` event). The reason is `ended_in_reasoning`, `reasoning_only`, `stop_sequence` or `no_output`. A reply
  cut off by its token limit keeps the reason it already had (`length`, `max_output_tokens`, `max_tokens`). Both fields
  are an **Experimental** vendor extension (docs/server.md, "Empty answers say why"): the set of values may change.

### Changed — resident prefix reuse is kept by one KV manager (no change in what a request gets)

The record of what each GPU KV slot holds, the choice of a slot for a prompt and the length it may skip moved from
`decoder` into one package, `internal/kvmgr`, the first step of `docs/tasks/task-kv-architecture-2026-10.md`. Nothing a
kernel computes or a backend allocates changes, and replies are the same: the new code is walked against the old at
random in the test suite. One rule is now stated where it was implied: a prompt of 15 tokens or fewer never runs CUDA's
fast prefill kernels, so it keeps a short reused prefix (with the default 512-token floor this changes nothing).
Library, Experimental: `decoder.Architecture.KVGeometry` and `decoder.Model.KVGeometry` (a model's KV layer groups and
recurrent state), their types, `decoder.KVBlockRows` and `decoder.KVSlotRow`.

### Fixed — Codex turns were cut at 512 tokens, and a thinking model's cut-off reply could show `</think>`

Codex sends no `max_output_tokens`, and `/v1/responses` gave such a request the 512-token default of the other routes,
thinking included. A reply over that was cut and marked `incomplete`. With a thinking model the reasoning budget then
closed the think block at 384 tokens, and Mellum2.1 went on reasoning in its answer and wrote its own `</think>` there:
Codex showed `5</think> maybe? Or just "5"? ...`.

- **`/v1/responses` with no `max_output_tokens` now allows a quarter of the context window**, at least 1,024 tokens and
  at most 8,192. That is the output limit `connect` writes for every agent, so Codex gets the limit its configuration
  was written with. A request that names a cap keeps it, and the other routes keep their 512.
- **An answer never carries a reasoning close tag.** One that arrives after the block has closed is dropped, on every
  route and in `goinfer-chat`. The model's own chat template reads an assistant message as the text after its last
  `</think>`, so a tag left in the answer was also re-read as reasoning on the next turn. `-reasoning-format
  deepseek-legacy` and `none` still return the raw text.

### Fixed — a request with several system messages lost all but the last (Codex lost its instructions)

On `/v1/chat/completions` and `/v1/responses` only the last `system` or `developer` message was used. Codex sends its agent
instructions as the first of two `developer` messages, so the model never saw them: its first request counted 2,297 tokens
where it is 5,850. Every system message is now kept. Those before the conversation starts are joined, in order, into the
system prompt; one sent after it has started stays where it is, as text of the user side, instead of replacing the system
prompt. A `/v1/responses` request with both `instructions` and a `developer` item keeps both.

### Fixed — a model whose MLP uses the exact GELU can no longer be put on a GPU with the tanh approximation

Every GPU backend's MLP kernel has two activations, tanh-GELU and SiLU, and picks one from a number the decoder hands it. The admission
check let any other activation through as if it were tanh-GELU.

- **A GPT-2 checkpoint that declares `activation_function: "gelu"` now decodes on the CPU under Metal.** It was admitted to the GPU and
  ran `gelu_new`'s tanh approximation, which differs from the exact function by up to 4.73e-4 per activation. The released GPT-2
  checkpoints use `gelu_new` and are unchanged. `DecodePath()` and `serve check` name the reason: `non-gated-gelu-erf`.
- **Spark-X2.5 was never affected, and now cannot be.** Its gated MLP uses the exact GELU; two other gaps keep it on the CPU today, and
  the activation is now a third, named `gated-gelu-erf`, so lifting the first two cannot put it on a GPU with the wrong activation.
- **Any other activation in a gated MLP declines too** (`gated-act-unknown`), until a backend has a kernel for it.
- Gemma, whose gated MLP uses tanh-GELU, is admitted as before.
- **A model the GPU runner cannot express now says which shape stopped it**: `arch is not eligible for the resident decode runner: own
  forward, not bridged`, for example, where the message ended at "runner".

### Changed — `docs/hardware-matrix.md` says why each family decodes on the CPU

The matrix gains a generated section, "Why a cell reads CPU". For each family and backend it lists every reason, not only the first one
the load path reports: the runner shape, the features the backend lacks, the activation hazard, the MoE router's capacity.

- It is generated from the same checks admission runs, and a test fails when a cell and its reasons disagree.
- **It shows two reasons that a first refusal hid.** Kimi K2 on Metal lacks latent-KV attention and also has 384 experts where Metal's
  router kernel routes 256. Spark-X2.5 lacks its activation as well as its attention output gate.
- **Phi-3 and Phi-4 get a note.** Their row reads a configuration the loader does not pick: a GGUF loads at `--quant q4k` on CUDA and
  runs on the GPU, and on Metal it does only with an explicit `--quant q4k`.

### Added — `serve check` tests tool calling on `/v1/messages` at a real agent's schema size

A new row, `tools, harness, Messages`, sends the same dozen tools and prompt as `tools, harness-scale` through the Anthropic
route, which is what Claude Code speaks. A model that does not call the tool is a skip, as on the OpenAI row. A `tool_use`
block a client could not use is a failure: no `id`, another tool's name, an `input` that is not a JSON object, or a
`stop_reason` other than `tool_use`.

### Security — the web UI has a content policy and survives hostile text; Copy drops hidden characters; smaller server and build hardening

The rest of the low findings from the 2026-10-12 security audit. None had a known way to be used against a default server.

- **The web UI is served with a full `Content-Security-Policy`.** Scripts, styles and requests come from the server itself and
  nowhere else; inline scripts and handlers are refused. The page already writes model output as text and never as HTML; this
  is the browser's second check behind that. `TestWebUI_contentPolicyInBrowser` opens the page from its real handlers in
  headless Chrome: the page does its work with no violation, and each thing the policy forbids is refused.
- **A long line could freeze the chat.** The Markdown renderer matched table separators, headings and code fences with patterns
  whose cost grows with the square of a line's length, on every frame of a streaming reply: a table row followed by a line of
  80,000 spaces took 18 s. Those three are now read with index loops (1 ms), on about a million generated lines the new readers
  agree with the old patterns, long inline text is parsed in pieces of 4,096 characters, and quotes or lists nested more than
  64 deep are shown as text (50,000 `>` on one line overflowed the stack).
- **Copy no longer carries characters you cannot see.** A reply could show one command and put another on the clipboard, using
  control characters, bidirectional overrides or zero-width characters. Copy now drops them, on code blocks and on messages, and
  what was hidden becomes visible in what is pasted. A joiner inside an emoji sequence or between Persian or Indic letters is
  kept.
- **A link needs two slashes.** `[x](http:v1/models)` was a live link, and a browser resolves it against the page's own address.
  Only `http://`, `https://` and `mailto:` links are live.
- **The HTML preview makes no request, and now a browser test says so.** A previewed page that tries a script, a redirect, a meta
  refresh, images, styles, fonts, frames and media reaches a local listener zero times, while the same page in a frame that may
  run scripts reaches it seventeen ways. On a browser where that second frame cannot reach the listener either, the gate
  reports the check as not verified instead of passed. **Fixed on the way:** the first click on Preview showed nothing (the frame was created
  hidden, so it took a second click).
- **A web load of a path outside the pull cache gets one refusal**, whether or not the path exists, so a page cannot learn which
  files are on the machine from the wording.
- **The API key is compared as SHA-256 digests**, so the time a refusal takes no longer depends on the length of the key tried.
- **`--admin-socket` is refused in a directory other users can rewrite** (group- or world-writable and not sticky; `/tmp` still
  works), and the socket is at mode 0600 from the moment it can be reached: it is bound inside a private directory and renamed
  into place. Before, a client that connected between the bind and the `chmod` kept its connection.
- **Build scripts.** `cuda/build_ptx.sh` no longer looks for the CUDA compiler library under `/tmp`, where any user could plant
  one; `scripts/bench_compare.sh` builds its binary into a `mktemp` directory.
- **Every shipped GPU kernel is checked against its source, in CI.** `go run ./cmd/gate ptx` rebuilds each
  `cuda/testdata/*.ptx` at the NVRTC version the file records and compares bytes; the `cuda` CI job runs it with both versions
  installed. The check inside `gate gpu` had been skipping the seven f16-KV twin files (`*_kv16.ptx`), which have no source of
  their own name; it now rebuilds them from the kernel they are built from.

### Security — a loopback server refuses a foreign `Host`; the tool prompt no longer lets a message forge a turn; a wider embedding table is refused at load

- **DNS rebinding.** A web page open in your browser could re-point its own name at `127.0.0.1` and then read every reply from a default `serve` (the browser sent `Host` and `Origin` both naming the page, which the same-origin check accepted). A listener bound to the loopback now answers only `localhost`, `127.0.0.1`, `[::1]` and the `-addr` host, and refuses any other `Host` with `421`. **If a reverse proxy on the same machine forwards a public name to the loopback port, add it with `-allowed-hosts`.** A listener bound beyond the loopback is unchanged. `demo/agent`'s `agent-web` has the same guard.
- **Turn forgery through tools.** With `tools` declared, a ChatML, Llama 3 or Gemma 4 prompt was tokenized as one control-token-aware string, so a marker typed into a user message, a tool result or the system prompt (`<|im_end|>`, `<|eot_id|>`, `<turn|>`, `<tool_response>`…) became a real control token and could forge a turn. The tool prompt is now built from segments, as the ordinary chat prompt already was: the family's own markers are control tokens and everything a caller wrote stays text. The prompt text is unchanged byte for byte, and on legitimate input the token ids equal the whole-string encode (checked on the qwen2.5-coder, llama3 and gemma4 vocabularies). Mistral gets the same treatment, ordinary and tool prompt alike: its `[INST]`/`[/INST]` markers are control tokens from v0.3 and plain text in v0.1, so the renderer asks the checkpoint's vocabulary which are tokens (checked against both versions' real vocabularies: identical ids on legitimate input, and a forged marker adds no token; the v0.3 `[INST]` could be forged before).
- **The HTML preview in the web UI no longer runs scripts.** A script in the preview frame could redirect the frame to a URL it built, carrying text the model had been given; the v0.19.0 note that a preview "cannot make a network request" overstated it. The preview is now a static render (JavaScript demos in the Preview button no longer run); the CSP still blocks every subresource.
- **A crash from one request.** A panic inside a job (`/v1/jobs`), a batch line or a batch's finalizer ended the whole process, because `net/http` recovers only its own handler goroutine. Each now fails just that job, line or batch (a generic `internal error` to the client, the stack on stderr). A batch is also capped at 10,000 requests (413 above it), `stop` at 16 sequences and a request at 128 tools (400 above), and a WAV whose declared sample rate would need a multi-million-tap resample filter is refused before the filter is built.
- **Out-of-range expert from the gpt-oss router (CUDA, Metal).** When no expert score beat the floor (every score NaN, from a crafted router or an overflowed activation), the router emitted expert `0xFFFFFFFF`, a row offset about 2^32 rows past the weights, which on CUDA kills every resident on the context. It now takes the lowest expert not yet chosen. The Metal routers had the same defect and are fixed the same way: the one-thread kernel, the one decode uses and the batched one prefill uses, which write the same bytes as each other on every input and the same bytes as before whenever a score is there to pick.
- **An absurd `feed_forward_length`** in a config or GGUF (2^40) made the decode scratch request terabytes, a fatal out-of-memory with no tensor in the file to give it away. Every feed-forward width is now bounded at load.
- **The web UI's Stop button was never shown.** Two elements had `id="stop"` (the stop-sequences box and the button), so the page's Stop handler and its show/hide landed on the box, which came first; the button stayed hidden for good and only Esc stopped a reply. The button is now `stop-btn`, and the browser gate drives and checks the real button. The page also refuses to be framed (`frame-ancestors 'none'`) and sends no Referer.
- **`.giw` embedding width.** A serialized model whose `Embed`, `LMHead`, `PosEmbed` or per-layer embedding table declared more columns than the architecture's hidden width passed every load check, and the first decoded token then wrote past a scratch slice. `validateShapes` now refuses it at load, naming the table. (aikit v1.70.1 and earlier also lack the length check in `DequantizeRowInt8`; fixed in aikit's next release.)

### Changed — under `--backend webgpu`, a text prompt on a 4-bit model prefills in one batched pass

At the default quant (`int4`) a dense model under WebGPU took its prompt one token at a time on the GPU: the batched prefill
existed only for 8-bit weights. It now takes 4-bit weights too, so a prompt of 8 tokens or more goes through in one pass (in
blocks of 512 tokens), and it gives the same logits as the token-by-token loop, bit for bit, so replies do not change. Qwen2.5's
q/k/v bias is covered at `int4`. Read in process, not through the server yet
([the record](docs/tasks/task-multimodal-support-2026-10.md), "S12.4b-1 and S12.4b-2"): on an M1 Pro a 1,024-token prompt on a
2B model prefilled in 8.2 s against 24.8 s, and on an RTX 2070 SUPER through Vulkan a 1.5B took 1.4 s against 10.9 s. It applies
on Apple GPUs and on Vulkan; on any other WebGPU backend the token-by-token loop still runs. `GOINFER_BATCHED_PREFILL=0` turns
it off.

**Gemma 3 and Gemma 4 take the pass too**, the small Gemma 4 models (E2B, E4B) with their image turns, again with the same
logits bit for bit. Before the attention kernel below they gained less: 300 tokens on Gemma 4 E2B
prefilled in 9.0 s against 15.2 s on the M1 Pro and in 2.7 s against 5.8 s on the RTX 2070 SUPER (in process).

**A long prompt on a Gemma model no longer takes a minute.** Every Gemma 3 and Gemma 4 has attention heads of 256, and a head
wider than 128 used a kernel that pays about ten synchronisations for every key, in prefill and in decode alike. Such a head
now gets the kernel narrow heads use (each GPU thread owns keys, one reduction a block of keys), and the batched pass runs it
once a layer instead of once a token. On Gemma 3 4B a 1,783-token prompt now reaches its first token, through the server, in
**4.8 s against 68.9 s** on the RTX 2070 SUPER and in **30.5 s against 172.4 s** on the M1 Pro (five alternating rounds each); a
decode step at that depth went from 72 ms to 41 ms on the RTX 2070 SUPER (in process). The pass still gives the token-by-token
logits bit for bit. It applies to a float32 KV cache (the default); `--kv f16` and `--kv i8` keep their kernels.

The decode kernel sums in another order, so **Gemma's replies under WebGPU can differ in wording from the previous build's**. They
are not further from the model: on 64 prompts against the float32 forward the new kernel agrees on 85.11% of next tokens and the
old on 85.45%, with a KL ratio of 0.996 (RTX 2070 SUPER; "S12.4c", "S12.4c-b" and "G-S12.4c-6" in the record). Not covered,
and unchanged: the mixture-of-experts families, the recurrent ones, and Gemma 3's image turn, which still prefills on the CPU.

### Changed — under `--backend webgpu` on Vulkan, a Qwen2.5-VL image turn prefills on the GPU

An image turn on Qwen2.5-VL prefilled on the CPU and uploaded the result, because its image rows carry three rotary positions
each and the GPU pass knew one. The pass now takes them, and on Vulkan it is used. Its positions are exact (the first layer's
keys match the CPU's to 0.99999998). The two routes quantize activations at different points, so **a reply can differ in wording
from the previous build's**; against the float32 model the new route is not the further one. On 94 prompts over 19 images on
an RTX 2070 SUPER: top-1 agreement with the float32 forward 92.79% against the CPU route's 92.55%, mean KL 0.0988 against
0.0996 ([the record](docs/tasks/task-multimodal-support-2026-10.md), "G-S12.4b-4a-5"). One request, exploratory: 19.7 s
against 43.9 s; the served timing is not read yet. On Apple GPUs the CPU route is the faster one and stays in use.

### Fixed — under `--backend webgpu`, the 8-bit batched prefill drifted from the token-by-token result on longer prompts

With `--quant int8int8` the batched prefill was meant to give the token-by-token loop's logits exactly, and on a real model it
stopped doing so somewhere past 20 tokens (cosine 0.9993 at 64 tokens on a 2B model). It stored each activation as a float and
quantized it in a second step, where decode quantizes inside the step that computes it, and a rare value rounded the other way.
The pass now quantizes the way decode does and matches it bit for bit at 64 and 300 tokens.

### Added — `--quant bf16` and `--quant f16`: a 16-bit checkpoint held at half f32's memory, bit-identical to f32 (CPU)

A bf16 (or IEEE half) safetensors directory loaded with `--quant bf16` (`f16`) keeps each matmul weight as 16-bit bit patterns and
widens 32 rows at a time into the f32 kernel, so the forward is the f32 forward bit for bit, at half the resident weights.
On `qwen2.5-0.5b-instruct` through `serve --backend cpu`: 1.6 GB resident against 4.3 GB for f32, and a greedy reply byte-equal to
f32's. It exists for the case that f32 does not fit and a lossy quant would change the answer (it was built for the Mellum2.1
investigation, whose 24 GB bf16 model f32 would have doubled). **CPU only, safetensors directories only**: a GPU backend, a `.gguf`
and a `.giw` refuse it by name, and it builds no sidecar. On an M1 Pro (aikit v1.70.1's NEON widen; by day, so exploratory,
[`docs/measurements/bf16-neon-widen-2026-10-11.md`](docs/measurements/bf16-neon-widen-2026-10-11.md)) the same model decodes at 36.4 tok/s with
`--quant bf16` against 12.9 for f32, **2.82 times, at 0.35 of the resident memory**, with the replies byte-equal; the widen alone is 7.76 times
the scalar loop it replaced (served bf16 decode on v1.70.0's scalar widen: 19.5 tok/s). It is the exact mode, and its speed against int4
was not measured. The widen is AVX2 on amd64 and NEON on arm64. Needs aikit v1.70.1 (`linalg.WrapBF16` and the other 16-bit `WeightMat`
constructors; v1.70.0 has them with a scalar widen on arm64).

### Changed — the sidecar's file name carries the format version, so two builds on one box stop rebuilding each other's

A sidecar is now `<model>.<quant>[.e4h].<target>.v16.giw` (the number is the weights format version this build reads), where it
was `<model>.<quant>[.e4h].<target>.giw`. A release binary and a dev build at different formats each keep their own file; a switch
between them costs nothing. A sidecar left under the old name by an earlier build is used when it already loads as this build's
format (it is hard-linked to the new name, no transcode); one in another format is left alone. **Nothing deletes an old-version
sidecar**, since another build may be using it: after a format bump the old file stays, as large as the model, until you remove
it. The build prints a note when it leaves one behind. `fit` finds the versioned name too
([`docs/giw-bundles.md`](docs/giw-bundles.md), "One version"). A script that builds the name itself needs the `.v16` segment.

### Fixed — `Model.Close` during a generation, and a generation after `Close`

`Close` while a generation was running released the Metal device under an open decode chain and killed the process
(`panic: send on closed channel`, on a library goroutine that cannot be recovered); on a `.giw` model a `Generate` after
`Close` was a SIGSEGV. `Close` now cancels every generation in flight, waits for each, and only then releases the weights
and the device; a generation it ends reports the new `decoder.ErrClosed` from `Generation.Err`, and a generation started
after `Close` is refused with the same error and a closed channel; the calls that read the weights for a caller (`HiddenLast`,
`PromptHidden*`, `PromptLogitsMany`, `ForwardCapture`, `OutputEmbeddingRow`, `NewBlockSpec`, `LoadAdapter`) are guarded the same way. The contract is written in
[`docs/use-from-go.md`](docs/use-from-go.md#closing-a-model) and on `Model.Close`. The Metal case itself needs the Mac to
confirm (`metal/close_during_generation_test.go`); the CUDA resident path is tested (`cuda/close_during_generation_test.go`).

### Added — speech to text: `POST /v1/audio/transcriptions`, and `input_audio` for Qwen3-ASR and Voxtral Mini

`serve --model <whisper checkpoint>` answers OpenAI's `POST /v1/audio/transcriptions` from a pure-Go Whisper in float32 on the CPU,
held to transformers' own generation token for token on `whisper-small`: 73 LibriSpeech clips come out byte-equal, 6.70% WER on
both sides. Audio longer than 30 s is transcribed window by window; the response formats are `json`, `text`, `srt`, `vtt` and
`verbose_json`; OpenAI's decode policy (temperature ladder, compression-ratio and log-probability fallback, silence skip) runs by
default. `prompt`, `stream` and word-level timestamps are refused by name. Chat models take `input_audio` too: **Qwen3-ASR**
(`qwen3_asr`; serve opens the assistant turn with `language`, which took int4's WER on the 73 clips from 8.26% (33 replies led by a
control token) to 5.13% against float32's 4.09%) and **Voxtral Mini** (float32 byte-equal to transformers on a 5.9 s and a 36 s clip,
int4 with 0 word edits against float32 on both). Only English clips and `whisper-small` are checked
([`docs/server.md`](docs/server.md), "Speech to text"; [`docs/tasks/task-multimodal-support-2026-10.md`](docs/tasks/task-multimodal-support-2026-10.md), S14).

### Added — Qwen3-VL-30B-A3B (`qwen3_vl_moe`): images through a mixture-of-experts decoder, checked on the CPU

The decoder, the vision tower and the whole model (CPU, int8int8 and int4) are checked against Hugging Face float32 (the 30B at int4
agrees with the reference on 92.5% of positions). On CUDA with expert paging (`--moe-cache-experts`, the only way the 8 GB card holds
it) the served check against the CPU arm **read FAIL** on one request (a counting token the two paths resolve differently, both replies
fluent); a re-read after the expert-major rounding fix is queued, and until it reads, treat that path as unvalidated
([`docs/tasks/task-multimodal-support-2026-10.md`](docs/tasks/task-multimodal-support-2026-10.md), S10, G-S10q-d).

### Changed — `--windowed-kv` is on by default (CUDA only)

A sliding-window layer keeps `window + 512` KV positions instead of the whole context, so a mixed sliding/full model fits a longer
context in the same VRAM. Texts were identical across two A/B passes and eight sessions; decode speed pooled at 0.987 and 0.991 of
full KV (the registered bar was 0.98), and a 1% to 2% cost is not excluded. It engages only on the CUDA resident path for a model
with sliding-window layers and a context above the window. **A turn that diverges more than 448 tokens before the end of what the cache
holds (up to 1,024 with VRAM to spare) re-prefills the whole prompt** (see the Fixed entry on reuse after a dropped reply): `--windowed-kv=false` is the opt-out
([`docs/tasks/task-cuda-windowed-kv-2026-10.md`](docs/tasks/task-cuda-windowed-kv-2026-10.md), sections 12 and 13).

### Added — Whisper and Voxtral's audio encoder on the GPU under `--backend cuda`

The speech route and Voxtral's `input_audio` ran their encoder on the CPU. Under `--backend cuda` it now runs on the device
(`--vision-device cpu` keeps it on the CPU): `whisper-small`'s 30 s window 1.74 s to 0.13 s (13.6 times) and Voxtral's tower
8.84 s to 0.75 s (11.9 times), float32, per-position cosine against the CPU encoder at least 0.99999999; the 73 LibriSpeech clips
come out byte-equal to transformers' and to the CPU encoder's. Where the layers do not fit next to a resident decoder (int4
Voxtral on an 8 GB card), the encoder streams them one at a time over the bus instead: bit-identical output, 1.0 s a window, and a
served 36 s clip 49 s to 34 s. Needs aikit v1.69.0 (`audio.WhisperDevice`). The Whisper decoder's cross-attention is also
1.95 times faster on every backend
([`docs/tasks/task-multimodal-support-2026-10.md`](docs/tasks/task-multimodal-support-2026-10.md), S14.6).

### Added — `Tokenizer.NewStream`: a streaming detokenizer

The smallest program in [`docs/use-from-go.md`](docs/use-from-go.md) printed each token with `tok.Decode([]int{id})`, which on a
SentencePiece tokenizer drops every piece's leading space (`ThecapitalofFranceisParis.`) and cannot hold half of a multi-byte
character. `tok.NewStream()` returns a `tokenizer.Stream`: `Write(id)` returns the text that is complete so far, `Flush()` the
rest, and the joined text equals `Decode` of all the ids (checked on 41 real tokenizers, byte-level and SentencePiece). The docs
and `examples/embed` use it.

### Fixed — under `--backend webgpu` on an Apple GPU, Gemma 3 misread images

The WebGPU vision tower's GELU overflowed to NaN on Apple's GPU for the activations the tower reaches at real size, and
the corrupted features made the model misdescribe images: an invoice came back as "a map of the city of Vinotai, Ireland".
The tanh argument is now clamped, as the decoder's kernels already did. On five test images the tower's output went from
a cosine of 0.30-0.36 against the float32 CPU tower to 0.87-0.985 (it is an int8 tower), and all five are read correctly.

### Changed — under `--backend webgpu`, Gemma 3's vision tower runs on the CPU in float32 by default

The WebGPU tower is now opt-in: `--vision-quant int8` for the int8 one, `--vision-device gpu` (or `--vision-quant f32`)
for a new float32 one that matches the CPU tower to a cosine of 0.9999996 a token. On an M1 Pro the float32 device tower
encodes an image in 0.43 of the CPU tower's time (10.5 s against 24.3 s, the median of five interleaved pairs, 2026-10-11).
The CPU tower is still the default in this release; the device towers have not been timed on a discrete GPU ([`docs/tasks/task-multimodal-support-2026-10.md`](docs/tasks/task-multimodal-support-2026-10.md), S12.3a).

### Added — the Gemma 4, Qwen2.5-VL, Qwen3.5+, Qwen3-VL and GLM-OCR vision towers on WebGPU, opt-in (`--vision-device gpu`)

Under `--backend webgpu` these vision towers can now run on the GPU in float32: `--vision-device gpu` asks for it, and
without it each tower stays on the CPU as before. Each one's image features match its CPU tower's on real checkpoints:
Gemma 4 E2B's to a cosine of 1.0000000 on every soft token of five test images, Qwen2.5-VL 3B's to 0.9999965, Qwen3.5
0.8B's to 0.9999993, GLM-OCR's to 0.999987 and Qwen3-VL 2B's (its DeepStack sets included) to 0.9999985, the lowest row
in each case. On an M1 Pro each
device tower encodes a large image in 0.36 to 0.49 of its CPU tower's time (medians of five interleaved pairs, 2026-10-11:
Gemma 4 E2B 0.37, Qwen3.5 0.8B 0.36, GLM-OCR 0.41, Qwen2.5-VL 3B 0.49), and an image turn's time to first token falls to
0.47 to 0.84 of what it is with the CPU tower. The CPU towers are still the default in this release. On a very small image
(a 6 by 8 grid of patches) the GLM-OCR device tower was slower than the CPU's
([`docs/tasks/task-multimodal-support-2026-10.md`](docs/tasks/task-multimodal-support-2026-10.md), S12.3d to S12.3f).

### Added — Gemma 4 26B's feed-forward block on WebGPU (checked on tiny fixtures only)

`--backend webgpu` no longer declines a Gemma 4 model whose layers carry the parallel dense and MoE feed-forward (the
26B-A4B): the decode runner now has that block. It matches the CPU on three tiny fixtures of that shape (every layer and
every logit vector at a cosine of 1.0000000). No real 26B has run under WebGPU: the model fits neither test machine's
GPU memory there, so treat it as unvalidated at real size
([`docs/tasks/task-multimodal-support-2026-10.md`](docs/tasks/task-multimodal-support-2026-10.md), S12.2).

### Added — Gemma 4 E2B and E4B decode on the GPU under `--backend webgpu`

The two small Gemma 4 models ran on the CPU for the whole model under WebGPU. They now decode resident on the GPU, text, image
and audio turns alike; the vision and audio towers still run on the CPU there. On one MacBook, against the CPU decoder at int4:
E2B agrees with it as closely as a reference model does (96.3% of positions against 95.6%); E4B agrees at 93.1%, 2.5 points under
that reference, which is the level it reads on CUDA. A served image request on E2B gave a correct reply that first differs from
the CPU's at a token the CPU itself was 75% sure of, so replies under WebGPU can differ from the CPU's in wording
([`docs/tasks/task-multimodal-support-2026-10.md`](docs/tasks/task-multimodal-support-2026-10.md), S12.1).

### Fixed — an image turn on a dense Gemma 4 under WebGPU could not upload its prefill

The upload that carries a CPU-prefilled image turn to the GPU used one attention shape for every layer, so on a model whose
layers differ it refused a prefill of a few tokens and grouped an int8 KV cache wrongly. No shipped checkpoint that fits a
tested box took that path; it is fixed before one does.

### Fixed — a zero `decoder.Options` loads a cpu-arm64 `.giw`

`decoder.Load(path, Options{})` on a `.giw` prequantized for cpu-arm64 failed with "Backend \"\" needs canonical bytes —
rebuild with `go run ./cmd/prequant`", although the zero `Backend` is documented as the CPU and `Backend: "cpu"` loaded
the same file. The zero value now loads it on the CPU (library surface review M5).

### Added — `/v1/models` publishes `context_length` and `max_model_len`

The same number as `context_window`, under the names Hermes and Oh My Pi read. Without them both assume a 128K window
and overrun a smaller served one.

### Fixed — `/v1/responses` reads tools in the Responses API's own shape

`/v1/responses` decoded `tools` only in the Chat Completions nesting (`{"function":{"name":…}}`), so a tool sent in the
Responses shape (`{"type":"function","name":…}`), as Codex and every harness's Responses mode send it, reached the
prompt with an empty name and no schema while the request returned 200. Both shapes are now read, on both routes, and
so is a Responses-shaped named `tool_choice`. Tool types the server cannot run (`custom` freeform-grammar tools,
`web_search`, `tool_search`, `namespace`) are left out of the prompt and named in an `X-Goinfer-Tools-Dropped` header.

### Fixed — on an amd64 CPU without AVX2, a quantized model no longer stops with an illegal instruction

The activation quantizer that every quantized matmul runs called its AVX2 kernels with no CPU check, so on an amd64 CPU without
AVX2 (or under an OS that does not save the wide registers) the first quantized forward crashed. It now takes the scalar path
there. On a CPU with AVX2 the output is unchanged, and arm64 is not touched. The fix is aikit v1.67.1, which every module now
pins; aikit tested it under an emulated pre-AVX2 CPU, and goinfer has not been run on such a machine.

### Changed — on macOS a cold `.giw` that fits in memory is prefetched before a load on the CPU

macOS reads little around a page fault, so a cold bundle's first reply was slow for a different reason than on Linux: the CPU decode
pulled the weights in a page at a time. Before a load on the CPU backend, a bundle that is not in memory and fits in three quarters
of the available memory is now prefetched (`MADV_WILLNEED` over its mapping), dense or MoE; one that is paged or does not fit loads
as before. On a 16 GB Mac in use that means small bundles. No weight or logit changes. In its gate on one 16 GB MacBook (four
interleaved pairs a cell) a cold 7 GB MoE reached its first reply in 5.4 s instead of 8.8 s and a dense 7B in 4.1 s instead of
5.5 s. A load on Metal is left as it was: with the same prefetch the 7B's first reply came 4% later (3.87 s against 3.73 s), so the
gate's kill rule took it off Metal ([`docs/completed/task-giw-cold-load-2026-10.md`](docs/completed/task-giw-cold-load-2026-10.md)).

### Changed — a cold MoE `.giw` is read front to back before it is loaded (Linux)

Loading a `.giw` walks every matrix's header through the file's mapping, and the kernel reads around each page it faults in. On a
bundle of thousands of small expert matrices that walk read nearly the whole file in scattered pieces. On Linux the load now
decides before the walk: an MoE bundle that is not in the page cache and fits in memory with room is read front to back first (the
load says so on stderr); one that is paged with `--stream-weights`, or larger than the installed memory, has the read-around turned
off for the walk; a dense bundle and a file already in the page cache load as before. No weight or logit changes. In
its gate on one Linux box (btrfs, NVMe, CPU backend, four interleaved pairs a cell) a cold Qwen3.6 35B reached its first reply in
23.0 s instead of 38.5 s (0.597) and Mellum in 7.7 s instead of 12.6 s (0.613); a dense 7B was level (1.001), and a paged 35B that
cannot stay in memory read 2% of its file at load instead of 93% ([`docs/completed/task-giw-cold-load-2026-10.md`](docs/completed/task-giw-cold-load-2026-10.md)).

### Fixed — a MoE model with `--moe-cache-experts` on CUDA gave a repeated prompt a different answer than a fresh one

With expert caching on, the batched prompt pass ran its MoE feed-forward through an expert-grouped path (on by default
since 2026-09-21) that was meant to be bit-identical to the token-by-token path and was not: it wrote each routed
expert's weighted output to a scratch buffer and added it afterwards, where the token-by-token kernel adds it in one
fused multiply-add. The two differ in the last bit of the residual, and the int8 requantization and expert routing
downstream turn that into different tokens some dozens of tokens later.
- **What it looked like:** the first request of a prompt and the same prompt sent again (which reuses the prompt's
  prefix and recomputes its last few tokens one by one) returned different text; and a model run with
  `--moe-cache-experts` did not match the same model fully resident. Both are deterministic, not a race. Seen on
  Mellum2.1 on an 8 GB card; Gemma 4's MoE path had the same construction.
- **Fix:** the expert-grouped path now stores each expert's output unweighted and folds it in rank order with the same
  single fused multiply-add (`moe_fold_wacc`, a new kernel in its own file; the audited `moe.ptx` is unchanged). The
  fold is one launch per rank, as before; the prompt pass's speed has not been re-measured.
- **Gate:** `TestMoEExpertMajorCUDA_residualIdentical` compares the f32 residual of every prompt row, expert-grouped
  against token-by-token and against the fully resident build, on four tiny fixtures. The earlier gate compared the last
  row's logits and passed throughout: on the old code the residuals differ on 13% to 32% of elements while the logits
  agree to the bit.
- `GOINFER_CUDA_MOE_EXPERT_MAJOR=0` still selects the token-by-token path.

### Changed — `.giw` weights format v16: one layout, and it is the only one read (breaking for a hand-built or embedded bundle)

This build writes weights format v16 and reads only v16; the bundle frame stays v3, and its v1 and v2 forms are no longer read.
[`docs/giw-bundles.md`](docs/giw-bundles.md) has the layout and the policy ("One version").

- **Sidecars rebuild by themselves.** A sidecar written by an earlier build fails its freshness check on the first load and is
  transcoded again from the source beside it, once.
- **A hand-built or embedded `.giw` from an earlier build is refused**, with `format vN, this build reads v16 — delete the sidecar
  (it rebuilds) or rebuild with go run ./cmd/prequant …`. Rebuild it with `cmd/prequant`.
- **Two builds on one box rebuild each other's sidecars** (until the next entry: sidecar names now carry the version). A build
  from before this change refuses a v16 sidecar as too new and rewrites it in its own format; this build then rewrites it
  again. Each switch costs one transcode per model.
- What left the layout: int4 kinds 4 (canonical plus row4) and 7 (a Metal-only single tensor), the float32 copy of every int4 scale
  array that a `-target metal` file carried beside the binary16 one, and the header's legacy quant enum. A `-target metal` file is
  smaller by those float32 arrays; a file for any other target keeps its size.
- On Metal a single int4 tensor's group scales now bind in place from any bundle, not only from a `-target metal` one.
- Removed from the serialization plumbing (Experimental tier): `decoder.SerializeWeightsRow4`, `decoder.SerializeWeightsToRow4` and
  `(*decoder.Model).Int4ScalesF16`. Each weight's own `Int4ScalesF16()` is the scale storage.

### Changed — Command-R7B and Command-R prefill on the GPU on Apple silicon

Metal's batched prefill now runs the Cohere family: a bias-free LayerNorm, its parallel attention-and-MLP block, and its logit scale
are in the pass. On an M1 Pro a 512-token Command-R7B prompt prefills in 2.5 s instead of 23.4 s (exploratory). Against the CPU at int4
the batched prefill's last token reads cosine 0.996 and the decode after it flips no token.

### Changed — GLM-OCR prefills on the GPU on Apple silicon, image turns included

Metal's batched prefill now runs GLM-OCR (its pairwise rotation kernels were already built), and so does the GPU image prefill for
its image turns. On an M1 Pro the test invoice's prefill went from about 5.7 s to 1.2 s and the whole run to 14-16 s, with a reply
byte-identical to the CPU decoder's (exploratory).

### Fixed — Metal's batched prefill no longer runs a model whose dimensions it cannot handle

Its matrix kernels need every reduction length (hidden size, attention output width, FFN width) to be a multiple of 32. An int4 model
always is; a native int8 model need not be, and one that was not got admitted and produced unrelated logits with no error (found on a
48-wide test model, cosine 0.22 against the CPU). Such a model now prefills sequentially. No real checkpoint is affected.

### Changed — building a `.giw` from a safetensors directory streams one layer at a time

`prequant` (and the sidecar `goinfer-serve` and `goinfer-chat` build for a model directory) loaded the whole model into
memory before writing the `.giw`. It now writes the header, then builds, writes and frees one layer at a time, and reads
the embedding in blocks of rows.
- **Memory:** on an M1 Pro, Command-R7B's sidecar peaks at 2.3 GB instead of the 8.3 GB that was refused without a fit-guard
  bypass, and GLM-OCR at 0.41 GB instead of 1.67 GB. The bundle is identical apart from the recorded quant label, which a
  streamed bundle leaves for the reader to infer, as streamed GGUF bundles already do.
- **Time:** the build is slower where the old one loaded layers in parallel (GLM-OCR 3.2 to 7.5 s).
- **Not covered:** a LoRA merge and the gpt2 layout still build the whole model.

### Changed — GLM-OCR, Command-R, Command-R7B and Aya run on the GPU on Apple silicon

These families rotate their positions GPT-J pairwise, and Metal's rope kernels were NeoX half-split only, so Metal ran them
on the CPU. Metal now has pairwise twins of its rope kernels, and every other family keeps exactly the kernels it had.
- **GLM-OCR:** the test invoice decodes at 92-95 tok/s against about 42 and finishes in about 20 s on an M1 Pro, with a
  reply byte-identical to the CPU decoder's (exploratory).
- **Command-R7B:** against the CPU at int4 per position, mean cosine 0.989 and worst 0.946, with no flipped token. The
  wrong kernels read -0.69.
- **Not covered:** Aya was not run on its real checkpoint. Neither family has a batched prefill on Metal yet, so their
  prompts prefill sequentially (Cohere) or on the CPU (GLM-OCR images).

### Changed — `goinfer-chat --image` runs GLM-OCR's vision tower on the GPU: an invoice in 23 s instead of 70 s on an M1 Pro

`goinfer-chat --image` always ran GLM-OCR's float32 vision tower on the CPU, even in the Metal and CUDA builds, where
`goinfer-serve` has run it on the device since S2. It now takes the same device tower serve does when the resolved backend is
metal or cuda and the binary carries one. A device that declines, or fails on an image, falls back to the CPU tower with a note.
On the M1 Pro the 1,656-token test invoice's tower went from 48 s to 5 s and the whole run from 70 s to 23 s, with a
byte-identical reply (exploratory, one run each). The decoder still runs on the CPU on Metal: it needs pairwise rope.

### Fixed — `ActQuantGroup` on Metal and WebGPU now runs on the CPU, as documented

A load with `Options.ActQuantGroup` set used to run Metal-resident at per-vector activation scales whenever the model family had no activation-outlier hazard: nothing on Metal reads the group, so the option was dropped without a word. Only CUDA residency implements per-group scales; on Metal and WebGPU such a load now declines to the CPU, which honours the group, and the decline names the option. Metal's q4k lane is unaffected. The CLIs set the group only for hazard families, which already ran on the CPU, so this reaches library callers.

### Fixed — chunked resident prefill no longer depends on whether another generation is decoding

With `Options.ResidentPrefillChunk` below Metal's batched-prefill floor (32 tokens with two KV slots), a prompt prefilled in chunks while another generation decoded came out slightly different (about 0.003 in log-probability) from the same prompt prefilled whole, because the first chunk ran on the other kernel class. A chunk below the resident's kernel floor is now raised to it. serve's default chunk (512) was never affected.

### Changed — KV session snapshots record the LoRA adapter (format v3)

`Session.Snapshot` now writes the name of the compute-time adapter the KV was built under, and `Model.LoadSession` rebinds that adapter, or refuses the snapshot when the model has not loaded it. A restored session that is then bound to a different adapter prefills cold instead of continuing from the other adapter's KV. Snapshots written by earlier builds (v2) are skipped on load, so each stored `-session-dir` session takes one cold prefill after upgrading.

### Fixed — `serve check`'s `stop sequences` row no longer fails on models that handle stop sequences correctly

The row asked a model to answer the bare line `Count: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.` with a stop at `5`. Qwen2.5-Coder-7B ("The count is now 10.") and the Gemma-4 26B ("The total count is…") never counted, so the row printed `FAIL` on a first run against a popular model. The prompt now says what to write (`Count from 1 to 10, separated by commas, and write nothing else.`). The row still fails a stop string that leaks and a reply that never reaches the stop. Checked on the 26B and Qwen2.5-7B-Instruct, both pass.

### Changed — the DeltaNet part of a hybrid's batched prefill runs on all cores, bit-identically (P26c)

A CPU profile of the 11 s, 684-token image prefill on Qwen3.5-0.8B showed 6.8 s of it in the DeltaNet conv, gates and recurrence, run one token at a time on one thread between matmuls that use all sixteen. `deltaNetCoreN` runs them over all the prompt's rows at once with the independent parts in parallel: the conv and q/k normalisation per row, the recurrence with the value heads in parallel (each head still walks its tokens in order), the gated norm per row. Every float operation of every element keeps its order, so the result is **bit-identical** to the per-token loop, recurrent state and conv window included (a test holds exact bit equality). Prefill 11 s to 4.6 s (62 to 149 tokens/s); time to first token for a 1024x640 image on the CPU backend 13.8 s to 7.7 s, and 10.7 s to 4.4 s for a resent image (exploratory, one run per cell; `docs/measurements/p26c-cpu-deltanet-fanout-2026-10-06/`). This speeds every long prompt on a Gated-DeltaNet model on the CPU through the batched forward (the embedding route and the image route), not only images.

### Changed — an image turn on a Qwen3.5 hybrid runs on the GPU on CUDA: 37 s to 3.6 s, and 0.3 s for a resent image (P26b)

On CUDA, an image turn on a Qwen3.5-style Gated-DeltaNet hybrid ran its whole prefill on the CPU (the resident path refused recurrent families), and the result was 37 s to first token for a 1024x640 image on a Qwen3.5-0.8B. The CUDA resident now prefills and decodes it: `rope_kv_mrope_batched` gained an interleaved layout mode (Qwen3-VL's and Qwen3.5's, beside Qwen2.5-VL's unchanged contiguous one; `rope_mrope_prefill.ptx` regenerated with the pinned NVRTC, which first reproduced the old PTX byte for byte), the decoder lets a resident that builds the recurrent state itself (`ResidentHybridMRoPEPrefill`) take the image prefill branch, and the recorded ids are forgotten before the attempt. **Dense hybrids only**: an MoE hybrid (the 35B-A3B) stays on the CPU path, because no image gate exists for it. On the 0.8B, time to first token is 3.6 s for a new image, of which 3.3 s is the CPU vision tower, and 0.30 s for a resend (exploratory, one run per cell, idle machine; `docs/measurements/p26b-cuda-hybrid-image-prefill-2026-10-06/`). Gates: the kernel against the CPU reference in both layouts; the tiny hybrid VL fixture end to end (cosine 0.99995 against the CPU, 0.99955 with the wrong layout injected); and a real-0.8B gate that is **a gross-error gate only**, because the resident sits about 0.97 cosine from the CPU's f32 on this model for any prompt, text included, which hides a layout error (documented with the controls). Reuse of a resident image prefix stays off for recurrent families, so a follow-up turn re-prefills on the GPU.

### Changed — an image turn on a Qwen3.5 hybrid prefills about 3x faster on the CPU (P26)

The image prompt of a Gated-DeltaNet model (Qwen3.5, and the Qwen3.6 and 3.8 MoE and dense variants) was run through the model one token at a time, which is decode speed (about 20 tokens/s on a 0.8B). It now runs the batched forward the embedding route already used, with every projection one matmul over the prompt and the m-RoPE positions applied to the full-attention layers; the DeltaNet recurrence stays sequential inside it. On Qwen3.5-0.8B on the CPU, time to first token for a 1024x640 image went from about 38 s to 13.8 s (a resend, with the tower's output cached, from 34.5 s to 10.7 s); exploratory, one run per cell (`docs/measurements/image-resend-2026-10-06.md`). **Not bit-identical to the old loop** (a batched matmul reduces in a different order), so a reply can differ in a word at temperature 0; the HF-golden tests (cosine 0.9999, argmax, continuation past the image), a new batched-vs-per-token test over four prompt layouts, and the real 0.8B gates (`TestQwen35VLReal_G2`, `TestServe_qwen35Image_G4`: exact reply text against HF for three images) all pass. A model with a layer pager, a capture request or the Olmo Hybrid layout still takes the per-token loop. CUDA users get the same gain, because their image prefill runs on the CPU; moving it onto the GPU is still open (queue P26).

### Added — EmbeddingGemma 2 embeds images

`/v1/embeddings` with EmbeddingGemma 2 takes images, in the same vector space as its text: an `input` element can be
`{"image": "<data: URI or base64>", "text": "..."}` or an OpenAI content-part array (`image_url` then `text`), mixed
with plain strings. The tower is aikit's Gemma 4 vision encoder, which this checkpoint shares; it loads on the first
image request. **Checked** on the real checkpoint against sentence-transformers over four images of different aspect
ratios, three input shapes each: identical ids; the tower on the reference's own pixels at cosine 0.999999996 or
better; and end to end at 1.000000000 in all twelve cases. The image is resized as the reference's processor does it,
torchvision's antialiased bicubic on the uint8 image, reproduced bit for bit (no pixel differs on the four gate images
or on twelve synthetic cases pinned from torchvision); `serve --embed-image-resize bilinear` (or
`Encoder.SetImageResize`) selects aikit's bilinear resize instead, which reads 0.99924-0.99986. Inline images only
(never a fetched URL), one per input, 16 per request. On a Mac the vision tower runs on Metal with the encoder
(1.000000000 end to end on the same twelve cases; about 1.2-2.0 s an image against 5.1-5.8 s for the CPU tower, an
exploratory read), through a weights export new in aikit.

### Changed — aikit v1.59.0

- **All five modules require aikit v1.59.0.** It carries the float32 tower exports the rebuilt Metal towers use (SigLIP,
  Qwen3.5+/Qwen3-VL, GLM-OCR) and Qwen3-VL's DeepStack.
- **`cuda` requires `gpu/qwencuda` v0.1.1.** In v0.1.0, an image too large for the memory beside the decoder killed the
  process; in v0.1.1 it is an error.
- **This branch builds from published tags again.** Its `go.work` no longer names the local aikit.
- **Text paths are unchanged.** The forward goldens passed, and only the parity manifest's dependency hashes moved.

### Changed — aikit v1.58.0

All five modules require aikit v1.58.0, which carries the pieces the entries below use: the Gemma 4 tower export, the
`audio` package, the reference bicubic resize and the Qwen3.5+ mmproj loader. Text paths are unchanged: the forward
goldens passed and only the parity manifest's dependency hashes moved.

### Added — Qwen3.5+ images from a GGUF `mmproj` (`--vision mmproj.gguf`)

`--vision` takes a llama.cpp vision projector file beside a Qwen3.5 or 3.6 GGUF model: unsloth's mmproj files, or the
`projector` layer Ollama ships with every `qwen3.5` and `qwen3.6` tag. The tower loads from it on the first image. On
Qwen3.5-0.8B the F32 and BF16 files and Ollama's blob give the checkpoint tower's features bit for bit (F16 within 7e-5).
A Q8_0 text model answers the same 32 tokens with either tower, and Ollama's 9B projector matches the 9B checkpoint
bit for bit. Startup refuses another family's projector, another model size's, or an mmproj beside a model that is
not Qwen3.5+, each by name. Qwen3.5 GGUF text models now carry their m-RoPE split, which an image turn needs; text is
unchanged. `docs/multimodal.md`, P8b.

### Changed — Gemma 4 images are resized like the reference processor

Gemma 4's image input now resizes with the reference processor's resampler: torchvision's antialiased bicubic, through
aikit's `Gemma4Preprocess` (it was bilinear). On four real images its pixels equal transformers' `Gemma4ImageProcessor`'s
exactly (`multimodal/gemma4_preprocess_pixels_test.go`). EmbeddingGemma 2 uses the same resize, now aikit's.

### Added — EmbeddingGemma 2 embeds audio

`/v1/embeddings` with EmbeddingGemma 2 takes audio, in the same vector space as its text and images. An `input`
element can be `{"audio": "<data: URI or base64 of a WAV>", "text": "..."}` or an OpenAI `input_audio` part. The WAV
is 16-bit PCM, mono, 16 kHz, up to 30 s; anything else is refused, not resampled. The tower is Gemma 4's audio
encoder, new in aikit (the conformer and its log-mel front end, in pure Go), and loads on the first audio request.
**Checked** on the real checkpoint against sentence-transformers over three clips, three input shapes each: identical
ids, the log-mel within 4.8e-7, every tower stage at cosine 1.000000, and every embedding at 1.000000000. On a Mac
the tower's blocks run on Metal with the encoder, at 1.000000000 on the same cases.

### Added — EmbeddingGemma 2 on Metal

On a Mac, `--embed-model` with EmbeddingGemma 2 now runs on the GPU when `--backend` resolves to `metal` (the default
there), still in float32, and falls back to the CPU with the reason if Metal declines (`--require-backend` refuses
instead). The attention runs as aikit's f32 GEMMs over blocks of query rows, never forming a full score matrix.
**Checked:** against the CPU forward on the tiny fixture at cosine 1.000000000 layer by layer (five planted defects
each fail it), and on the real checkpoint against sentence-transformers, 48 texts at cosine 0.999999989 or better.
**Speed, exploratory** (by day on an M1 Pro, not a speed result): 4.3x the CPU over those 48 texts, 1.2 s for a
1,771-token document against 5.1 s. `docs/tasks/task-embeddinggemma2.md`, Phase M.

### Fixed — a request with exactly one tool could never get an answer after the tool's result (`/v1/chat/completions`, `/v1/responses`)

With one tool in `tools` and `tool_choice` auto or absent, the reply was constrained to that tool's call from its first token on every turn, including the turn after the tool's own result, so the model called the tool again, forever. `serve check` reported it as `tools, OpenAI`: "turn two asked for the tool again instead of answering — the agent-livelock shape", and it did so on Qwen2.5-7B-Instruct as well as Qwen2.5-Coder-7B. The lone-tool constraint now applies only to the first call: it is lifted when the conversation already ends in a tool result and `tool_choice` is auto or absent. An explicit `required`, a named function and `none` behave as before, and a request with two or more tools never had the problem. After the fix `serve check` passes 9 of 9 on the Instruct model. (`docs/measurements/g39-lone-tool-livelock-2026-10-06/`.)

### Added — `serve -lenient-tool-calls`: read one fenced JSON call at the end of a reply as a tool call (off by default)

Qwen2.5-Coder-7B under opencode wrote its edit call as a ```` ```json ```` block, in prose, twice, and no edit happened (the cold-user run; `docs/queue-correctness.md` G39). With `-lenient-tool-calls`, a reply on the `<tool_call>` families (chatml, mellum2) is read as a call when exactly one fenced block is the last thing in it, its tag is `json` or none, it holds one object with only `name`, `arguments`/`parameters` and `id`, the name is a supplied tool, and the arguments validate against that tool's schema. A reply that fails any of it is prose as before, and nothing streams from the fence on until the turn settles. **It cannot tell a shown call from a meant one when a demonstration ends on one valid call, so it is off by default;** use it with a client that confirms before it acts. The cases, written before the code, are in `chat/fenced_tool_call_test.go`; measured under real opencode 1.18.29 with Qwen2.5-Coder-7B on CUDA (exploratory, `docs/measurements/lenient-tool-calls-opencode-2026-10-06/`): with an explicit read-then-edit prompt, 3 of 8 runs fixed the file with the flag and 0 of 8 without; with a vague prompt, 0 of 3 either way; `serve check`'s `tools, harness-scale` row goes from skip to ok. The model still asks for the file or answers in prose in most runs, and `serve check`'s other two failures (`tools, OpenAI` turn two, `stop sequences`) are unchanged.

### Changed — `serve` remembers each image's vision-tower output, so a resent image is not encoded again

A chat client resends the whole conversation every turn, so an image in the history was run through the vision tower every turn. The tower's output is now cached per loaded model, keyed by the SHA-256 of the image bytes (256 MiB of features at most, least recently used out first), and a hit hands back the same numbers: the reply is identical. The log says which happened: `vision: encoded a N-byte image in 3.4s` or `vision: reused the cached encode of this image`. **Measured effect, on a Qwen3.5-0.8B on the CPU: about 3 s of a 38 s time to first token** (exploratory, one run per cell, `docs/measurements/image-resend-2026-10-06.md`). The other 34 s is the prefill of the image turn, which on a Gated-DeltaNet hybrid runs one token at a time and is not helped by this; that is queued as P26. Where the tower is the slow part (a family whose prefill is batched), a resend now skips it, which that run did not measure.

## [v0.22.0] — 2026-10-06

### Highlights

- **EmbeddingGemma 2 at `/v1/embeddings`.** Google's 270M text encoder, on the CPU in float32, matched against
  sentence-transformers on the real checkpoint (48 texts, ids exact, worst cosine 0.999999987). A non-standard
  `task` field chooses among its 20 prompts; with none named, no prompt is applied, as sentence-transformers does.
  `dimensions` takes 768 and 512. Parity and the Metal device gate carry over from v0.21.0, unchanged code
  (`docs/measurements/release-v0.22.0/record.md`).

### Added — EmbeddingGemma 2 at `/v1/embeddings`, with a `task` field for its prompts

`--embed-model` takes Google's EmbeddingGemma 2 (`google/embeddinggemma-2`, the 270M text encoder; the vision and audio
towers in the same checkpoint are not loaded). It is a bidirectional Gemma 4-style encoder, so it is its own package,
`embeddinggemma2`, not a `decoder.Load` family: CPU, float32, mean-pooled and normalised as sentence-transformers does.
`dimensions` takes 768 and 512 and nothing else: the model card also lists 256 and 128, but on 341 sections of this
repo's docs they cut heading-to-section recall@10 to 0.89x and 0.68x of the full width, under the pre-registered 0.90x,
so they are not offered. **A non-standard `task`
field** picks one of the model's 20 named prompts (or `"none"`); without it `input_type` selects its query or document
prompt, and with neither no prompt is applied, sentence-transformers' own default. The prompt applied is echoed in
`goinfer_task` and the `X-Goinfer-Embedding-Task` header. **Checked:** a tiny fixture pinned with transformers' own
modeling code matches at cosine 1.000000000 layer by layer and is as close to a float64 run as the float32 reference,
with 12 planted defects all failing it; on the real checkpoint, 48 texts (10 to 1,771 tokens, four past the sliding
window) have sentence-transformers' ids exactly and its embeddings at cosine 0.999999994 or better
(`docs/tasks/task-embeddinggemma2.md`, Gate 2). Speed on an M1 Pro's CPU: about 1 s for a 450-token document and 3.8 s
for 1,771 tokens; sentence-transformers is about 2.4x faster.

## [v0.21.0] — 2026-10-06

### Highlights

- **The CLIs use the GPU by default.** `goinfer-serve`, `goinfer-chat` and `decide` default to `--backend auto`; CUDA's default context is up to 16384 when the card has room, enough for a coding agent's first request.
- **Metal**: int8, int8int8 and `int4mix` models run as themselves on the GPU, Qwen3.5 hybrids prefill in one batched pass, paged Gemma 4 MoE prompts read each expert once per layer, and several decode and prefill kernels are faster. Each change is output-identical (see Changed).
- **Tool use and reasoning**: gpt-oss calls tools and separates its analysis channel from `content`; Qwen3.5's own tool-call form is read always and prompted with `-tool-format`; parallel tool results are one user turn on the Qwen templates that write them so.
- **Batch and scripting**: `goinfer-chat --batch in.jsonl -o out.jsonl` runs a resumable batch locally, and `goinfer-chat -p "prompt"` answers one prompt and exits.
- **Decisions**: Clef decision models load on `/v1/systemone` (Route C), and a decision request's questions share the prefill of what their prompts have in common.
- **Safer to run**: the first model load runs a CPU self-test, `check --hardware` prints what was selected, and a load the swap tripwire does not cover now says so.
- **Release binaries no longer read `-dirty`.** The stamp is now read back off every asset before it is published.
- **Under the hood**: aikit v1.57.0, and a series of bit-identical removals of redundant copying, zeroing and quantizing on the CPU, CUDA and WebGPU paths (audit R-11 to R-25), each gated by identity tests; the CPU gains are small and are measured per entry.
- **Parity**: the §C1 sweep is green at 7b50947a (`docs/measurements/release-v0.21.0/parity-sweep-2026-10-06.md`), and `olmo3` is now `validated` on its real Olmo-3-7B-Think gate.
- **Changes to check before upgrading** (not API-breaking): the CLIs' default backend is now `auto`, decision models load at `int8int8`, Metal keeps 2 resident KV slots by default (was 4; `--kv-sessions N` still asks for N), CUDA's default context is larger, and the Qwen3.5 / gpt-oss / Gemma 4 template changes alter prompts for tool-using conversations. The entries marked "Changes resource use" below say what moves.

### Changed — CPU W4A8 quantizes each input once for the projections that share it; aikit v1.57.0 (audit R-13, R-14)

Every CPU W4A8 matmul quantized its own activation, so one normed row was quantized for q, k and v, again for gate and up, and once per routed expert in a MoE layer (2k+2 times a layer). aikit v1.57.0 adds entries that take an activation quantized
once (`ActQ`, `QuantizeActW4A8`, `MatmulBTW4A8PreInto`, `MatmulBTW4A8F16Pre`), and its grouped `MatmulBTW4A8Batch` now quantizes once for the batch; goinfer uses them in the MoE and dense MLPs, the fused gate+up workers, decode attention,
`forwardN`, Qwen3.5, Gated DeltaNet, KDA and Gemma 4. **Bit-identical** by construction (each quantizing entry is now quantize then the same dispatch), and by gate: 10 tiny fixtures at activation groups 0 and 32, with the shared path taken.
**Speed:** none measurable on the Mac's CPU (1.5B decode 0.995x, 256-token prefill 1.014x, a MoE slice's decode 1.008x; NEON quantization is cheap); on amd64 (nobara-pc, 7 interleaved reps) decode is 1.001x and a MoE slice's decode 0.997x, no measurable effect, and 256-token prefill is 1.007x with 7 of 7 reps above 1, a small measurable win; the MoE slice's predicted 1.01 to 1.03 did not appear. `w4a8PreOff` is a test seam. Records: `docs/measurements/r13-cpu-ab-2026-10-05.txt`, `docs/measurements/r13-amd64-ab-2026-10-05.md`.

### Changed — decode attention writes each head's context straight into `ctx` (audit R-17, the remainder's main item)

`attendBatchedHeads` computed a head's `scores·V` into scratch (`ch`, the grouped `gCtx`, Arm B's combined buffer) and then copied it into `ctx`, though `MatmulAVAcc64` and `MatmulAVAcc64Group` overwrite a contiguous destination and the head's slice of
`ctx` is contiguous on every K=1 path. They now write into `ctx` directly (the multi-row tile keeps its scratch: its result is not contiguous in `ctx`), and Arm B's `groupCtxCombined` is gone. Bit-identical: a hash of `ctx` for eight shapes against
values recorded before the change, the same table on amd64 and on arm64 under QEMU (the NEON grouped kernels included), red under a planted bug at each site; and 48 decode steps of full logits on the real Qwen2.5 1.5B and Gemma 3 1B equal
between the pre-change build and this one. It removes up to about 14 KB of copying per attention layer per token on a 7B, tens of microseconds against a 130 ms token, so there is no speed claim. The other items R-17 listed are each smaller and were
left, with their sizes in `docs/tasks/task-recompute-audit.md`.

### Changed — int8-KV decode widens its history on all cores instead of one (audit R-15)

With `--kv i8` every decoded token widens every stored K and V row of every global layer (and a ring layer's window) back to f32 in front of the attention, on a single thread: 17.4 ms of an 80.5 ms token on Qwen2.5 1.5B at depth 2000,
where the f32 token is 59.5 ms. The widen is elementwise, so it is now split by rows across the usual fan-out width, above a size where a fork/join pays. **Bit-identical and memory-neutral:** random-shape and whole-decode tests (int8
rings and global layers), and 48 x 151936 real logits with 0 differing, each red under a planted bug. **Paired ABBA:** Qwen2.5 1.5B at depth 2000, 81.87 to 66.55 ms/token, median 1.234x, 4 of 4 pairs faster (the int8 penalty over f32
drops from about 22 ms to 7); Gemma 3 1B (small int8 rings) 1.017x. The widen is still O(context) per token (a persistent f32 shadow would cost more memory than f32 KV, and a fused int8 attention would not be bit-identical to the path
decode, prefill and verify share). `kvDequantParallel` is a test seam, not an environment variable. Record: `docs/measurements/r15-kvi8-widen-2026-10-05.md`.

### Changed — WebGPU batched prefill reuses each layer's buffers and quantizes each input once (audit R-25)

The batched prefill created fresh storage buffers for every intermediate of every layer and held them all until the pass finished, and wgpu zero-filled each one before the kernels overwrote it. Each layer now reuses the previous layer's buffers of the same
size, so the pass holds one layer's intermediates instead of all of them (on internlm2-1.8B, 87 MB instead of 2.09 GB at 512 tokens, computed from the buffer sizes). q, k and v now share one quantization of their input, and gate and up another.
**Bit-identical:** logits and K/V against fresh buffers and per-projection quantization, with and without q/k/v biases, and with every reused buffer poisoned first. **Speed:** in-process on the Mac's wgpu-on-Metal, internlm2-1.8B, 1.033x at 512
tokens and 1.005x at 128 (7 of 7 reps each) for the buffer reuse; the shared quantization measured 1.002-1.004x. An in-process direction, not a served claim. Record: `docs/measurements/r25-webgpu-sharedquant-2026-10-05.txt`.

### Changed — CPU decode on a sliding-window model reads its window in place instead of copying it every token (audit R-12)

On Gemma 2 and 3 and Cohere2, each decoded token copied every resident window row of K and V out of the ring into scratch, for every local layer: 2.46 ms of a 39.4 ms token on Gemma 3 1B at depth 900, and 31.7 ms of 201 ms (15.7%) on Gemma 2 2B at
depth 4500, measured with a throwaway timer. The f32 ring now keeps a mirror of its slots (`[w, 2w)` equal `[0, w)`, allocated the first time a layer's window wraps) so any window is one contiguous slice; decode writes the new row first and
attends over the slice. **Bit-identical:** a random-operation ring invariant, three tiny sliding-window checkpoints across every wrap, and 48 decode steps x 262144 logits on the real Gemma 3 1B (0 differ), each red under a planted bug.
**Speed:** paired ABBA on Gemma 3 1B at depth 900, 39.39 to 37.73 ms/token, median 1.045x, 5 of 5 pairs faster (an in-process direction, not a served claim); the Gemma 2 2B arm, run on the night queue under its pre-registered rule, read 202.45 to 170.00 ms/token at depth 4500, paired median 1.194x, 3 of 3 pairs faster.
**Memory: a layer that has wrapped holds 2W rows instead of W** (+436 MB on Gemma 2 2B at full window, nothing before the first wrap, nothing for `--kv i8`), and the host-RAM fit guard counts it. `ringDirectDecode` is a test seam, not an environment
variable. Record: `docs/measurements/r12-ring-direct-2026-10-05.md`.

### Changed — CUDA batched-prefill tails and the Gemma 4 `g4x2` clear stop doing host round trips they do not need (audit R-24, two of four)

**Prefill tail.** After every batched pass the resident downloaded the whole `[M, hidden]` residual, though only `ResidualAll` reads it on the host: the argmax and all-logits heads read it on the device, and the last-row tails downloaded
all M rows, then uploaded one back. It is now downloaded only for `ResidualAll`, and the last-row tails copy that row on the device. **Gemma 4 `g4x2`:** the per-layer accumulator clear is a stream-ordered `ZeroAsync` in every mode; the
non-overlap path did `r.stream.Sync()` and a pageable host-zero `Upload` (two more context syncs); `g4zero` is gone. **Bit-identical:** `TestPrefillTails_bitIdenticalToTheRecordedBaseline` (new, 15 tail outputs over three fixtures against
`cuda/testdata/prefill_tails_baseline.json`, recorded from the unmodified code) and the existing `TestKEqVCopy_*` decode baseline (CUDA graphs on and off); each shown red by a planted bug. Full `cuda` suite: 389 pass, 0 fail. Not timed.
**Declined:** `launchToken`'s embedding upload (20.5 microseconds median, against about 4.5 ms per token), and the block-spec drafter's device-host-device trips (an interface and loop change in `decoder`, a few percent on one path by estimate).

### Changed — CUDA expert-major MoE prefill no longer round-trips the router output through the host once per row (audit R-22)

For each row of a chunk, per layer, the expert-major path did a `stream.Sync`, then two `Download`s (the expert ids and the weights), and after the loop uploaded all the weights back; the host never used the weights. The route kernel now writes each
row's ids and weights into per-chunk device arrays, the row loop is launches only, and the host reads the ids back once per layer per chunk (the weights stay on the device). The rank accumulators and Gemma 4's `g4x2All` are zeroed with
`ZeroAsync` instead of a pageable zero upload (about 46 MB per layer per chunk at M=512 on the real model). **Bit-identical**: `TestMoEExpertMajorCUDA_bitIdentical` (k=2, k=3) and `TestMoEExpertMajorGemma4CUDA_bitIdentical` compare it with the
unchanged per-row path on every logit, 0 differ, and each is shown red by pointing the route output at row 0 or removing a zeroing. Full `cuda` suite: 388 pass, 0 fail. **Speed, exploratory only:** on the real gemma4-26b at M=512, 3 runs per
arm in separate processes, order-balanced, the old path read 18.27 ms/token and the new 16.03 (every new run faster than every old run, about 12%); no pre-registered rule, so not a result (`docs/measurements/r22-cuda-moe-route-roundtrip-2026-10-05.txt`).
The Gemma 4 `g4x2All` fold into `rankScratch[0]` was not taken: `0 + x` and `x` differ in the sign of a negative zero.

### Changed — a new or just-reset session no longer zeroes its recurrent state a second time (audit R-16, the cheap variant)

`sessionLRU.fresh` Reset an evicted session (which zeroes the Mamba, DeltaNet, KDA and LFM2 state) and the first `Generate` then ran `TruncateTo(0)` again, zeroing the same state; a brand-new session did the same on its first
rewind. `Session` now carries a `cleanCache` flag, true only from `NewSession` and `Reset`, which `rewindForReuse` consumes; it skips the redundant reset only when the flag is set, the token list is empty and the cache is at position 0.
The flag defaults to false, so snapshot-restored sessions and every session after its first generation behave exactly as before. **The full fix the audit proposes, a dirty flag set at every state-mutating site, was not built:** a missed site
leaks one conversation's state into the next (the C-01 and C-03 class) for a saving of one memset per request, an estimate of a few milliseconds. `TestSession_cleanCacheSkipsTheSecondRecurrentReset` counts `resetRecurrent` calls
(a new diagnostic counter, `KVCache.recurrentResets`; nothing branches on it) and pins both the skip and every case where it must not happen. Shown red by dropping the guards, not consuming the flag, and not setting the flag.
Output is unchanged (a reset of an already-reset cache is idempotent). Not timed. Parity refresh: 64 goldens passed, 39 `deps_hash` lines changed.

### Fixed — `pull` no longer reads a downloaded file a second time to learn its hash (audit R-18)

`Download` verified the sha256 while streaming but never wrote the `.sha256` sidecar, so the first `Resolve` after a pull, through `cachedIntact`, read the whole file again to arrive at the digest the download had just computed:
several seconds on first start for a 5-20 GB model. `Download` now records the verified digest (normal and resumed downloads, and the 416 path that finds a complete `.part`), and only when a digest was declared, so nothing unverified is
ever recorded. The sidecar is still keyed on size and mtime, so a changed file re-hashes. `TestDownload_recordsDigestSoResolveDoesNotRehash` counts full-file hashes (a seam, `hashFile`) on a fresh and a resumed download, and fails
with the write removed; `TestDownload_noDeclaredDigestWritesNoSidecar` pins the other direction. Not timed.

### Changed — aikit v1.56.1 and `gpu` v0.33.5; a lint for dead zeroing before aikit's overwrite kernels (audit R-11, C-N01)

All five modules require aikit v1.56.1, and `cuda/` and `metal/` require `gpu` v0.33.5 (they were on v0.33.3). aikit v1.56.1 is documentation and tests: every non-test Go file is code-identical to v1.56.0 apart from comments. `gpu` v0.33.5
is the first `gpu/` tag with the Encoder bind-limit guard (31 buffers, a clear panic message on a 32nd), so **goinfer's Metal path now has audit C-N01's length guard** (its widest dispatch binds 15). Parity refresh: 64 goldens passed, 0 skipped,
0 failed; 40 `deps_hash` lines changed. Full `cuda` suite on the new pins: 388 pass, 0 fail. Metal was not re-run on this commit.

`internal/prezerolint` reads the `Output contract:` lines from the pinned aikit source (68 writers with an overwrite or zeroes-internally contract) and fails on a `clear(x)` or zeroing loop within six statements of a call that takes x
and whose callee has such a contract, because the callee overwrites and the clear is dead work. It refuses to pass if the pinned aikit predates the contract lines, and **a planted dead clear turns it red**. On today's tree it finds
nothing: goinfer has 17 non-test `clear()` calls, all before accumulating writes or masks. It is name-and-proximity: it does not follow a buffer through a helper, a zeroed `make`, or GPU-side zero uploads. The speed levers that remain are
elsewhere (R-12, R-13, R-14, R-19, R-22, and R-20's GPU scratch); none of this commit changes a measured speed.

### Changed — CUDA K=V layers copy the k projection into v instead of projecting twice (audit R-23); Metal's zero-fill reliance is now written down (R-11)

On a Gemma 4 global layer (`attention_k_eq_v`) V is `v_norm` of the RAW k projection, and the CUDA resident path used to compute that projection twice on identical inputs: decode (`doG(Ly.k → kB)` then `doG(Ly.k → vB)`) and prefill (the same
pair of `bGemvB`). It now projects once and copies `kB → vB` (`cuda/resident.go` `copyF32`, one launch of the existing `kv_store` kernel at position 0, which is an exact copy), in decode and prefill in the same change, as the prefill
comment required. The copy is a kernel launch like every other op in the captured segments, so it records into the CUDA graph; `gpu.CopyDevice` could not (it synchronizes the context and is not stream-ordered). No new PTX.
**Cleanup, not a speed claim**: it removes one `kvDim x hidden` weight read per K=V layer per token, under 1% of a Gemma 4 token, and it was not timed.

- **Gate:** `TestKEqVCopy_bitIdenticalToTheDoubleProjection` (`cuda/keqv_copy_test.go`, `cuda && goinfer_testhooks`) compares full logits and the greedy token stream, for decode and for prefill, with CUDA graphs on and off, against a
  baseline recorded from the UNMODIFIED code on this card and driver (`cuda/testdata/keqv_copy_baseline.json`, keyed by GPU and driver, so a different box skips rather than mis-compares). Fixtures: `gemma4-dense-scaled` and
  `gemma4-moe-scaled` (K=V plus MoE, resident on CUDA). **`gemma4-moe-kv-tiny` is not CUDA-resident (it declines), so it cannot gate this change**; `gemma4-moe-scaled` is the K=V MoE gate in its place. Bit-identical on all of them,
  and graphs-on equals graphs-off.
- **The gate can fail:** copying from the wrong source (`qB`) in decode turns it red, and in prefill likewise; both were reverted. Full `cuda` suite after the change: 0 failures (153 s).
- **R-11, goinfer side:** `prefillScratchU16` and its callers (`metal/prefill.go`, `metal/prefill_deltanet.go`) rely on Metal handing back a zero-filled buffer for the pad rows of the f16 scratch. That is a Metal property
  (aikit v1.56.1 documents `gpu.NewBufferLen*`: CUDA is uninitialized, Metal zero-filled), so each site now says so and points at the contract; a CUDA port of the pattern must zero explicitly. Comments only; no goinfer production
  code beyond R-23 changed, so no aikit bump is needed for it.

### Changed — aikit v1.56.0: DotProd is detected on Windows on ARM

goinfer now requires aikit v1.56.0 in all five modules. Its one library change is that `detectDotProd` asks Windows (`IsProcessorFeaturePresent`) instead of assuming none, so a Windows ARM machine whose CPU has DotProd
(Snapdragon X, Azure Cobalt 100) runs the SDOT kernels and row4 int4 layouts, and the default CPU bundle target there is `cpu-arm64` (the sidecar fix of `bf4e5759` selects it only where the core can read it). **Not measured:**
the speed effect on Windows ARM, and goinfer's own Windows ARM tests on those kernels, until the first `root-windows-arm64` run on this commit. Nothing changes on any other platform: aikit's compiled `linalg` file set is
identical to v1.55.0 on linux/amd64, linux/arm64, darwin/arm64 and windows/amd64. Parity refresh: 64 goldens passed, 40 `deps_hash` lines changed.

### Added — the startup self-test covers Metal, and `check --hardware` prints the Metal device

The resident self-test now runs for the Metal backend too. On an M1 Pro its worst cosine is 0.99937 and its worst relative L2
0.0358 at int4 (all four checkpoints), and 0.99971 and 0.0243 at int8int8, against bars of 0.995 and 0.10, in about 0.5 s once per
process and quant. At int8int8 Metal re-quantizes the two Qwen3.5 hybrid checkpoints to int4, and the self-test names them as
re-quantized and does not compare them, rather than holding an int4 resident to the CPU's int8int8 and declining a healthy Mac. The
bars were measured on that one Mac: other Apple GPUs are held to them unmeasured, so a healthy one near a bar could be declined to the
CPU path (the `WARN` line and `/health` say so, and `-no-selftest` skips it). WebGPU on the same Mac, through its Metal backend, clears
the same bars by the same margins as the NVIDIA card it was first measured on. `check --hardware` on the Metal build prints the GPU's
name, unified memory, threadgroup memory and the macOS version and build; Metal does not expose the GPU family through goinfer, and the
report says so.

### Fixed — a Linux or Windows arm64 core without DotProd rebuilt its sidecar on every start

On arm64 the default CPU bundle target was `cpu-arm64` (row4-only int4 layouts, kind 5) by `GOARCH` alone, but aikit's row4 kernels need DotProd (`Int4Row4Usable`). A core without it, a Raspberry Pi 4 or Windows on ARM
(aikit assumes no DotProd on any OS but Linux and Darwin), wrote a sidecar its own loader refused ("stored row4-only ... but this core cannot use that layout") and rebuilt it on every start, never getting a cache
hit. `GIWTargetForBackend("cpu")` now returns `cpu-arm64` only when `linalg.Int4Row4Usable` says the core can read it, and otherwise the canonical target, which any core loads; a `cpu-arm64` bundle can still be built
for a DotProd reader with `-target cpu-arm64`. **Found by the first `windows-arm64` CI run** (the job added the same day; the release ships windows-arm64 binaries that nothing had run), and reproduced exactly under QEMU
`-cpu cortex-a72`. Three tests failed there (`TestGIWAligned_scalesAliasTheMapping` and `TestFreshSidecar_findsTheOneChatAndServeBuild`'s two subtests); all pass on the A72 model, on a DotProd model and natively
after the fix. New test `TestGIWTargetForBackend_cpuArm64NeedsDotProd` asserts the target follows the core and that a bundle built for it loads back, shown red by reverting the fix on the A72 model. The Linux
forced-nodotprod CI job now runs it too.

### Added — the startup self-test covers WebGPU, and `check --hardware` prints the WebGPU adapter

The resident self-test (the four tiny checkpoints through the resident path against the CPU path, once per process and quant) now runs for the WebGPU backend, on a real adapter. On an RTX 2070 SUPER over
Vulkan all four checkpoints go resident at int4 and int8int8: worst cosine 0.99988 and relative L2 0.0155 (int4), 0.99929 and 0.0378 (int8int8), in 1.2-1.4 s; a wrong `rms_norm_eps` or `rope_theta` in the
GPU copy only makes it decline (cosine 0.67 and 0.93). **The bars were measured on that one adapter**; AMD, Intel, DX12 and Metal-backed adapters are held to them unmeasured. A **software adapter** (lavapipe,
llvmpipe, SwiftShader) is not probed and is reported as skipped with the reason. `goinfer-serve check --hardware` prints the adapter name, vendor, graphics API, adapter type, limits and whether
`dot4I8Packed` compiles (WebGPU exposes neither VRAM nor the driver version, and the report says so). Metal is covered too: see the entry above.

### Changed

- **`olmo3` is `validated` (was `experimental`), on a real checkpoint.** Its real-model gate, `TestOlmo3Real_gate` (f32 against `allenai/Olmo-3-7B-Think`, exact argmax and continuation, last-logit cosine bar 0.9999), passed in the v0.21.0 sweep, so the manifest row and the capability matrix move from the tiny fixture to the real oracle. No code change.
- **README and the opencode recipe name the measured agent checkpoint.** Qwen2.5-7B-Instruct `q4_k_m` on a CUDA GPU with 8 GB or more is the one measured to work; Qwen2.5-Coder-7B-Instruct on the same card failed `serve check` on 2 of 9 rows and made no edits under opencode (cold-user run, v0.20.0).
- **Metal: long prompts on mixture-of-experts models that page their experts start faster, with the same output.** The
  prompt now runs layer by layer on the decode kernels, so the per-token command-buffer round trips go: 1.42-1.43x on the
  Gemma-4-26B-A4B's short prompts and 1.26x on a paged Qwen1.5-MoE slice at 128 and 512 tokens, bit-identical to the
  token-by-token prompt. Covers Gemma 4's MoE, Mixtral, Qwen MoE and the Qwen3.5/3.6 DeltaNet MoE hybrids. Paged MoE
  decode also stops waiting on half its command buffers (1.13x per token on the Gemma-4-26B-A4B).
- **Metal: the paged Gemma 4 MoE prompt reads each routed expert once for all the rows that chose it.** The layer-major
  pass ran an expert's matrix-vector products once per (row, expert) pair; it now groups a layer's pairs by expert and runs
  each expert's weights once across up to four of its rows, then adds each row's experts back in route order. On the
  Gemma-4-26B-A4B on a 16 GB M1 Pro (51 expert slots): 1.201x at a 128-token prompt and 1.234x at 512, logits and K/V
  bit-identical to the per-pair pass in every rep. Audit D-P01, `docs/tasks/task-m26-mac-2026-10.md`.
- **Metal: mixture-of-experts decode is a little faster, with the same output.** The routed experts' matrix-vector
  products compute four output rows per SIMD group: 1.05x per token on a resident Qwen1.5-MoE slice and 1.05x less GPU
  time per token on the paged Gemma-4-26B-A4B. And on a resident MoE a repeated prompt now continues exactly as its
  first run did, which before could drift after some tokens (the batched prefill's warm-prompt fix now covers MoE).
- **Metal: multi-client serving steps faster, with the same output.** When several conversations decode together, each
  step now takes its greedy tokens' argmax on the GPU instead of copying every row's logits back (1.03x / 1.05x / 1.10x
  per step at 2 / 4 / 8 clients on the 1.5B coder), reads a shared weight tile once for two clients' projections on the
  7B (1.08x per step at 2 clients), and runs deep-context attention for all clients in one dispatch (1.02-1.06x). All
  three are bit-identical to decoding each conversation alone.
- **Metal: int8 models run as int8 on the GPU.** `-backend metal` with an int8 or int8int8 model (dense Qwen/Llama-style
  families) used to re-quantize every weight to int4. It now runs W8A8 kernels at the precision asked for, compiled
  with precise math. Decode is 1.56-2.09x the CPU at int8int8 on the 0.5B and 1.5B coder, and 0.78-0.88x the old int4
  re-quant, which carried int4's error. Prompts take the batched prefill pass, about as fast as int4's, and multi-client
  serving batches int8 models too (1.40x / 1.75x / 2.00x aggregate at 2 / 4 / 8 clients on the 1.5B). The decode path
  reads `metal-resident (int8int8)`. Generic resident MoE models (Qwen-style routed experts, with or without a shared
  expert) run int8 too: on the Qwen1.5-MoE 4-layer slice at int8int8 the output is about as close to f32 as the CPU's
  int8int8 at the same KV precision (KL 1.034x of it), against 4.4x for the int4 re-quant. Gemma 4 MoE, gpt-oss,
  paged-expert and DeltaNet models keep the int4 re-quant for now.
- **Metal: `-quant int4mix` runs as int4mix.** Its attention projections run at int8 (W8A8) and its FFN at int4, where
  Metal used to re-quantize the attention half to int4 too. On the 0.5B coder its output is 2.2x closer to f32 than
  the re-quant's (mean KL 0.290 against 0.641), and closer than the CPU's own int4mix at the same KV precision. It
  covers dense families on the plain path (Qwen/Llama-style); sandwich-norm, parallel-block, MoE and DeltaNet models
  keep the int4 re-quant. `-backend auto` still keeps int4mix on the CPU.
- **`-backend auto` now puts dense int8int8 models on the Mac's GPU.** They used to stay on the CPU because Metal would
  have re-quantized them; they now run natively at their own precision. The model-included `goinfer-chat` bundles are
  int8int8. A model Metal would still re-quantize (an int8int8 MoE or DeltaNet hybrid) stays on the CPU and says why;
  weight-only int8, int4mix and f32 stay on the CPU under auto, as before. On the 1.5B coder the GPU path decodes 1.56-2.01x
  the CPU and reaches the first token of a 1,000-token prompt in 0.32x the time.
- **Metal: Qwen3.5 hybrids (Gated DeltaNet) prefill in one batched pass.** It is 8.1x the token-by-token loop at 512
  tokens on Qwen3.5-0.8B and 6.7x on the 9B, and passed the pooled prefill fidelity gate. Audit D-B01.
- **Metal: short prompts prefill faster through a 16-token GEMM tile.** The batched pass's matrix multiplies take the
  token tile (64, 32 or the new 16) that pads the prompt to the fewest rows, within measured bounds. A 16-token prompt's
  pass is 1.56x faster on the 1.5B and 1.73x on the 7B, 40-88-token prompts 1.05-1.11x. MoE prefill's per-expert GEMMs
  gain too: 1.09x on a 512-token Qwen1.5-MoE pass. The output is bit-identical. Audit D-B02.
- **Metal: batched prefill no longer builds and copies a zeroed host buffer for each of its scratch buffers.** Metal
  zero-fills new buffers itself. The pass is about 1% faster on the 1.5B (5-14 ms at 512-2048 tokens), and the output is
  bit-identical.
- **Metal: the MoE router runs on a full simdgroup instead of one GPU thread.** Top-k expert selection took 68 us per MoE
  layer per token at 60 experts (Qwen1.5-MoE), 201 us at 128 (Qwen3-MoE, Gemma 4) and 430 us at DeepSeek-V3's grouped 256.
  The new kernels pick the same experts with the same weights, bit for bit, ties included. On a 4-layer Qwen1.5-MoE
  slice, decode is 1.06x faster per token, 68 us per MoE layer. Audit D-P04.
- **Metal: prompts of 16 to 63 tokens take the batched prefill pass on a single-slot resident.** The floor below which a
  prompt runs one token at a time drops from 64 to 16 tokens, which passed the same pooled fidelity gate as before at
  16, 32 and 48 tokens. The pass takes a 16-token prompt about 3.5x faster than the token loop on the 1.5B (2.5x on the
  7B). A multi-slot resident (serve's default on Metal) takes the pass from 32 tokens, where it is faster than its exact
  batched step (1.49x at 32 tokens on the 1.5B), and keeps the step below. Audit A-P02.
- **Faster greedy and sampled decode on Metal: the next token's forward is queued on the GPU before the host sees this one.**
  Each command buffer ends with the pick (the argmax, or the device's temperature-only draw) and the next starts by
  gathering that token's embedding on the GPU, so the 0.58-0.66 ms per-token gap between buffers is gone. Graded
  in-process: the 1.5B decodes 1.085x greedy and 1.066x at T=1, the 0.5B 1.063x / 1.160x, the 7B 1.010x / 1.022x.
  Every token is identical to before. An untied LM head (all the Qwen2.5 GGUFs) puts the int8 embedding table on the
  GPU on first use (136 MB on the 0.5B, 233 MB on the 1.5B, 545 MB on the 7B), priced against the memory guard; if it
  does not fit, decode keeps the old path. Audit C-B01 / C-P02 (`docs/audit-metal-2026-09-30.md`). **In `serve` too,
  since 2026-10-03:** with more than one KV slot every generation used to take the batched (MC3) path, which the chain
  did not cover, and Metal serve keeps 2 slots by default, so a served read had measured the 1.5B at 0.991x against the
  build before it. Now a generation decoding alone on the batcher runs the chain with the GPU held across its tokens,
  and hands it back the first token another client, its prefill, or a consumer that stops reading (2 ms grace) wants
  it. Tokens identical to before; the served speed is graded separately.
- **Faster decode attention on Metal at long context, for more models.** The block attention kernel now also covers
  64-wide heads (the Qwen2.5 0.5B family), and query groups of 2, 3, 4, 5 and 8 heads per KV head.
  - **64-wide heads, on the 0.5B:** attention 3.17x faster at 2048 keys and 3.63x at 3900; whole tokens 1.52x and
    1.92x.
  - **Two-head groups** (internlm2-1.8b, qwen3-0.6b): attention 2.30-2.47x faster, whole tokens 1.24-1.62x.

  It reorders the attention sum, so the tokens are not bit-identical to before. Each part passed the pre-registered
  fidelity gate for reordering-only decode kernels: per-head error against float64 below the old kernel's, and a KL
  ratio of at most 1.05 against the references. Audit B-P01 / B-P02. B-P03 starts it at 1024 keys instead of
  1536, which passed the same gate (GPU time per token 1.17x faster at 1024 keys on the 1.5B, 1.06x on the 7B).
- **DeltaNet and shared-expert int4 GEMVs on Metal take the rows-per-simdgroup kernels.** These are the Qwen3.5 9B's
  gated-DeltaNet qkv and z projections, and a shared expert's gate|up and down. The 9B decodes 1.064x faster at depth
  128 and 1.061x at 1024, bit-identical. Audit D-B04.
- **Short prompts and follow-up turns prefill faster on Metal.** A batched prefill pass of under 64 rows takes a 32-row
  and/or 32-column GEMM tile instead of the 64x64 one: a 32-token pass is 1.80x faster on the 1.5B and 1.55x on the 7B,
  bit-identical. A prompt below the fast-prefill floor now runs as decode rows on the batched step kernels instead of
  one token at a time, also bit-identical. Audit A-P01 / E-P01.
- **Changes resource use. Gemma 4 26B on Metal no longer holds a 1.36 GB heap cache of expert scales.** The MoE pagers
  read each expert's scales from the file with its weights instead (heap -1451 MB, decode 1.061x the old build). Audit
  C-P01.
- **Changes resource use. Metal keeps 2 resident KV slots by default (was 4); `--kv-sessions N` still asks for N.** On unified memory every slot's KV is resident
  from the first token (measured: 4 slots cost 335 MB more than 1 on the 1.5B after one token, though only one was written), so the default's other 2 slots
  cost about 224 MB on the 1.5B and 470 MB on the 7B. Two slots keep MC3's batched decode for two concurrent clients and a second conversation's prefix; a
  third and fourth client wait for a slot. The CPU path's session count and CUDA's and WebGPU's slots are unchanged. Audit E-P09
  (`docs/audit-metal-2026-09-30.md`).
- **The startup `context:` and `fit:` lines say when a figure is a CPU-path ceiling.** After a CUDA decline the CPU path printed `context: 262144 tokens` and `fit: ... 10.4 GB KV`
  next to a `fit` that had priced the GPU plan at 8192, which read as a contradiction. On the CPU path `-ctx` caps nothing and KV is allocated per request, so those figures are a
  ceiling, not memory held; the lines now say that, and after a decline that a GPU-resident load would have capped it. No limit changed. `docs/tasks/task-first-hour.md` R20.
- **A chat that keeps its first image in history no longer fails (`/v1/chat/completions`, `/v1/messages`).** Chat clients resend the whole conversation, so the second image
  turn carried two images and got `400 v1 supports 1 image per request, got 2`. The newest image is kept; each image in an earlier message is replaced by a text note the
  model reads, and the response carries `X-Goinfer-Images-Omitted: <n>`. Several images in the one latest message are still a 400. Multi-image history is not supported (one
  image span per generation). `docs/tasks/task-first-hour.md` R23.
- **Changes resource use. CUDA's default context is now up to 16384 (was 8192) when the card has room.** A coding agent's first request is about 11,000 tokens,
  which 8192 refused. The default is a candidate, not a grant: it is shrunk to what the card holds and until the 4 KV slots fit, so a model that could not hold it
  lands where it did before; `-moe-cache-experts` and `-fit=off` are unchanged. The cost is VRAM allocated up front: the 1.5B Coder holds 3507 → 5299 MiB on
  an 8 GB card, with the same decode speed. A 7B on 8 GB still needs `-ctx 16384`. `goinfer-chat fit` plans at 16384 to match. Metal's default (4096) is
  unchanged. `docs/tasks/task-first-hour.md` R19.
- **`goinfer-serve -log-requests`: one line per generation request.** Route, model, status, prompt and completion tokens, time to first token and
  total time, on stderr, for the chat, completions, responses and messages routes. Off by default. A cold-user run had learned its prompt sizes from
  error bodies alone. `docs/tasks/task-first-hour.md` R25.
- **`goinfer-chat -p "prompt"`, and plain output when it is scripted.** `-p` answers one prompt and exits, printing only the answer. Without `-p`, piped
  stdin or redirected stdout now gets plain output too: no banner, `you>` label, ANSI escapes or `bye` (a thinking model's reasoning goes to stderr). A
  script that matched the old `you>`/`bye` text in piped output will no longer see it. `docs/tasks/task-first-hour.md` R26.
- **`--help` names the model cache directory.** `goinfer-serve -h`, `goinfer-chat -h` and `pull -h` print where pulled models are cached on this
  machine and what moves it (`XDG_CACHE_HOME` on Linux), instead of leaving it to be found by hand. `docs/tasks/task-first-hour.md` R28.
- **`--vision <mmproj>.gguf` and `pull` of an mmproj file now say what is true.** Handing `serve` a llama.cpp-style mmproj GGUF failed with
  `.../config.json: not a directory`; it now says that `-vision` takes a directory with a vision tower and that GGUF mmproj is not supported yet. `pull`
  marks an mmproj file in a repo's listing and explains it before fetching one, instead of downloading a file nothing can load. Loading mmproj
  is unchanged (`docs/multimodal.md`). `docs/tasks/task-first-hour.md` R22.
- **A CUDA resident decline now says what to change.** A model that cannot become GPU-resident (the 26B on an 8 GB card without
  `-moe-cache-experts`) printed a decline reason made of a Go panic message and a goroutine stack, or `unsupported projection kind ""`, and
  nothing about how to stay on the GPU. The reason is now one line naming the cause and what to try (`-moe-cache-experts`, a smaller `-quant`
  or `-ctx`, `-backend cpu`); the stack moves to a separate stderr block. `docs/tasks/task-first-hour.md` R20 (the context a CPU fallback
  reports is not changed).
- **A prompt too long for the GPU context now says what to change (`serve`, `goinfer-chat --batch`).** The 400 for a prompt that fills the
  resident KV capacity said only "the model's context window is 8192", which reads as the model's own limit; opencode answered an 11,137-token
  first request with 34 compaction retries. When the GPU context (`-ctx`, default 8192 on CUDA, 4096 on Metal) is smaller than the model's
  window, the message now says so and gives a `-ctx` to use. The default itself is unchanged (the README's agent line now says to use
  `-ctx 16384`). `docs/tasks/task-first-hour.md` R19.
- **Release binaries no longer read `-dirty` (takes effect at the next tag).** `goinfer-serve --version` printed `vX.Y.Z (<rev>-dirty)`
  from the release assets because the build edited `cuda/go.mod`/`metal/go.mod` in the checkout (`go mod edit -replace`) and, for the
  embedded assets, wrote the model licence into an untracked `licenses/`. Either marks the tree modified in the VCS stamp. The submodules
  now build through a `go.work` outside the checkout, the licence goes to the runner's temp directory, and `scripts/check_asset_vcs.sh`
  fails the workflow on any asset whose build info says `vcs.modified=true` (or has none). Reproduced and checked on a clean clone;
  `docs/tasks/task-first-hour.md` R18.
- **Parallel tool results are one user turn on the Qwen templates that write them so (Qwen2.5, Qwen3, Qwen3.5).** goinfer wrote a user turn per
  result; the templates open the user turn only after a non-tool message, so several results in a row share one. Read from the template text, so
  a ChatML template that does not group is unchanged; compared against HuggingFace for all three families. Single results are byte-identical to
  before. Two other differences from the Qwen templates are recorded in `docs/tasks/task-qwen35-think-prompt-2026-09.md`: the tool-declaration
  JSON bytes (measured on four models and left as they are: the template's form helped Qwen3.5-0.8B, hurt two others slightly, did nothing for
  the 7B) and a blank line before a call with no text (unchanged, pending its own measurement).
- **Gemma 4 renderer: consecutive assistant messages are one model turn, and a tool result that carries only `tool_call_id` names its
  function.** Both found by comparing against the canonical template (`testdata/chat_think_goldens/think_history.json`, now 83 cases):
  the first was skipped in the golden by name, the second was a bug (`response:{value:…}` with no function name for the many OpenAI clients
  that omit `name`). The canonical template's own order for text beside a tool call (text after the results, turn closed, no header after a result) is now the
  **default** for canonical Gemma 4, adopted by a pre-registered A/B that tied (21/21/3 on both arms); `-tool-format hermes` restores goinfer's earlier
  order, and the flag's default is now `auto` (each family's measured default: Gemma 4 the template's form, Qwen3.5 goinfer's own). Not applied to
  older Gemma 4 templates.
- **The earlier Gemma 4 template (the E2B GGUF's) is managed for thinking: no more `<channel|>` in `content`.** It was served as
  `thinking: unmanaged` through the generic prompt, whose closed `<|channel>thought\n<channel|>` scaffold this template does not have, so the
  E2B ended its replies with a bare `<channel|>` and reasoning leaked into `content`. Thinking off is now a bare `<|turn>model\n`, on is the
  `<|think|>` system line, the reply is split like the canonical one, byte for byte against HuggingFace's rendering of the E2B's template
  (`testdata/chat_think_goldens/gemma4_old.json`, `scripts/pin_gemma4_old.py`). Its tool-loop history stays the generic rendering, and it has no native tool form.
- **Qwen3.5's own tool-call form: read always, prompted on request (`-tool-format`).** The reply parser now reads
  `<tool_call><function=NAME><parameter=K>…` alongside the JSON form, typing parameters from the request's schema, so a model that writes it
  is no longer ignored. `-tool-format template` renders the model's own tool prompt, byte for byte against HuggingFace's rendering of its
  template (23 cases). The default stays `hermes`: the suspected defect (the model emitting XML that is dropped) did not occur in 96 measured
  replies, and the native prompt, run against a pre-registered rule, was parked, not adopted (`docs/measurements/qwen35-tool-format-2026-09-30/`).
- **gpt-oss can call tools (`serve`).** Tools are declared the way the model's own chat template declares them (a TypeScript-like
  `namespace functions` in the developer message), a call and its result replay as the template renders them, and the call the model
  writes — a channel message addressed `to=functions.NAME` — comes back as an ordinary `tool_calls` entry on `/v1/chat/completions`,
  `/v1/responses` and `/v1/messages`. Rendering is pinned byte for byte against HuggingFace's rendering of the template for 16
  conversations (tool schemas that reach each branch of the template's type macro, tool loops, analysis kept or dropped); on the real
  gpt-oss-20b a full loop ran through serve's handlers: a `get_weather` call for Paris, then, given the result, an answer using it. The
  call's form is parsed, not constrained (a named `tool_choice` is a 400, `required` is not enforced), and prose is buffered on a
  tool-capable request. See `docs/server.md` § Reasoning models.
- **gpt-oss: `content` is the answer, the analysis channel is `reasoning_content` (`serve`, `goinfer-chat`, `--batch`, the demo
  agent).** A Harmony reply is a sequence of channel messages, and until now every `<|channel|>…<|message|>` marker reached
  `content`. A new parser behind the same splitter the Qwen/Gemma work uses routes `analysis` to reasoning, `final` (and a
  `commentary` preamble) to content, and keeps function-addressed messages off both. Built from a real gpt-oss-20b capture and held to
  chunk-independence at every split point. gpt-oss has no off switch, so `-thinking off` cannot stop its reasoning; tool calls
  are not built for it yet (`docs/server.md` § Reasoning models).
  - **`reasoning_effort` low | medium | high now reaches gpt-oss.** It is written on the template's own `Reasoning:` line (goinfer
    hardcoded `medium`), from chat completions, `/v1/responses` `reasoning.effort`, jobs and batches; `goinfer-chat` gets
    `--reasoning-effort` and `/effort`. No other model's prompt moves: on them the field still means only `"none"`. Pinned against
    HuggingFace's rendering of the template. On one prompt at temperature 0, `low` took 64 tokens against `medium`'s 106.
  - **A small `max_tokens` now gets an answer from gpt-oss.** The reasoning budget forces the end of the analysis and the opening
    of the `final` channel (the whole six-token sequence), where before a turn that ran out inside its analysis returned an empty
    `content`. Measured on gpt-oss-20b at `--max 60`: the analysis is cut mid-sentence and a real answer follows.
  - **Fixed: multi-turn gpt-oss prompts.** An earlier assistant turn was rendered without its channel; the model's own template
    puts it on `final`. Pinned against HuggingFace's rendering of the template from the GGUF.
- **`goinfer-chat --batch in.jsonl -o out.jsonl`: run a batch file locally, resumable (J5).** The same JSONL that
  `POST /v1/batches` reads, run in-process with no server. Finished lines are fsynced to `-o` as they land; a rerun skips the
  `custom_id`s already answered, cuts off a line a killed run died in, and retries failures (`out.errors.jsonl`). The file
  format moved to `internal/batchio`, shared by serve and the CLI, and `TestBatch_cliAndServeAgree` checks the two give
  identical replies. Lines that ask for tools, images, logprobs or `n` > 1 are refused by name. serve's two batch endpoints
  now also refuse a duplicate `custom_id` (400, naming both positions), as OpenAI's and Anthropic's do. See `docs/server.md` §
  Batch files.
- **The CLIs use the GPU by default.** `goinfer-serve`, `goinfer-chat` and `decide` now default to `--backend auto`.
  It picks CUDA when a device answers, else Metal on Apple silicon, else the CPU, and prints one line saying which and
  why; `--backend cpu` keeps the old default. Metal is picked for int4 models only: it re-quantizes int8, int8int8
  and int4mix weights to int4, so auto keeps those models on the CPU, the model-included `goinfer-chat-0.5b` and
  `-1.5b` files on macOS among them (`--backend metal` still runs them re-quantized). auto never picks WebGPU, and does
  not pick Metal on an Intel Mac, where it has not been run. Under `--require-backend`, an auto that passed over a GPU
  backend in the binary refuses to start rather than run on the CPU. The library default stays the CPU;
  `decoder.Options{Backend: "auto"}` opts in. The cold-user run found the CPU default on a machine with an NVIDIA
  GPU: 14.4 tok/s, against 173.8 with `--backend cuda` (R17, `docs/measurements/cold-user-2026-10-01-nobara-pc.md`).
- **Decision models load at `int8int8` by default.** A model with a trained decision head (`goinfer-chat decide
  --head`, or `goinfer-serve`'s `head=`) now loads at `int8int8` unless `--quant` or `quant=` chooses otherwise. Other
  models keep the process default, and `decide` prints which quant it used and why. The choice comes from D6b's
  grading against the transformers f32 reference on 150 items. f32 was exact; `int8int8` read mean KL 0.009 and top-1
  agreement 92.7%; int4 read 0.030 and 94.0%; and no precision was measurably worse calibrated
  (`docs/measurements/decisions-d6b-2026-09/results.md`). `int8int8` fits where f32 does not: JEV-9B at f32 is about
  36 GB. The capability matrix records the default.

### Added

- **A load the swap tripwire does not cover says so.** The load-time guard watches only a direct `.gguf` build, so a `.giw` (including the one a `.gguf` is transcoded to), a safetensors directory or a `-stream-weights` load armed nothing and printed nothing; a cold-user run loaded one for 20 s with an empty log. `serve`, `goinfer-chat` and `fit` now print `swap guard (load): not armed for <path> — only a direct .gguf build is watched…` on stderr. The serving watch still arms once the server is up.
- **Startup self-tests (H2, CPU part) and `check --hardware` (H3).** The first model load of a process runs aikit v1.55.0's `linalg.SelfCheck(true)`: the dispatched CPU kernels against their portable references, held to the agreement
  aikit's own tests assert (exact, or a relative 1e-5), in about 1.2 ms. A mismatch steps the highest active ISA tier down (AVX-512 VNNI, then AVX2; DotProd on arm64) and prints one `WARN: self-test:` line naming the kernel, the observed
  and allowed figures and the tier. Results are in `GET /health` under `selftest`; `-no-selftest` (serve and chat) skips it. `goinfer-serve check --hardware` and `goinfer-chat check --hardware` print the block a hardware bug
  report needs (build, OS, CPU, kernel tiers detected against in use, memory, linked backends with device facts, the self-test results, and with `--fit MODEL` the fit decisions) and send nothing anywhere; a bug-report issue form asks
  for it. The CUDA build reports the device, its compute capability (and whether the PTX is native or JIT-compiled forward), SMs, memory and driver. **The CUDA backend's self-test (H2) is built:** four tiny committed checkpoints (`decoder/selftestdata`, byte-identical copies of `testdata/` ones, 1.9 MB) run through the resident path against the CPU path once per process and quant, after the real model's resident is built; logits must agree to cosine 0.995 and relative L2 0.10, and on a mismatch that model's resident is dropped and it continues on the CPU path with the reason on its decode path. About 0.9 s on an RTX 2070 SUPER (`-no-selftest` skips it), against the plan's 5 ms. **Metal and WebGPU self-tests are not built yet.** Needs aikit v1.55.0 (`SelfCheck`, `ActiveKernels`).
- **`-vision-max-pixels N` (serve) and `goinfer-chat --vision-max-pixels N` lower GLM-OCR's image pixel budget.** The default is unchanged, the model's own 4.82 MP ceiling (6,144 image
  tokens), by the owner's decision of 2026-10-04 (O4); the flag only lowers it and never raises it, and a cap below the model's own minimum is refused by name. The reason to lower it is cost: the
  vision tower is CPU f32 on every backend, and measured on an M1 Pro it takes 28.8 s at 1 MP, 92.3 s at 2 MP and 427 s at 4.8 MP (3.04 times the per-patch cost at 4.8 MP against 1 MP),
  `docs/measurements/glm-ocr-tower-cost-2026-10.md`. No accuracy-against-resolution measurement exists above 1.3 MP (O5's 15 invoices are 1.0-1.3 MP), so the flag carries no recommended value.
- **A CUDA-resident model now answers the Clef route's all-positions hidden state on the device (D11's follow-up).** `decoder.ResidentResidualAll` is a new optional resident hook: the batched prefill returns
  every row's residual stream after the last layer and before the final norm, and `PromptHiddenAll` applies the final norm on the host in f32, so the rows are not the int8-requantized vector `HiddenLast` returns.
  CUDA implements it as one more tail of its existing batched pass (no new kernel; every row takes the exact kernels). On the tiny Qwen3.5 fixtures the per-row cosine against the CPU is at least 0.99996 (dense)
  and the MoE mean 0.9996 with the last row at 0.99999. **A Clef model is not served at int4: `quant=int4` is refused at load (owner decision 2026-10-03, after D13 measured it at KL 0.051 and top-1 0.840 against the default's 0.0165 and 0.907).** **On the real Clef-flash at int4 (RTX 2070 SUPER) the backbone took 3.2 ms per token against 54 to 68 on the CPU. D13 graded that CUDA arm on 150 records: KL 0.044 and top-1 0.840 against the f32 reference, the same failure as the CPU int4 (KL 0.051, top-1 0.840), and the device against the CPU is not resolvably different. `--embed-int4` (on by default with `-quant int4`) moved single answers by up to 0.53 in P(true); its mean effect is unresolved.** Metal and WebGPU do not implement it yet and take the CPU path.
  `docs/measurements/decisions-d11-resident-hidden-2026-10-03.md`.
- **Metal implements `decoder.ResidentResidualAll` too, per token** (`metalResident.ResidualAll`). It runs `HiddenLast`'s sequential trunk, one submit per position, and copies
  the pre-norm residual from `r.x`, never the int8 output of Metal's fused final norm. On the tiny Qwen3.5 fixtures the per-row cosine against the CPU is at least 0.99996
  (dense; MoE mean 0.9994 to 0.99996 with its last row 0.99994+), and skipping the host final norm fails the gate. On the real 0.8B (exploratory) it matches the existing
  `HiddenLast` path's agreement with the CPU. The 9B Clef-flash does not fit resident on a 16 GB Mac, so no real Clef check ran on Metal. See
  `docs/measurements/decisions-d11-resident-hidden-2026-10-03.md`.
- **A decision request's questions share the prefill of what their prompts have in common (D8, CPU path).** On the hybrid Qwen3.5 family each question used to prefill its whole prompt
  again (D7 measured five questions costing five times one). `/v1/systemone` now sends a request's questions to the model in one call: the prefix the prompts share is prefilled once,
  into a cache that is then deep-copied (KV rows and the Gated DeltaNet state, which can be copied but not rewound) for each question's own suffix. Where the template puts the
  state first (label scoring's chat template) all questions share it; JEV's head template puts the question's kind first, so only same-kind questions share (five mixed questions
  become three prefills). On the real Clef-flash backbone at int8int8 the shared hidden state was bit-identical to the separate one, and one exploratory run by day took 52.7 s
  against 80.0 s (head template) and 29.1 s against 83.3 s (chat template) for D7's five questions at 256 state tokens. **Applies to the CPU path only**: a GPU-resident model keeps its
  own prefill, and copying a device's recurrent state is not done. Any other model, and any request asking for several answer orders, is answered one question at a time as before.
  `docs/measurements/decisions-d8-shared-state-2026-10-03.md`.
- **Clef decision models on `/v1/systemone` (Route C).** A `--model` directory that carries `joint_head.safetensors` (Cloudflare's Clef-flash or Clef) loads as a decision model:
  one backbone pass over the whole record answers every question, through the model's joint head, in the reference's own response shape. `confidence` is the top probability on
  this route (the label route keeps its margin over uniform), probabilities are rounded to four decimals as the reference rounds them, and a state longer than the context is cut
  to its first tokens with `goinfer.state_tokens_truncated` saying how many. Text in the request is tokenized literally, so a `<|im_start|>` in a customer's message cannot become
  a control token (the reference would). The record encoder and head (`internal/clef`) match the official `joint_schema_model.py` to 1.8e-7 on a tiny end-to-end fixture and
  the encoder matches it on 150/150 recorded items; **D13 graded the real Clef-flash weights against the f32 reference on 150 records: f32 agrees to about 1e-7, `int8int8` (the default) reads KL 0.0165 and top-1 0.907, `int4` KL 0.051 and top-1 0.840, and the third-party Q4_K_M GGUF KL 0.021 and top-1 0.887; none of the quantized arms meets the registered 98% top-1 bar, and calibration is unresolved in all of them**, and the backbone runs on the CPU, or on the device on a CUDA-resident model (below; graded at int4). Images are refused until P8a. A Clef
  model loads at `int8int8` unless `quant=` says otherwise (the decision-model default). `docs/measurements/decisions-d12-clef-encoder-2026-10-02.md`,
  `docs/tasks/task-constrained-confidence.md` D12 and D13.

- **`decoder.Model.PromptHiddenAll(ctx, prompt)`** returns the final-norm hidden state at every prompt position (K rows), the input a decision head that reads all positions consumes (Route C, Cloudflare's Clef). CPU only. Matches HF's
  `last_hidden_state` at f32 on the tiny Qwen3.5 checkpoints, per position, to relative L2 4e-7.

### Fixed

- **Metal: a repeated prompt gives the same reply as the first time.** When a prompt was sent again and its cached
  copy was reused, its last position was recomputed one token at a time, while the first (cold) request had computed it
  in the batched prefill pass. The two differ in the last bits, so a long enough reply could part some tens of tokens
  in. A reused prompt now continues on the same prefill route the cold one took. This affected prompts that take the
  batched pass (64 tokens and up on a multi-slot resident, 16 and up on a single-slot one).
- **Windows: `fit` and the load-time memory guard read the machine's RAM.** Windows had no host-memory probe, so
  `fit` placed nothing ("no memory probe available") and the guard let every load proceed unchecked. It now reads
  `GlobalMemoryStatusEx` (total and available physical memory), as macOS and Linux read theirs.
- **A Windows checkout is LF.** `.gitattributes` now pins every text file to LF, so a clone with Windows' default
  `core.autocrlf=true` matches the repository byte for byte, and the tests that read the tree as data pass there.

- **Metal, concurrent generations: a generation with a slow `LogitProcessor` could sample from another generation's
  logits.** Under batched decode a token served alone, and the prompt's first token, handed the generation the
  resident's shared logits buffer, which another generation could overwrite before it was read. Both are copied now.
  Audit E-C01.
- **Two decoder test fixtures that had never been committed.** `decoder/testdata/qwen3_5-tiny-normw/model.safetensors` (the tiny checkpoint with a random final-norm weight) and `decoder/testdata/qwen3_5_moe-tiny/model.safetensors` were missing from the repository (the `*.safetensors` ignore rule), so
  `TestPromptHidden_matchesHF` skipped the one subtest that can see a missing or doubled final norm, and every MoE subtest, on every fresh checkout. Both are committed, and the new all-positions test fails instead of skipping when a fixture is absent.
- **On CUDA a reply no longer depends on a leftover KV slot's short prefix.** A long prompt (512 tokens or more, which prefills on the fast kernels) that reused even a 3-token chat header from a slot a SHORT earlier request had left behind
  got a KV that was part exact-kernel and part fast-kernel, and a near-tied token could flip: under four-way simultaneous load every arm differed from the sequential reply in 1 to 3 replies of 30, which is also why the MC4 identity gate failed. A prefix reuse of fewer than 64 tokens is now declined
  when the prompt will run the fast kernels (the prompt is prefilled whole); a reuse of 64 or more is unchanged. With the change those schedules reproduce the sequential reply in every arm. Not fixed: a longer reuse whose rows were computed by a different kernel class (a chat that began as a short turn and grew; generated tokens'
  rows) can still differ from a cold prefill. The fused prefill kernels themselves are start-offset-invariant (`TestPrefillStartOffset`). `docs/measurements/mc4-candidate-cuda-2026-10-01.md`, ROOT CAUSE and FIX.
- **A resident GPU vision tower that cannot be attached no longer stops serve from starting.** With `--backend webgpu` or `cuda`, Gemma 3's tower asks for a resident encoder; when the
  upload failed (on an 8 GB card the decoder's KV took the VRAM) serve exited and threw away the model it had loaded. It now warns, runs the tower on the CPU, and the startup line says
  `encoder int8` without `-resident`. Found by the multimodal audit (`docs/measurements/multimodal-audit-2026-10-02.md` item 1).
- **The Qwen2.5-VL, Qwen3.5+ and Gemma 4 towers are no longer forced to int8 under `--backend cuda|webgpu`.** They are CPU-only, so the rule bought no speed, and against each tower's own f32
  the int8 output was far off (relative L2 0.21, 0.14 and 0.31 on one image; `docs/measurements/vision-tower-int8-fidelity-2026-10-02.md`). They load f32 unless `-vision-quant int8`, as GLM-OCR
  already did. Gemma 3 keeps int8 under those backends because its resident tower needs it. The f32 tower holds more host memory.
- **`--help` said `--backend` defaults to `cpu`;** it is `auto`. The capability matrix lists `vision` for Gemma 3 and the hardware matrix explains that Gemma 4's E-models run on the CPU on every
  backend. Two CUDA Gemma 3 real-checkpoint gates that skipped silently on an 8 GB card now pin a context and run.
- **An image request with `logprobs: true` now returns them.** The vision route accepted the flag and answered 200 with no `logprobs` field, because `driveVL` discarded the per-token
  logprobs. The buffered reply carries `choices[0].logprobs` (one entry per completion token, with `top_logprobs`), and a streamed image request with `logprobs` is a 400, as on the text
  route. Found while explaining why WebGPU Qwen2.5-VL gives different text on a cold and a prefix-reused turn at temperature 0 (a CPU-prefill versus GPU-last-token arithmetic gap, not a
  defect; CUDA is identical). `docs/measurements/multimodal-audit-2026-10-02.md` items 8 and 10.
- **A schema that types a numeric column as `string` no longer loops on whitespace until `max_tokens`.** The grammars allowed unlimited
  whitespace at every structural boundary, so when the model wanted a bare number where the schema said `string` the mask left whitespace as
  the best legal token and generation padded spaces forever, silently. Whitespace between tokens is now bounded at 64 bytes, and at 1 between a
  `:` and its value (`constrain`; no API change; formatting only, no value the schema allows becomes unreachable). On a GLM-OCR invoice with
  every amount typed `string` the reply went from no output to six correct line items in 445 tokens; correctly typed schemas are byte-identical.
  `docs/measurements/constrain-whitespace-bound-2026-10-02.md`.


## [v0.20.0] — 2026-10-01

### Highlights

- **Gemma 1, CodeGemma and Gemma 2**, checked against the released checkpoints; 39 model families in all.
- **Several generations of one model at once**: `--max-concurrent` defaults to 4, with batched decode on the CPU, Metal
  and CUDA and resident KV slots per conversation on Metal, CUDA and WebGPU. Each reply is identical to the same request served alone.
- **`POST /v1/systemone`**: decisions in TypeSafe's wire shape, answered by label scoring or by a trained decision head (`head=`).
- **Reasoning models**: `content` is the answer and the thinking is a separate field, on every route.
- **Constrained output**: tool calls with two or more tools are grammar-constrained by default, and JSON output can
  carry per-field confidence (`goinfer_confidence`).
- **Metal**: prefill GEMM 3.23x and decode GEMVs rewritten, both bit-identical; decode measured at 1.03-1.06x (1.5B) and
  1.06-1.19x (7B) of Ollama v0.32.5 in the same session.
- **goinfer.dev** and a "Use it from Go" page for library users.
- **BREAKING / output changes to check before upgrading**: plain-`temperature` sampling draws a different stream for a
  given seed; `--embed-int4` now defaults on (lossy) except on Metal; `GOINFER_*` knobs are read once per model at load;
  unused decoder API (EAGLE-3 and others) and two dead `serve` flags are removed.

### Added

- **Gemma 1, CodeGemma and Gemma 2 (`gemma`, `gemma2`), from safetensors or GGUF.** Validated against released
  checkpoints (gemma-2b-it, codegemma-2b, gemma-2-2b-it): cosine 1.000000 for safetensors f32 and 0.999981–0.999999
  for llama.cpp Q8_0 GGUFs, argmax exact, 8/8 greedy continuation tokens on each (`docs/measurements/gemma12-gates-2026-09-30/`).
  Gemma 1 and CodeGemma go resident on the GPU backends (measured on CUDA and Metal). **Gemma 2 runs on the CPU only**:
  its attention-score softcap has no GPU kernel yet, so a GPU load declines to the CPU and names the reason.
- **Spark-X2.5 as a new family** (`spark2_5`; XHToken, 1.7B/4B, community coding-tuned quants).
  Fused QKV (one `q_k_v_proj` linear, split Q‖K‖V by output rows — `buildSpark25Weights`, modeled
  on `buildPhi3Weights`'s split), a head-wise sigmoid attention-output gate applied before
  `out_proj` (the same STRUCTURE Laguna's own gate ships, sigmoid where Laguna's is softplus — the
  math already existed via `applySigmoidGateRow` for MLA/Bailing Hybrid, but reaching it from the
  plain-GQA forward path this family uses was new wiring: `Architecture.AttnGate`/`GateSigmoid`),
  a 1:3 sliding:full attention interleave (window 512) with layer-dependent partial RoPE (full
  layers rotate 1/4 of head_dim at theta 5e6, sliding layers rotate the full width at theta 1e4 —
  reuses Laguna's `RotaryDim`/`RotaryDimLocal`/`RoPEGlobalBase`/`RoPELocalBase` mechanism
  verbatim), and a gated MLP whose activation is exact-erf GELU rather than SiLU or GELU-tanh
  (`gegluExact`, `decoder/mlp.go` — `ActGelu` had previously only ever reached the non-gated MLP
  path). `decoder/forwardn.go`'s batched-prefill path carries its OWN copy of the gated-MLP
  activation switch, separate from `mlp.go`'s — `ActGelu` was missed there on the first pass, so
  any multi-token prompt through the real `Generate()` entry point hit `errNotImplemented`
  immediately; none of the three gates below caught it (all drive `m.forward()` directly, never
  `Generate()`), `decoder/serialize_census_test.go`'s `.giw` round-trip check did (it calls
  `Generate()` for real). Fixed by mirroring the same case into both switches. The scoping audit's
  own claims that this family used Cohere's parallel residual block and
  a non-gated MLP were both wrong — checked directly against the real `configuration_spark.py`/
  `modeling_spark.py` before writing any code; it is a standard sequential (Llama-shaped) residual
  block, and the MLP is gated. CPU-only for now (`FeatAttnOutputGate`; no resident backend
  implements the gate). Gate 1 (tiny synthetic): cosine 1.00000000. Gate 2 (real
  Spark-X2.5-1.7B): argmax exact, cosine 1.000000, full 8-token greedy continuation match. Gate 3
  (fit guard at 131072 context): the sliding-window KV price is correctly capped at the window
  (3.80 GB) instead of the naive full-context price (15.03 GB, a 3.95× difference), and an
  oversized explicit pin is cleanly refused rather than silently swapped. The 4B was not
  attempted — its real-oracle load needs ~16 GB resident at f32, this machine's entire RAM, not a
  close call the way the 1.7B's small shortfall was.
- **Qwen3.5 image input (`serve`, safetensors, CPU).** An OpenAI `image_url` content part now works on a Qwen3.5
  checkpoint that carries its vision tower (`Qwen3_5ForConditionalGeneration`; the tower is auto-discovered and loads on
  the first image, not at startup). Qwen3.5 does not use DeepStack, so this is the ordinary splice-at-placeholder path
  plus m-RoPE on the hybrid's full-attention layers (new aikit tower, `vision.Qwen3VisionEncoder`; new
  `LoadQwen3PreprocessConfig`). Verified on Qwen3.5-0.8B: 32 greedy tokens identical to HuggingFace f32 on three images,
  text-only logits byte-identical to the previous build (`docs/measurements/p8a-qwen35-vl-2026-09/`).
  - **Image turns decode on the CPU**, even with a GPU backend: the resident executors cannot yet carry a Gated-DeltaNet
    image turn (the KV upload skips the recurrent layers, so decode would start from a zeroed state). `GenerateQwenVL`
    now refuses the resident path for a recurrent family rather than merely not engaging it. Images are capped at 1024
    merged tokens; larger ones are resized down. 9B and the MoE checkpoints are not yet verified. Images that need a
    resize are not yet fidelity-gated against the HF processor. Needs aikit v1.51.0 (the tower, `vision.Qwen3VisionEncoder`).
- **Several generations of one model run at once.** `--max-concurrent` (default 4, capped by `--kv-sessions`; 1 restores
  one at a time). On the CPU each runs on its own session, and `--cpu-batch auto|on|off` (default `auto`: at least 2 GiB
  of dense weights) joins their decode tokens into one batched forward; on Metal (dense W4A8) and CUDA (dense families
  with batched prefill) they decode in shared batched steps, and `--prefill-chunk` (default 512) prefills a long newcomer
  between steps. `--spec`, adapter, vision and weight-streaming models still run one at a time. Every reply is
  bit-identical to the request served alone. 4 clients: CPU 1.5B 1.97x serialized (`docs/measurements/concurrency-mc3c-2026-09-26.md`),
  CPU 7B batched 2.187x the unbatched workers (`docs/measurements/concurrency-mc3c-step2-2026-09-27.md`), Metal 1.5B 1.593x
  (`docs/measurements/concurrency-mc3-2026-09-26.md`), CUDA 1.380x (1.5B) / 1.826x (7B) (`docs/measurements/concurrency-mc3-cuda-2026-09-27.md`).
- **`POST /v1/systemone`: decisions in TypeSafe's wire shape**, so jevx and the TypeSafe SDKs can use goinfer. Each
  `noul`, `choice` or `score` question is answered by label scoring: one prefill, the model's probabilities read at the
  label tokens, nothing decoded. Up to 256 questions, validated before any prefill (422). `--decisions-template`
  (`chat-v1`, the default, or `bare-v1`) and `--decisions-calibration`; `goinfer-chat decide` and `decisions-calibrate`
  do the same from the command line and fit per-kind temperatures. See `docs/server.md`, `docs/integrations/typesafe-jevx.md`.
- **Label scoring is measured, and is not a substitute for a trained head**: Qwen3.5-9B Q4_K_M with its chat template,
  calibrated, top-1 0.4197 and ECE 0.1656 on 872 out-of-distribution rows, against the trained JEV-9B's 0.9181
  (`docs/measurements/decisions-d6a-2026-09-28.md`).
- **`/v1/systemone` can answer with a trained decision head (Route B).** `--model name=DIR,head=DIR` loads a head in the
  JEV layout (`judge_config.json`, `head.safetensors`, `calibration.json`, and `adapter/` when its LoRA is unmerged); the
  entry then answers as the JEV reference does, and `goinfer.route` says `"head"`. Option descriptions are dropped (JEV's
  template has none) and named in `goinfer.descriptions_dropped`; a score question must use JEV's six levels; a state over
  1024 tokens is cut to its first 614 and last 410 tokens as the reference cuts it. It runs on the GPU when the model is
  resident (CUDA or Metal). `goinfer-chat decide --head DIR` does the same from the command line.
- **A LoRA adapter is merged at load for Qwen3.5 (safetensors)**, and `prequant -lora DIR` bakes one into a `.giw` with
  a `.lora.json` sidecar naming the adapter and its sha256; `head=` refuses a bundle built without the head's own adapter.
  Every adapter tensor must be merged, or the load is refused: an adapter on an internlm2 or gpt-oss model used to load
  and change nothing.
- **Per-field confidence on constrained JSON output.** `constrain.Masker.CaptureConfidence` / `FieldConfidence` report,
  for enum, boolean and integer fields, the probability mass on the chosen option (enum, boolean) or the lowest
  free-token probability (integer). `serve` adds a `goinfer_confidence` array when a `/v1/chat/completions` or
  `/v1/completions` request with a `json_schema` response format sets `"goinfer_confidence": true`; other routes refuse it
  (400). It ranks answers (AUROC 0.85/0.73/0.68) but is not calibrated and is not a probability of being right
  (`docs/measurements/confidence-c0-2026-09-27.md`). Example: `examples/confidence`.
- **`--quant q4k`**: a GGUF's Q4_K tensors are kept in their native form and the rest is int8 W8A8 with per-32 activation
  scales. CPU and CUDA only, loaded straight from the `.gguf` (no sidecar, no `--stream-weights`). The default for a Phi-3
  `.gguf` on the CPU and CUDA (see Fixed); `int4` stays the general default, and q4k measured behind llama.cpp on all 6
  headline CUDA cells (`docs/measurements/q4k-peer-2026-09-26/`).
- **Swap tripwire.** After its startup loads, `serve` watches swap; once it has grown by 512 MiB, new requests get a 503
  naming the reason until swap recovers, and running generations finish. A `.gguf` direct build in `serve` or
  `goinfer-chat` is aborted the same way (`decoder.Options.LoadAbort`, `decoder.ErrLoadAborted`). `GOINFER_SWAP_GUARD`
  sets the threshold in MB, or `off`.
- **`--moe-pager mmap|pool`** (`decoder.Options.MoEPager`) chooses how a `.giw`-paged MoE model's experts are held:
  `mmap` (zero-copy) or `pool` (owned buffers, a firm memory cap). Default `pool` on macOS, where `mmap` does not hold the
  budget, `mmap` elsewhere. Qwen3.6-35B-A3B on the Mac: pool 2.272 vs mmap 2.222 tok/s, mmap holding 3.7-4.1 GB of expert
  pages against a 1.5 GB budget (`docs/measurements/moe-pager-mode-darwin-2026-09-23.md`).
- **`--spec-adaptive`** (experimental, off by default): with `--spec ngram`, a generation speculates only while it is
  alone and joins batched decode when others arrive, instead of holding the model for the whole generation. Under
  copy-heavy load it measured slower than plain `--spec ngram`, so it is not recommended there.
- **`goinfer-chat --spec ngram`**, the lossless n-gram speculation `serve` already had. A turn it cannot take (for
  example with `--schema`) decodes plainly; `--spec` with `--draft` is refused.
- **`goinfer-chat` has every model-loading flag `goinfer-serve` has**: `--ctx`, `--stream-weights`,
  `--weight-cache`, `--moe-cache-experts`, `--moe-cache-slots`, `--moe-pager`, `--accept-slow`, `--embed-int4` and
  `--cpu-exact-prefill` are new to chat. A cold-user run reached for `--moe-cache-experts` in chat and got
  "flag provided but not defined". Both binaries now register these flags from one place (`internal/loadflags`) and
  build their `decoder.Options` from it, so they cannot drift apart again. The help texts are serve's; serve's also
  names its per-model overrides.
  - `--stream-weights` is no longer redirected to `goinfer-serve`.
  - On the baked-in model, `--stream-weights` is refused with a reason, because that model lives in the binary's own
    image.
  - A `--draft` model never inherits `--stream-weights`.
  - As in serve, chat's flags now decide the CPU prefill attention: an exported `GOINFER_CPU_FAST_ATTENTION` no
    longer overrides them. Use `--cpu-exact-prefill` or `--exact-prefill`.
  - Both binaries now refuse a negative `--ctx`, `--moe-cache-slots` or `--weight-cache` at startup.
- **New library API.** `decoder.Model.PromptHidden` (the final-norm hidden state at the last prompt position, resident
  on CUDA and Metal); `decoder.Options` fields `ResidentKVSlots`, `ResidentPrefillChunk`, `CPUBatchDecode`, `MoEPager`,
  `ActQuantGroup`, `AcceptSlowMoE`, `LoadAbort` and `Knobs`; in `chat`, the reasoning handling `serve` uses
  (`ThinkSplitter`, `ReplySplitter`, `ReasoningBudget`, `Template.WithThinking`, `ThinkMode`, `NewReplySplitter`,
  `NewReasoningBudgetFor`) and the `Phi3` / `Phi3Orig` templates.
- **`GET /admin/status` reports `resident_batch`**, the batched-decode counters of each model running several
  generations at once.
- **Docs: "Use it from Go" (`docs/use-from-go.md`)**, the library user's starting point: the working `go get`, the
  smallest program, output shaped like a Go struct or a JSON Schema, per-field confidence, and what v1.0 will bind.
  Every code block is copied from a program under `examples/` and tested. New `examples/structured` fills in a Go
  struct through `constrain.GrammarFromStruct`.
- **goinfer.dev**, generated from this repository: a page per model family with how it was checked, the vetted
  checkpoints, downloads with checksums, the docs, the "What's different" writeups, and the book at `/book/` (the old
  GitHub Pages address redirects there). The README now leads with embedding goinfer in a Go program.
- **New docs pages**: `docs/flags.md`, every `serve` flag, generated from the binary and checked against it in tests;
  `docs/tool-call-coverage.md`, tool-call behaviour per family; `docs/integrations/typesafe-jevx.md`;
  `docs/bigger-than-memory.md` and `docs/small-devices.md`, moved out of the README.

### Changed

- **BREAKING for seeded output: plain-`temperature` sampling now draws a different stream, and is faster.** Sampling
  at `temperature` > 0 with none of `top_k` / `top_p` / `min_p` (the OpenAI default) now draws by **Gumbel-max**:
  the token is `argmax(logit/T + noise)`, the noise from a Philox4x32-10 counter generator keyed by the seed and the
  draw index, on every backend. **The distribution is unchanged, but for a given seed the tokens are not the ones any
  earlier release produced.** Sampling with a `top_k` / `top_p` / `min_p` is unchanged token for token. Logprobs,
  penalties and bias no longer change which token a seed yields. CUDA, WebGPU and Metal draw the token **on-device** and
  return only its id: paired against greedy on the 0.5B, CUDA plain `temperature` **0.744 → 1.008**, WebGPU
  **0.796 → 1.035**, Metal **~0.80 → ~0.96** (`docs/measurements/r7b-metal-mac-2026-09-20.md`; Metal declines
  for softcapped / logit-scaled and paged-MoE models and falls back to the host draw); CPU still draws on the host, ~1.8x cheaper than before
  (`docs/measurements/sampled-gumbel-2026-09-20.md`). Verified by a goodness-of-fit and two-sample test against the
  exact distribution and the old sampler, the device kernels agreeing with the host reference on 15,840 (CUDA) and
  12,000 (WebGPU) draws, and identical device/host token streams on real checkpoints. Speculative decoding's seed and
  bonus tokens use the same draw, so its first token still equals plain decoding's under the same seed.
  `GOINFER_NO_SAMPLE_FASTPATH=1` disables the device draw (an A/B switch: the stream is the same either way except
  where two candidates' scores differ by an f32 rounding, ~1e-6 per token).
- **BREAKING for a program that changes a `GOINFER_*` variable after `Load`.** The per-call operator knobs (the
  decoder's 14, then CUDA's and Metal's) are read once per model at `Load`, so a later environment change no longer
  alters a loaded model, and two models in one process can differ. `decoder.Options.Knobs` sets them per model. `serve`
  no longer writes any environment variable; `--exact-prefill` and the CPU prefill flags travel in `Options`.
- **Changes output. `--embed-int4` defaults on: with `--quant int4`, the token-embedding / LM-head table is int4 too**,
  halving the largest resident tensor on a big-vocabulary small model; CPU decode 1.122x/1.094x/1.054x on 0.5B/1.5B/7B
  (`docs/measurements/cpu-decode-peer-gap-2026-09-27.md`). It is lossy (about 2.3 points of top-1, mostly rare tokens,
  measured before the flip and not re-run since); `--embed-int4=false` restores the int8 table. A default load builds a
  separate `e4h` sidecar `.giw` once. **On `--backend metal` it defaults off**, because the Metal resident path does not
  take an int4 table yet; CUDA and WebGPU keep the int4 table resident.
- **Changes output.** **Reasoning models: `content` is the answer, the thinking is a separate field (`serve`).** A Qwen3 / Qwen3.5 / Gemma 4
  reply no longer mixes `<think>…</think>` into `content`. `chat.Template` now declares each checkpoint's thinking
  behaviour, read from its own template text — Qwen3 and Qwen3.5-9B default to thinking on, Qwen3.5-0.8B and Gemma 4 to
  off — and `serve` splits the reply on every route: `reasoning_content` (OpenAI chat, streamed), `thinking` blocks
  (`/v1/messages`, when the request asks), clean `output_text` (`/v1/responses`), jobs and batches. New request controls
  `chat_template_kwargs.enable_thinking`, `reasoning_format`, Anthropic `thinking`; new flags `-thinking` (default `template`:
  each model's own chat-template default; `asis` restores the old prompt bytes) and `-reasoning-format` (default `deepseek`;
  `none` restores the old raw output).
  A template control that is not recognised is left alone. See `docs/server.md` § Reasoning models and
  `docs/tasks/task-qwen35-think-prompt-2026-09.md`.
  - **A thinking reply always gets room to answer.** `-reasoning-budget` (default `auto`) force-closes the think block once
    it has used three quarters of `max_tokens` (or the request's own `thinking_token_budget` / Anthropic `budget_tokens`,
    clamped to leave a quarter), so a small `max_tokens` with thinking on no longer returns an empty `content`. Off under
    `-spec` / `-drafter`. A gated logit processor: decode fast paths are untouched until the budget is due.
  - **Replayed reasoning reaches the model.** An OpenAI `reasoning_content` / `reasoning` or an Anthropic `thinking` block on an
    assistant message is now rendered the way the model's own chat template would — kept for the tool loop in progress, dropped
    before the last user query — instead of ignored. Pinned against HuggingFace for Qwen3, Qwen3.5 and Gemma 4 (144 prompts).
    Claude Code's reminder text inside a `tool_result` message is not treated as a new query. `-thinking asis` ignores it.
  - **Stop strings are matched against the answer only.** A `stop` / `stop_sequences` string that the model wrote in its
    reasoning used to end the reply there with no answer; the reasoning is no longer watched. A stop in the answer, and every
    existing stop-string behaviour when the reasoning is not separated (`reasoning_format none` / `deepseek-legacy`), is unchanged.
  - **`goinfer-chat` and the demo agent no longer print raw `<think>` text.** Both now take `--thinking` (default: the model's own
    mode) and separate the reasoning from the answer: `goinfer-chat` prints it dimmed before the answer (`--show-thinking=false` to
    hide it, `/think` to change mode), stores only the answer in the history, and applies the reasoning budget. The demo agent's
    constrained DECIDE phase is always thinking-off; its answer streams through the same splitter, with the reasoning going to an
    optional `Events.Reasoning`.
  - **Fixed on the way:** Gemma 4 with thinking on ends a prompt inside an open thought channel after a tool response; serve's
    splitter did not know, so the reply's reasoning would have landed in `content`.
  - **What changes for an existing client:** a model that was writing `<think>` into `content` now writes it to
    `reasoning_content`. A small Qwen3.5 (0.8B) now gets its closed empty think block and answers without thinking, as
    HuggingFace's default does (+4 prompt tokens); Qwen3, Qwen3.5-9B and Gemma 4 prompts decode as before. A client that parsed the tags out of `content` sets `-reasoning-format none`.
  - **Fixed on the way:** the Gemma 4 tool prompt put a newline between a system prompt and the first tool declaration
    that Gemma's own template does not; the tool goldens had no system-prompt case.
- **Changes output.** **llama3 tool calls are constrained under `auto` too, when the reply begins as a call.** llama3's call is bare JSON with no opener,
  so the multi-tool union now arms when the output begins `{"name": "` (optionally after `<|python_tag|>`); nothing is masked before
  that, so prose and other JSON are untouched (119/119 outputs byte-identical to `GOINFER_TOOL_UNION=0`). On Llama-3.2-1B: unusable
  `auto` calls 12/185 → 4/185, invalid-argument calls 3 → 0; the remaining four are prose followed by JSON, which is still only parsed.
- **Changes output.** **Tool calls can no longer be malformed or name an unsupplied tool with 2+ tools (T1–T3; closes N-18), default on
  (`GOINFER_TOOL_UNION=0` opts out).** A union grammar over the supplied tools constrains `required` / Anthropic `any` from the first
  token and `auto` from the model's call opener (`<tool_call>` / `[TOOL_CALLS]`), each call in a turn independently. A new
  `SamplingParams.LogitProcessorGate` keeps every on-device fast path until the opener, so a prose `auto` turn is unchanged: 630/630
  outputs byte-identical to `=0` at greedy and T=0.7, decode 0.999–1.001× (an ungated first build cost 0.81–0.99× and was not shipped
  default-on). On the Qwen2.5-7B agent transcript: 14 unusable calls and 10 invalid-argument calls of 111 → 0 and 0. llama3 (no
  opener) is armed differently — see the llama3 entry above; a server running speculative decoding keeps its drafter on `auto` turns. Form, not judgement.
  `docs/measurements/tool-union-2026-09-24.md`.
- **Changes output.** **Tool calls: an unwrapped call is accepted on chatml/mellum2 when it names a supplied tool.** Qwen2.5-Coder (0.5B, 1.5B and
  7B; also on Ollama) practically never writes `<tool_call>` under `tool_choice: auto` and emits the call object alone, which
  every surface returned as prose: 0 parsed calls in 1,200 samples. Now an output that opens with a JSON object whose `name` is
  exactly a supplied tool and whose arguments are an object is that call (first object only). On the 0.5B/1.5B: 0 → 236 / 219
  parsed calls of 300 with prose unchanged to the sample; 7B and llama3 outputs identical. OpenAI chat, Responses and Anthropic
  Messages (both paths) all use it; streaming holds an output that opens with `{`. Fixes form only — most recovered small-model
  calls pick the wrong tool. `docs/measurements/tool-call-failure-t0-2026-09-23.md`.
- **Changes output. One `--kv` flag for every backend.** `--kv f32|f16|i8` now sets the KV precision on the CPU as well
  as on a GPU (the CPU cache has no f16 form, so `f16` is f32 there), and `goinfer-chat` has it too. `--kv i8` on a
  CPU-served model now selects the lossy per-head int8 cache, where before it was ignored off the GPU. `--kv-quant` (and
  per-model `kv-quant=`) still works as a deprecated CPU-only override.
- **Changes output.** **CPU int4 group scales are stored as binary16 (aikit v1.50.1, `.giw` v15), and an older int4 sidecar is rebuilt
  once.** A v15 sidecar maps the f16 scales straight from the file. An older one still loaded, by converting its f32
  scales to a heap f16 copy on every load, and because it loaded it counted as fresh and was never replaced. The first
  load after upgrading now prints `… is format v12 … rebuilding once` and re-transcodes (21 s for a 1.5B, minutes for a
  7B). int8 and f32 sidecars are not rebuilt; a `.giw` passed directly to `--model` is not a cache and is left alone.
  - Peak RSS, Qwen2.5-Coder-1.5B on CPU (nobara-pc): 1,123–1,127 MB before the change; 1,179–1,184 MB after it on a
    kept v12 sidecar; **1,045–1,053 MB** after the rebuild. The Mac's +478–589 MB on the 7B was the middle case.
  - **Served CPU int4 decode**, against the f32-scale build just before the change (qwen2.5 0.5B / 1.5B / 7B):
    - amd64 (nobara-pc, Ryzen 7 3700X): **1.016× / 1.047× / 1.089×**;
    - arm64 (M1 Pro): **1.041× / 1.053× / 1.080×**.

    Logits are bit-identical to that build run with f16-rounded scales.
  - **arm64 needs aikit v1.50.1.** v1.50.0 widened the scales in scalar Go there, and CPU decode fell to 0.44–0.55×.
    v1.50.1 widens them with NEON `FCVTL`, in-kernel for the M=1 decode matmul. That regression was never in a
    goinfer release: `main` ran it from `5c85f7c0` to `c731ca1d`
    (`docs/tasks/task-cpu-decode-peer-gap-2026-09.md`, "L1 arm64 fix").
- **Changes output.** **CUDA flash-decode attention lane (R6) is now DEFAULT ON (`GOINFER_CUDA_FLASH_DECODE=0` opts out).** Owner decision,
  2026-09-23. It replaces decode attention's three-launch exact path with a key-split online-softmax kernel once the attended
  span reaches 2048 keys (`GOINFER_CUDA_FLASH_DECODE_MIN_KEYS`), so anything shallower — every short chat turn — is untouched, and
  unsupported geometries (head dim outside 64/128/256, GQA > 8, attention sinks, phi3-mini's 96) stay on the exact path. **It is
  not bit-identical to the exact path**, so decode output at depth can differ from earlier releases in the last bits and, on a
  near-tie, in the token; it passed its pre-registered fidelity gate on held-out prompts (D7 KL 0.986×, S 1.02×,
  `docs/measurements/attn-decode-fa-fidelity-2026-09-20.md`), which is evidence for Qwen2.5 dense only — other families ride on
  that gate plus the geometry rules above, and the residual unexplained D7 prompt is recorded there. Served, greedy, paired: 1.5B at
  3900 124.7 → 194.1 tok/s, qwen2.5-7b at 8000 39.6 → 61.1, both inside R6's registered ships band (≥170 / ≥50).
  Speculative decoding works with it on (verify runs on a multi-row lane bit-identical to the single-row lane). Default-vs-`=0`
  served A/B at 3900 keys: 1.5B 1.609×, gemma3-1b 1.022×, phi3-mini 1.001× (declines, head dim 96); 1.002× at 128 keys (lane not entered)
  — `docs/measurements/attn-decode-fa-default-2026-09-23.md`.
  **C′ expert-cache MoE models are excluded from the default** (their VRAM budget is sized to the byte and the lane's partial buffer,
  ~34 MB at the 26B's geometry, would come out of it); setting the variable explicitly still turns it on there. Both `serve` and the
  library load path pick this up; nothing else changed.
- **Changes output.** **Metal decode attention now defaults to `attention_fa` past depth 1536** (dense-GQA, hd=128;
  the shipped `attention` kernel still runs below the floor, and for windowed/sink/paged-MoE/f32-KV
  layers unconditionally). A real, deterministic **1.11–1.19× at depth** (54.9 vs 49.4 tok/s at
  2048, 44.9 vs 37.8 at 4000, qwen2.5-coder-1.5b; identical below the floor —
  `docs/measurements/r2-attn-fa-speed-2026-09-21.md`), shipped by owner decision despite missing
  the peer-parity band this repo registers speed decisions against (needed ≥60 tok/s at depth
  4000). Its first fidelity verdict
  (`docs/measurements/r2-attn-fa-rootcause-2026-09-21.md`) was voided on 2026-09-25; re-gated on held-out set B, it
  passes (KL 0.9674, `docs/measurements/metal-decode-attn-r17-2026-09-25.md`). **Not bit-identical** to the previous
  kernel (reduction/combine order differs by design — moves argmax at the margin on some inputs,
  same class of change as any non-bit-identical kernel this repo has shipped). `TestMetalSnapshotGolden`
  now exercises this path (fixture `llama-attnfa-tiny`, checkpoints either side of the floor). `GOINFER_METAL_ATTN_FA=0` opts back to the
  previous kernel unconditionally. The 1.11–1.19× was measured
  before `attention_fa_blk`, which Qwen2.5-1.5B and -7B now run (below).
- **Changes output. Metal decode attention past depth 1536 runs `attention_fa_blk` for GQA group sizes 6 and 7
  (Qwen2.5-1.5B, Qwen2.5-7B).** Not bit-identical to `attention_fa`; it passed its pre-registered fidelity decision on
  held-out set B. Served against the previous build: 1.5B 68.6 vs 56.2 tok/s at 2048 (1.22x), 65.4 vs 46.4 at 3900
  (1.41x); 7B 1.18x / 1.33x (`docs/measurements/metal-decode-attn-r17-2026-09-25.md`).
- **Changes output. Metal's short-prompt fast-prefill floor is 64 tokens (was 256)**, so prompts of 64-255 tokens now
  take the fast (not bit-identical) prefill. It passed the pooled fidelity gate at K=64; TTFT 3.83x at K=64 and 4.66x at
  K=128 against sequential prefill (`docs/measurements/metal-prefill-floor-2026-09-20.md`).
- **Changes output.** **CUDA vision tower: the R8 fused attention kernel is now DEFAULT** (26.0 -> 4.1 s/image, 6.4x), overriding both pre-registered rules on owner decision: tower-level cosine vs the old kernel was 0.96 (registered pass line 0.98) and a served downstream check found it perturbs greedy generation somewhat more than a 1-LSB pixel jitter control (registered pass line f_N<=1, measured 6/8) — no defect found in either check. `GOINFER_CUDA_VISION_ATTN=exact` restores the old kernel. `docs/measurements/vision-tower-mma-2026-09-21.md`, `vision-tower-downstream-2026-09-21.md`.
- **`/v1/messages` streams prose while a tool-call turn is being written**, as `/v1/chat/completions` already did; it
  used to send only heartbeats until the generation ended. `/v1/responses` streams it as `response.output_text.delta`.
  All three routes now share one tool-call turn. Fixed on the way: a streamed OpenAI answer that opened with a newline
  ended in an error.
- **Prefix reuse survives an edited or cut-short turn.** The session cache now picks the session with the longest common
  prefix instead of requiring the whole session to be a prefix of the new prompt, so a stop-string hit, a `max_tokens`
  cut or an edited last message no longer forces a cold prefill (148x TTFT on the measured case). A session that only
  shares another conversation's system-prompt preamble is not taken.
- **When a GPU backend declines to run a model resident, `serve check` and the load banner now say why.** Before,
  every decline was recorded as "arch is not eligible for the resident decode runner" or "backend declined to build a
  resident path", and the backend's real reason went only to stderr. Now it is, for example, "metal does not implement
  [kda mla], which this model needs", or the memory guard's own figures. The load path also runs every admission gate
  the published hardware matrix is built from, so what the matrix shows is what the runtime does.
- **GPU backends keep a resident KV cache per conversation.** `--kv-sessions` (default 4) now also sets a model's
  resident KV slots on Metal, CUDA and WebGPU, clamped by the memory guard (recurrent families keep one), so interleaved
  conversations no longer re-prefill each other's history. On CUDA, and WebGPU on macOS, an unpinned context shrinks (not
  below 4096) until every slot fits; an explicit `--ctx` is never shrunk. 4 interleaved clients against one slot: Metal
  1.22-1.24x (`docs/measurements/concurrency-mc1-2026-09-26.md`), CUDA 1.250x
  (`docs/measurements/concurrency-mc1-cuda-2026-09-27.md`), WebGPU 2.805x (`docs/measurements/concurrency-mc1-webgpu-2026-09-27.md`).
- **darwin: a `.gguf` now loads through its sidecar `.giw` by default (`--direct-load` / `GOINFER_GGUF_DIRECT=1` opts
  out)**, so the weights are mapped from a file instead of copied onto the heap. The first start per model and backend
  transcodes once and writes the sidecar beside the `.gguf`. Anonymous footprint 16-21% of the direct load's, swap flat,
  greedy output byte-identical (`docs/measurements/sidecar-default-2026-09-22.md`).
- **linux: a `.gguf` now loads through its sidecar `.giw` by default, as on darwin (`-direct-load` / `GOINFER_GGUF_DIRECT=1`
  opts out).** Owner decision. Measured first: CPU decode 1.0007× / 1.0016× (1.5B / 7B, inside the do-nothing arm), CUDA
  decode 0.99–1.005× with byte-identical output, and loads that map instead of re-quantizing — CUDA 2.7 s vs 8.2 s (1.5B) and
  10 s vs 26.6 s (7B); CPU Go heap after load ~0 vs 1.3 / 5.0 GB. The first start per model and backend transcodes once
  (20 s / 86 s here) and writes ~model-size beside the `.gguf`; with less free disk than that, `serve` refuses to start and
  names `-direct-load`. `docs/measurements/cpu-giw-vs-direct-2026-09-24.md`.
- **GGUF→`.giw` transcodes also stream one layer at a time for gpt-oss, laguna, granite (the Mamba-2+MoE hybrid),
  nemotron and llama4**, so their sidecars build without holding the whole model in memory. A real gpt-oss-20b transcode
  kept swap flat (`docs/measurements/transcode-streaming-2026-09-23.md`).
- **`.giw` weights v12 / bundle v3 align the scale arrays, so a load maps them instead of copying them** (older files
  still load; a pre-v12 reader refuses v12). Heap after load: a streamed 35B-A3B MoE 5.82 -> 1.62 GB, 7B 0.615 -> 0.003 GB.
- **A `.giw`'s whole-file CRC is checked once per file** (size and mtime, recorded in a `<file>.giw.verified` marker)
  rather than on every load; `GOINFER_GIW_VERIFY=always` checks every time. Truncation is still caught. Real 7B `.giw`:
  later loads 0.35 s vs 2.1 s.
- **Load-time memory guards.** A `.giw` load checks that its KV cache and prefill scratch fit (auto-pinning a smaller
  context, or refusing an explicit one that does not fit); an `auto` `--stream-weights` budget comes from the live memory
  probe; Metal's ceiling is the smaller of 70% of RAM and what is available now. A paged-MoE load predicted below 2 tok/s
  is refused unless `--accept-slow` is given (the predictor ran ~15-20% high in 6/6 runs).
- **A gemma4 `.gguf` now transcodes to a `.giw` one layer at a time (S2), like every other family.** The 26B-A4B's
  transcode drops from 18.1 GB of anonymous memory (34.8 GB RSS) to a 1.61 GB peak, with byte-identical output, so its
  sidecar can be built on a machine smaller than the model. It is 45% slower than the old in-memory build (1:50 vs 1:16).
- **Metal serves a `.giw`'s weights straight from the file, by default (S6).** A Metal load of a `.giw` now binds its int4
  nibbles, the int8 LM head and (weights format v14, `-target metal`, new) the f16 group scales in place from the file mapping
  instead of copying them into GPU buffers, so they are page cache the OS can reclaim rather than memory that swaps. Memory
  held after 32 tokens: 7B 4,134 → 105 MB, 1.5B 1,013 → 90 MB; logits byte-identical to the copy path; decode within 3%
  (worst −1.49%). `GOINFER_METAL_ALIAS=0` restores the copy path. A sidecar written before v14 still loads and aliases less,
  and the load banner says to rebuild it. The `.giw` is now mapped shared on darwin and excluded from `fork()`.
- **Metal decode GEMVs process 2-4 rows per simdgroup, in MLX's half-staged form, bit-identical.** Full token at depth
  128: 12.93 -> 10.46 ms (1.5B), 45.78 -> 33.12 ms (7B). End to end against Ollama v0.32.5 in the same session: 1.5B
  1.03-1.06x, 7B 1.06-1.19x (`docs/measurements/metal-decode-gemv-r18b-2026-09-26.md`).
- **Metal prefill GEMM is 3.23x faster, bit-identical** (1.5B, K=512: 1534.2 -> 475.6 ms). Served TTFT against Ollama
  v0.32.5: 1.05x behind at K=512 (was 2.65x), 1.96x at 3900 (was 4.18x) (`docs/measurements/metal-prefill-gemm-s2-2026-09-25.md`).
- **Metal prefill attention for head dim 128 is `attention_prefill_steel`**: PrefillLast on the 1.5B at K=3900
  8171 -> 4316 ms, at K=512 596 -> 526 ms. It is gated on fidelity (set A, both reference models), not on bit-identity
  (`docs/measurements/metal-prefill-attn-2026-09-27.md`). Served TTFT against Ollama v0.32.5 after it: level at K=3900
  (0.983), ambiguous on the high side at K=512 (`docs/measurements/peer-sweep-2026-09-29.md`, cell h, 2026-09-30).
- **`--spec ngram` on Metal verifies on the batched step kernels (bit-identical, greedy requests)** with a cost-aware
  depth controller: 2.082x plain decode on copy-heavy traffic and 1.068x on chat (1.5B; 7B 1.846x / 1.014x), where the
  old verify read 0.977x / 0.956x (`docs/measurements/metal-spec-step-verify-2026-09-27.md`).
- **CUDA: `top_k` / `top_p` / `min_p` sampling is now 0.96–0.97× of greedy speed, up from ~0.66** (qwen2.5-coder-0.5b,
  same-session paired, n=15; `docs/measurements/sampled-topk-2026-09-20.md`). The resident CUDA forward reduces the
  logits row on-device to its K best (a new `topk_select` kernel) and the sampler draws from those instead of
  reading and filtering the whole vocab-wide row. Applies at temperature > 0 with none of: logit bias,
  repetition/presence/frequency penalties, logprobs, a constrained-decoding processor; families whose logits are
  transformed on the host after readback (Gemma final-logit softcap, Cohere logit scale) keep the full path.
  Token streams are identical to the full-row path at a fixed seed (12 of 12 real-model streams, up to 1,000 tokens;
  the one theoretical exception is a `top_p` draw that lands on a rounding-level boundary of the cutoff, because the
  device's normaliser differs from the host's in the last bits). A per-token fallback reads the full row when the
  K best cannot prove they hold the retained set (0–0.5% of steps). **Plain `temperature` with no truncation
  was not served by this change (it is, by the entry above)**, which needed a different draw (`docs/server.md` amended). `GOINFER_NO_TOPK_FASTPATH=1` disables it. CPU, Metal and WebGPU are
  unchanged.
- **CUDA prefills Gated-DeltaNet prompts in a batch** (qwen3_5, qwen3_5_moe, qwen3_next, olmo_hybrid) instead of one
  token at a time, bit-identical to per-token decode: 5.7x on Qwen3.5-9B (561 tokens 9.27 s -> 1.61 s)
  (`docs/measurements/cuda-deltanet-prefill-2026-09-28/`).
- **CUDA prefill attention uses a 128-row `attn_fused` tile on head-dim-128 layers without a window**, bit-identical:
  attention 2.39x, prefill 1.50x at 3900 (`docs/measurements/attn-fused-tile128-default-2026-09-21.md`).
  `GOINFER_CUDA_ATTN_FUSED_TILE=64x64` restores the old tile.
- **CUDA speculative verify runs on a multi-row flash-decode lane**, bit-identical to the single-row lane: 1.5B
  1.49x/1.91x, D7 1.46x/1.87x over exact attention plus speculation (`docs/measurements/spec-decode-lane-2026-09-21.md`).
- **n-gram speculation verifies by argmax ids** on the device-argmax path instead of reading a full logits row per
  verified row: +13-41%, lossless; 2.26x on copy-heavy traffic, 8-11% below plain decode on fresh text.
- **CUDA decode: two more bit-identical fusion-kernel speedups (D7 +1.7-3.5%, 1.5B +1.9-3.0%).** `fused_rms_qkv` and `fused_rms_gu` recomputed the layer's rmsnorm + int8 quantisation in every block before streaming any weight; the QKV and gate/up
  projections now let each warp walk several rows off one shared activation, and size the grid to one resident wave from the device's SM count and per-SM limits (`GOINFER`-independent; a device whose shape cannot be read keeps the previous static rules). Output is unchanged:
  1.3M kernel outputs and the decode-logit hashes of four models are bit-identical. D7 GPU time per token 13.39 -> 11.87 ms across this and the `glu_quant` change (`docs/measurements/fused-rms-qkv-2026-09-21.md`, `fused-rms-gu-diagnosis-2026-09-21.md`); the down/o-projection GEMV was measured to be at its bandwidth bound (`gemv-w4a8-2026-09-21.md`, no change).
  Also fixed: `cuda/flash_decode.go` lacked its `//go:build cuda` tag, so an untagged build of the package failed.
- **CUDA decode is ~4-5% faster on models with a wide MLP, bit-identically.** `glu_quant` (the SwiGLU/GeGLU activation + int8 quantise, a single-block kernel) was launched with 256 threads and
  cost 36 us per layer on qwen2.5-7b, 7% of a token; it now uses 1024 (13.6 us). Its only reduction is a max, so the output is unchanged (SHA-256 of 25 steps' logits identical on three
  models; `TestGluQuantBlockSizeInvariant`). Same-session vs the previous build: 1.5B +5.3-5.8%, qwen2.5-7b +4.1-4.5% (now 0.99-1.03x of Ollama v0.32.5 from 0.95-0.98x), 0.5B +0.5%
  (`docs/measurements/d7-decode-breakdown-2026-09-21.md`).
- **CUDA C′: expert-stack DMA source pinned in place, DEFAULT ON (`GOINFER_MOE_PIN_REGISTER=0` opts out).**
  The C′ expert-stack staging buffer used to allocate pinned host memory first and copy into it —
  `cuMemAllocHost` has to find that many bytes of lockable physical RAM right then, which on a box with a
  large page cache means reclaiming cache pages first. Populating ordinary memory and pinning it in place
  afterward (aikit `Device.RegisterMappedHostBuffer`, gpu/v0.33.3, plus the additive `Queue.UploadAsyncAtFrom`
  the C′ decode overlap's async DMA needed for this source) needs no such reclaim. Measured 1.33×–4.46× in an
  isolated microbenchmark; the real decision measurement (one 26B load per sample, fresh process, 5/5
  trials) read 1.105× (10.5%) — below the 15% bar pre-registered before either measurement, so this ships
  as an owner override (same shape as R2/R8): a real, direction-consistent, zero-numerics-risk win taken
  despite missing its own bar, not a promoted measurement. `docs/measurements/lead3-pin-order-2026-09-22.md`.
- **CUDA: C′ expert-cache decode overlaps compute with the miss DMA, DEFAULT ON (`GOINFER_MOE_DMA_OVERLAP=0` opts out).**
  The per-layer routing readback used to drain the stream, so every cache-miss DMA ran against an idle GPU (30% of a
  26B token). Now the host waits on an event recorded after the router, misses are DMA'd on a second stream while the
  kernels issued after the router (Gemma-4's dense branch, then the hit-expert ranks) execute, and each MoE rank waits
  device-side only if it missed. Launch order and arithmetic unchanged → bit-identical (48 tokens × 262k logits,
  `Float32bits`). Real 26B on the RTX 2070 SUPER, paired ABBA on one loaded model: **1.271× (30.4 → 38.7 tok/s)**, 8/8
  pairs within 1.269–1.288. Generic to every C′ architecture (Qwen3-MoE, GLM, gpt-oss, …), not only Gemma-4. Needs
  aikit gpu/v0.33.2 (`Event`, `Queue.UploadAsyncAt`, `Queue.ZeroAsync`). Ceiling profile, pre-registered rule and A/B:
  `docs/measurements/moe-streaming-decode-overlap-ceiling-2026-09-22.md`.
- **CUDA: expert-major MoE prefill, DEFAULT ON (`GOINFER_CUDA_MOE_EXPERT_MAJOR=0` opts out)** (R11/P20). Reorders the batched prefill FFN to admit/DMA each distinct routed expert once per chunk instead of once per (row, rank) — no new kernel, reuses the frozen `moe.ptx` GEMVs and `residual_batched`, bit-identical by construction (mutation-checked on tiny fixtures for both the generic MoE path and Gemma-4's own parallel dense‖MoE FFN). Real measurement on Gemma-4-26B (10 C′ slots, the tight-VRAM case this was built for): **2.66x / 2.50x / 2.39x / 2.26x at M=512/2048/4096/8012**, sequential control unmoved — `docs/measurements/p20-expert-major-m26-2026-09-21.md`. The generic path's own real target (Mellum2, a looser 51-slot cache) measures a smaller 3.5-4.3% — `docs/measurements/p20-expert-major-2026-09-21.md`.
- **CUDA speculative decode: the block drafter's head and the verify head reduce their argmax on the device**
  (R14). Both tails used to sync, download the whole `M×vocab` logits block and argmax on the host — measured at
  14.9–16.0% of a spec round on Qwen3-4B + DFlash (4.7 GB/s pageable D2H + a serial 1.2 ns/element loop). A new
  `argmax_rows` kernel (`argmax_reduce`'s reduction, one block per row) returns `M` ints instead. Row-for-row
  identical to the host loop on 582 calls, lossless (emitted sequences equal), **1.234× spec wall-clock** (6/6 ABBA
  pairs 1.22–1.25×). `docs/measurements/r14-drafter-argmax-2026-09-22.md`.
- **WebGPU batched prefill: register-blocked W8A8 GEMM, DEFAULT (`GOINFER_WEBGPU_GEMM=tiled16` opts out)** (R10).
  The 16×16 tiled kernel was 81–94% of batched prefill at ~1 TFLOPS (~11% of f32 peak). The new 64×64 kernel gives
  each thread a 4×4 block of outputs (8 shared loads per 16 dot4s instead of 2 per 1). Bit-identical by construction
  (exact i32 K-sum, same dequant expression) and pinned on 8 kernel shapes plus model logits. Measured on the RTX
  2070 SUPER, paired ABBA on one loaded model: **GEMM class 7.10×, whole prefill 5.89× at 1.5B/P=512 (1.44 s →
  0.25 s TTFT); 5.08× / 3.31× at 0.5B/P=1024.** `docs/measurements/webgpu-prefill-profile-2026-09-22.md`.
- **CPU decode on non-arm64: fused gate+up+SwiGLU fork/join, DEFAULT ON (`GOINFER_CPU_FUSED_GATEUP=0` opts out).** A layer now pays
  one barrier instead of two for its gate and up projections, and the SwiGLU's scalar float64 `exp` (3.65 ms/token on the 1.5B, serial
  because fanning it out separately loses) runs in parallel inside that barrier. **Bit-identical**: each output column is a self-contained
  dot and the activation is elementwise — pinned by a mutation-checked element-wise `!=` test across widths and ragged N, and on the real
  0.5B/1.5B/7B by comparing the full logits vector at 48 decode steps (~21.9M values, 0 differ). Paired ABBA on the Ryzen 7 3700X:
  1.5B **1.066×**, 0.5B **1.113×**, 7B **1.029×** in-process; served, same session, interleaved against the previous build:
  **1.24× / 1.135× / 1.02×** (46.9 / 19.4 / 5.0 tok/s), which is **0.82× / 0.815× / 0.83× of Ollama v0.32.5** (was 0.66× / 0.72× / 0.82×).
  arm64 stays off (measured on amd64 only). Found by a per-component roofline of the 1.5B token from real weight bytes and measured
  DECODE SPLIT ms: goinfer streams *fewer* bytes per token than Ollama (0.73× on the 0.5B, 0.94× on the 1.5B) but at 17–23 GB/s against
  Ollama's 26–28 (a ~30 GB/s ceiling, measured independently) — the gap is achieved bandwidth, and the small projections and the serial
  activation are where it is lost. Also corrects the earlier record's "19.5 GB/s" (it counted 0.5 B/param and ignored the f32 scales: real
  traffic was ~24 GB/s). `docs/measurements/cpu-decode-roofline-2026-09-23.md`.
- **CPU decode on non-arm64: two bit-identical defaults from the Linux attribution (R9).** (1) The SwiGLU/GeGLU
  activation no longer fans out to 6 goroutines per layer on non-arm64 — the wake stagger cost 3× what the
  9–19k scalar `silu` calls save (1.5B 13.5 → 3.9 ms/token, 7B 27.9 → 8.0). (2) R13's grouped attention path is
  gated on the platform actually having aikit's grouped kernels (NEON only); on amd64 it was running the pure-Go
  fallback, 1.18× (depth 128) to **2.86× (depth 4096)** slower than the per-head path on 6-heads-per-KV geometries
  (Qwen2.5-1.5B). Paired ABBA on the Ryzen 7 3700X: **1.189× and 1.118×; 1.5B 74.5 → 54.5 ms/token (1.37×), 7B
  1.10×.** arm64 defaults unchanged. `GOINFER_DECODE_TIMING` now also prints a DECODE SPLIT of attention (q/k/v,
  core, o), MLP (gate+up, activation, down) and LM head. `docs/measurements/cpu-decode-attribution-2026-09-22-linux.md`.
- **CPU decode on non-arm64: a layer's W4A8 q/k/v run as one fork/join by default (`GOINFER_W4A8_BATCH=0` opts out)**,
  bit-identical: 1.016x / 1.030x / 1.018x (0.5B / 1.5B / 7B), paired in-process.
- **amd64 CPU decode: the activation quantizer is AVX2-vectorized (aikit v1.50.2, fixed in v1.51.1)**, bit-identical
  as of aikit v1.51.1: served 1.13-1.17x / 1.07x / 1.04-1.05x (0.5B / 1.5B / 7B). v1.50.2 to v1.51.0 rounded the one
  value 0.49999997 to 1 instead of 0 in int8 activations and in int8 weights quantized at load, which no release
  shipped; the v0.20.0 sweep found it through TestQwen35GGUF_gate
  (`docs/measurements/release-v0.20.0/qwen35-gguf-bisect-2026-10-01.md`).
- **arm64 CPU int4 decode: the W4A8 kernel folds its centering term (aikit v1.47.0)**, bit-identical: 1.5B ~1.05-1.10x
  (~49 -> ~52 tok/s) (`docs/measurements/s05-centering-fold-2026-09-22.md`).
- **arm64 CPU decode attention runs grouped kernels for six query heads per KV head** from 128 keys
  (`GOINFER_ATTN_GROUPED=0` opts out): 1.32x served at depth 8192 on Qwen2.5-Coder-1.5B (20.09 vs 15.26 tok/s), level at
  2048 (`docs/measurements/r13-served-decode-2026-09-20.md`).
- **CPU: Gemma's final-logit softcap runs in parallel**, bit-identical: 3.47 -> 0.76 ms per token at a 262,144 vocabulary
  (M1 Pro).
- **CPU gemma4 MoE: expert fills overlap the dense branch**, bit-identical: ~1.09-1.19x under heavy expert eviction (M1 Pro).

### Fixed

- **Metal: two prefill paths could corrupt the KV cache without an error** (both off the defaults; found by
  `docs/audit-metal-2026-09-30.md`, A-C01 and F-C02). With `--kv i8`, batched prefill wrote half-precision K/V into the
  int8 cache, so the prompt's K/V was in the wrong layout and positions past half the context were written beyond the
  buffer. And the exact prefill attention kernel, used when the fused one cannot run (head dim above 128, or
  `GOINFER_METAL_FUSED_ATTENTION=0`), holds 4096 scores and ran past them on a longer context. Both now decline batched
  prefill and take the sequential path, and say why.
- **Metal: a machine short of memory could get a larger resident KV cache than a roomy one, or none at all**
  (`docs/audit-metal-2026-09-30.md`, C-C01). When the load-time fit guard trimmed an unpinned context to what memory
  allowed, Metal read the trimmed value as a request. A trim above 4096 allocated KV for that many positions instead of
  the 4096 default, and one above 32768 (a long-window model with memory for most of its window) was refused, which
  moved the whole forward to the CPU. Metal now treats the guard's value as a ceiling, so an unpinned load gets 4096
  positions or fewer; an explicit `-ctx` is unchanged. `goinfer fit` plans Metal at the context Metal allocates (4096
  unpinned, `-ctx` up to 32768, a decline above it). The refusal below the 2048-token floor now states the floor's
  memory need, not the whole window's.
- **Metal: three checks that fall back instead of computing a wrong answer** (`docs/audit-metal-2026-09-30.md`, F-C03,
  D-C01, A-C02). A NaN or infinite logit from batched prefill now declines it, and the prompt re-runs sequentially.
  The split-K decode attention kernel holds 8 query heads per KV head; a model with more (Llama 3.1 405B has 16) now
  stays on the standard kernel. And gpt-oss is kept off batched prefill by an explicit check: no prefill kernel
  implements its attention sink or its clamped, biased SwiGLU, and until now only the prefill feature list kept it out.
  Each changes the path only where the old one gave a wrong answer.
- **Changes output. Phi-3 (and Phi-4, by model type; unmeasured) gave junk under every quantized precision.** Its
  projection inputs carry outliers that one int8 scale per row cannot hold (cosine ~0 by position 16). A default Phi-3
  load now uses `--quant q4k` on the CPU and CUDA (1.31x int8int8 + per-32 on the CPU; 1.26x / 1.17x at depth 128 / 2048
  on CUDA, resident at the default 4096 context) and `int8int8` with per-32 activation scales elsewhere; an explicit
  `--quant` is honoured, with a warning for int4. Also fixed: Phi-3 had no chat template (now `chat.Phi3` / `Phi3Orig`),
  and the tokenizer ignored added-token `rstrip`, adding three tokens per marker.
- **CUDA: every prefill chunk but the last of a prompt over 512 tokens ran on the exact kernels**, 3.5x slower at K=3900.
  A regression in v0.19.0.
- **Speculative decoding left the cache one position off at a `max_tokens` stop**, so the next turn re-prefilled or
  reused a stale position and could diverge from plain greedy: `--spec ngram` one short, the `--drafter` block drafter
  (CUDA) one long, the grammar-fused loop one short. All now end holding the prompt and every emitted token, as plain
  decode does (CUDA two-turn tests with the real drafter: 14/14).
- **A tokenizer.json SentencePiece vocabulary spelling `<s>` / `</s>` with no pad (Llama-2, Mistral, Phi-3) failed to
  load**, and a directory load never read its chat template. A checkpoint that keeps its template only in
  `chat_template.jinja` (recent transformers) also got none. All three are read now.
- **A Gemma 4 `.gguf` (for example the 26B) never went resident on Metal** (`int4Concat weight kind ""`): the GGUF's
  per-layer K=V marking was ignored.
- **gpt-oss-20b with `--backend cuda --moe-cache-experts` ran out of host memory while loading** (peak RSS 50 GB+,
  killed). It now peaks at 39 GB and completes; the fit guard prices that peak (35.5 GB against a measured 39.1), and RSS
  after the build falls from 39 GB to 22 GB.
- **WebGPU speculative decoding over-drafted**: an unmeasured 0.5 default made it 1.22x slower than not speculating. It
  now lands within noise of plain generation, 1.28x faster than before (`docs/measurements/theta-webgpu-2026-09-23.md`).
- **LFM2 with `--kv-quant i8` panicked on the first decode step**; Metal's MoE slot sizer used a larger budget than its
  memory guard, so a load could fall to the CPU; `Options.ExactPrefill` leaked to every later model in the process (now
  per model, `Model.ExactPrefill()`).
- **`usage.prefill_reused_tokens` reported 0 for a CPU session** even when the prefix was reused.
- **Fixed: a gemma4-26B `.gguf` loaded directly (`-direct-load`, or any platform without the sidecar default) generated only
  `<pad>`.** Every MoE layer's output was scaled by 0 — the loader copied the per-layer output scale into the MoE branch
  before reading it. The sidecar path was unaffected. Direct and sidecar loads now produce byte-identical greedy text.
- **Fixes found while rewriting the architecture doc:**
  - **`goinfer-serve` started without a model can serve one loaded later.** The `/v1` generation, job and batch routes
    were registered only when a model existed at startup, so a server started with only `--web`, `--allow-admin` or
    `--admin-socket` answered 404 on `/v1/chat/completions` for its whole life, including the web UI's own chat. They
    are always registered now, and answer "model not found" until a model is loaded.
  - **`--lora` with a `.gguf` or `.giw` is refused.** Since the sidecar default, a `.gguf` became a `.giw` before
    loading, and the adapter was dropped without a word. A merged LoRA needs a safetensors base; the refusal says so,
    before any transcode.
  - **`fit` reuses the sidecar chat and serve build.** It looked only for a `canonical` `.giw`, and a default load
    writes `cpu-amd64`/`cpu-arm64`; it also looked only for the int8-head sidecar, and since the `--embed-int4` default
    a CPU, CUDA or WebGPU load writes the `e4h` one. On the 0.5B it now reads the sidecar in under 0.01 s instead of a
    3 s, 1 GB direct load.
  - **An explicit `--quant f32` against an unquantized `.giw` is accepted.** It was refused, and the error said to
    pass `--quant native`, which the flag does not accept.
  - **The sidecar disk check prices the sidecar, not the source.** An int4 sidecar is up to 1.16× its q4 source and
    int8int8 ~1.6×, so the old check could pass and the transcode still fill the disk.
  - **`pull` refuses an exact split-GGUF shard filename**, as it already refused a quant that resolves to one. No loader
    can assemble a split checkpoint.
  - **Serve's banner** no longer says every resident turn re-prefills its whole prompt: the GPU cache reuses a
    conversation's prefix, one per resident KV slot (`--kv-sessions`). On CUDA it reports KV as f32, which is what CUDA allocates, whatever `--kv` asks.
  - **CI and govulncheck no longer install X11/GL packages** for the WebGPU build. The current binding links neither.
- **A baked-in chat model now honours `--kv`, `--fit` and `--exact-prefill`.** The
  prequant build (`-tags prequant`, the release binaries with a model inside) built its model through
  `decoder.NewModel`, which read nothing but the backend, so those flags were accepted and did nothing. New
  `decoder.NewModelWithOptions(w, opts)` applies the same per-model options a `.giw` load through `Load` does;
  `NewModel` is now that with only the backend set. All four model constructors build from one helper: the raw-GGUF
  build (`LoadGGUFBytes`) had also dropped a drafter's `ExtraResidentBytes` / `ExtraResidentKVPerPosition`
  reservation.
- **`fit` and CUDA's own context sizing now price CUDA's KV cache as CUDA allocates it.** CUDA holds f32 K/V whatever
  precision is requested, and one latent buffer per layer on an MLA model (DeepSeek, Kimi). `fit` priced a requested
  f16 / i8 KV at half / ~0.28× of that, and every CUDA plan counted MLA models' KV twice — so CUDA's default context for
  an MLA model was sized to fit twice its real KV. Dense, sliding-window, Gemma 4 and DeltaNet-hybrid models were already
  priced exactly. `docs/measurements/memory-accounting-cuda-2026-09-25.md`.
- **`fit` and Metal's resident memory guard now compute the same number.** `fit` left out Metal's host copy of the weights
  (2.1 GB on a directly loaded 1.5B) and counted Metal's KV cache at f32 when Metal allocates f16. So it could report
  *resident* for a direct `.gguf` load that Metal then refused, and over-state KV for an aliased `.giw`. Both now use one
  accounting function. Serve's banner reports the KV precision that actually runs (`KV f16` on Metal, not `KV f32`).

### Removed

- **BREAKING.** **Removed two dead `serve` flags.** `--metal-fast-prefill` had been a no-op since Metal's fast prefill became the
  default (2026-09-09). `--cpu-fast-attention` defaulted to `true`, so the only thing it could do, `=false`, was
  `--cpu-exact-prefill` under another name. **A script that still passes either now fails at startup** with
  `flag provided but not defined`; delete the flag. `--cpu-exact-prefill` (CPU) and `--exact-prefill` (all backends)
  are the opt-outs, and `--cpu-exact-prefill`'s help now carries the default's full disclosure (not bit-identical,
  cosine 0.9976, 2.28× faster, 512-token floor). `--exact-prefill`'s help gave Metal's fast-prefill floor as 512 tokens;
  it is 64.
- **BREAKING for library callers: removed unused decoder API.** EAGLE-3 speculation (`EagleHead`, `LoadEagleHead`,
  `EagleState`, `TreeDraft`, `Model.GenerateEagleSpeculative`, `Model.GenerateEagleSpeculativeTree`; 0.41x / 0.16x at
  its CPU kill gate, `docs/spec/05-eagle3-head.md`), the L-01 exports `F16BitsToF32`, `CPUExpertWeights` and
  `ComputeExpertMLP`, and `Model.NewCPUBlockSpec`. None had a caller in any goinfer module.
- **Removed the MTP self-draft measurement adapter** (`decoder/mtp.go`: `MTPHead`, `LoadMTPHead`, `HasMTPHead`, `MTPStep`,
  `MTPPrefill`, `MTPDraftFrom`, `NewMTPState`). It was the Gate 1 probe for `docs/spec/09-mtp-heads.md` and had no caller;
  the track stopped under its own pre-registered rule, and the spec says where to recover the code if it resumes.
- **Removed environment variables**: `GOINFER_SSM_W8A16`, `GOINFER_SSM_F16MAMBA`, `GOINFER_CUDA_L01_CPU_OFFLOAD`,
  `GOINFER_MOE_PREFILL_SCRATCH`, `GOINFER_MOE_WILLNEED`, `GOINFER_SSM_STOP_LAYER`, `GOINFER_ATTN_TIMING_DEBUG` and
  `GOINFER_INT4_F16_SCALES`. Setting one now has no effect.
- **Removed the never-released gemma demos**: `internal/gemmaapp`, `demo/gemma`, `metal/cmd/gemma`, `demo/gemma-web`
  (~710 lines, stale help text, no release ever shipped them). `goinfer-chat` and `goinfer-serve` cover what they did.

## [v0.19.0] — 2026-09-18

### Added

- **Opt-in CUDA flash-decode attention lane, `GOINFER_CUDA_FLASH_DECODE=16` (R6).** Replaces decode attention's three-launch exact path with a
  key-split online-softmax kernel (one CTA per kv-head x 16 key splits, fixed-order combine) once the attended span reaches
  `GOINFER_CUDA_FLASH_DECODE_MIN_KEYS` (default 2048). **Not bit-identical** to the exact path, so it is off by default. Speculative decoding
  works with it set, and gets the lane's speed: verify rows run on a multi-row version of the lane that is bit-identical to the single-row lane, so speculative
  output equals plain lane greedy (`GOINFER_CUDA_FLASH_DECODE_VERIFY=0` falls back to running speculation on the exact tree). Served on a copy-heavy prompt,
  `--spec ngram` with the lane vs without: 1.5B 1.49x at ~4k tokens and 1.91x at ~7.8k, qwen2.5-7b 1.46x / 1.87x (`docs/measurements/attn-decode-fa-verify-2026-09-21.md`). Served, greedy, paired, idle box: 1.5B at 3900 **124.7 -> 194.1 tok/s**, qwen2.5-7b at 8000 **39.6 -> 61.1**, 0.5B
  at 3900 206 -> 305; below the floor and on unsupported geometries (hd outside 64/128/256, GQA > 8, attention sinks, phi3-mini's hd 96) it is
  the exact path (ratio 1.000). Same-session vs Ollama v0.32.5 (`docs/measurements/attn-decode-fa-peer-2026-09-21.md`): ahead on every 0.5B/1.5B cell (1.11-1.25x) and D7@8000 (1.08x), still 0.95-0.97x on D7@2048-3900. Fidelity gate on held-out prompts passed on both registered cells (D7@8000 KL 0.986x, hard flips 7 vs 7; 1.5B@3900
  KL 1.021x, 10 vs 11) — see `docs/measurements/attn-decode-fa-fidelity-2026-09-20.md`..

- **`serve -web` is becoming a full chat interface** (`docs/tasks/task-web-ui-2026-09.md`; the page
  is now a product surface by owner decision, 2026-09-14). So far:
  - Model output renders as Markdown (code blocks, lists, tables, links). The renderer builds DOM
    nodes only and is gated against hostile input in a real browser.
  - Copy buttons on code blocks and on every message.
  - The conversation survives a reload, including one mid-answer. New chat clears it.
  - A system prompt box. It is a setting kept across chats, not part of the saved conversation.
  - **Load a pulled model from the page.** A finished pull offers "Load it now" instead of telling
    you to restart the server. New route `POST /web/models/load`, only under `-web`, with the same
    same-origin/API-key/body-cap gates as pull. It loads **only regular `.gguf` files inside the pull
    cache** (symlinks resolved on both sides first). Anything else still needs `--model` or the
    `-allow-admin` load, which is unchanged.
  - A reasoning model's thinking (Qwen3's `<think>`, gpt-oss's analysis channel) is folded into a
    collapsed section above the answer. Copy and later turns carry only the answer.
  - Regenerate the last reply, edit one of your messages and resend from it, or delete an exchange.
  - A context meter: about how many of the model's tokens the conversation uses, with a warning at
    80% and 95%, and a plain explanation when a message no longer fits. Per-reply token counts now
    come from the server's reported usage.
  - Separate conversations in a Chats list. New chat keeps the conversation you were in, and each
    conversation can be opened, renamed or deleted. A title starts as your first message; after the
    first reply the model is asked once, in the background, for a short one. The request is cancelled
    whenever you send a message, and it never overrides a rename. The conversation stored by earlier
    versions is migrated into the list.
  - Sampling controls: top_p, top_k, seed, stop sequences, and frequency and presence penalties, next to
    temperature and max tokens. Blank fields use the server's defaults. Out-of-range values are marked
    and refuse to send, rather than being quietly clamped. Settings are kept across reloads and tabs.
  - Attach an image on a vision model: button, drag-and-drop or paste, with a preview. Hidden on text-only
    models. Images are converted to PNG/JPEG and scaled to at most 1344 px before sending. Only the most
    recent image in a conversation is sent, because the server accepts one per request.
  - Errors say what happened and what to do, with a button for the fix: a missing API key, a full
    queue, a halted server, a model that isn't loaded, an unreachable server. A reply cut off by a
    server error or a dropped connection now keeps what arrived, marked incomplete, instead of losing
    it. Replies that stopped at Max tokens, or were cancelled by the server, say so.
  - Export a conversation as Markdown (readable, with images and folded thinking) or JSON (as stored).
  - Dark mode: follows the system setting, or choose Light or Dark in the header. Every text colour was
    measured against WCAG AA on every surface in both themes, which also fixed four light-theme colours
    that fell short on reply bubbles: links, the stats line, success and warning text.
  - Phone layout: the header wraps instead of forcing sideways scrolling, and small controls grow to
    at least 32 px on touch screens.
  - Keyboard: an optional "Enter sends" setting (Shift+Enter for a new line; never while an input
    method is composing), ↑ in an empty box edits your last message, Esc stops a reply.
  - Each reply shows which model wrote it and the compute path it ran on, and a divider marks where the
    model changed in a conversation.
  - Attach one or more text/source files to a message (read client-side, fenced and prepended to the
    text — not a server content-part the way images are), a rendered preview for fenced code in a
    reply, and a coarse **fits / tight / won't-fit** tag on every file in the Models tab's file list
    before you commit to pulling it.
  - The repo box does live HuggingFace search (GGUF only for now) instead of requiring an exact
    `owner/repo` from memory.
  - A **Batch tab**: pick a `.jsonl` file, upload and run it against `/v1/batches`
    (`/v1/chat/completions` only), watch progress, download the result.
  - A generation now runs as a server-side job and the page **re-attaches after a reload** instead of
    losing it — including from another conversation, and including a job that finished while the page
    was away. The queue-full `429` now says how busy, not just that it's busy. A backgrounded job can
    be cancelled by id from the chat list.
  - **Unload a model from the page**, and see what's currently resident — the load half shipped
    earlier had no way to free room on the 16 GB Mac this product targets, so the only option used to
    be "load until full, then restart".
- New background job queue (`docs/tasks/task-work-queue-2026-09.md`): fair admission, a durable job
  journal, `/v1/jobs` (submit/poll/re-attach) and two batch APIs (`/v1/files`, `/v1/batches`) over one
  job store. A job's event stream closes the same way a chat stream does, and reports its queue
  position while waiting; a full queue is reported as a queue state, not folded into a cancellation.
- **CUDA MLA resident decode** (`FeatMLA`) — DeepSeek-V2/V3 and Kimi K2 now run resident on CUDA
  instead of falling back to the CPU/staged path.
- **WebGPU/Metal: Gemma4 dense residency, batched-prefill feature parity, and deep-context Metal
  attention** (up to 32768 tokens) — see `docs/gpu-residency-coverage.md` for the updated coverage
  table.
- `decoder.Options.ExactPrefill` is now a real load-time field (previously only `serve`'s own
  CLI-local env-var helper existed, though the docs described it as if it were this); `goinfer-chat`
  and `goinfer-gemma` gain their own `--exact-prefill` flag on top of `serve`'s.
- `/v1/models` and `/health` publish `context_window` per model: the exact token limit a text request
  is held to, from the same function that enforces it (on a GPU backend this can be the resident KV
  cap, lower than the model's own maximum). A goinfer-only extension field, like `decode_path`.
- `/v1/models` and `/health` publish `vision` per model: whether image content parts are accepted, from
  the same check that otherwise refuses them with "this model has no vision tower".
- `pull.CacheRoot()` — the directory every pulled model lands under (Experimental, like the rest of
  `pull`).

### Changed

- **CUDA prefill attention: 128-row query tile for hd128 layers without a sliding window** (R5/P24). `attn_fused`'s K/V staging is a per-block cost, so a taller tile amortises it: attention at 3900 tokens on the 1.5B 804 -> 337 ms (2.39x), whole prefill 1.42 s -> 0.95 s (1.50x), output bit-identical to the previous kernel (0 of 151,936 logits differ, 456 kernel shapes). hd64 (0.5B, measured 1.05x slower) and windowed layers keep the 64x64 kernel; `GOINFER_CUDA_ATTN_FUSED_TILE=64x64` restores it everywhere. A 32-row tile, R5's original proposal, was 2.9x slower and is not shipped (`docs/measurements/attn-fused-tile-2026-09-21.md`).

### Fixed

- **CUDA prefill of any prompt longer than 512 tokens ran all but its last 512-row chunk on the slow exact kernels (v0.19.0 included).** The M-09/M-10/M-11 audit fix (2026-09-10) forced the exact GEMM and attention for every pass whose tail is not `tailLastLogits`, to keep speculative-verify and embedding tails decode-identical — but the non-final chunks of a long prompt use a KV-only tail, so they were demoted too: at 3900 tokens on the 1.5B, 5.0 s instead of 1.4 s (3.5x; 2.4-3.3x for 1-3k tokens); prompts of 512 or fewer tokens were unaffected. The fast kernels now serve every chunk of an ordinary prompt (and `HiddenLast` still keeps every chunk exact), and the fast-prefill floor is judged on the whole prompt, not the prompt so far. `TestPrefillChunked_bitIdentical`, red since the audit fix, is green; fidelity gate S K=3900 passes (`docs/measurements/prefill-chunk-demotion-2026-09-21.md`).

- **A CUDA load of a large MoE (gpt-oss-20b) no longer leaves ~17 GB of dead host memory behind.** The Go heap kept the
  build's transient host copies after the weights moved to the device; the decoder now returns them to the OS once a
  resident build succeeds. Measured on gpt-oss-20b with `--backend cuda --moe-cache-experts`: RSS 39.5 GB at peak,
  22.2 GB within ~10 s of load and stable (was 39 GB for 5+ min).

- **The `serve` startup banner hid the real context size.** Its `context:` line printed "backend
  default" when `-ctx` was unset, and the requested `-ctx` when it was set, even above the model's own
  maximum. It ignored a per-model `ctx=` too. It now prints the limit requests are actually held to,
  and what set it, e.g. `8192 tokens (backend default; model maximum 40960 — raise with --ctx)`.
  Audit N-26. The `fit:` line below it still prices the requested cap and is tracked separately.

- **gpt-oss never gave its answer.** The harmony chat template stopped on `<|end|>`, which closes each
  message rather than the turn, so a reply ended after its analysis (thinking) channel and never
  reached the `final` channel. This affected `serve`, `goinfer-chat` and the demo agent. The stops
  are now gpt-oss's own (`<|return|>`, `<|call|>`, `<|endoftext|>`, from its
  `generation_config.json`). Replies still contain the raw channel markers in `content`.

- **The 2026-09-10 audit's every Critical (9/9), Gate (13/13) and Major (58/58) finding is now
  closed**, along with 94/101 Minor findings (batches A–J) — see `docs/audit-2026-09-10.md` for the
  full, itemized record; the standouts:
  - **A resident route past the context cap could die mid-prefill with a leaking 500 instead of a
    clean 400** — an adapter's own first turn, and a vision P9a image-reuse turn, both keyed context
    enforcement on "no adapter" rather than on whether a resident GPU decode was actually active, so
    the one case where both were true went unenforced (M-01).
  - **Six GGUF MoE families (Laguna, Granite-H, Nemotron, Llama-4, Gemma4, and the shared
    GLM/Mellum/Qwen3-MoE/DeepSeek2 loader) quantized the MoE router on load**, which silently declined
    CUDA/Metal residency at every quant but f32 — discrete top-k expert selection needs an f32 router
    or quantization can flip which experts win near a tie, not just add rounding noise (M-27).
  - **WebGPU's resident context cap wasn't clamped to the model's own window**, so a no-GQA model
    (phi3-mini: `head_count_kv == head_count`, ~6× a typical GQA model's KV bytes/position) could run
    out of VRAM mid-load and silently fall back to CPU speed under a "webgpu" label. Fixing that
    clamp exposed a real, still-unexplained resident-decode divergence on no-GQA WebGPU models, so
    `BuildResident` now declines `nKV == nH` outright (scoped around MLA/DeltaNet/Nemotron, whose own
    `nKV`/`nH` can coincide for unrelated reasons) rather than ship a fast-but-wrong path —
    `docs/completed/task-webgpu-nogqa-decode-bug.md` has the elimination trail.
  - **`--fit`'s default-ON context sizing (shipped in v0.18.0) could starve `-moe-cache-experts`'s
    VRAM budget** — an unpinned load's context growing from the historical 4096 default toward 8192
    ate headroom the expert cache needed on an already-oversubscribed card, costing MoE decode up to
    ~2× (traced and reproduced by bisection; `docs/benchmarks.md` "Re-run 2026-09-15/16"). Fixed by
    excluding `-moe-cache-experts` loads from the auto-grow, the same way `-fit=off` already is.
  - **Ministral 3 was rendered with the wrong template** (plain Mistral `[INST]`, no
    `[SYSTEM_PROMPT]`); it now gets its own renderer. SmolLM3 and Olmo 3 previously fell through to a
    silent ChatML match with no confirmed template on file; `Detect` now declines them explicitly
    instead of guessing (M-36).
  - **Vision image-block newlines didn't match the real HF processors** — Gemma 3 was missing its
    `\n\n` sentinel pair, Gemma 4 and Qwen were adding a spurious `\n` neither processor emits (M-38).
  - **The pre-tokenize request-size guard didn't price tool schemas or replayed tool-call
    arguments**, only message text — a large tool definition or a long replayed call could pass a
    guard sized to block exactly that class of request (M-15).
  - **`prequant`'s directory-transcode path wrote its output in place**, unlike the single-file path's
    existing temp-file-then-rename; a failure partway through could leave a corrupt bundle at the
    real output path instead of no bundle at all (M-33).
  - Nemotron-H MoE without a shared expert failed `BuildResident` outright instead of loading (M-35);
    gpt-oss/Llama 4/Nemotron 3 Nano's MoE loops never touched the expert pager, so their paging stats
    stayed permanently zero (M-34); Metal's quant label only special-cased `int8int8`, so `int8`/
    `int4mix` silently ran the same int4 GEMV requant without saying so in the banner (M-25); the
    resident embedder was unreachable and `-embed-quant` was ignored (M-17); the resident CUDA vision
    tower leaked scratch memory and was never actually enabled (M-18); a Gemma4 VL resident commit
    dropped the image-block record (M-07); VL resident clamp sites never published
    `Budget`/`BudgetClamped` (M-02); speculative decoding loops weren't refused at the resident
    context cap (M-03); `fit -measure` double-loaded the checkpoint and folded prefill time into its
    reported decode rate (M-20); the Metal fit guard double-counted `.giw`-mmap-backed weights as a
    fresh host copy (M-24); the fit guard's KV/weight pricing was wrong for hybrid/MLA/GPTQ/vision
    checkpoints (M-28, M-29); the safetensors-directory refusal recommended a remedy that couldn't
    actually work (M-30); `-embed-int4` was silently ignored for GGUF input (M-31); the ctx-fit margin
    was ignored and a drafter's K/V went unpriced against the chosen context (M-12, M-22); a
    speculative drafter's device scratch grew-and-abandoned at four sites instead of reusing (M-21);
    fast-kernel dispatch wasn't gated by call purpose on CUDA/WebGPU (M-09, M-10, M-11); a declined
    pre-tokenizer wasn't surfaced outside `serve` (M-41); the release process could publish before an
    asset embedded, auto-created releases it shouldn't have, and `readme-smoke` didn't test `@latest`
    (M-42, M-43, M-45); `--exact-prefill` never actually covered the CUDA backend (M-48, M-54, M-55,
    M-58); recurrent/Nemotron non-attention layers reserved dead KV capacity they never use (P-02,
    M-28 addendum).
  - **v0.18.0 published with zero release assets.** `internal/serveapp/main.go` referenced
    `syscall.SIGUSR1`/`SIGUSR2` unconditionally for K2's halt signal wiring; those identifiers are
    undefined on `GOOS=windows`, so `release-assets.yml`'s windows cross-compile failed and — because
    nothing checked that the release which resulted actually had anything attached — the tag still
    published, looking identical to every prior release page except a 0 asset count where each of the
    three before it had 27 (H1). Fixed by moving the signal wiring behind a build tag
    (`internal/serveapp/haltsignal_unix.go` / `haltsignal_windows.go`), verified with a real
    `GOOS=windows GOARCH=amd64` build.

- **Loading a large `.gguf` (e.g. `gpt-oss-20b`, 12.11 GB MXFP4) drove real, incremental swap
  growth with no warning printed first**, on `chat --backend cuda` and
  `serve --backend cuda --moe-cache-experts` alike, on a machine with 37+ GB RAM free — while
  `chat fit`'s pre-flight estimate reported it comfortably fitting (cold-user 2026-09-18,
  `docs/measurements/cold-user-2026-09-18-nobara-pc.md` Scenario D). Measured on the CPU-resident
  path with a heap profile + `/proc` RSS sampling: `decoder.Load`'s non-streamed `.gguf` path keeps
  the entire source file mmap-resident for the whole build (`embed.OpenGGUFMmap`'s mapping stays
  open until every layer is quantized), simultaneously with the fully-built resident weight set —
  peak RSS ~24.5 GB, matching weights+file-size (12.58+12.11 GB) to within 2%, not the ~12.58 GB
  the fit guard priced. The load-time guard (`decoder/fitguard.go`) now also prices the on-disk
  `.gguf` file size as a transient term for a plain resident load (not `--stream-weights`, which
  resolves through a `.giw` instead). **This does not fully cover `--backend cuda
  --moe-cache-experts`:** a monitored load of the same checkpoint there reached ~42.7 GB RSS
  (still climbing, killed) against the guard's 29.5 GB, with VRAM untouched until the host-side
  build finished. An earlier version of this entry called CUDA a red herring (gpt-oss declining
  CUDA for lack of `FeatAttnSink`); that was wrong — CUDA declares `FeatAttnSink` and runs
  gpt-oss resident. The extra CUDA peak was Go garbage: `cuda.packWeightStack` appended each of a
  layer's 32 experts onto an unsized slice, stranding every outgrown copy, and across 24 layers the
  collector let the heap reach ~40 GB with ~23 GB live. It now reserves the whole stack up front. On
  the same real load the peak RSS fell from 50 GB+ (killed unfinished, 6 GB left available) to 39 GB
  (15 GB left) and the load completes cuda-resident. The fit guard now prices that build separately
  (`--backend cuda --moe-cache-experts` on a plain `.gguf`): weights + a packed copy + a pinned copy
  of the experts, 35.5 GB for this checkpoint against a measured 39.1 GB peak (the remaining ~9% is
  Go heap slack), taken as the larger of that and the CPU-path total, not their sum. A smaller
  context cannot fix that peak, so it is refused or warned rather than auto-capped.

## [v0.18.0] — 2026-09-13

### Changed

- **Three default-ON flips that change greedy output on `serve`/`goinfer-chat`, none previously
  recorded here (M-53):**
  - Metal's f16-MMA batched prefill is now default ON above 512 tokens (§3.2 gate, 2026-09-09).
    Opt out with `GOINFER_METAL_BATCHED_PREFILL=0` or `--exact-prefill`. `--metal-fast-prefill` is
    now a no-op (deprecated, kept for compatibility — see Added).
  - Metal's fused flash-attention prefill kernel (`attention_prefill_fused`) is now default ON
    (§3 gate, 2026-09-10), replacing the exact scalar kernel wherever `hd%8==0 && hd<=128`. Opt
    out with `GOINFER_METAL_FUSED_ATTENTION=0` or `--exact-prefill`.
  - `--fit` is now default ON (`docs/task-gpu-paths-2026-09.md`, `task-fit-to-hardware.md` Phase
    2): an unpinned CUDA context now sizes to real free VRAM headroom instead of a flat 4096
    positions (commonly up to 8192, `cuda/resident.go`'s `fitDefaultCtx`, or higher); a dense
    `.gguf` that won't fit resident RAM on CPU gets one automatic `--stream-weights` retry instead
    of a bare refusal. Never overrides an explicitly-set `-ctx`/`-quant`/`--moe-cache-slots`/
    `--stream-weights`. Opt out entirely with `--fit=off`.

### Added

- **K1, cancel-by-id (docs/task-halt-2026-09.md).** A process-wide registry of in-flight
  generations, keyed by the id every response already carried. `GET /admin/generations` lists
  them; `POST /admin/generations/{id}/cancel {"reason":...}` stops one from outside the request
  that started it — the token loop exits at its next context check (already there; nothing in
  `decoder/` changed), and the response reports it loudly: `finish_reason`/`stop_reason`
  `"cancelled"` plus one more named event/field carrying the reason, so a client cannot mistake
  it for a natural stop. Non-streaming responses get a 499 JSON error instead of a 200. Served
  behind the existing `-allow-admin` gate.

- **K2, global halt with no restart (docs/task-halt-2026-09.md).** `POST /admin/halt
  {"reason":...}` stops every inference route with a `503 {"error":"halted","reason":...}`
  before it would take an inflight slot, cancels every in-flight generation (K1's registry), and
  blocks until they have actually stopped (bounded 30s) before responding — the response itself
  carries the measured `quiesced_in_ms`. `POST /admin/resume` clears it; the model stays loaded
  either way, so resume is instant. `GET /health` gains `halted`/`halt_reason`/`halt_at`. Two
  non-HTTP triggers: `-halt-file <path>` (polled every 250ms — `touch` halts, `rm` resumes, no
  HTTP client needed) and `SIGUSR1`/`SIGUSR2`. `-halt-exit-code N` makes any halt exit the
  process with `N` once quiescence is reached, for a supervisor whose restart policy must not
  undo a deliberate halt. All off by default; existing behavior is unchanged until one is set.

- **K5, the admin socket (docs/task-halt-2026-09.md).** `-admin-socket <path>` serves `/admin/*`
  (load/unload, K1's generations list/cancel, K2's halt/resume, and a new `GET /admin/status`)
  on a Unix socket instead of the TCP listener — mode 0600, unlinked and recreated fresh at
  start, no `-api-key` check at all (the socket's file permissions are the auth). When set,
  `/admin/*` is not registered on the TCP listener at all (a request there 404s, not 403s — the
  surface is not even advertised); `-allow-admin` keeps its TCP-only meaning otherwise. Default
  suggested path `/run/goinfer/admin.sock` (`~/Library/Application Support/goinfer/admin.sock`
  on macOS). Control it with the same binary: `serve status|ls|cancel <id> [reason]|halt
  [reason]|resume`, dispatched the same way `pull`/`check` already are. Off by default; existing
  behavior is unchanged until it's set.

- `--exact-prefill` — forces bit-exact prompt ingestion on all backends, disabling both the CPU
  f32-attention fast path and Metal's fast/fused prefill kernels in one flag.
- `fit` subcommand (`fit [-measure]`) — reports what `--fit` would size a model to without
  actually serving it.

### Deprecated

- `--metal-fast-prefill` — superseded by the default-ON behavior above; now a no-op, kept only so
  existing invocations don't fail to parse.

### Fixed

- **`cuda/testdata/glue.ptx` (the embedded, driver-JIT'd kernel blob every CUDA resident load
  compiles) was stale by three commits — every CUDA resident build, on any machine, from any
  commit since `7357856` (Cohere/Command-R's G5 row) has been silently declining to CPU.**
  `7357856` added `layernorm_quant` to `cuda/glue.cu` and wired it into `cuda/backend.go`'s
  pipeline table, but never committed the regenerated `.ptx` alongside it — so `BuildResident`
  failed at `cuModuleGetFunction` with `CUDA_ERROR_NOT_FOUND` for `layernorm_quant` and declined
  the whole model to the CPU/staged path, unconditionally, for every family, not just Cohere
  (`layernorm_quant` loads eagerly for every resident model). Two further already-committed
  optimizations to `glue.cu` (`glu_quant`/`rmsnorm_quant`'s warp-shuffle maxabs, RoPE's YaRN
  mscale) were caught in the same gap and never actually shipped either. Found while bringing up
  an unrelated feature on a fresh CUDA build — the first one attempted against a full checkout
  since the staleness landed. Fixed by regenerating via `cuda/build_ptx.sh glue` (no
  toolchain-pinning concern per `cuda/testdata/REGEN.md` — unlike `moe.ptx`, `glue.ptx` is not one
  of the version-pinned audited artifacts). Verified: `layernorm_quant` now present in the shipped
  PTX, and the full `cuda` test suite passes (117/0/105, real GPU) with the resident path actually
  reached rather than silently declined.

## [v0.17.2] — 2026-09-08

The third cold-user run (macbook-arm64, M1 Pro / 16 GB, run 2b against v0.17.1 — a targeted
continuation after run 2's own opencode leg tripped the swap-safety stop rule) and the fixes it
found. [`docs/tasks/task-first-hour.md`](docs/tasks/task-first-hour.md) "Batch 3".

The headline is not the memory guard everyone was watching — it is that `Config.MaxPositions` was
silently unset for 16 of the 18 GGUF architectures this project supports, which had left the
*pre-existing* context-length safety checks silently inert for those families for however long
they have shipped, and would have left this release's new guard just as inert on arrival had it
gone unnoticed. Both memory-guard fixes below shipped, went to a live Mac re-run, and were found
to still swap — twice — for a reason narrower each time; the third re-run confirmed the exact
scenario that produced the original swap no longer does, because the guard now refuses honestly
instead. All three live re-runs are recorded, not smoothed over, in the doc above.

### Fixed

- **`Config.MaxPositions` (the model's own context ceiling) was never populated for 16 of 18 GGUF
  architecture families — only Phi-3's builder set it, apparently by accident.** This silently
  disabled the pre-existing per-request context-length checks for nearly every family this
  project supports, invisibly, for as long as they have shipped: every existing test fixture
  pinned `MaxPositions` by hand, so the gap was invisible to the whole prior test suite by
  construction. Fixed for all 16, with a new regression gate driven through the real
  architecture-dispatch table that itself caught two further, independent bugs while being
  written (a wrong metadata key in the Llama config builder; a missing required field for the two
  Mamba-hybrid families).
- **A resident model's memory guard priced against a fixed fraction of TOTAL machine RAM, not
  what was actually free — so a real, shared machine (a browser and an IDE open, ordinary desktop
  load) could swap hard on a load or a request the guard had rated comfortably within budget.**
  Found on a live Mac, twice: the request-time admission check (new this release) and,
  separately, the pre-existing load-time guard and its banner line both had the identical bug.
  Both now price against currently-available memory instead, read live rather than cached. A
  third live re-run confirmed the fix: the exact model/machine pair that swapped now refuses to
  load at all under real desktop memory pressure — cleanly, in under five seconds, with zero
  swapping — because the guard finally measures what is actually true. `GOINFER_NO_FIT_GUARD=1`
  remains the escape hatch for a machine the guard is wrong about.
- **`pull` rejected the `hf:owner/repo:quant` reference syntax that `--model` itself accepts**,
  and a quant that exists only as a split (multi-shard) GGUF file matched no candidate at all,
  so the dedicated "this is a split file" refusal was unreachable. Both fixed; the split-file
  refusal now names every shard and, when one exists, the nearest single-file quant that would
  work today.
- **`constrain.JSONSchema` — the compiler for the one schema surface an API caller controls
  directly (`response_format`) — silently accepted trailing garbage after a valid schema**, so
  `{"type":"number"}0` compiled as though the schema were just the object. Found by continuing to
  fuzz past where a scheduled CI run had stopped; a second, unrelated bug in the fuzz test's own
  oracle (an inconsistent JSON-number decode that flagged a correct compile as wrong) was found
  and fixed in the same pass.
- **The README's Mac cold-start comparison and a `go get` error message were both a release
  behind.** Both now cite the real v0.17.1 numbers/behavior instead of the v0.16.0-era ones they
  still carried.

### Added

- **`docs/integrations/opencode.md`** — the README has named opencode as a real-agent target
  since the previous batch; no recipe existed anywhere. States plainly that no run in this
  project has yet completed a full opencode tool-call turn end to end, for two different reasons
  on two different machines, rather than implying success nothing has measured.

Full findings, gates, and all three live Mac re-runs:
[`docs/tasks/task-first-hour.md`](docs/tasks/task-first-hour.md),
[`docs/measurements/cold-user-2026-09-07-macbook-arm64.md`](docs/measurements/cold-user-2026-09-07-macbook-arm64.md).

## [v0.17.1] — 2026-09-07

The second cold-user run (nobara-pc, Ryzen 3700X + RTX 2070 SUPER 8 GB, against v0.17.0) and the
fixes it found. Same ritual as v0.17.0's: a stranger, a published tag, no access to the tree —
[`docs/tasks/task-first-hour.md`](docs/tasks/task-first-hour.md) "Batch 2".

Two of the seven findings turned out to need a second look after the first fix shipped internally:
R9's first pass found CUDA's int4 staged path was CPU-only and wrongly generalized that int8/f32
"reach the backend" on every backend — they do not on CUDA or Metal, which have no staged GPU path
at any quant. R7's first pass, unable to verify a download for the checkpoint the run named,
substituted a different real one rather than fabricate a digest — which was the right instinct,
but the original checkpoint turned out to have a real download after all, findable on Hugging Face
directly rather than by grepping this tree's own test fixtures. Both are corrected here, before
release rather than after.

### Fixed

- **`goinfer-chat --version` was unanswerable; the released `goinfer-serve`'s `--version` reported
  a VCS pseudo-version instead of its tag.** `goinfer-chat` gained the same `--version`/`version`
  dispatch and unknown-positional error `goinfer-serve` already had; both binaries' release assets
  now have their version injected via `-ldflags -X` at build time (the release workflow's ephemeral
  submodule checkout, with R2-follow-on's `go mod edit -replace` applied, was enough on its own to
  make the VCS stamp read "modified" even on an exact tagged tree). Embedded-tier binaries
  (`goinfer-chat-0.5b`/`-1.5b`) now report the quant they were actually baked at, instead of
  `--help`'s unrelated `-quant` flag default. Verified end to end against real binary builds,
  including the actual edited `build-embed.sh` run against a real checkpoint.
- **CUDA and Metal have no staged (non-resident) GPU decode path at any quant — the "cuda-staged"/
  "metal-staged" banner labels named a path that was never real.** Neither backend implements
  `decoder.QuantBackend`, and each one's own `Backend.MatmulBT` is a bare CPU call with no device
  dispatch, so a model that is not resident-eligible on cuda/metal was always running fully on CPU
  regardless of quant — confirmed on real hardware, VRAM sampled at 1 Hz through a full request,
  unchanged from idle. The banner now reports this the same way `BackendReport()` already reports a
  backend that failed to build in the first place (`requested cuda → running on cpu: <reason>, and
  cuda has no staged decode path`), matching what `docs/hardware-matrix.md`'s generated table
  already only ever claims (`resident` or `CPU`, never a third state). WebGPU keeps a real staged
  path (the only backend that has one) for f32/int8/int8int8, with its own int4 gap noted
  separately. `--backend`'s help text on both binaries states the rule plainly.
- **A registry-recommended checkpoint (`granite-4.0-h-tiny`) loaded with a tokenizer pre-tokenizer
  decline on every pull.** Measured the real HF `tokenizer.json`'s Split regex (byte-identical to
  an already-implemented shape, different digit cap and merge-handling than its nearest sibling)
  and added the missing case. A new registry gate reads each entry's committed GGUF-header fixture
  and fails on any pre-tokenizer decline. **Correction (N-55, docs/audit-2026-09-10.md):** "each
  entry" overstated it at the time and still does — `registryTokenizerFixtures`
  (`pull/registry_tokenizer_test.go`) covers 2 of the registry's 5 checkpoints
  (`granite-4.0-h-tiny`, `qwen2.5-coder-0.5b`); the other 3 (`phi3-mini-4k`, `gpt-oss-20b`,
  `gemma-4-26b-a4b`) SKIP for lack of a committed fixture, which the test's own output already
  states plainly ("this is a skip, not a pass") — this entry just hadn't caught up to it.
- **`serve check`'s minimal one-tool schema passed against a server that a real agent then broke
  under its own larger tool schema.** Added a second, harness-scale tools row (a dozen tools with
  nested parameters, shaped like a real agent's) that reports a checkpoint too small to hold up as
  a SKIP naming the reason, not a false green. The registry gained a measured `tools:` column,
  shown in `goinfer-chat models`, populated from real runs where time allowed and marked honestly
  `not yet measured` otherwise — never guessed.
- **README numbers lacked provenance/network context, and a citation could silently rot.** The
  cold-start figure now states its download size and measured network speed; the steady-state
  hedge names the specific packaging defect (R2's Metal-less Mac asset) that produced the old
  comparison instead of reading as an engine result. A new `readme-smoke` step asserts every
  `docs/`-relative link the README cites resolves to a real file.

### Added

- **The recommendation registry gains two real 20-35B-class MoE checkpoints** — `gpt-oss-20b`
  (OpenAI, real-oracle parity, validated resident on an 8 GB card via `-moe-cache-experts`) and
  `gemma-4-26b-a4b` (Google's own QAT q4_0 GGUF — the checkpoint `docs/benchmarks.md` §B4/§B4.1
  already has the most measurements on at this size). Neither the README's prior size-class example
  nor the curated `models` list had anything a cold user could actually download at this scale.
  Both sha256/bytes are Hugging Face's own git-LFS digest, cross-verified against real local copies
  of each file already on this box. A new `readme-smoke` marker resolves every README-named model
  reference (registry short name, `demo:` tier, or `owner/repo`) against the registry or Hugging
  Face directly, metadata only — currently red for both new entries against the published module,
  by design, until this tag lands.
- **`docs/task-fit-to-hardware.md`** now states explicitly that its planner covers slot/context
  placement, not per-layer CPU/GPU placement, and that real hybrid layer placement — the gap a peer
  comparison exposed at this same size class — is a separate, larger, unscheduled item.

Full findings, gates and the run report: [`docs/tasks/task-first-hour.md`](docs/tasks/task-first-hour.md),
[`docs/measurements/cold-user-2026-09-06-nobara-pc.md`](docs/measurements/cold-user-2026-09-06-nobara-pc.md).

## [v0.17.0] — 2026-09-07

Seven new model families, and the fixes from the first time somebody who had never seen goinfer
was handed the release and asked to use it.

The families first, because that is most of the diff: **Qwen3-MoE** (Qwen3-30B-A3B and the Coder
variant — the most-run local MoE of the year, and a hole this project should not have had), dense
**Granite 4.2**, **Ministral 3**, **SmolLM3**, **Olmo 3**, **Olmo Hybrid**, and **Bailing Hybrid**
(Ling 3.0 — the first checkpoint here with Kimi Delta Attention). Each is parity-gated against a
tiny oracle built from the real modeling code, with the departures from its nearest sibling
written down rather than assumed; the real-checkpoint runs for the two 30B-class ones are queued
on the Linux box and the tiers say so.

Then the part we would rather state here than have found: **v0.16.0's downloadable Mac and Linux
binaries had no GPU backend in them, and the Mac one had no way to tell you so.** A cold user on a
16 GB M1 Pro measured goinfer at 37.9 tok/s against Ollama's 82.3 and had every reason to believe
that was the engine. It was the packaging — the assets were built from an entrypoint that imports
no backend — and the gate written to catch it then found that every release's Mac and Linux
binaries had also been built against the *previous* release's engine. Both are fixed in the
workflow and asserted on every asset from now on; if you downloaded a v0.16.0 binary, please
download this one. `goinfer-serve --version` now tells you which backends a binary carries, the
load banner names the backend that is actually executing, and a model that will not fit in RAM is
refused before it is loaded, with the flag that would have made it fit. The protocol that found
all of this is in the repo and is now part of the release pre-flight.

### Added

- **Qwen3-MoE as a new family** (`qwen3_moe`; Qwen3-30B-A3B / Qwen3-Coder-30B-A3B-Instruct): qwen3's
  QK-norm dense attention with the FFN replaced on every layer by a sparse MoE, and — unlike its
  `qwen2_moe` sibling — no always-on shared expert, confirmed against the real released config.json
  and a real GGUF's tensor list. Pure composition of two already-shipped adapters: no new forward
  path, so the family rides the generic uniform-layer dispatch (`canBatchN`/`specRollbackSafe` answer
  correctly for free) and is resident-admitted on cuda/metal/webgpu from day one, same backends as
  `qwen2_moe` and `qwen3`. GGUF support included (`general.architecture == "qwen3moe"`, verified
  against a real file's header via HTTP Range, not assumed). Parity-gated against a tiny oracle
  (100.0% / 1.00000); real-checkpoint T3 is a follow-up (`docs/task-families-2026-09.md`).

- **Dense Granite 4.2 (3B/8B/30B) as a new family** (`granite`; distinct from the existing
  `granitemoehybrid` Granite-4.0-H). A plain llama skeleton — confirmed byte-identical tensor names
  to llama by instantiating `GraniteForCausalLM` directly — plus three of Granite's four scalar
  multipliers, all already generic on the shared `Architecture` descriptor (embedding/attention/
  logits scale); `residual_multiplier` is rejected unless 1.0, the only value any released 4.2 size
  ships. Reuses `llamaTensorSchema` verbatim — no new tensor schema. GGUF support included
  (`general.architecture == "granite"`, verified against a real file). Resident-admitted on
  cuda/metal/webgpu from day one (empty feature profile — every scalar that varies from identity on
  a real checkpoint is either baked into the generic attention scale or checked to be 1.0).
  Parity-gated against a tiny oracle with non-trivial multipliers (100.0% / 0.9999999999999).

- **Ministral 3 as a new family** (`mistral3`/`ministral3`; 3B/8B/14B): Mistral's GQA skeleton
  (tensor names byte-identical, reused verbatim) plus two real deltas found by checking the
  release rather than assuming a config alias: no sliding window at all on any released size, and
  YaRN RoPE with an extra field, `llama_4_scaling_beta`, that scales the query by
  `1 + beta·ln(1 + floor(pos/original_max_position_embeddings))` after RoPE, on every layer —
  Llama 4's own attention-temperature-tuning formula, generalized here into two new generic
  `Architecture` fields (`AttnTempBeta`/`AttnTempOrigMaxPos`, 0 = off) and wired into both generic
  forward paths (sequential decode and batched prefill/verify), proven to agree bit-for-bit. A new
  `FeatAttnTemp` resident-admission flag keeps this CPU-only until a GPU backend implements it —
  no backend declares it, so cuda/metal/webgpu all correctly decline rather than silently dropping
  the scale. Parity-gated against a tiny oracle whose prompt is deliberately longer than its
  `original_max_position_embeddings`, so the new mechanism is actually exercised, not identity
  (100.0% / 0.9999999999999605).

- **SmolLM3-3B as a new family** (`smollm3`): a plain llama-shaped dense GQA model with per-layer
  NoPE on every 4th layer via `no_rope_layers` — a field whose VALUES are the opposite of what its
  name suggests (1 = has RoPE, 0 = NoPE), verified against the real `modeling_smollm3.py` rather
  than assumed from the name; getting this backwards would silently flip which 9 of 36 layers are
  NoPE with correct shapes and plausible-but-wrong logits, no crash. Reuses the `Config` field and
  boolean convention `llama4_text` already established for the same JSON key, and the same
  `layerNoPE` `Architecture` hook `cohere2` already populates — no new mechanism, just composed
  onto a third family. Tensor names byte-identical to llama (`llamaTensorSchema` reused verbatim).
  CPU-only (`FeatNoPE` is undeclared on every resident backend, same as `cohere2`). Parity-gated
  against a tiny oracle at the release's own every-4th-layer pattern (100.0% / 0.9999999999999544).

- **Olmo 3 as a new family** (`olmo3`; Ai2, 7B/32B): two real departures from every other family
  here, both verified against the real `modeling_olmo3.py`/`configuration_olmo3.py` rather than
  assumed. `NormPlacement` gains a fourth value, `NormPostOnly` — no pre-norm at all; only the
  attention/MLP sublayer OUTPUT is normalized before the residual add. QK-norm applies to the WHOLE
  projected q/k vector, not per head — a new `QKNormWhole` flag reuses the existing `rmsNorm` kernel
  with `rows=1, dim=numHeads*headDim` instead of `rows=numHeads, dim=headDim`, so no new math (and
  fixed a latent bug the addition surfaced: the existing `FeatQKNorm` derivation would have also
  incorrectly required the per-head kernel for a whole-vector family). YaRN scaling applies only to
  full-attention layers, sliding layers stay at plain RoPE — the same local/global RoPE split
  Mellum's own gate already implements, reused with the sliding-layer scaling left unset. Parity-
  gated against a tiny oracle whose sliding/full split and RoPE tables are actually exercised
  (prompt length exceeds the fixture's sliding window): 100.0% / 0.9999999999997883.

- **Olmo Hybrid as a new family** (`olmo_hybrid`; Ai2, 7B): the sibling MoE-free DeltaNet+softmax
  hybrid — qwen3_5's Gated DeltaNet on 3-of-4 layers, olmo3's own full-attention shape on the rest.
  Its norm placement differs BY LAYER KIND within one model (full-attention layers: `NormPostOnly`;
  DeltaNet layers: plain `NormPre2`) — the first family here where that varies, so `Architecture`
  gains `NormPlacementLinear`, a per-layer override keyed on the same `layerIsLinear` hook that
  already selects the mixer (nil for every other family, unaffected). Every other departure is a
  parameterization of the shared DeltaNet code, not new math: `linear_allow_neg_eigval` doubles the
  write-gate beta after the sigmoid; q/k/v projections AND the depthwise conv are separate tensors
  rather than qwen3_5's pre-concatenated ones (the conv split's true q/k/v-boundary layout was only
  confirmed by fetching the real checkpoint's safetensors header directly — both the source and a
  local re-save produced different, wrong splits); the output gated-RMSNorm is named `o_norm`/
  `o_proj` with a hardcoded 1e-5 epsilon independent of the model's own `rms_norm_eps`. The released
  checkpoint's `rope_parameters` is `{"rope_theta": null}` — no RoPE anywhere, on any layer — handled
  by a new `NoPositionEncoding` flag naming this as a fourth legitimate "no RoPE table" case in the
  existing position-information guard (alongside GPT-2/Nemotron-H/MLA). Parity-gated against a tiny
  oracle whose fixture reproduces the release's actual tensor layout: 100.0% / 0.9999999999998704.

- **Bailing Hybrid as a new family** (`bailing_hybrid`; inclusionAI, Ling 3.0): DeepSeek-style
  Multi-head Latent Attention alternating with Kimi Delta Attention (KDA) every `layer_group_size`
  layers being MLA, over a DeepSeekMoE FFN. MLA and the MoE router compose `deepseekArchitecture`'s
  existing code, parameterized for two real naming departures (both mixers are `self.attention`,
  not `self.self_attn`; MLA's output projection is `self.dense`, not `o_proj`) plus an optional
  per-head sigmoid attention-output gate riding the same mechanism Laguna's own gate already ships
  (sigmoid where Laguna's is softplus — a real, checked difference, not an assumption). KDA is the
  one genuinely new primitive: a delta-rule recurrence structurally identical to Gated DeltaNet but
  with a PER-CHANNEL decay (one value per row of the state matrix, where Gated DeltaNet's is a
  single scalar per head) — proven against `fla-org/flash-linear-attention`'s actual reference
  implementation, not the HF modeling file's opaque Triton-kernel call (this was proven ahead of
  time as a standalone rehearsal; see the "Fixed" entry below for what shipping it as a real family
  found). `layer_types` is not a config.json field for this family at all — the MLA/KDA pattern is
  computed from `layer_group_size`, replicated exactly from the real decoder layer's own layer-type
  formula. The real `BailingMoeV3ForCausalLM` can't be instantiated on this Mac (its modeling file
  imports Triton transitively, unavailable on this platform), so the tiny fixture is a hand-assembled
  reference verified piece by piece against the real source, with KDA's own recurrence calling
  `fla-org`'s real reference functions directly. Parity-gated: argmax exact, cosine
  0.9999999999999437; a deliberate negative control (reverting the decay to a per-head scalar)
  dropped cosine to 0.93984, confirming the gate actually discriminates the new primitive.

- **`goinfer-serve` is a release asset again, and it carries a GPU backend.** v0.16.0 shipped 21
  assets and none contained the string "serve", while the README used `goinfer-serve` as a
  runnable command three times. The workflow now cross-compiles it per platform from the backend's
  own entrypoint — darwin from `metal/cmd/serve`, linux from `cuda/cmd/serve` — and asserts each
  asset's main module from `go version -m`. **A `-tags=metal` grep would not have caught this**:
  nothing in `metal/` is gated on that tag, so the check has to look at the module.

- **`serve --version`** prints the version, the Go toolchain, and — the load-bearing part — **the
  backends compiled into that binary**, read from the registry rather than a hand-written list. It
  is the question a downloaded asset could not be asked before.

- **A load-time fit guard.** Before allocating, the loader prices the checkpoint at the requested
  quant and refuses if it needs more than 70% of physical RAM, naming `-stream-weights` and the
  arithmetic. A cold user drove a 16 GB Mac +7.8 GB into swap in five seconds with no message; the
  flag that fixes it was 13,583 bytes into `--help`. Escape hatch: `GOINFER_NO_FIT_GUARD=1`.

- **Load time, instrumented and printed.** Both banners now report the phase split —
  `load 4.9s (map 8ms build 4.9s) — 100% build`. The split is the product: "load 4.9s" is a number
  to be annoyed by, "100% build" says a faster disk will not help and a different quant might.
  Measured cold-vs-warm on NVMe in `docs/benchmarks.md` Table 4.

- **`goinfer-chat models` and short names for `pull`.** A registry of checkpoints this project has
  actually run — size, quant, what each is good for, what it costs — **derived from
  `docs/capability-matrix.json`**, so nothing is listed that the parity gates do not back. Each
  entry carries a sha256 the download verifies. goinfer hosts no weights.

- **`docs/quantization.md`** — which quants this project stands behind, which it measured and
  refused (3-bit KV at 22–30× worse than int8; resident int8 for Mamba-2 hybrids at 66% agreement,
  precision-invariant), and where there is no evidence at all. Reading a format and recommending it
  are different claims.

- **`serve check` gains a two-turn tool round-trip**, checking both halves: a server can emit a
  well-formed `tool_call` and then choke on the `role:"tool"` message coming back, which a harness
  experiences as a conversation that dies on turn two.

- **`docs/tasks/task-first-hour.md`** — a cold-user protocol, now part of `RELEASING.md`'s pre-flight.
  It is the only gate that reads the product from outside, and v0.16.0 shipped a README naming a
  binary that was not in the release with every internal gate green.

### Changed

- **Two more kernels moved to aikit**, on the same terms as MXFP4 below — land there with a
  raw-bit gate, tag, then swap the call site and delete the local copy, never the other order.
  `dequantHeads` now calls `linalg.DequantizeRowsInt8Into` (M5) and `attendTileFused` calls
  `linalg.AttendTileFused` (M1, aikit v1.35.0); both gated over int8's full range including −128,
  denormals, and the tail shapes the cache actually uses.

- **aikit v1.37.0**, pinned identically across all five modules. It adds a numeric contract for the
  f32 transcendentals with NEON/AVX2 kernels that obey it; goinfer calls none of them yet, so this
  is the pin rather than the adoption. Its own release records a perfgate FAIL alongside the two
  passing re-runs rather than replacing it, which is the discipline worth copying.

- **`--quant int4` uses MORE resident RAM than `int8int8` on Apple Silicon** — 1.2500 against
  1.0156 bytes/element, because the NEON row4 repack keeps a second buffer beside the canonical
  nibbles. int4 remains the *faster* option there, so the trade is "faster and larger", not
  "worse". Two claims in `serve --help` were wrong about this and are corrected; the fit guard's
  own remedy line no longer offers int4 as "the smallest" on a machine where it is not. Found by a
  gate of mine that asserted the opposite and went red on arm64 CI — the assertion was the bug.

- **Gemma's final-logit softcap is parallelized on Metal**, and the WebGPU `DecodeRunner` reuses
  its logits host buffer instead of allocating one per token.

- **MXFP4 moved to aikit** (`embed.DequantMXFP4Split`/`Blocks`, v1.36.0); `decoder/mxfp4.go` is
  gone. The two block layouts stay separate functions on purpose — GGML packs elements j and j+16,
  safetensors 2j and 2j+1, and feeding one to the other produces finite, plausibly-scaled,
  completely wrong weights. Proven by a paired real-checkpoint cell: argmax 244/244 and logit
  cosine 0.999058 on both sides of the swap.

### Fixed

- **The load banner named a backend that was not executing.** `[backend=metal quant=int4]` printed
  one line after "metal backend not built in … using cpu". On the reporter's Mac that was the
  difference between 37.9 and 82.3 tok/s. It now reads `requested metal → running on cpu: <reason>`,
  and all four `Model` construction sites record the split so a new load path cannot skip it.

- **Every release's Mac and Linux binaries were the PREVIOUS release's engine.** The workflow fires
  on the root tag, when the submodules still require the previous root release, and `go.work` is
  gitignored — so CI resolved goinfer from the proxy at the stale version. Only the Windows asset
  was ever current. Fixed with a `replace` onto the checked-out tree, gated on the `h1:` hash a
  proxy-resolved module carries.

- **`aikit_version` in the parity manifest was hand-typed and seventeen versions stale** (v1.19.0
  against a go.mod of v1.36.0), so the staleness gate could not fire on any aikit change. Re-armed
  and re-validated by a full 2h51m sweep on amd64 plus the arm64/Metal half on the MacBook: the
  drift cost nothing measurable — argmax 100% on every family except one known, bisected trade.
  All five modules now pin the same aikit, gated by `TestAikitPinsAgree`.

- **`--help` was 13,583 bytes across 39 flags with no map.** Both binaries now print a skimmable
  header first. The long text stays — every paragraph is a disclosure some measurement earned, and
  shortening a page by deleting disclosures is how a trade-off stops being disclosed.

- **`goinfer-chat serve` silently ignored the subcommand** and `-web` reported an undefined flag,
  with nothing to say they belong to a different binary. Both now name the replacement.

- **`decoder.LoadSession` allocated before validating**, so a corrupt snapshot could ask for an
  arbitrary allocation. Bounds-checked first, with a 16 GiB ceiling.

- **`docs/capability-matrix.md`'s "GPU-resident" column read the wrong gate for six families**
  (`cohere`, `cohere2`, `mistral3`, `smollm3`, `olmo3`, `olmo_hybrid`): it derived from
  `decodeRunnerEligible()` alone — an arch-SHAPE predicate, "can the generic resident forward
  represent this at all" — instead of the full admission truth (`decoder/features.go`'s own
  `ResidentEligible`, which additionally checks whether any real backend's declared feature set
  covers what the arch needs), which `docs/hardware-matrix.md`'s generator already used. All six
  read "GPU-resident: yes" despite their own `admissionGolden` rows being empty (CPU-only) — the
  same failure mode the 2026-08-31 LFM2 fix patched for one family via a shape-level special case,
  recurring here through undeclared FEATURES instead. Fixed by pointing the column at the same
  `ResidentEligible` gate the other doc uses, so the two generated docs can't disagree about the
  same family again.

- **`decoder/serialize.go` (`.giw`) had no idea Bailing Hybrid's KDA mixer, or MLA's optional
  attention-output gate, existed** — the exact failure class `audit-2026-09-02`'s R3/C-03 already
  named for LFM2 (a field added to `LayerWeights` with no corresponding round-trip code, nil-
  dereferencing in the decode goroutine on the first token). Caught by
  `TestSerializeCensus_noSilentFieldDrop` panicking on a round-tripped `bailing_hybrid` fixture.
  Fixed by bumping the format to v9 (`kda.go`'s nine tensors, plus `mlaWeights`' `gProj`) rather
  than retrofitting v6Layer's fixed byte layout, which would have corrupted every already-shipped
  v6/v7/v8 file's read.

### Performance

- **Elementwise activation loops (SwiGLU/GeGLU `silu`/`geluTanh` gate·up) fan out across the same
  worker pool attention already uses, above an 8192-element threshold** — `decoder/mlp.go`'s new
  `parallelElementwise`, applied at the dense and MoE-expert SwiGLU sites, the batched dense-MLP
  switch (`decoder/forwardn.go`), and both GeGLU sites in `decoder/forward_gemma4.go`. Bit-identical by
  construction (each output depends only on its own index; splitting the range cannot reorder an
  accumulation) and verified, not assumed: the full `decoder` suite reproduced every golden
  unchanged. Measured paired/interleaved on a 1.5B int4 checkpoint (arm order rotated per round):
  prefill at K=1024 ~1.17× faster (four rounds, 1.15×–1.20×); decode is flat (~1.01× mean,
  0.95×–1.07× range — inside noise), reported rather than omitted since a step that only speeds
  prefill is not a decode win. The 8192 threshold came from a standalone microbenchmark of the
  same fan-out idiom, not from argument: parallel loses below ~4096 elements (fork/join stagger
  exceeds the work) and wins clearly from 8192 on. Recovers part of the elementwise-activation
  upper bound aikit measured on this Mac (`docs/task-simd-audit.md` S-06: 24.7% of prefill at
  K=512, 19.0% at K=3900, stubbed-vs-real) — see `docs/task-prefill-gap.md` §4 L4 for the full
  writeup. Softmax's own reduction loops, RMSNorm, RoPE, and the recurrent-mixer (DeltaNet/Mamba2/
  KDA) per-channel convs are untouched, out of scope for this step.

## [v0.16.0] — 2026-09-05

This release is two things at once. The headline is prefill: CUDA prompt ingestion moves to tensor
cores and is on by default above 512 tokens, MoE prefill runs expert-major, and the CPU path gets
head fan-out, a fused schedule and aikit's register-blocked int4 tile — so the prefill deficit
against Ollama, the repo's largest open gap, narrows on every backend. Underneath that is a
whole-repo audit (`docs/audit-2026-09-02.md`) and its review (`docs/completed/review-2026-09-04.md`) worked
through in a fortnight, plus the first pieces of the onboarding work: a `pull` command, a browser
UI, a `serve check` doctor and a startup banner. Three defaults in this release change output at
temperature 0 on long prompts; all three are called out below with their opt-outs.

### Added

- **LFM2 / LFM2.5 as an experimental family** (`lfm2`; gated short convolution on most layers, GQA +
  QK-norm on the rest). CPU-only — no backend implements the short-conv feature yet — and
  parity-gated against a tiny oracle (100.0% / 1.00000). The bring-up found two silent bugs the
  forward hid (a zeroed `NormEps` read from the wrong JSON key, an absent `AttnScale`), which is why
  `resolveArchitecture` now runs a `validateResolved()` chokepoint for every family, written or not
  yet. The first cut also fell through seven family-dispatch lists (any prompt of two or more tokens
  panicked) and serialized without its conv weights; both were caught by the audit before the tag
  and are fixed here (`audit-2026-09-02.md` C-01/C-02/C-03).

- **`pull` — fetch a model without leaving the tool.** `goinfer-chat pull <owner/repo>[:quant]` and
  `serve pull` fetch a GGUF from HuggingFace, sha256-verified from the tree API, resumable; `demo:`
  shortcuts carry pinned digests, and a cached `demo:` ref resolves offline before any network call.
  `--model` accepts `hf:` and `demo:` refs directly. `pull -embed` bakes a pulled model into a single
  static binary. The package is exported as `pull` for embedders. HF repo names are validated
  against an allow-list rather than a slash count.

- **`serve -web`** — a local browser UI for chat and model pulls, served from the same binary. The
  root page is reachable without the API key so a browser can load it; the pull/list routes behind
  it are same-origin-checked and authenticated like the rest of the API.

- **`serve check`** — drives a running server the way an agent harness would (chat, streaming,
  tool call, structured output) and reports each surface; the structured-output check verifies the
  returned value, not only that JSON parsed, and the summary names what it skipped.

- **The startup banner now reports the state a harness otherwise has to discover** — backend,
  residency and prefill path (with its chunk width), and the declines that change what the server
  can do, including a pre-tokenizer shape this build cannot walk (`PreTokenizerDecline`).

- **gpt-oss decodes GPU-resident on CUDA.** The resident gate (G7) ran for the first time and
  failed: CUDA never applied gpt-oss's per-expert down-projection bias, and under expert caching the
  bias table was indexed by slot id rather than expert id. With `gemv_w4a8_moe_wacc_bias` the parity
  cosine went 0.750 → 0.9993 and the gate is green.

- **Release binaries are attached to the GitHub Release** (the README's download link previously
  pointed at nothing), the embedded 1.5B tier ships, and `NOTICE` now lists the Qwen2.5-Coder
  weights those binaries embed, with their licence (`audit-2026-09-02.md` M-33).

- **Peer benchmarking:** `scripts/bench_peer.py` gains llama.cpp as a third engine (with `--fit`
  left to place MoE layers rather than a forced `-ngl 99`) and MLX on the Mac; a new
  `scripts/bench_peer_prefill.py` measures TTFT-derived prefill rate with unique prefixes per
  request so a peer's prompt cache cannot stand in for its prefill. The redone matrix is scoped in
  `docs/task-peer-benchmarks.md`; its first pass is in `docs/benchmarks.md`.

- **MTP / NextN self-draft head loader** (`decoder/mtp.go`) — reads the head that every existing
  load path skips, by two detection routes because the formats disagree (GGUF declares a count in
  arch-prefixed metadata; the safetensors Qwen checkpoints declare nothing and are discoverable only
  by tensor presence). **Measurement adapter only**: nothing is wired into serving, the router or any
  generation path.

### Changed

- **CUDA prompt prefill runs on tensor cores, and is ON BY DEFAULT for prompts of 512 tokens or
  more.** Two new kernels — `attn_fused` (FlashAttention-style attention, `mma.sync m16n8k8`) and
  `gemm_w4a8_mma` (int4×int8 GEMM with group scales, `mma.sync m8n8k16`) — replace the batched
  decode-shaped kernels for prompt ingestion. **End-to-end prefill 3.91× faster** at a 3900-token
  prompt on a 1.5B int4 (5.451 s → 1.393 s) and **4.10×** at 512; against Ollama v0.32.5 the
  overhead-free marginal gap at depth narrows from **12.1× to 3.16×** (1.5B) and **14.5× to 1.89×**
  (0.5B), and goinfer is now faster to first token at every swept depth on the 0.5B.

  **These kernels are NOT bit-identical to decode** — the fused attention uses f16 K/V with an
  online-rescaled softmax, and the GEMM re-associates the cross-group float sum. They ship as a
  default only because `docs/task-prefill-gap.md` §3's fidelity gate passed: both arms scored
  against a CPU reference with f32 weights *and* f32 activations, teacher-forced on the reference's
  own continuation, over 10 prose prompts per cell on two models. **At depth the fast path is
  measurably CLOSER to that reference than the exact path it replaces** (hard flips 7 vs 10 at
  K=1024, 8 vs 12 at K=3900). It **fails at K=256**, which is why the 512-token floor exists and
  why it is 512 — a K=512 reference was generated specifically so the floor rests on a measured
  cell rather than an interpolation.

  `GOINFER_CUDA_FAST_PREFILL=0` restores the previous behaviour completely; `=attn` / `=gemm`
  select one lever. The exact path stays bit-identical to the M=1 decode kernels and is what
  spec-decode verify and the parity gates run regardless of this setting.

  **If you have prefill numbers from before this change, they measured the exact path.** In
  particular `TestPrefillTTFT`'s "batched" column now times the fast path at K ≥ 512 without the
  test having changed; set `=0` to reproduce the older rows.

- **Prefill attention now uses a FUSED (FlashAttention-style) schedule under `--cpu-fast-attention`,
  and THIS CHANGES OUTPUT.** The score block is kept resident and folded into the output
  accumulator with a running max and running sum, instead of materialising a `kt × nKeys` matrix
  and making three passes over it. **A long prompt can now produce a different response than the
  same build produced before, at temperature 0** — the committed long-prompt goldens are
  regenerated on both architectures.
  - **What it buys: +8.0% end-to-end** (dense 1.5B, K=4096, paired and interleaved). The kernel
    win is much larger — 1.69–1.73× over a whole prefill's tiles — but A3's head fan-out already
    took most of what attention had to give, leaving it ~18% of this prefill.
  - **This is a deliberate trade and it is a close one.** Eight percent for a user-visible output
    change is a worse ratio than the flip that introduced this flag (1.43–2.28×). It ships because
    the operator chose it after the measurement was presented, not because the number argued for
    itself.
  - **The divergence is small relative to what the flag already accepts**: measured on one
    checkpoint at one depth, acc64 vs f32-materialized is cosine 0.998283 and acc64 vs f32-fused is
    0.998262 — an increment of ~2e-5. It rides `--cpu-fast-attention` rather than adding a second
    user-facing flag for that reason. `GOINFER_FUSED_ATTENTION=0` restores the materialized path.
  - Declines, rather than approximating, for acc64 (whose bit-identity it would break) and for tree
    attention. See `docs/measurements/p19-fused-attention-2026-09-01.md`.

- **`--cpu-fast-attention` is now ON BY DEFAULT, floored at 512 prompt tokens, with
  `--cpu-exact-prefill` as the opt-out.** Prompt attention on the CPU backend runs in f32 unless
  you ask otherwise; the opt-out wins if both flags are passed. **This changes output.** Above the
  floor, prefill is no longer bit-identical to decode, and a long-prompt response can differ from
  what the same build produced before, at temperature 0.
  - **The floor is the part that makes it safe to default.** Attention cost grows with the square
    of the prompt, so the saving grows with length while the divergence does not — an eight-token
    prompt was measured diverging at the third generated token while buying nothing measurable
    (1.15× at 512, 1.43× at 2048, 2.28× at 8192). Below 512 tokens the exact kernel runs
    regardless, which is why every pre-existing forward golden still passes untouched.
  - **It is not reproducible across architectures.** The same prompt on the same checkout produces
    a different first token on arm64 than on amd64 — the compiler fuses multiply-add on one and not
    the other, and f32 has no wider accumulator to absorb it. `--cpu-exact-prefill` is the way to
    get a byte-comparable transcript between machines, and exists for that reason rather than as a
    courtesy.
  - Decode is unaffected either way, and speculative verify is structurally excluded (it passes the
    exact kernel as a parameter, not a runtime check).

- **`--cpu-fast-attention` now covers Mixture-of-Experts architectures.** The flag previously
  refused MoE outright, on the argument that an f32 QKᵀ reassociation flips a top-k expert at a
  near-tie and cascades. That argument had **never been measured on a MoE** — no MoE appears in the
  A3 kernel-ratio record, and both G24 divergence tests load the dense bench checkpoint, including
  the one whose doc comment claimed it pinned the exclusion and whose body asserted nothing about
  MoE at all.

  Measured, the argument is **half right**. The mechanism is real: at 28 layers, 14.5% of `moeMLP`
  calls select a different expert set, and replaying the acc64 routing recovers 70.1% of the
  divergence. The magnitude does not carry a categorical refusal — matched on depth *and* prompt
  length (28 layers, K=2048 both sides), MoE diverges **2.126e-3** against dense's **2.352e-3**,
  and a 48-token greedy continuation is **identical**. Both sit ~4× inside the ≥0.99 bar the flag
  already ships behind.

  **What it buys, on the full model rather than a slice: 1.52×** (Ryzen 3700X, int8int8, 28-layer
  Mellum2, K=8192, 8411.6 s → 5540.1 s), corroborated at 1.59× on an M1 Pro at int4. Earlier
  figures of 3.11× came from a **4-layer slice** and were quoted as if they were model-level
  numbers; they are not. The flag remains **off by default** — this removes a refusal, it does not
  turn anything on. Record: `docs/measurements/mellum2-moe-prefill-split-RESULT.md`.

- **Optimistic forward is gated at T ≤ 0.2** (previously enabled for all sampled decode). It is a
  measured loss of **5.5–6.8%** at the T = 0.7–1.0 range typical of chat, against a best case of
  1.1% at T = 0.2 — an asymmetry that settles the question independently of exactly where the
  crossover sits.

- `scripts/bench_peer.py` now takes its token count from each engine's own reported `usage` where
  the engine provides one, falling back to frame counting only where it does not, and records a
  `tokens_per_chunk` diagnostic per cell so the assumption is a recorded number rather than an
  inherited belief.

### Performance

- **Resident prefix reuse — an agent's third turn goes 9.13 s → 0.42 s (21.7×).** A GPU-resident
  model used to re-prefill the whole conversation on every request; it now reuses the resident KV
  for the longest matching prefix and prefills only the suffix, so a turn costs its new tokens, not
  its history. In `docs/benchmarks.md` §B10 that is a warm TTFT of 7 ms against a cold 1.7–1.9 s on
  the same 256-token prompt. The reused prefix is held to the same bit-identity contract as a cold
  prefill.
  - Recurrent families (Gated-DeltaNet, Mamba-2 hybrids) are handled rather than assumed: reuse
    first excluded them outright after it was found returning wrong output on Qwen3.5 (the
    positional bookkeeping has no notion of recurrent state), and now reuses an *exact extension*
    only — the same exactness rule the CPU `Session` already applied (`docs/task-recompute-audit.md`
    R-01 phase 0). A rewind still costs a cold prefill on those families.
  - The cache is committed wherever it is provably consistent — natural completion, both cancel
    exits, and speculative completion — and cleared by every path that writes it without completing
    (R-00, R-02, R-03; review V-04, V-09, V-11). Agent harnesses cancel constantly, and each of
    those used to cost the next turn a full re-prefill.

- **MoE prefill runs the experts EXPERT-MAJOR — 4.36× end-to-end, bit-identical.** At K=4096 on a
  full 28-layer Mellum2, batched prefill went 1206.9 s → 276.6 s (second pair 4.50×). Previously
  the FFN ran one row at a time, issuing its three expert matmuls at M=1, so an expert's weights
  were re-read for every token routed to it — ~10³ times per expert per layer at K=8192.
  - **Bit-identical, so nothing about the output changes** — no golden updates, no documented
    divergence, no flag to reason about. Achieved by computing every (row, rank) expert output
    first and folding each row in *routing-rank* order, since float addition is not associative and
    an expert-major visit order would otherwise change results.
  - It declines, rather than approximating, for a live expert pager, a shared expert, and the
    routing test seams; those fall through to the per-row path unchanged.
  - `GOINFER_MOE_EXPERT_MAJOR=0` restores the old path.
  - **The obvious explanation is wrong and was measured, not assumed:** per-row allocation churn
    (339,293 GCs / 20.9 GB in the profile) accounts for *none* of it — reusing one scratch across
    the row loop is worth 0.99×. See `docs/measurements/p18-expert-major-e2e-2026-09-01.md`.

- **f32 prefill attention now fans out over query heads — 1.58× at K=2048 and 1.92× at K=4096
  end-to-end, with byte-identical output.** CPU only; CUDA and Metal attention are separate
  implementations and are untouched. Applies to the f32 prefill path, i.e. prompts above the
  512-token floor with the default `--cpu-fast-attention`.
  - **It is bit-identical, so nothing about the output changes** — this is the same computation on
    more cores. The committed long-prompt golden, which pins real token ids through this exact
    path, passes unchanged, and the A/B asserts the two arms' logits match bitwise before timing
    anything.
  - **The item was costed at ~13% and the estimate was wrong for an instructive reason.** It rested
    on "the f32 branch is single-threaded by construction". That is true of the head loop but not
    of the work: `MatmulBT` already fanned out internally over output columns, so the path was
    running at 1.67× utilization, not 1.0×. The ~13% came from feeding a *serial-vs-serial* kernel
    ratio into an Amdahl model built on a *parallel-path* profile share. What was actually left on
    the table was the ~58% of the arm outside any matmul — the K/V gather, the per-row softmax and
    the scatter — which only head-level fan-out reaches.
  - Every worker slot already owned a full-size `kh`/`vt` pair (`prefillAttnWorkers` had budgeted
    them on every prefill all along, including the acc64 path that never touches them), so the
    fan-out needed no new allocation. `GOINFER_PREFILL_ATTN_WORKERS=1` restores the previous
    single-worker shape.
  - **SCOPE, measured after the fact and worth reading before quoting the number:** the 1.92× is a
    0.5B *dense* model at K=4096. On the full 28-layer Mellum2 **MoE** at K=8192 the fan-out adds
    nothing resolvable — 1.597× against the 1.59× that f32 alone already delivered — because at
    that size attention is ~70% of the work under acc64 and the f32 kernel swap alone collapses
    most of it. Do not quote these figures for large-MoE prefill.
  - Measurement, method and the retraction: `docs/measurements/a3-f32-attention-fanout-2026-09-01.md`,
    `docs/measurements/mellum2-fullmodel-profile-RESULT.md`.

- **CUDA C′ expert cache batches its uploads** through `gpu.UploadBatch` (aikit `gpu/v0.32.0`),
  submitting one batch per layer instead of two synchronizes per admitted expert:
  **20,916 copies → 2,038 synchronizes (10.3× fewer)**, worth **+9.3% tok/s** on
  gemma-4-26b-a4b-it int4 at 30 slots/layer (14.55 → 15.90 tok/s, arms interleaved in one session,
  two passes each, `-count=1`). H2D time falls 10.2% = **2.98 ms/token**, against the ask's
  predicted "~3.0 ms". Bit-exact: batching changes *when* copies are issued, never what is copied.

- **Metal `pread` expert staging** for the generic `qwen3_5_moe`-class MoE path, replacing the
  mmap byte-copy: **3.23×** (0.595/0.641 → 1.967/2.022 tok/s) on a 35B-A3B, M1 Pro 16 GB, by
  eliminating major page faults (98.5 per staging operation → essentially zero). Note the honest
  denominator: against the **CPU pager** measured in the same session the Metal path's advantage is
  **1.23×**, not 3.23× — the byte-copy arm was not the shippable alternative.

- **aikit v1.32.0 → v1.34.0, across all five modules.** The register-blocked W4A8 int4 tile (S-01)
  roughly doubled Apple Silicon CPU prefill (67.6 → 141.7 tok/s at K=512 on the M1 Pro, pre/post on
  one box): the Mac CPU-prefill peer row went from **2.98× behind Ollama at K=512 and 1.80× at 3900**
  to **1.54× behind at 512 and 0.91× — ahead — at 3900**, marginal ratio 0.86× goinfer-faster
  (`docs/measurements/cpu-peer-prefill-2026-09-05.md`); int8int8 no longer beats int4 at M>1.
  v1.33.0 replaced three Go fallback blocks with NEON — the int8 quantiser (13–19×), and the f64
  attention AV/QK accumulators (2.3–2.5× / 1.7–2.0×), worth **2.14× on depth-8192 attention** on the
  M1 — all bit-identical to the blocks they replace. v1.34.0 adds `MatmulBTW4A8Batch`.
  `aikit/gpu` v0.31.0 brings the device-to-device copy that spec/09's state-snapshot design was
  waiting on.

- **WebGPU decode attention splits over keys, not head dims — 2.4× at 1k context**; and the
  quantize kernel no longer computes its row max-abs serially on lane 0 (**104.8 → 118.4 tok/s**,
  bit-identical). §B10 measures the resident WebGPU paths **~1.25–1.35× up** on the June table.

- **Constrained decoding: an exact plain-string bitmap** replaces the per-token automaton walk for
  literal strings — mask **6.03 → 0.35 ms**, constrained decode **1.21×** end-to-end; the EOS map
  became a slice (mask −15%). Measured under `docs/audit-2026-09-02.md` P-20.

- **Loading and CPU MoE:** `loadFusedExperts` no longer materialises whole 3-D f32 expert tensors per
  layer × GOMAXPROCS (P-11); the Gated-DeltaNet state update walks its `[hk,hv]` state row-major
  instead of stride-`hv` (P-07); the fused-attention scratch that the P19 default allocated per
  decoded token and never read — 11.9 MB/token at context 256, 42.6 MB at 1024 — is allocated only
  where it is used (M-03); the safetensors source mapping is released at end of load, not at `Close`
  (P13); the layer pager's resident set is sized at window+ahead, which is what it peaks at (P-12).

- **Serving hot paths:** `/v1/embeddings` tokenized each input twice and prefilled one token at a
  time — it now tokenizes once and prefills batched (R-07); the streaming path re-decoded and
  rescanned the whole generated sequence on every token (R-08); `top_logprobs` no longer full-sorts
  the vocabulary per token (P-13); sampled n-gram speculation reuses its scratch instead of two
  full-vocab vectors per position (P-14); the repetition-penalty map rebuild was O(n²) over a
  generation (P-15). CUDA expert-cache uploads fold the slot index into the batch and the generic
  MoE pool is pinned like the Gemma-4 one (P-21, P-22).

- **CUDA batched prefill now covers MoE and non-uniform-geometry models, and no longer OOM-declines
  on long prompts — bit-identical throughout.** Three things kept M26 (Gemma-4-26B-A4B) and
  similar families on the one-forward-per-token sequential path:
  - **Per-layer geometry and K=V.** `prefillCore` hoisted layer 0's head/KV dims into every launch
    (Gemma-4's local/global layers differ), and its global layers have no `v_proj` (V is
    `v_norm(k_proj)`, handled here as a second k-projection GEMV into the V buffer). Neither needed
    a new kernel. `TestPrefillNonUniform_bitIdentical`: 0/256 logits differ vs the sequential path
    on a fixture with both shapes at once; mutation-proven (dropping the v_norm reddens 255/256).
  - **The MoE FFN guard.** `r.moe || r.gemma4Moe` is gone — a MoE layer's FFN now runs row-by-row
    off the batched residual (attention batches, routed experts keep decode's exact per-token
    order). **+8.0–8.5% end-to-end on real M26** (43.7→43.4 ms/tok at M=512/2048), against a 2.3×
    parameter-count projection that was wrong for a measured reason: M26's expert stack exceeds
    the card, so the host→VRAM expert DMA is **59.5% of prefill wall-clock and identical in both
    arms** (`GOINFER_MOE_CACHE_PROF=1`) — batching removed VRAM weight-reads that were never the
    constraint. End to end at depth 8000 the *cell wall clock* moved **384.3 s → 368.4 s (4.1%)** with
    the decode rate unchanged at 15.5 tok/s — the 8.0–8.5% above is per-token prefill, and the cell
    is prefill plus four decodes under prefix reuse, so the two numbers are consistent and measure
    different things. `TestPrefillMoE_real26B`: 0/262,144 logits differ, equality not tolerance
    (routing is a discrete argmax, so a small numeric drift runs a different expert, not a
    slightly-off one); mutation-proven (binding row 0 for every row reddens 4095/4096).
  - **Chunking.** Batched prefill was all-or-nothing on `M`, with `O(M×inter)` device scratch — an
    8012-token prompt on an 8 GB card (D7 int4 at `-ctx 8192`, the peer-benchmark harness's own
    deep cell) OOM'd on its first allocation and silently fell back to sequential, **4× slower,
    with `PrefillPath()` still reporting "batched"** because it reads static properties, not the
    per-call decline. Now runs in passes of ≤512 rows with a KV-only tail on non-final passes; an
    OOM retries at half width from the same position, and the surviving width is remembered on the
    resident. **8012-token D7: 153.9s → 50.9s, 3.02×.** `TestPrefillChunked_bitIdentical`:
    real 1.5B, 0/151,936 seed logits differ and 8 greedy decode steps match id-for-id;
    mutation-proven (an off-by-one position reddens all 151,936 logits).
  - **`Prefiller.PrefillLast` now takes a `context.Context`** (Experimental tier per
    `docs/api-tiers.md`, so the signature change is in-contract). The sequential fallback checks
    `ctx.Err()` **per token** — G18 added that so "an abandoned client leaves the whole prompt
    streaming through the device" could not happen — and a batched pass had no equivalent, so
    chunking would have taken a cancelled MoE request from ~46 ms to ~22 s of uninterruptible GPU
    work. Checked at entry, at each chunk boundary, and between rows of the MoE FFN loop: measured,
    a cancel at 237 ms returns at **239 ms** against 1.183 s uncancelled. A cancelled prefill
    returns `ctx.Err()` rather than falling through to the sequential loop the caller was also
    cancelling. Each of the three checks is separately mutation-proven — two of them were
    initially untested, because the MoE fixture's per-row check masked the chunk-boundary one and
    a prompt fitting in a single pass skipped both.
    **Still open:** `PrefillSeedArgmax` (block-spec seed) ingests a whole prompt and remains
    uncancellable; `decoder.ResidentSeedArgmax` carries no context.
  - `PrefillPath()` now states chunk width instead of claiming "one pass"; a call-time decline
    warns once via `warnPrefillDeclined`.
  - **Does not touch M35** (Qwen3.6-35B-A3B): 30 of its 40 layers are Gated-DeltaNet with in-place
    recurrent state, which needs a chunked delta-rule scan, not this batching — see the Fixed
    entry below for why that boundary matters. See `docs/measurements/prefill-moe-m26-2026-09-04.md`,
    `docs/measurements/prefill-chunking-d7-2026-09-04.md`.

### Fixed

- **`LoadSession` rejected valid session snapshots.** The guard bounding a blob's `pos` by
  `len(body)/(numLayers·kvDim)` assumed every position stores at least one byte of KV — which
  `kvsnapshot.go`'s own writer contradicts: a never-written ring and a KV-shared layer each
  serialise zero KV bytes, and a ring layer stores only `min(count, W)` rows. In production that
  rejected any session longer than ~8× the window on an all-sliding-window model. Replaced with two
  checks that do not assume a body layout: `pos == len(tokens)` moved *before* the allocation (a
  tighter bound than the old ratio for the OOM it was written for, and an invariant the format
  actually guarantees), plus an explicit ceiling on the bytes the cache would occupy. The original
  hostile-header protections are unchanged and still tested.

- **Speculative decode's `Theta` could not express Metal, so Metal drafted when it should not
  draft at all.** `AdaptiveDepth.Theta` was documented and enforced in `[0,1)` and reset anything
  outside that to 0.5. Metal measures **1.006–1.048** (two models, two depths), so every value
  Metal actually has was rejected and replaced by 0.5 — and because depth is
  `floor(ln Theta / ln alpha)`, a *smaller* Theta drafts *deeper*, so the substitute was the most
  over-drafting setting available. Measured effect on Metal: speculation was **1.07× slower than
  not speculating**; wiring the measured value recovers it (**~6%**) by declining to draft.
  - `Theta >= 1` is now legal and means what it measures — a verify node costing at least a whole
    target step, which no acceptance rate repays.
  - The periodic probe that forces `D>=1` to refresh a stale estimate is skipped under
    `Theta >= 1`, where it can never change the answer and is pure wasted draft work.
  - **Theta is now wired per backend from the probes** (CPU 0.5, CUDA 0.251, Metal 1.02) instead of
    every backend running the CPU constant. It keys on *resident vs staged*, not on the requested
    backend, because a declined-residency model verifies on the CPU path.
  - **Validated end-to-end on the RTX 2070 SUPER** (driver 595.91.07): on two of four cells the
    shipped 0.5 was *slower than not speculating at all* (0.91× and 0.92× of no-drafter), and the
    wired value returns both to parity (+9.3%, +6.0%) while leaving the already-winning cells
    unchanged. Zero lossless violations. The conservative 0.251 lands within ~1% of the true
    measured 0.155/0.235 on every cell, so under-claiming the win cost nothing here — a result,
    not a guarantee.
  - **Read the size honestly: this buys back a regression rather than adding a speedup**, on both
    Metal and CUDA. See `docs/measurements/theta-per-backend-2026-09-01.md` and
    `docs/measurements/theta-cuda-ab-2026-09-01.md`.

- **`stream_options: {"include_usage": true}` is now honoured on the OpenAI-compatible streaming
  surface**, emitting the spec's final usage-only chunk (empty `choices`, populated `usage`) after
  the finish chunk. Previously the field was accepted and silently dropped, so a streaming client had
  **no way to obtain a token count from goinfer at all** — it either guessed or counted SSE frames.
  This is an OpenAI spec conformance point, not a convenience: clients use it for cost accounting,
  rate display and context-budget tracking, and its absence is the kind of thing that reads as
  "goinfer does not support usage" rather than as a bug worth reporting.

  **The practical consequence for anyone who worked around it: counting SSE chunks under-reads
  goinfer's token rate, and only ever downward.** A chunk is not a token — the stream holds bytes
  back for UTF-8 continuation and for stop-string matching, so several tokens can arrive in one
  frame. Measured across 92 goinfer cells on this fix: chunks equal tokens exactly at temperature 0,
  and diverge with sampling to as much as **1.046 tokens per chunk (a 4.4% under-read)** on
  phi3-mini at T=0.6. A client measuring that way sees goinfer as slower than it is, silently and
  with no error to notice.

- **From the audit and its review** (`docs/audit-2026-09-02.md`, 2026-09-02/03;
  `docs/completed/review-2026-09-04.md`, 2026-09-04) — the fixes a user could have hit, each with a gate that
  can fail:
  - **One writer per SSE response.** Two goroutines wrote the same `http.ResponseWriter` on the
    incremental tool-call stream; every frame in both protocols now goes through one `sseWriter`
    (C-06).
  - **Paged gpt-oss on Metal applied expert 0's biases to every routed expert** — finite, plausible,
    wrong (C-09).
  - **Sampling:** a rounding miss in `drawChunked`/`drawFull` could return a token top-k/top-p had
    removed (N-02); the chunked scans' decay underflowed f32 at real checkpoint rates (N-01).
  - **Vision:** user text could forge a turn boundary through the image path (M-22); the demo
    agent's image turn was encoded as ordinary text after that fix (V-03) and the image block is
    spliced at its last occurrence, not its first (V-19).
  - **Constrained output:** four ways the grammar constrained the wrong thing (M-27–M-30); embedded
    structs are promoted the way `encoding/json` promotes them, unexported-typed embeds included
    (M-28, V-14); `TokenText` reports an added token's surface verbatim in byte-level mode, so the
    grammar mask sees the right bytes (V-13).
  - **`serve`:** `-web` was unreachable when `-api-key` was set (V-02); `/v1/responses` now stores
    `tool_calls` so `previous_response_id` continuity survives a tool turn (V-18); the split-KV
    guard covers prefill, verify and the drafter and names its decline at the source (M-16, V-05 —
    the decline is still swallowed by `residentPrefillSeed`; filed as B20).
  - **Gemma-4 PLE `validateShapes` checked the wrong axis**; Metal's `DecodeTokenFusedBatched`
    deadlocked on the command-buffer cap; `LoadSession` validated after allocating (M-04); a
    header-only `.giw` bundle and a poisoned prequant cache are refused (M-09, M-12).
  - **Gates that could not fail:** metal-parity never selected `TestBatchedVerifyKernelParity`
    and now must list or explicitly exclude every gate-shaped test; webgpu-parity and metal-prefill
    could print PASS having run nothing (V-06, V-21); WebGPU has its own `gate gpu` group instead of
    a private env var (G-09); the suite frees the resident models that were emptying the card
    mid-run (peak VRAM 8034 → 274 MiB) and says "out of VRAM" instead of "no GPU".

- **Compute-time LoRA now refuses every own-forward family** (derived from `arch.ownForward()`,
  LFM2 included) instead of loading cleanly and applying nothing (review V-12).

- **A batched-prefill change above accidentally removed the only thing keeping Gated-DeltaNet
  models off it — caught and fixed the same night, before any shipped row was actually wrong.**
  Removing the categorical `r.moe` refusal also removed the sole guard keeping M35 (`qwen3_5_moe`)
  off the batched path, which has no notion of recurrent state: a Gated-DeltaNet layer's conv ring
  and matrix state must advance strictly one token at a time, in order, and a batched pass would
  advance them `M` rows at a time and return plausible-but-wrong logits. `ForwardN` already
  excluded this deliberately (`r.prefillReady && r.dnet == nil`); the new `PrefillLast` path never
  had to, because `r.moe` happened to be refusing M35 for an unrelated reason.
  - **No shipped commit was actually unsafe — checked, not assumed.** A DeltaNet layer loads no
    q/k/o (it builds `dnQKV`/`dnZ`/`dnOut` instead), so the same commit's `nonBatchableKind` fix
    (an absent weight had been reported as kind `""`, read by its caller as "no problem") still
    caught M35 by coincidence and declined it. **That was an accident of this family's weight
    layout, not a guard**: a hybrid whose recurrent layers also carried q/k/o would have sailed
    past the weight-kind check into the dense attention stack — the same silent-wrong-computation
    bug class as the LFM2 incidents (`docs/audit-2026-09-02.md` C-01), which has reached `main`
    twice before.
  - `prefillStaticDecline` now refuses `r.dnet != nil` directly, for the true reason. New fixture,
    `TestPrefillPath_recurrentDeclines`: a synthetic DeltaNet model **with valid int4 q/k/o** — the
    one shape the accidental guard could not have caught, and which no real checkpoint here
    produces, so the real guard had never been exercised by anything before this. Carries a
    no-`dnet` control and is mutation-proven (disabling the check turns it red).
    `TestPrefillPath_matchesPrefillCore` could not have caught this on its own: it asserts the
    guard and the report agree, so deleting the check just makes both sides say "batched" together.

### Measured and NOT shipped

- **Expert-major MoE prefill batching is parked.** Its ceiling was measured at **under 5%** at
  K=1–2k and was **not resolvable above run-to-run spread** at K ≥ 4096 — the two passes disagreed
  in sign at K=8192. Attention runs **77.3% → 97.1%** of MoE prefill work from K=1024 to K=8192
  while all weight matmul falls to 2.9%, so the two levers scale in opposite directions. The case
  for it has to be made on streaming I/O, not compute, and measured there.

- **MTP acceptance (spec/09 Gate 1) passes on all three suites** — 2.024 / 2.905 / 2.476 tokens per
  verify on code / math / chat against a 1.60 cross-target reference, on a 0.8B target. Read as
  pre-registered: a pass on **mechanism**, not economics. Gate 2 was not evaluated and is not
  evaluable at that scale, one prompt per suite makes the third digit noise, and the MTP-bearing
  families are exactly the ones `specRollbackSafe` refuses — so shipping would require the
  state-checkpoint track first.

## [v0.15.0] — 2026-08-27

**CPU decode roughly doubled on Apple Silicon, the Gated-DeltaNet family went GPU-resident on two
backends, and a 35B runs on an 8 GB card.** 183 commits since v0.14.0, in six days. The one users
of v0.14.0 should act on is smaller than any of that: **`.giw` was silently dropping gpt-oss
attention sinks**, producing a CRC-valid, sink-free bundle that generated confidently wrong text
with no error at write, load, or run time. If you built a `.giw` for gpt-oss on v0.14.0 — via
`prequant` or `serve --stream-weights` — rebuild it.

### Added

#### Residency

- **Gated-DeltaNet is GPU-resident on WebGPU *and* CUDA** — `qwen3_5` dense, its MoE sibling and
  `qwen3_next` all resolve to a real runner instead of a feature-gate decline. **15.9× CPU decode**
  on CUDA at released width, measured 2026-08-20 on the pre-2026-08-25 driver stack and NOT
  re-anchored since (driver `595.91.07` / Nobara 44); the correctness gates were re-verified across
  that bump, the throughput figure was not. Resident-vs-CPU worst cosine 0.999919,
  replay-after-Reset self-cosine 1.000000000.
- **Qwen3.6-35B-A3B decodes RESIDENT on an 8 GB card** — ~20 GB of int4 experts against 8 GB of
  VRAM, via C′ host→VRAM expert streaming. Raising the C′ slot default to `8*topK` is worth
  **1.59×** on the 35B and **2.6×** on the 26B.
- **Metal MoE expert paging is generic**, no longer gemma4-only.
- **`gpu`: strided-lane wide attention** — `head_dim` is no longer a reason for the WebGPU backend
  to decline a model.

#### Loaders and formats

- **Qwen3.8 GGUF loader (arch `qwen35`)** — **55.6 GB bf16 → 16.5 GB** on disk (3.4×). A 1.69×
  decode difference against the safetensors path was also measured, but only with 46.8 GB of 62 GB
  already resident, and its own record says not to assume it transfers — so it is recorded, not
  claimed. Real 16.5 GB Q4_K_M gate passes: 64 layers, correct geometry, distinct-trigram 0.847.
- **`.giw` v6 — every registered family is representable and `canSerialize` is now EMPTY.** The
  tail writes `GProj` (Laguna), `AttnSinks` and per-expert biases (gpt-oss), the MLA sub-struct
  (DeepSeek/Kimi) and the Mamba-2 sub-struct (Granite/Nemotron). The tail is UNCONDITIONAL rather
  than arch-gated — arch-gating is precisely how gpt-oss's sinks went missing.
- **arm64 W4A8 row4 repack wired into GGUF and safetensors loading**, at the two streaming choke
  points every family's int4 path funnels through. A no-op off arm64 and on any shape the repack
  rejects, so it needs no per-family changes.

#### Elsewhere

- **Optimistic next-token forward for sampled decode** — **+21.4% at T=0.2** on CUDA.
- **`cmd/gate`** — seven shell/Python gate scripts collapsed into one Go runner over
  `go test -json` (`census`, `heavy`, `parity`, `composition`, `selector`, `gpu`, `mutation`).
- **DeltaNet Gate D0**, an env-gated component timing split (`GOINFER_DELTANET_TIMING=1`): on real
  35B-A3B decode, projections 37.6% / recurrence 42.1% / other 20.2%, reconciling to 100.0%.

### Changed

- **`--cpu-fast-attention`** — opt-in f32 prompt attention on the CPU backend. **2.28× faster
  prefill on an 8k prompt** (dense 1.5B, M1 Pro: 602.9 s → 264.6 s): attention is ~70% of a long
  prefill and the f64-accumulating kernel is ~8× slower than f32 at those shapes. **Not
  bit-identical** — measured cosine 0.9976 against the default, stable across 256/1024/2048-token
  prompts — so a long-prompt response can differ from the default even at temperature 0. Off by
  default; decode is unaffected. **Speculative decoding is never affected** (its verify pass always
  uses the exact kernel, structurally, or verify would stop matching greedy), and **MoE is refused
  at any setting** because an f32 reassociation can flip a top-k expert at a near-tie and cascade.
- **Streaming tool calls stream their prose incrementally** on the ChatML/Qwen, Mellum2 and Gemma 4
  families, instead of arriving in one delta at the end. Only families whose tool-call parser
  derives its prose as a prefix of the output qualify; Mistral and Llama-3 normalize theirs, so
  they keep the buffered behavior. Nothing about tool-call parsing changes — the full output is
  still parsed as before, so what a client finally receives is identical; only *when* the prose
  arrives is different.
- **Streaming tool calls now emit SSE keep-alives instead of going silent — and a streaming
  generation error is now an SSE error event, not a 500.** The tool paths must buffer the whole
  generation before a tool call can be parsed, so `stream: true` with `tools` sent **zero bytes
  until the generation finished** — measured at **1682.6 s to first byte** against a harness whose
  idle timeout was 300 s, which no output survives however correct it is. They now emit SSE
  **comment frames** (`: ping`) while the buffer fills; comments carry no data and every SSE parser
  drops them, so tool-call parsing and the emitted content are unchanged.
  **Compatibility note:** keep-alives require the SSE headers to be sent *before* the generation, so
  on `/v1/chat/completions` and `/v1/responses` **with `tools` and `stream: true`**, a generation
  failure now arrives as a mid-stream `error` event on a 200 response rather than as a 500. This
  matches what the non-tool streaming paths already did (a status code is no longer available once
  headers are flushed). **Non-streaming requests are unchanged and still return 500.**
- **`/v1/messages` now validates message roles** — the array accepts only `user` and `assistant`,
  as the upstream Anthropic API does, and anything else is a `400 invalid_request_error` naming the
  offending role. Previously **any** unrecognized role — a typo, an invented name, or `system`
  (which is a top-level field on this API, not a message role) — was silently folded into the
  conversation as a *user* turn, restructuring what the model saw with no error anywhere. Real
  Anthropic-shape clients only ever send legal roles, so this costs them nothing; everyone else now
  gets a loud failure instead of a quiet mangling. Applies to `/v1/messages/count_tokens` and the
  vision path too, which share the same conversion.
- **`role: "developer"` is accepted as an alias for `role: "system"`** on the OpenAI-compatible
  routes — same position, same last-one-wins precedence two `system` messages already have.
  OpenAI's newer APIs send the system prompt under that role for reasoning-class models and agent
  harnesses have followed; notably, at least one harness sends it to *any* endpoint it cannot
  identify, which is every goinfer deployment. Previously the role matched no case and fell through
  to a **user** turn — silently demoting a whole agent scaffold into the user's first message.
  `/v1/messages` is unaffected (the Anthropic API carries `system` as a top-level field and has no
  developer role).
- **`/health` and `/v1/models` no longer describe CPU prefill as plain `batched`.** The word named a
  weight-streaming *shape* and was being read as a throughput claim; the measured best-case CPU
  prefill rate is the same order as the model's decode rate, on one thread. The field now says so.
- **`aikit` v1.21.0 → v1.28.0**, **`aikit/gpu` v0.28.0 → v0.30.0**, all five modules aligned.
- **Go 1.26.6 → 1.27.0** across all five modules.
- **Attention restructured (A1), bit-identical, 2.4–2.8×** — `attendBatchedHeads` now uses aikit's
  `MatmulQKAcc64`/`MatmulAVAcc64`. Real 1.5B shape on M1 Pro: depth 128 **10.84 → 4.54 ms**,
  depth 8192 **828.77 → 298.36 ms**. Zero logit difference on the parity tests.
- **`int4` is the right CPU default again on Apple Silicon.** An earlier measurement this cycle
  found `int8int8` ~60% faster and the guidance was changed to say so; with the W4A8 kernel and
  the int4-mode LM head both shipped it is now backwards — int4 matches or beats int8int8 at both
  real sizes, at half the RAM. **Both measurements were correct when taken**; the guidance moved
  twice because the code did.
- **The qwen35 projections honour `Options.Quant`** instead of staying f32 — **1.60× decode,
  7.4× TTFT**, and it is a deliberate bandwidth trade with a stated cost: min cosine on the GGUF
  gate moved 0.99298 → 0.98740 and coherent prompts 8/10 → 7/10. If you run qwen3_5 and care more
  about the last fraction of accuracy than about decode rate, that is the trade you are now taking.

  > **CPU prefill now runs attention's heads in parallel** (v0.15.0, G16), bit-identical to the
  > serial path: measured M1 Pro, dense 1.5B `int8int8`, **1520 tok 89.7 s → 33.8 s (2.65x)** and
  > **3020 tok 333.3 s → 101.6 s (3.28x)**. The fan-out is budgeted against per-slot scratch that
  > grows with the square of prompt length, so it steps down toward serial on very long prompts —
  > attention is computed in query-row tiles (G20), so per-slot scratch stays flat — ~16 MB at an
  > 8k prompt rather than 272 MB — and the fan-out survives long prompts instead of collapsing to
  > one worker. Measured at 8192 tokens: **2381.8 s → 607.6 s (3.92x)**.
  > `GOINFER_PREFILL_ATTN_WORKERS=1` restores the old serial behavior.
  >
  > **Prefill remains superlinear in prompt length**
  > — roughly n^1.85 for *both* quants (measured M1 Pro, dense 1.5B: 170 tok 4.1 s · 620 tok 22.5 s ·
  > 1520 tok 100.3 s · 3020 tok 355.5 s at int4; int8int8 within ~5% at every point). That is
  > attention's own cost curve, not a quantization effect, and it is why a multi-thousand-token
  > prompt is minutes on CPU. It does **not** change which quant to pick: int4 and int8int8 scale
  > alike. See `docs/queue-performance.md` G16 for the single-threading, which is the lever.

### Fixed

- **Prefill ignored cancellation — an abandoned client left a core running.** The serve layer passed
  `r.Context()` into the generation correctly, so it reviewed as wired, but the context never
  reached the work: `prefillLogits` / `forwardLayersN` / `runLayersFromEmbedN` took no context at
  all and the resident prefill loop never checked one. A client that gave up left the whole prefill
  running to completion, and a harness that retries stacked one generation per retry — measured at
  **47:38 of CPU with nothing attached**. Context is now threaded through the prefill chain and
  checked per layer (per token in the sequential fallback and the resident loop). **The bound is one
  layer's work, not instant:** ~12.3 s at a 3072-token prompt, against a full prefill of ~335 s
  (`int8int8`) or ~1587 s (`int4`). Found by a real agent harness driving the server, not by a gate.
- **`.giw` silently dropped gpt-oss attention sinks** (see the note at the top). `canSerialize`
  ACCEPTED gpt-oss; per-head sinks were per-layer state the writer had no field for. Refused first,
  then properly represented in v6. Laguna was accepted too and failed loud at load instead of
  silent — still a broken artifact produced without a warning.
- **The `realckpt` test build was broken on `main`** — two incompatible `envOr` in one package, so
  the release parity sweep could not compile, let alone run. Untagged `go vet` was clean, which is
  why CI stayed green. **CI now vets the `realckpt` build**, the configuration the sweep uses and
  the one nothing built.
- **Optimistic-forward raced the resident's logits buffer on CUDA.**
- **`matmul`/`matmulInto` never actually called `w.MatmulBTW4A8Into`** — the W4A8 kernel was
  shipped but not reached from the dispatch path.
- **The kind-4 pager double-`WILLNEED`'d**, registering more than the span the kernel reads.
- **qwen35 GGUF transcode streams** instead of building the model resident first.
- **`TestQwen35GGUF_weightDiff` died on a stale precondition and named the wrong tensor.** Its
  helper was f32-only, which held until the projections started honouring `Options.Quant`; the
  failure message hardcoded "router" while the tensor that was not f32 was `in_proj_qkv`. It
  measures rather than refuses now, and the router is confirmed bit-identical.
- **Two GPT-2 int4 golden floors** raised/exempted on measured grounds.

### Measured and NOT shipped

Recorded because a negative result costs the same to obtain and is worth as much:

- **`.giw` kind 4 — correctness fully green, throughput regresses 25–30%.** Kind-3 vs kind-4
  byte-identical at real scale on both bundles, paged full-vs-paged decode byte-identical with real
  non-vacuous eviction, T3 green — and it is a **loss**, not the projected ~1.3× win, confirmed at
  a fixed budget and at one matched to kind-3's residency fraction. The dispatch-inertness trap and
  a paging-budget artifact were both ruled out.
- **DeltaNet D1 parked** — a 6–7% projected ceiling, below the ~10% floor this repo already used to
  reject another retry, and at *more* implementation cost. Parked shovel-ready, not abandoned.
- **Metal `quant_vec`+o-proj fusion: net loss.** **CUDA `attn_block_full` max-shuffle: refuted**
  (0.41%, ranges overlap) — reverted, benchmark kept.
- **W4A8 is compute-bound on NEON, and this is the second independent confirmation.** It runs
  ~1.6× slower than W8A8 while reading 1.6× fewer bytes; the nibble-unpack ALU is the limiter. A
  June spike measured 1.58× and shelved a 3-bit follow-on for the same reason; this cycle measured
  1.63×/1.57× on different hardware two months later.

### Parity and evidence

- **The peer benchmark was re-measured on both boxes, and its fairness guarantee had to be
  replaced.** `bench_peer.py` promised "the same GGUF file on both sides (verify by md5)". That is
  **unsatisfiable through Ollama's import path for any model**: `ollama create` repacks the
  container in a different tensor ORDER, so the file hash always differs even when every tensor is
  bit-identical. New `scripts/gguf_same_weights.py` compares per tensor at each file's own offsets
  — **339/339, 339/339, 291/291 tensors identical** across the three models used.
- **The CPU deficit was found, diagnosed, and largely closed.** goinfer decoded 0.32–0.54× of
  Ollama on CPU at the start of this cycle (worse on arm64, not better). The quant confound was
  real but partial; thread count and E-core inclusion were **ruled out by measurement** for
  goinfer, while confirming llama.cpp's 6-thread default is doing real work. With the W4A8 row4
  repack, the int4-mode LM head and the A1 attention restructure shipped, M1 Pro int4 decode went
  **34.5 → ~82 tok/s (0.5B)** and **17.0 → ~40 tok/s (1.5B)**.
- **Two op-level goldens stopped pinning identity weights.** `granite_mamba` and `qwen35_deltanet`
  pinned HF's default init, leaving `D=1`, `dt_bias=1`, `norm.weight=1`, `conv1d.bias=0` — so a bug
  in how goinfer *applies* those (×1 or +0) could not move the reference and the test passed
  regardless. Regenerated from HF with seeded non-trivial values; both pass, so those paths are now
  genuinely pinned. A scan of all 89 goldens found no other all-identical weight array.
- **`TestQwen35GGUF_gate` floor re-baselined on the bisect, not on "it changed".** The 0.992 min
  floor was set long ago and never revisited; `6d4fc79`'s deliberate bandwidth trade crossed it.
  Min → 0.985 **plus a new mean floor at 0.995**, so the re-baseline does not simply lower a bar:
  the mean now carries the systematic-drift duty because min is box-sensitive (~0.0015 across CPUs).
  Both sit below the measured value with margin rather than at it.

## [v0.14.0] — 2026-08-19

**Six new model families, gpt-oss on Metal, and the v1.0 API tiers declared.** 188 commits since
v0.13.0. The headline for consumers is smaller and more boring than any of that: **the tagged
submodules are `replace`-free**, so `go install github.com/townsendmerino/goinfer/...@v0.14.0`
works from outside a checkout for the first time (v0.13.0's `gpu`/`cuda`/`metal` tags each carried
`replace … => ../`, which `go install pkg@version` applies because that module becomes the main
module — and `../` does not exist).

### Added

#### Model families

- **Qwen3-Next (`qwen3_next`)** — the 80B-A3B Gated-DeltaNet/softmax hybrid, gated by a real-weight
  layer-slice oracle at **cosine 1.00000000**.
- **Nemotron 3 Nano (`nemotron_h` MoE)** — T3 real oracle **cosine 0.997668**, continuation exact,
  plus a real Q4_K_M GGUF gate (coherent, 0.843 distinct-trigram).
- **Laguna (poolside) XS-2.1 / XS.2 / M.1** — safetensors **and** GGUF (llama.cpp's own arch),
  tiny goldens at cosine 1.000000 for all three generations, a real 33B-A3B gate, and a
  real-weight slice oracle at cosine 1.00000000. Softplus attention output gating and **per-layer
  query-head counts** are new axes; the real gate found two per-layer-head bugs a tiny fixture
  could not.
- **InternLM2** (adapter: renamed tensors + a GROUPED fused `wqkv` de-interleave) and **InternLM3**
  (a llama ALIAS — its dynamic-NTK rope is in-window identity).
- **Qwen3.8 (`qwen3_5`)** — the dense member of the DeltaNet/softmax hybrid; see below.

#### gpt-oss

- **safetensors/MXFP4 loader** for `gpt-oss-20b` and `-120b`, gated against the GGUF path
  (argmax identical, cosine 0.999121).
- **The `harmony` chat template** — without it the family was unreachable through `chat.Detect`.
- **GPU residency on Metal (G10): SHIPPED and admitted end-to-end** — attention sinks, the
  clamped-SwiGLU MoE expert kernel, and a custom router. The CUDA kernels landed too, **without
  touching the audited PTX**.

#### Elsewhere

- **GPT-2 GPU residency on Metal (G9)** — shipped, admitted end-to-end.
- **Block-drafting speculation as a production API**: `serve --drafter`, `BlockSpec.GenerateStream`,
  a resident block trunk, batched hidden-state capture, and `PrefillLastNArgmax` (batching the
  verify's LM head).
- **Metal batched prefill behind `--metal-fast-prefill`** (P11) — a 3.9–4.6× TTFT lever, opt-in
  because it is not bit-exact.
- **`serve`: optional native TLS** (`-tls-cert`/`-tls-key`), and a **hard failure when `-addr` is
  non-loopback with no `-api-key`** — the unauthenticated-by-default posture is now enforced, not
  merely documented.
- **The v1.0 API tier declaration** (`docs/api-tiers.md`, signed off 2026-08-18) and the
  **apidiff gate** that enforces it (`scripts/apidiff_check.sh`, wired into CI). v0.13.0 → this
  release is **clean: zero incompatible changes** to any Hard-tier name.
- **`docs/release-1.0-gate.md`** — v1.0 as a decision against criteria, each line naming its
  evidence.

### Changed

- **`aikit` v1.17.1 → v1.21.0** (root module).
- **GPT-2's `"gelu"` now runs the exact-erf form.** It had been silently running the tanh
  approximation — a different function, not a different rounding.

### Fixed

- **Qwen3.8's two `pos>0` bugs**, the Laguna per-layer-head pair, and the batched-prefill path that
  never applied the attention gate (it read as a plausible cosine 0.957, not as a failure).
- **`multimodal`: oversized Qwen vision inputs are rejected before the pixels are decoded**, not
  after.
- **The w4a8 decode-parity gate now RUNS** — its matched int8 `.giw` half had never been built, so
  it had skipped at every tag since 2026-08-12. Built from the same source GGUF as the int4 half;
  **16/16 greedy-token agreement** on first invocation.
- **The parity-manifest emitter no longer promotes on evidence it does not have.** `EMIT_MANIFEST=1`
  used to write `status: validated` beside `method: tiny-golden` for four families, and mangled
  `real-model-oracle` into a name no tier rule recognises. Status is now DERIVED from the method,
  the method is a closed vocabulary, and a source census over all 18 call sites runs in plain CI —
  where the emitter itself never does, which is why the typo survived for months.
- **Two tautological CUDA gates**: the expert-cache bit-exactness tests never checked the cache was
  engaged (and `allocSlots` really does clear it silently), and the greedy fast-path test never
  checked `ResidentGreedy`. Both would have compared a path to itself and reported success. Guarded
  and mutation-verified on the hardware.

### Measured and NOT shipped

Recorded because a negative result costs the same to obtain and is worth as much:

- **CPU block drafting is a loss** — 0.75× on dense, and break-even (8.89 tok/round) exceeds the
  ceiling (8.00). Implemented, measured, unwired.
- **DFlash pairing on CPU MoE: 0.82×** — works, lossless, and still a loss. Do not ship.
- **Metal's batched small-M verify kernel: bit-identity holds, the ceiling does not** (NO-GO).
- **`--drafter` is a loss on the served default.** The published 1.60×/1.50× figures rested on a
  wrong baseline; re-measured, code is 1.44× and math 1.58× while **chat is 0.61× unguarded**.
  Corrected in place rather than quietly dropped.

### Parity and evidence

- **Mellum2 real-weight slice oracle (G11)** — the CPU half at **cosine 1.00000000** on both the
  sequential and batched-prefill paths, and the Metal resident half at 9/12 argmax-exact,
  cosine 0.972006. This closes the one open correctness gap G10 opened by admitting Mellum to
  Metal's resident path with no end-to-end validation there.
- **B13's standing reds are closed.** `TestSerializeWeightsTo_matchesBuffer` was already green.
  `TestQwen35GGUF_vsSafetensors` was **reclassified on measured mechanism, not on a moved floor**:
  the router is bit-identical between containers, every transform-bearing tensor sits at a uniform
  Q8_0 noise floor, the per-layer divergence curve has no step, and the two containers pick
  different top-8 experts in 779 of 3200 decisions — quant noise at a routing decision boundary,
  not a loader defect. The gate now floors the MEAN with a measured min.

### Qwen3.8 (`qwen3_5`), in full

- **The dense member of the Gated-DeltaNet/softmax hybrid family.**
  Alibaba's Qwen3.8-27B (2026-08-14, Apache 2.0) is the same 3:1 hybrid goinfer already runs
  as `qwen3_5_moe` and `qwen3_next`, with a plain SwiGLU where they have a router. The
  checkpoint is multimodal; **this is the text decoder only** — the vision tower
  (`model.visual.*`, 333 tensors) and the MTP head (`mtp.*`) are never requested.

  The structural change in the forward is one FFN branch; everything else — the DeltaNet
  step, the gated softmax attention, the hybrid cache, the sequential prefill — is the
  existing path untouched. Registered as both `qwen3_5` and `qwen3_5_text` (the released
  config nests the text dims under `text_config` and states each spelling at a different
  level).

  Three things were read off the released checkpoint rather than inherited by resemblance,
  and each would have been a silent wrong answer:

  - `head_dim` is **256** at `hidden_size` 5120 with 24 heads, so **nH·hd = 6144 ≠ hidden**.
    Deriving head_dim (or the query projection width) from hidden is wrong for this family.
  - `attn_output_gate` is true, so `q_proj` is **double width** (query ‖ gate, 12288 rows).
  - The DeltaNet projections ship as `in_proj_qkv` / `in_proj_z` / `in_proj_a` / `in_proj_b`
    — qkv fused, z separate — which is **neither** `qwen3_next`'s fused pair
    (`in_proj_qkvz` + `in_proj_ba`) **nor** four fully-separate tensors. The existing split
    reader is the right one; the index is what says so.

  The config carries `mrope_section [11, 11, 10]` with `mrope_interleaved: true`. For
  **text** input this reduces exactly to standard partial RoPE — `position_ids` arrive 2-D
  and are expanded to three identical components, so the interleaved overwrite is a no-op —
  which is why no m-RoPE code was added. Image input is a follow-on, not a silent gap.

  **Parity: tiny-oracle.** HF f32 tiny golden (tiny-random `Qwen3_5ForCausalLM`, text path):
  argmax exact, logit cosine 1.000000, greedy continuation exact. The fixture keeps the
  released model's *shape character* rather than its size — head_dim independent of
  hidden/heads, 3:1 `layer_types` so both mixers run, GVA value/key head ratio, and
  `mrope_section` present.

  **And the real 27.8B runs.** `TestQwen38Real_gate` loads Qwen/Qwen3.8-27B (18 bf16 shards,
  55.6 GB) at int4 on a 62 GB linux/amd64 box, asserts the geometry and BOTH mixers' tensor
  sets against the released index, and generates 96 greedy tokens: distinct-trigram 0.770,
  three correct Paris landmarks with correct detail (Champ de Mars, the 1889 World's Fair,
  the *Mona Lisa*). That is **coherence, not an oracle** — no bf16 reference forward was run
  against it — so the family stays `experimental` rather than claiming a validated tier.

  **Admission: CPU-only**, the same posture as every DeltaNet hybrid (no backend implements
  the mixer). GGUF and vision are follow-ons.

## [v0.13.0] — 2026-08-14

### Security

- **Go 1.26.5 → 1.26.6 across all four modules**, closing three standard-library
  vulnerabilities that are **reachable from this project's own code** — not dormant
  transitive imports:

  | | | reached via |
  |---|---|---|
  | [GO-2026-6090](https://pkg.go.dev/vuln/GO-2026-6090) | `crypto/tls` — limit post-handshake messages | `serve` → `http.Server.ListenAndServe` → `tls.Conn.HandshakeContext`; also `prequant.readHead` → `io.ReadFull` |
  | [GO-2026-6089](https://pkg.go.dev/vuln/GO-2026-6089) | `net/http` — apply `ReadHeaderTimeout` on the unencrypted HTTP/2 check | `serve` → `http.Server.ListenAndServe` |
  | [GO-2026-5972](https://pkg.go.dev/vuln/GO-2026-5972) | `encoding/asn1` — enforce maximum recursion depth | `serve` → `signal.Notify` → `asn1.Unmarshal` |

  `govulncheck ./...` reports **no vulnerabilities** after the bump. If you build
  `goinfer serve` yourself, use Go 1.26.6 or later; the `go` directive now requires it.

  The CUDA gate was re-run in full on 1.26.6 before tagging — a toolchain change is a
  compiler change, and the resident parity gates exist to catch a forward that moved.

### Performance

- **Prefill is ~4.5% faster on one measured shape**, from `aikit`'s f32 blocked-matmul rework
  (arriving with the v1.17.1 bump below). **Benchmark-level +4.49%** (median; bootstrap 95% CI
  +4.24% to +5.26%).

  **Measured, and the method is part of the claim:** `BenchmarkPrefillLong`, Qwen2.5-Coder-0.5B
  (dense), **f32**, **512-token** prompt, batch prefill, on one box (Ryzen 7 3700X, linux/amd64).
  Both arms interleaved in a single session, warm-up discard and a 0.6% significance floor fixed in
  advance from the instrument's own characterization, 12 retained samples per arm. The arms do not
  overlap and per-visit medians are consistently ordered across three rounds. Full record, including
  every raw sample and the pre-registration: `docs/measurements/aikit-v1.17.1-prefill-ab.md`.

  **Scope — what this does not say.** One model, one prompt length, one quantization, one box,
  **prefill only**. It says nothing about decode, about other prompt lengths, about MoE or Gemma4
  architectures (which route down a sequential per-token path and never reach this shape), or about
  any other machine. A *derived* figure of ~8.6% within the reworked kernel itself follows from
  dividing by that path's profiled share of runtime — **derived, not measured**, and quoted second
  for that reason.

  *Recorded because it was measured to the standard this project demands of a regression. A record
  that discloses losses and withholds equally-measured wins is biased, not cautious.*

### Changed

- **`aikit` v1.16.0 → v1.17.0, `aikit/gpu` v0.27.0 → v0.28.0** across all five modules. A
  dependency update. The quantized GEMV is untouched — `gpu/testdata/gemv_quant.ptx` is
  byte-identical across `gpu/v0.27.0..gpu/v0.28.0`, and the `gemv_quant.cu` diff is three comment
  lines — as is the vision tower (`vit.ptx` byte-identical, `ViTBlock`/`LNBLOCK` still 256). What
  reaches goinfer is in the root module: a new AVX2 int8 kernel behind `w8a8Span` on the W8A8 decode
  path, and a reworked inner loop in the blocked f32 matmul. Both are argued bit-identical upstream;
  what demonstrates it here is the forward goldens — **33 passed, 0 failed, 9 skipped, of which 14
  drive a quantized path and 19 are f32**, all against recorded values.

  **The only performance figure carried for this bump is goinfer's own prefill measurement above.**
  Upstream reports its own numbers; those are not reproduced here. Decode was also measured and is
  **flat** — no benchmark-level change against v1.16.0 — recorded in
  `docs/measurements/aikit-v1.17.1-decode-ab.md` rather than claimed here, because "no measurable
  change" is not a release-note item.

## [v0.12.0] — 2026-08-12

**MINOR** (0.11.0 → 0.12.0): a correctness release for the CUDA MoE expert cache, three
bit-identical performance items, and behaviour changes that are disclosed above. No public API was
removed. The core-numerics surface is unchanged since `6edd1ca`; every change to a path covered by
`testdata/parity_manifest.json` carried a goldens run whose axis composition is printed with the
result.

> **⚠ Gemma 4 output changes on CUDA and Metal.** Gemma 4 previously fell back to the CPU path
> unless you set `GOINFER_GEMMA4_RESIDENT`; it now runs GPU-resident by default. The resident path
> is W4A8 — it quantizes activations to int8, which the CPU path does not — so **logits differ and
> a token can flip at a near-tie.** Both paths are parity-gated — argmax-exact with a calibrated
> cosine, which is the contract; GPU and CPU are not byte-identical to each other — and
> argmax agreed at every position on the new real-width gate, but this is a real output change for
> anyone running Gemma 4 on a GPU. It is opt-out: `--backend cpu` keeps the previous numerics.
>
> **This is the third consecutive release to change output for some users** — v0.10.3 moved the
> sampler tie-break, v0.11.0 shifted the seed→token mapping for the temperature and filtered
> sampling paths, and this one moves Gemma 4 from CPU to GPU numerics. Each was individually
> justified and each was disclosed, but three in a row is worth stating plainly in one place
> rather than leaving a user to assemble it from three release notes. If you depend on
> reproducible output across upgrades, pin a version and read this section before moving.

### Changed
- **Gemma 4 is resident by default on CUDA and Metal.** `GOINFER_GEMMA4_RESIDENT` is now inert and
  can be dropped from any script that sets it. The flag was a bring-up gate that outlived its
  purpose in an instructive way: because every real Gemma-4 checkpoint reaching the resident path
  was only ever compared against *itself* (expert-cache on/off, CUDA-graphs on/off), the flag had
  become the only thing standing between users and a forward whose numerics no gate asserted at
  real width. It comes off because that gate now exists, not because it looked like residue.
  WebGPU still declines (no Gemma kernels) and E-models (E2B/E4B, PLE) decline everywhere.

### Added
- **A real-width parity gate for the Gemma-4 resident forward** (`TestGemma4MoEScaled_residentParity`)
  and the composition gate the expert cache never had (`TestGemma4MoE_cacheExpertsBitExact_scaled`,
  `..._cacheReuse_scaled`), on a new fixture that keeps the real per-expert row geometry
  (hidden 2816, `moe_intermediate` 704) and transplants per-group weight scales from the real 26B.
  The scaled cache gate had never executed since it was written: it named a fixture that did not
  exist. Generate with `scripts/pin_gemma4_moe_scaled.py`.

### Performance

All three are **bit-identical** — same operands, same order, no tolerance involved.

- **Gemma's final-logit softcap runs in parallel: 1.43 ms → 640 µs** per sampled token at a 262,144
  vocabulary. Elementwise, so each output depends only on the input at the same index and the split
  cannot change a bit. Sampling path only — greedy reduces the argmax on-device and never paid it.
  The threshold is measured rather than chosen: below ~32k elements the split is a *loss* (8,192
  elements parallelise at 0.95×), so small vocabularies keep the serial path.
- **MoE experts share one gate/up buffer pair per token instead of one per expert** — at top-k 8,
  **16 allocations per token become 2**. The experts run sequentially, so the extra pairs were never
  simultaneously live. Applied to both MoE forwards.
- **W4A8 reuses the per-stream `Workspace`** instead of allocating a fresh one per projection per
  token. It was excluded by a dispatch that tested "is this W8A8" rather than "does this weight have
  a form that takes a workspace"; it now asks the second question.

### Fixed
- **The MoE expert cache sizes itself correctly on an 8 GB card, and the 26B decodes.** The cap was
  a division over a raw byte sum; the CUDA driver charges each of four buffers per MoE layer its own
  whole **2 MiB quantum**, so the requirement is a *step function* of the slot count. At 34 slots all
  four tip at once — putting the requirement **203,816,960 B over free** — and the granted cap
  allocated successfully and then could not launch. The forward produced **zero tokens**.
  `capSlots` is now a **search** over the granularity form rather than a division (a division plus a
  correction term is wrong at exactly the boundaries the failure lives on), and it is the single
  implementation `allocSlots` calls. On this card the auto-cap moves **34 → 31** and the 26B decodes
  coherently.
- **The deferred first-launch reservation is paid before the cache is sized.** The on-GPU router
  kernel declares per-thread scratch, and the driver backs it for the device's occupancy the *first
  time that kernel runs* — **138,412,032 B retained, 289,013,760 B demanded at the launch itself**,
  none of it visible to the free-VRAM reading the cap was computed from. Forcing that launch before
  the reading makes the cap correct **by construction** instead of covered by a margin. Measured
  after: nothing at all is consumed between the sizing decision and the end of the token.
- **A launch that runs out of memory now names the kernel and both slot counts.** Previously a bare
  `cuLaunchKernel: CUDA_ERROR_OUT_OF_MEMORY` with nothing tying it to the setting that caused it. It
  now names the kernel, the **requested** count and the **effective** count after capping — they
  differ once the cap fires, and naming only the effective one sends someone who set 48 to lower it
  to 40, which caps to the same value and fails identically.
- **A resident decline now always says why.** The reason was gated behind `GOINFER_RESIDENT_DEBUG`
  on all four backends, so a model silently moving its entire forward to CPU looked identical to
  one running resident. Unconditional now — one line at load.

### Docs
- **The 26B-A4B section is retracted and rewritten.** It told users the slot count was "a manual
  workaround for a safety net that is not holding". That was accurate and is no longer: the cap
  holds. The section now records what the old behaviour was (34 slots allocates, then cannot launch),
  names both costs the cap was missing with their measured figures, and gives a version test —
  `capping to 33` has the fix, `34` does not. The example sets the slot count high and lets the cap
  choose, because it can now be trusted to.

### Verification

- **int4 now has forward goldens** — 23 fixtures across 16 architectures, comparing int4 output
  against *recorded int4 output*. int4 is the documented default quantization and nothing gated it:
  every golden that ran was f32, so a change that was correct in f32 and wrong in int4 passed. This
  is a note about what the gates cover, not a feature; nothing in the runtime changed because of it.
  The goldens run that gates a core change went from 19 to 33 tests, 14 of them on a quantized path,
  and now prints that composition alongside the count.

### Known unfixed

- **~150 MiB of reported-free VRAM is not allocatable**, on this driver and card. `cuMemGetInfo`
  reports it as free and `cuMemAlloc` refuses it at *any* request size down to 1 MiB —
  **151,191,552 B**, measured, cause unattributed. It is not fragmentation (a request 2.71× smaller
  than free was refused) and not exhaustion.

  This is why the 384 MiB slot margin cannot simply be lowered to recover the two slots the sizing
  fix costs: **151,191,552 B of that margin is this floor, not slack.** A 128 MiB margin was measured
  working on this card and is *below* the floor — it worked because the cap it produced happened to
  leave enough leftover, which is luck rather than safety. The margin holds the correct value for the
  wrong-looking reason, and lowering it needs the floor understood first.

## [v0.11.0] — 2026-08-10

**MINOR** (0.10.3 → 0.11.0): backward-compatible additions and behavior changes — new flags
(`-ctx`, per-model `ctx=N`, `GOINFER_SPLITKV_MIN_KEYS`, `-unload-drain-wait`), eligibility changes
(`top_k=1` greedy routing, MoE router cap 256→512), and performance/gating fixes. No public API was
removed. The core-numerics surface is unchanged since `6edd1ca`; the delta from there to the tag is
docs-only.

> **⚠ Sampled output for a given seed changed in this release** (the temperature-only path AND the
> filtered `top_p`/`top_k`/`min_p` paths). **The distribution is unchanged** — same sampler semantics,
> same probabilities — only the seed→token mapping shifts, once, for both paths together. If you pin a
> seed for reproducible sampling, expect a different token stream; see the sampling entry below.

### Docs
- **The post-v0.10.3 "still slow" campaign is closed and filed** (`docs/completed/plan-still-slow.md`;
  a pointer remains at `docs/plan-still-slow.md`). Relay executed 2026-08-09. Outcomes: the sampling
  cliff is largely closed — temperature-only decode +126–137%, temp+top_p +98–108% (P2b), `top_k=1`
  +18–22% (P1); the published sampled deficit fell from 2.1–2.9× to 1.08–1.40×. `top_k=1` closed
  outright (C-14 was already fixed; stale docs corrected, P0). Long-context was measured to 32k —
  linear with a plateau coefficient (~0.74/1.0 µs/pos CUDA, ~9–12 Metal vs peer ~0.03–0.09; 5.54× at
  32k) — split-KV re-gated (+19% @0.5B@512) and a live regression fixed (P6a); KV-quant was refuted
  as a speed lever on both backends (P4, reachability-only, build-deferred) and prefill (P5) stays
  banked. The remaining decode lever is a non-bit-identical FA-class rewrite (unfunded).

### Changed
- **Sampled output for a given seed changed; the distribution is unchanged.** The full-vocabulary
  softmax denominator on both the temperature-only and `top_p` paths is now summed in parallel over
  a fixed 64-chunk split rather than in one sequential pass. Float addition is not associative, so
  the regrouping moves the denominator by a few ULPs, which can flip a draw that sits exactly on a
  token boundary. Same distribution, same sampler semantics — only the seed→token mapping shifts,
  once, for both paths together.
- **Temperature sampling is 1.6–4.7× faster on the host, and up to 2.4× end-to-end.** The
  normalization is parallel (fixed chunk count, reduction ordered by chunk index — so output stays
  identical across machines and `GOMAXPROCS`, gated by `TestChunkedSoftmax_MachineIndependent`), and
  the separate normalize-divide pass is gone: the draw walks unnormalized weights with a two-level
  chunk walk. Measured decode-only on an RTX 2070 SUPER, q4_K_M int4, 128-token prompt:
  temperature-only **97.6 → 220.2 tok/s** (qwen2.5-coder-0.5b), **56.6 → 134.2** (gemma3-1b),
  **88.8 → 113.7** (phi3-mini); `temperature+top_p` **93.4 → 184.7**, **56.3 → 117.0**, **81.5 → 94.7**.
- **`top_k=1` requests now take the on-device greedy fast path.** A request with `top_k=1` and no
  `logprobs` / `logit_bias` / repetition-presence-frequency penalties is deterministic — temperature
  scaling is monotone so it preserves ordering, and a one-token distribution has nothing to sample —
  so it now skips the full-logits readback (594 KB/token at a 151936 vocab) exactly as
  `temperature=0` does. **Emitted tokens are unchanged**; this is a routing change, gated
  byte-for-byte by `decoder.TestTopK1_MatchesGreedy`. Measured on an RTX 2070 SUPER (decode-only,
  prefill excluded, q4_K_M int4, 128-token prompt, 8 completions × 2 runs): qwen2.5-coder-0.5b
  **271.4 → 319.2 tok/s (+17.6%)**, gemma3-1b **144.3 → 175.9 (+21.9%)** — landing on the greedy
  figure in both cases. Implemented as a new `Sampler.GreedyEquivalent()` predicate rather than by
  widening `ArgmaxEquivalent`, so each call site chooses deliberately. **Speculative-decode
  eligibility is unchanged** (those paths gate on `temperature <= 0` directly): `top_k=1` with a
  temperature is still not speculative-eligible. Metal inherits the routing but has no e2e
  measurement yet.
- **Parity `status: validated` now MEANS a T3 run, enforced — and a new `experimental` tier lets a
  weak row stop lying.** The manifest parsed `Method` as an opaque blob and never checked it against
  the T3 method list, so a row could sit at `validated` with a T1 artifact in a T3 slot and be counted
  as *supported* (the staleness gate keys on `deps_hash`, which says nothing about HOW a row was
  validated). `TestParityManifest_methodTier` now requires a T3 method (`full-forward-oracle` /
  `real-model-oracle` / `weightDiff` / `shared-path`) for `validated`; a genuine but sub-T3 row takes
  the new `status: experimental`, keeps its method and metrics, renders as `experimental: <method>` in
  the generated capability matrix, and is **excluded from the supported count**. Validation-semantics
  and docs only — no numerics.

### Documentation
- **Deep-context decode is measured for the first time (8k/16k/32k) and it is linear, not
  superlinear.** With the cap raised, `docs/benchmarks.md` §B7 records decode by KV depth out to
  32000 against Ollama v0.32.6. goinfer's per-position cost rises from +0.330 µs/pos mid-range to a
  **plateau of ~+0.74 (0.5B) / ~+1.0 (1.5B)** reached by ~8k and confirmed flat by a 16384→32000 probe
  (+0.748 → +0.735) — so deep context is an optimization target with a predictable cost, not
  unreachable in principle. Against the peer that is a flat ~25× per-position penalty (5.54× end-to-end
  at 32k on the 0.5B). The bound is **not DRAM bandwidth**: goinfer moves KV at 6–10% of peak at depth
  while Ollama is 3.2× faster reading identical bytes. This decides `docs/plan-still-slow.md` **P4** —
  KV quantization is **no-go as a CUDA speed lever, go as a reachability lever** (4× VRAM cut from f32).
  The 1.5B/32000 cells were deliberately skipped and the omission is stated in §B7's header.

### Changed
- **Kimi K2 is now GPU-resident-eligible on WebGPU: the MoE router capacity cap is raised 256 → 512.**
  This is an **eligibility** change, not a correctness change — nothing about how a model computes
  moved. K2 ships 384 routed experts, and the router scored experts into a fixed-size scratch array
  of 256, so it correctly declined to CPU rather than route on only the first 256 (plausible-looking
  wrong output). Raised to **512**, which also covers DeepSeek-V4-Pro's 384; it deliberately stops
  short of Kimi-K3's 896, since an unbuilt family should not set a validated limit. Models past the
  new cap still decline cleanly, gated by `TestResidentMoECapacity_routerCap`. **`Kimi K2` flips
  `CPU → ✅ resident` on WebGPU in the generated hardware matrix.**

  "The cap" was three shader constants plus one Go map, not one number: `gpu/moe.go` (WGSL, 512),
  `cuda/moe.cu` `MOE_MAX_E` (512), `metal/moe.go` (**still 256** — raising it is Mac-validation work),
  and `residentBackendMoECap`. **Metal is now DECLARED in that map for the first time** at its real
  `{256, 64}`: the map claimed "absent entry = no fixed-size router cap", which was false for Metal
  and made the generated hardware matrix derive a different answer than the runtime gives.

  Note the CUDA raise does **not** by itself make K2 resident there — `FeatMLA` is declared by WebGPU
  only, so on CUDA/Metal K2 declines on features regardless of capacity. CUDA's raise admits non-MLA
  MoEs at 257–512 experts and clears one of two blockers ahead of any MLA-on-CUDA work.

  Raising CUDA's constant required regenerating the **audited** `cuda/testdata/moe.ptx`, which the
  repo otherwise avoids. Done at the **pinned, identical** NVRTC 12.6.85 with a byte-identical
  rebuild-unchanged control run first; the resulting PTX diff is confined to `moe_route`'s stack depot
  (2368 → 4416 B) with `gemv_f32_a8` / `gemv_w4a8_moe` / `gemv_w4a8_moe_wacc` / `shared_gate_combine`
  byte-identical. Procedure, shas and the perf control (router 1.038× at nE=8, within the 5% budget):
  `cuda/testdata/REGEN.md`. The policy comment now states the actual rule — *never regen at a
  different toolchain*, a pinned same-version regen is the sanctioned edit path — so the next reader
  does not clone the kernel into a second file to dodge it.

### Added
- **`-ctx N` raises the CUDA resident KV capacity, which was a hard-coded 4096.** The effective cap is
  `min(model context window, -ctx)`; per model via `--model name=path,ctx=N`. **The default is
  unchanged** — `-ctx` unset still means 4096, so nobody who did not ask allocates deep-KV VRAM, and a
  request past the cap still fails cleanly to the staged path. The KV a configured cap implies is
  computed and **VRAM-checked at load**, after the weights are resident and before the caches are
  allocated: a configured cap that does not fit is a **hard startup failure naming the cost**
  (`resident context 32768 positions needs 1.88 GB of KV (56.0 KB/position across 28 layers) but only
  0.37 GB is free …`), surfaced in the startup `decode path:` line and on `/health`, and a non-zero
  exit under `-require-backend`. A *default*-cap miss keeps the historical decline, so existing
  deployments cannot start failing to boot. This is an allocation-size change only — no kernel and no
  numerics; `checkCap` guards the same invariant at the new cap. Measured: at `-ctx 8192` the 1.5B's
  VRAM rose exactly +224 MiB over the default and at `-ctx 32768` +1570 MiB, against a predicted
  +1568 MiB. It unblocks the 8k/16k/32k depth cells, which previously fell to the staged path.

### Fixed
- **Split-KV decode attention is re-gated per geometry; up to 1.19× faster decode on CUDA, with
  byte-identical output.** This is a **kernel-selection change only** — no kernel, numerics, or weight
  path was touched, and both arms remain bit-identical (`TestSplitKV_bitIdentical`), so any given
  request produces exactly the same tokens as before. The previous gate turned the split-KV path on at
  `nKeys ≥ 256` for every model, a constant characterized on one geometry (qwen2.5-1.5b) by an
  in-process best-of-3-minimum microbenchmark. End-to-end measurement across four geometries × six KV
  depths shows it fired **3–12× too early** and was a live regression of up to **18–25%** — and that it
  was wrong on its own geometry too (the 1.5B loses at both 256 and 512; its real crossover is
  (512, 1024]). phi3-mini (MHA, nH=32) **never** benefits at any depth: its ratio declines
  monotonically to 0.754 at 3900. Because a threshold rule always predicts "wins eventually", no
  formula can express that, so the gate is now a measured per-geometry table with a "never" class and a
  conservative default, documented with its derivation beside the constants and pinned by
  `TestSplitKVGate_measuredGeometries`. The gate also now tests the **effective attended span** per
  layer rather than the raw position, so sliding-window layers are judged by their window: gemma3-1b at
  3900 ctx now beats both uniform arms (163.0 vs 154.5 all-split and 142.4 all-single). Measured
  decode-only, RTX 2070 SUPER, q4_K_M int4: qwen2.5-coder-0.5b at 512 ctx **240.0 → 286.6 tok/s**,
  gemma3-1b at 512 **152.7 → 167.7**. `GOINFER_SPLITKV_ATTN=0` still force-disables; new
  `GOINFER_SPLITKV_MIN_KEYS=<n>` overrides the threshold without a rebuild. Full table and method:
  `docs/benchmarks.md` §B6. Note these thresholds are **not device-portable** — the occupancy term
  scales with SM count and all cells are one 40-SM part.
- **`POST /admin/models/unload` now frees the model's native memory instead of leaking it.** Unload
  deleted the entry from the registry but never called `Close()`, and with no ARC or finalizers under
  purego, GC reclaimed only the Go wrappers — so each unload/reload cycle leaked a full model
  (measured ~450 MB on Metal; on an 8 GB CUDA card the reload then OOMs). Adding a bare `Close()` was
  a use-after-free: a request between resolving the model and taking its mutex touches the model
  unlocked, so `Close()` could free weights mid-request (a driver SIGSEGV on CUDA). The fix is a
  drain: a per-`*decoder.Model` liveness `RWMutex` is held by every request from resolution through
  completion (via a single `withModel` wrapper; the old `pick` is gone so no handler can skip it),
  and unload unpublishes the model, then on a detached goroutine waits that lock out before closing —
  freeing the shared model only when it is the last owner (a base and its adapters share one). Design
  and rationale: `docs/completed/task-admin-unload-drain.md`.

### Changed
- **`POST /admin/models/unload` no longer returns `409 busy` for a model that is generating; it
  drains.** The model is unpublished immediately (unroutable at once), then the response is a bounded
  wait: `200 {"freed":true}` when the native memory is released within `-unload-drain-wait` (default
  5s), else `202 {"freed":false}` with the release continuing in the background. `GET /health` gains a
  `draining` array listing models whose memory is not yet freed; `?wait=false` returns `202`
  immediately. The old `409` was only ever safe because unload never actually freed anything.
- **New flag `-unload-drain-wait` (default `5s`)** — how long an unload waits for in-flight requests
  to drain before answering `202` (the release always completes regardless).

## [v0.10.3] — 2026-08-08

### Security
- **Request bodies are bounded before they are buffered or tokenized (G1/G2/G3).** An oversized
  body was read and tokenized in full before the context-window check ran, so a body under the
  32 MiB chat cap (e.g. 20 MB) drove RSS up by gigabytes and spent ~27 s tokenizing only to be
  rejected 400, and a ≥40 MB body tripped the reader mid-upload and closed the connection with no
  HTTP response. This ran before the request queue, so `-max-queue` did not bound it. Now, in
  increasing cost order: a **Content-Length pre-check** rejects an over-cap declared body with a 413
  before a byte is read (O(1) in body size — measured 6–145 µs, ~5 KB heap at 1/20/40 MB); the
  existing `MaxBytesReader` backstop's 413 now **names the limit and received size**; a
  **pre-tokenization guard** rejects an input whose text cannot fit the context window before the
  O(n) tokenize (the ~27 s → µs fix), as a conservative upper bound that never rejects a servable
  prompt; and the body cap is **derived per route** (`-max-body-bytes` to override every route) and
  reported on the startup line. Gated in `internal/serveapp/bodylimit_test.go`.
  - **The cap is derived per route, not globally** (pre-tag review). The text cap comes from the
    largest served *decoder's* context window; the vision routes (`/v1/chat/completions`,
    `/v1/messages`) add 32 MiB for base64 image data; and **`/v1/embeddings` gets its own 64 MiB
    cap, independent of any decoder**. That last one was a real false rejection: `/v1/embeddings` is
    served by the encoder, which is not in the decoder registry, so on an embed-only server the cap
    collapsed to the 4 MiB text floor and rejected a batch the route's own bounds
    (`maxEmbedInputs=2048`, `maxEmbedInputBytes=1 MiB`) accept — a legal 2048×4 KiB batch is ~8 MiB.
    Multimodal was checked and is safe: the pre-tokenization guard measures only `type:"text"`
    content parts, so base64 image bytes are never charged against a context window they do not
    consume. Both pinned in `internal/serveapp/bodycaps_routes_test.go`.

### Fixed
- **`temperature` is validated consistently with `top_p` (G4).** A negative `temperature` returned
  200 while `top_p=-1` returned 400. It was not silently-wrong output — the sampler treats
  `temperature <= 0` as greedy argmax before any scaling — but the inconsistency is fixed: negative
  `temperature` is now a 400; `0` stays valid as greedy/deterministic.
- **A chat request with no `messages` is now a 400 (G5)** naming the field, instead of a 200
  generated from a BOS-only prompt.
- **An unknown `model` name is rejected on a single-model server (G6).** `pick` fell back to the
  only loaded model for any name, so a wrong id produced confident output from a different model; it
  now serves an omitted name but rejects a non-empty unknown one, naming what is served (the
  multi-model behavior was already correct).
- **`POST /v1/embeddings` is registered even when no embedding model is loaded (G7).** It returned
  Go's text/plain `404 page not found` (SDKs surface it as a wrong-URL `NotFoundError`); it now
  returns a JSON 501 naming the `-embed-model` flag that enables it.
- **Sampling with `top_p`/`top_k` no longer full-sorts the whole vocabulary on the host every
  token.** The filtered-sampling path softmaxed all V logits and then ran a `sort.Slice` over all V
  — an O(V·log V) sort whose per-comparison reflection cost made it *present* as linear in V, single-
  threaded on the decode critical path. It is replaced with bounded selection in logit space
  (`decoder/sampler.go`): a k-bounded min-heap for `top_k` (O(V·log k)), an adaptive partial
  selection for the `top_p` nucleus (grown until the retained mass provably reaches `p`), and a
  `min_p` logit-space threshold — with the softmax applied **only to the retained set**, not all V.
  Measured on synthetic logits at `temperature=0.8, top_p=0.95`: selection cost **122.3 ms→1.80
  ms/tok at 152 064-vocab (68×)** and **233.0 ms→4.37 ms/tok at 262 144-vocab (53×)**; the full
  sampling path at `temperature+top_p` now runs within **1.1–1.5×** of temperature-only sampling
  (was ~7×). `top_k` no longer funnels through the general `top_p` routine. A test-only reference
  implementation gates the bounded path bit-for-bit across a wide seed sweep and both vocab sizes
  (`decoder/sampler_selection_test.go`), and a throughput gate asserts the ratio to the
  temperature-only baseline. Speculative decoding's distribution vector uses the same selection, so
  it stays lossless. **This does not address the separate `temperature==0`→nonzero cliff** (loss of
  on-device argmax → full logit readback per token); that needs device-side kernels and is scoped in
  `docs/ollama-chase.md` §8 D6.

### Changed
- **Tied-probability selection order is now specified.** The old `sort.Slice` filter was not stable,
  so tokens with equal probability were ordered arbitrarily — and since that order feeds the
  cumulative-CDF draw, it was an unspecified part of the sampling result. Ties now resolve by
  **ascending token id**, and the renormalization/`top_p` sums run in a fixed **descending-
  probability** order (a load-bearing contract: a different summation order can move the denominator
  by ULPs and flip a draw near a `top_p` boundary). Greedy (`temperature==0`) argmax is unchanged.
  Sampled output for a given seed may therefore differ from prior releases at tie/boundary points;
  the distribution is unchanged. (Same defect class as the CUDA argmax-reduce index tie-break.
  **Correction (2026-08-09):** this entry said that tie-break was "open ... not fixed here". It was
  already fixed — audit C-14, `c6600fc`, 2026-08-05 — which predates this release, so the statement
  was wrong at press time, not merely overtaken. Gate: `cuda.TestArgmaxTieBreak`.)
- **`docs/benchmarks.md` now requires sampling configuration as a per-number metadata field**, on
  the same footing as machine/driver/peer-version/date, for goinfer and the peer. Rows whose
  sampling config was not recorded are marked `sampling: unrecorded` and must not be assumed greedy
  (the one such row is the §B2 v0.32.5 re-measure box).

## [v0.10.2] — 2026-08-08

### Changed
- **The `.giw` bundle format (v5) now records the resolved quant label in its header** instead of
  leaving the reader to re-infer it (T1-6 follow-up, structural). A freshly baked bundle stores
  `int4` / `int4mix` / `int8int8` / `int8` / `native`, and the loader **prefers** that field; a
  pre-v5 bundle (or a streamed bundle, which writes the header before its layers load) has the field
  absent and falls back to the corrected tensor-kind inference — so **existing bundles keep working
  unchanged**. The reader still accepts v3/v4. Also single-sourced the "which tensors define the
  quant" fact: `quantLabel` and the recorded field now both classify over one `bodyMatmulWeights`
  (matmuls minus the int8-pinned logit tables), so the T1-6 class of bug — two lists of one fact
  drifting apart — cannot reopen within the decoder. (The cuda batched-prefill gate inspects the
  resident per-layer projections, a different type in a different module; it agrees on excluding the
  logit tables but cannot share the host-side list — documented at both sites.)

### Fixed
- **`--quant` on a prequantized `.giw` bundle is now a startup error when it conflicts, instead of
  being silently ignored** (T1-7). A `.giw` is serialized at a fixed precision, so `--quant` cannot
  re-quantize it — but it was accepted and dropped, so a user who passed `--quant int8int8` at a
  `.giw` baked at int4 got int4 with no signal. `serve` and `chat` now fail before binding a port:
  `--quant "int8int8" cannot apply to the prequantized .giw bundle <file> — it is baked at "int4",
  and a .giw carries its own quant; pass --quant int4 or omit --quant` (same shape as the
  safetensors int4mix decline). The comparison uses the corrected `Quant()` label, not the raw
  header field. A **matching** quant proceeds silently, and a bare default never conflicts — only an
  *explicit* `--quant` (global flag actually passed, or a per-model `quant=` override) is checked, so
  scripting one command across GGUF and `.giw` targets still works.
- **The submodule build command is now correct in every active doc** (field-report F2). The README
  build section already carried the verified per-backend entrypoints (v0.10.1); this sweeps the
  rest: `docs/cuda-backend.md` used the pre-split `go build -tags cuda ./cmd/serve` (the root, now a
  no-op) — replaced with the verified `CGO_ENABLED=0 go build -tags cuda github.com/townsendmerino/goinfer/cuda/cmd/serve`.
  The historical `docs/releases/v0.9.0.md` keeps its original command (correct at v0.9.0) but gains
  a forward-pointer note; `docs/completed/audit-2026-08-05.md` is left verbatim (it documents the
  finding). Every command written was run in-tree first. Note: the *published* v0.10.0 GitHub
  release notes still show the pre-split command and a literal `<exact command — fill from the repo
  before publishing>` placeholder — flagged for a maintainer decision (not editable from the repo).
- **`go build -tags cuda|gpu|metal ./cmd/serve` on the ROOT module now fails the build instead of
  silently producing a CPU binary** (audit D-B / field-report F1). Since the M-19 submodule split
  the root `cmd/serve` imports no backend, so those tags were accepted, exited 0, and yielded a
  CPU binary 48 bytes larger than the untagged one — the trap anyone upgrading from a cached
  README, blog post, or the v0.9.0 release page falls into. The v0.10.1 guard already failed the
  build, but with one generic message; it is now **one guard file per tag**, and the compiler
  error names the *exact* replacement command (`… go build -tags cuda github.com/townsendmerino/goinfer/cuda/cmd/serve`,
  and the gpu/metal equivalents). A new `TestBackendTagGuardFailsBuild` runs in the default
  `go test ./...` (no `-short`, no build tag): it shells out `go build -tags <backend> ./cmd/serve`
  for all three backends and asserts both a non-zero exit and the exact replacement command in
  stderr. The submodule entrypoints (`./cuda/cmd/serve`, `./gpu/cmd/serve`, `./metal/cmd/serve`)
  are a different module and build unaffected — verified after the change.
- **A prequantized int4 `.giw` bundle no longer mislabels itself as `int4mix`** on `/health`,
  `/v1/models`, and the startup line. `-quant int4` pins the embedding / LM head to int8 by
  default (logit-critical; `--embed-int4` opts out), and the label inference counted those tables
  — so an all-int4-projection bundle read as `int4mix` while the batched-prefill gate (which
  inspects only the seven projections) correctly batched it. The label now scans just the body
  matmuls the quant actually selects, matching the gate; the int8-pinned logit tables are
  excluded. Generation was always correct (the bundle is genuinely int4 — bit-identical logprobs
  to the GGUF int4 load); only the reported label and the KV-snapshot fingerprint were wrong.
  Direct (non-`.giw`) loads were unaffected — they report the requested quant string verbatim.
  (Reported as T1-6.)

## [v0.10.1] — 2026-08-07

### Added
- **Batched CUDA prefill for int8 weights (`int8`/`int8int8`), closing the "int4-only" TTFT gap.**
  A new `gemv_w8a8_batched.cu` (the per-row W8A8 GEMV plus a tiled multi-column loop) lets the
  dense resident prefill path batch int8 and int4mix bundles, not just int4. Because int8 is
  per-row symmetric — the dot accumulates in exact int32 and the scales apply once at the end —
  the batched result is **bit-identical** to the sequential per-token GEMV *by construction* (no
  reduction-order sensitivity, unlike the int4 lane's group-scaled float sum). Gated at three
  levels on both int4 and int8int8: kernel bit-identity at M ∈ {1,8,45,100}, prefill KV +
  logits bit-identical across all layers × all rows past a sliding window, and a 64-token greedy
  decode byte-identical. Measured TTFT (qwen2.5-coder-1.5b, RTX 2070 SUPER), sequential →
  batched: **128 tok 642→312 ms (2.06×), 512 tok 2.73→1.47 s (1.86×), 2048 tok 12.3→6.69 s
  (1.84×)**. The win is smaller than int4's (~4.4–5.7×) because int8 doubles the weight bytes per
  row on a bandwidth-bound kernel — but the ~9× sequential fallback the old int8int8 default hit
  is gone, and **every quantized mode now batches** (only native f32 stays sequential).

### Changed
- **BREAKING (behaviour): the default `--quant` moved from `int8int8` to `int4`.** int4 is
  smaller in RAM and, being the lightest quant on a bandwidth-bound kernel, the fastest to
  prefill and decode. **Output will differ from prior versions for anyone who relied on the
  default** — int4 is lossier than int8 (a decode/quality change, not just speed). Pass
  `--quant int8int8` (or `int8`/`int4mix`/`""`) to keep the old behaviour. `demo/chat` aligned
  to the same default; `demo/gemma` stays native-f32 (a faithful inspection CLI) and
  `cmd/prequant` stays `int8int8` (it bakes a `.giw` bundle that carries its own quant). The
  flag help now enumerates all five values with their accuracy/speed/RAM tradeoffs — including
  that **`--backend metal` requires `int8int8`** (int4 declines to CPU on the dense Metal
  resident path), and that all quantized modes get batched prefill while native f32 falls back to
  the sequential path. (At v0.10.0 batched prefill was int4-only, so this default flip also moved
  the out-of-box path off the ~9× slower sequential prefill; the int8 batched-prefill work above
  now removes that restriction entirely.)

### Fixed
- **The pre-v0.10.0 GPU build command no longer silently produces a CPU binary.** After M-19
  moved the backend imports to the submodule entrypoints, `go build -tags cuda|gpu|metal
  …/cmd/serve` (the *root* command in every ≤v0.9.x doc/note) kept exiting 0 while building an
  inert CPU binary — you only found out from a warning line at startup. The root `cmd/serve`,
  `demo/chat`, and `demo/gemma` now carry a `//go:build cuda || gpu || metal` guard that **fails
  the build** with a message naming the submodule entrypoint to use instead. (Reported by an
  external v0.10.0 trial, F1.)
- **The runtime "backend not registered" note pointed at the command that no-ops.** It said
  "build `-tags cuda`" — exactly what the user did — instead of naming the submodule entrypoint.
  Now: "build the submodule entrypoint (… `…/cuda/cmd/serve`) — not `-tags cuda` on the root".
- **README documents the GPU `serve` entrypoints, including the out-of-tree module-path form**
  (`go build -tags cuda github.com/townsendmerino/goinfer/cuda/cmd/serve`) and an explicit
  upgrade note. Previously the only GPU example was the in-tree `cd cuda && … ./cmd/chat` (the
  REPL, and `cd cuda` presumes a checkout an out-of-tree consumer doesn't have). (F2.)

## [v0.10.0] — 2026-08-07

### Added
- **Resolved compute paths are reported, not inferred.** Both GPU fast paths — the resident
  decode runner and the batched prefill — decline *per call* and fall back correctly but
  silently. The sharp case: `--backend cuda --quant int8int8` on a dense model builds a full
  resident decode path (looks healthy, decodes at ~0.7× int4) and then takes the sequential
  per-token prefill on every prompt, because the batched GEMV is int4-only — **TTFT 1.73 s vs
  0.19 s on a 300-token prompt (9×), 4.56 vs 0.22 CPU-seconds (20×)**, with nothing logged.
  Now:
  - serve prints the **resolved** `decode path` / `prefill path` per model at load;
  - **`GET /health`** (new) carries `decode_path`, `prefill_batched`, `prefill_path`; the same
    three fields ride on each `GET /v1/models` entry as a **vendor extension** (unknown keys
    are ignored by the Go/Python/JS OpenAI clients, but `/health` has no schema contract to
    break for strictly-typed decoders);
  - **`--require-backend`** (new, opt-in) exits non-zero at startup on either decline, so a
    batch client fails at second zero instead of discovering a 9× under load;
  - `Model.ResidentDecline` names *which* residency decline applies — module not built in, no
    usable device, or ineligible arch — since the three need different fixes and are otherwise
    indistinguishable from outside.

  The prefill report shares `prefillStaticDecline` with `prefillCore` rather than restating
  its conditions, so the startup line cannot drift from the decline it describes.

### Changed
- **BREAKING (build): the opt-in GPU/CUDA/Metal builds moved to submodule entrypoints** (audit
  M-19). The pure-Go root module no longer imports any backend, so `go install
  …/goinfer/cmd/serve@latest` — and any SBOM/vuln scan of the root — no longer resolves
  `cogentcore/webgpu`, `ebitengine/purego`, `eitamring/gocudrv`, or `aikit/gpu`. The accelerated
  binaries now live in the submodules:
  - was `go run -tags cuda ./demo/chat` → now `cd cuda && go run -tags cuda ./cmd/chat`
    (likewise `./cmd/serve`); `gpu/cmd/*` under `-tags gpu`.
  - was `go run -tags metal ./demo/gemma` → now `cd metal && go run ./cmd/gemma` (the metal
    module is `darwin`-gated, so no `-tags metal`); `metal/cmd/{serve,chat}` too.
  The root `cmd/serve`, `demo/chat`, `demo/gemma` are unchanged as **pure-Go CPU** binaries. Serve
  logic moved to importable `internal/serveapp` / `internal/chatapp` / `internal/gemmaapp`.
- **BREAKING (API): `decoder.StreamTranscodeGGUF` gained a leading `ctx context.Context`** (audit
  M-21), so a minutes-long, multi-GB `.gguf`→`.giw` transcode is cancellable — a cancelled context
  aborts at the next layer boundary. `cmd/prequant` now aborts on Ctrl-C/SIGTERM; serve's admin
  model-load cancels on client disconnect.
- **BREAKING (API): `cuda.SpecStats` renamed to `cuda.GPUSpecStats`** (audit M-22) so the GPU
  batched-verify counters no longer share a name with `decoder.SpecStats` (CPU-spec counters); the
  two have distinct, non-1:1 field sets and now carry reciprocal doc comments.

### Fixed
- **The entire 2026-08-05 code audit is closed** ([`docs/completed/audit-2026-08-05.md`](docs/completed/audit-2026-08-05.md)):
  14/14 blockers, 31/31 criticals, 6/6 gates, 23/23 majors (+ the later latent M-25), 24/24 minors.
  Behaviour-affecting highlights:
  - **No silently-wrong output:** gemma4 session KV snapshots refuse a per-layer-KV geometry the
    format can't restore instead of mis-slicing on reuse (C-05); aborted Metal command buffers surface
    as an error instead of the host reading stale logits (C-09); the resident build declines odd
    (non-%8 / non-%32) GEMV/pack widths → CPU fallback rather than corrupt logits (C-10/C-11); the cuda
    f16 scale conversion is byte-canonical (C-15); group-limited MoE masks trailing experts to −inf
    (N-02); the vision projector errors when `mm_tokens_per_image` exceeds the patch grid, instead of
    emitting silent NaNs (N-19).
  - **API / serving:** `/v1/responses` reports `status:"incomplete"` (+ `incomplete_details`) when cut
    off by `max_output_tokens` (N-15); a chat request carrying both `tools` and an image now 400s
    instead of silently dropping the tools (N-16); the backend-fallback note goes to stderr, never
    contaminating a piped token stream (N-03).
  - **Hostile-input robustness:** the resident build declines a threadgroup-memory budget over the
    device limit (M-11); the GGUF metadata reader bounds a hostile `n_dims` / nested-array header into
    a typed error instead of a ~4e9-iteration spin or stack overflow (N-17/N-18); a corrupt tokenizer
    merges array is a typed error, not a misleading "decode-only vocab" (N-20).
  - **Concurrency:** resident `GenerateSpeculative` claims (C-03) and recurrent + multimodal
    cross-sequence state resets (C-01 / M-25) are regression-gated; the adapter registry and the webgpu
    fallback counter are race-clean (C-29 / N-06).
  - **Cancellation & perf:** multi-GB `.gguf`→`.giw` transcodes are cancellable (M-21, above); the
    ~152k-entry constraint token→bytes table is built once per model, not per request (N-14); the
    fused-decode rmsnorm dispatches one workgroup, not 64 (N-07).
  - Plus test-gate hardening (env/fixture independence — G-03/G-05, `GOINFER_MODELS_DIR` — G-06) and
    dependency hygiene (pure-Go root module graph — M-19, above; `go 1.26.5` in demo/agent — N-23).
- **Two independent post-audit reviews closed** ([`docs/completed/goinfer-post-audit-review.md`](docs/completed/goinfer-post-audit-review.md),
  [`docs/completed/goinfer-fresh-review-2026-08-07b.md`](docs/completed/goinfer-fresh-review-2026-08-07b.md)):
  30 findings (R-01…R-30) + 7 follow-ups (F-01…F-07) — residuals and regressions of the audit fixes,
  all fixed and device-verified (the CUDA leg on the RTX box). Behaviour-affecting highlights:
  - an adapter (LoRA) request against a resident base returned **base-model output at HTTP 200** — now
    routed down the adapter-applying session path (R-01);
  - a transient `.giw` read error on the Metal paged 26B decode could **crash the whole server mid-token**
    — now a failed request via the command-buffer-abort path (R-02);
  - a CUDA gemma-4 MoE accumulator zero-fill raced the previous layer's kernels (R-03);
  - the webgpu **MLA (DeepSeek/Kimi) residency path was silently disabled** by an over-broad head-dim
    guard introduced with the M-12 fix (R-05);
  - the resident context cap over-rejected vision and adapter prompts the CPU path serves (F-01);
  - plus crafted-`.giw` shape validation (R-07/F-02), JSON-error Go-type-name leaks (R-11/F-03), a
    defective FMA lint that couldn't see its own kernel (R-04), and several bounded GPU resource leaks
    (R-06/R-17).
- **Docs: batched-prefill coverage was stated per family without the int4-only caveat**, in
  both `CHANGELOG` and `docs/releases/v0.9.0.md`. A family inside the covered seven, loaded at
  `--quant int8int8`, also falls back to sequential prefill. Corrected in place.
- **`TestQwen2Moe_forwardParity` `Fatalf`'d on a partial fixture** — it stat'd
  `model.safetensors` but not `config.json`, so a half-present checkpoint (interrupted HF
  download) failed as if it were a numeric parity regression, which made
  `scripts/refresh_parity_hashes.sh` refuse a provably non-numeric refresh. It now skips
  unless every file `Load` needs is present.

### Known
- The int8 prefill fallback itself is **not yet fixed** — only made visible. The fix is scoped
  in `docs/ollama-chase.md` §C6: int8 is per-row symmetric, so an int32-accumulated batched
  W8A8 GEMM is bit-identical *by construction* (unlike the int4 lane, where group scales force
  a non-associative float sum). Speed is unmeasured and deliberately not predicted.
## [v0.9.2] — 2026-08-05

Docs only; no code, `go.mod`, or numerics change from v0.9.1.

### Fixed
- **README benchmark figures corrected.** The 1.5B 2048-context row was measured before
  split-KV attention landed and understated the result (~133 tok/s / 0.71× → **160.1 tok/s
  / 0.86×**); the table now carries the full four-depth curve (128 / 512 / 2048 / 3900) from
  `46829cc` and states the decode crossover at roughly 1000 tokens of context.
- **Two overstated claims corrected** — the feature taxonomy declines an architecture a
  backend can't fully run rather than making wrong output "structurally impossible", and the
  CUDA speed claim is stated against the measured curve. Docs only; no behaviour change.

## [v0.9.1] — 2026-08-05

Release plumbing only, no code or numerics change from v0.9.0: the final step of the
tri-module tag — the root module now requires the tagged `gpu` / `cuda` / `metal` v0.9.0
(previously Aug-2 pseudo-versions), closing the module requirement cycle so the opt-in GPU
backends are `go get`-able at a real version.

## [v0.9.0] — 2026-08-04

Theme: **two cgo-free GPU decode backends land as opt-in — CUDA (Linux/NVIDIA) and Metal
(macOS/Apple Silicon) — joined by speculative decoding, batched prefill, and long-context
decode, all under a bit-identity contract that makes every GPU execution strategy
byte-reproducible against every other.** *(Corrected 2026-08-11: this originally read
"byte-reproducible against the CPU reference", which overstates it. Bit-identity holds
GPU-vs-GPU — batched vs sequential prefill, graph replay vs live, cache on vs off, split-KV vs
full. Agreement with the CPU path is argmax-exact with a calibrated cosine, not byte-identical.
See the correction note in `docs/releases/v0.9.0.md`.)* Both backends are `CGO_ENABLED=0` (pure Go via purego/dlopen),
behind build tags + `--backend`, with graceful CPU fallback — so the default pure-Go build
is unchanged. **Pre-1.0:** the full per-family parity backfill remains the 1.0 gate;
families without both a T1 committed golden and a current T3 manifest row ship
*experimental* (`docs/parity-coverage-policy.md`). See `docs/completed/task-cuda-cgofree-spike.md`,
`docs/completed/task-metal-cgofree-spike.md`, `docs/completed/metal-verdict.md`, `docs/ollama-chase.md`, and
`docs/spec/` for the full arcs, scorecards, and dead ends.

> **Peer numbers re-anchored.** Every goinfer-vs-Ollama comparison in `docs/benchmarks.md`
> was re-measured against **current Ollama v0.32.5** (the prior figures used 0.5.7 / 0.32.0,
> 12–18 months stale). Lead with absolute tok/s + the cgo-free property, never a peer
> multiple — the ratio is size-, depth-, and platform-dependent (below).

### Added
- **cgo-free CUDA backend** (`cuda/`, `-tags cuda`, `--backend cuda`) — resident decode +
  prefill via **gocudrv** (dlopen `libcuda`) + **NVRTC** (PTX JIT), no cgo. Measured on an
  RTX 2070 SUPER (real q4_K_M): **1.5B 218.6 tok/s, 0.5B 507.5 tok/s** (goinfer absolute).
  Optimization arc: coalesced W4A8 GEMV + 2× ILP unroll (a dp4a-latency frontier, ~46% of
  peak), launch diet (18→13 dispatches/layer), f16 group scales, on-device greedy argmax
  (`ResidentGreedy`), pinned logits readback, and super-kernels **K1/K3a** (fold rmsnorm
  into the QKV / gate-up GEMV, +21.3% on 0.5B; K2 measured null and reverted). Qwen3 runs
  resident (QK-norm kernel). CI builds/vets/tests `-tags cuda`; the executor tax is 15.3
  µs/token (0.34%); the forward is guarded by a mutation-proven parity gate
  (`TestRealForwardParity`, `t.Fatalf` on any position past a 3% logit-range flip).
- **cgo-free Metal backend** (`metal/`, `-tags metal`, darwin-only, `--backend metal`) —
  resident decode + prefill via **purego-objc** (dlopen Metal.framework, `objc_msgSend`,
  MSL 3.1 compiled at runtime). Defused the `LC_BUILD_VERSION`/MSL-2.4 landmine
  (golang/go#77917; explicit MSL 3.1 + read-back assertion). Decode arc **~20 → 73.6 tok/s**
  (W4A8, best-of-40 warm); the practical batch-1 ceiling on M1 without DP4A. Server-to-server
  wall-clock vs Ollama-Metal v0.32.5 (`benchmarks.md` §B3): 0.5B **0.96×**, 1.5B **0.74×** —
  Metal's story is cgo-free / no-Xcode, not raw speed.
- **Speculative decoding** — opt-in, lossless. **CPU n-gram** (`--spec ngram`, prompt-lookup
  drafter over batched verify+rollback) wins on copy-heavy traffic (rag-copy 1.55×, agent-json
  1.59× on 0.5B; code-edit ~parity) — greedy bit-exact vs sequential (`TestNgramSpeculativeGreedyParity`,
  `TestResidentSpecServe`). **Grammar-fused** drafting for constrained/tool requests (forced
  DFA bytes drafted free, lossless, modest). **Resident CUDA (D1)** — batched M=k verify,
  **1.23×@128 / 1.86×@512 / 1.18×@2048**, byte-identical to plain greedy
  (`TestSpecDecodeCurve`). Recurrent families (Mamba-2 SSM, Gated DeltaNet) and the staged
  sliding-window ring are **guarded out** → plain decode (`TestSpecRollbackSafetyGuard`).
- **Batched prefill (CUDA), default-on, bit-identical** — weight-stationary batched W4A8
  GEMV ingests the whole prompt in one M=len pass. TTFT vs sequential: 128 **5.78×**, 2048
  **6.17×** (13.1 s → 2.1 s). Families joined bit-identically: llama, mistral, phi3, qwen2,
  qwen2_5_vl, qwen3 (batched qk-norm), gemma3 (batched sandwich norms) — 7 of 23
  (`TestPrefillCoverageAudit`). **W4A8 means int4 only**: a covered family loaded at
  `--quant int8int8` still takes the sequential prefill (9× TTFT) while building a full
  resident decode path. Reported at load — see [Unreleased]. The Metal MMA prefill path (3.7× TTFT) exists but **declines
  by default** (not bit-identical — 54% stream divergence; opt-in `GOINFER_METAL_BATCHED_PREFILL=1`).
- **Split-KV long-context decode (CUDA), default-on ≥256 ctx, bit-identical** — splits the
  independent key/value axes without touching the reduction (FA's online rescale is *not*
  bit-exact, so it is deliberately not used). 2048 decode **133→160 tok/s (1.20×)**; with the
  preceding attention coalescing, **99.5→160 = 1.61× over glue** (Campaign A, closed at the
  bit-identity ceiling). Gates `TestSplitKV_bitIdentical{,_gemma3}`; `GOINFER_SPLITKV_ATTN=0`
  disables.
- **Attention coalescing** — half4/float4-coalesced decode+prefill attention K-read.
  **Metal**: bit-identical, isolated kernel 1.79× @2048, end-to-end decode **1.37×@2048 /
  1.40×@4000** (the first Metal decode speed win, long-context). **CUDA prefill**: float4 QK,
  3.1× isolated, bit-identical.
- **Model-family coverage expanded.** Resident on **both** backends: Qwen2/Llama, **Qwen3**
  (QK-norm), **Gemma3** (sandwich norm / gated-GELU / embed-scale / per-layer RoPE), **MoE**
  (router + stacked int4 experts + shared expert; Mixtral / Qwen2-MoE / Qwen3-MoE / GLM-4.5/4.6).
  Metal-only: **Mistral** (sliding-window), **Phi-3** (partial rotary). **Cohere / Command-R
  v1 + v2** land CPU-correct (cosine 1.0 vs HF; new NormParallel / interleaved-RoPE / bias-free
  LayerNorm / per-layer-NoPE / reciprocal-LogitScale primitives; committed tiny fixtures —
  below). Every GPU backend auto-declines what it cannot run.
- **Shared feature taxonomy** (`decoder/features.go`) — admission is one subset check over
  arch-flag-derived requirements vs each backend's declared implemented set; a registry-driven
  gate (`TestResidentAdmission_registryCovered`) fails CI on any unclassified arch. Eliminates
  the silent-wrong-output class (a family the backend can't fully run now declines to CPU
  instead of running with a feature dropped). Metal + CUDA + WebGPU all use it.
- **Gemma-4 26B-A4B fully GPU-resident via host↔VRAM expert paging (CUDA)** — decodes a
  ~15 GB MoE on an 8 GB card at **16.98 tok/s** by streaming routed experts host→VRAM into
  an LRU slot cache (81.6% hit at 30% residency; auto-caps slots to free VRAM, never OOMs).
  The bottleneck is **capacity, not kernels** — a model that fits would decode *faster* than a
  dense 7B. Metal MoE expert paging primitives (slot-pool LRU, pread staging default-on,
  MTLResidencySet-pinned pool) land for the same path on Apple Silicon.
- **Bit-identity gate suite** — the **Metal snapshot golden** (`TestMetalSnapshotGolden`):
  a machine+OS-pinned sha256 of Metal's own logits at fixed inputs, decoded past both
  reduction widths through two committed tiny models — the absolute stored reference that
  catches changes a self-consistent gate (paged≡non-paged, GPU-vs-CPU tolerance) is blind to
  (width sweeps, fused rewrites, accumulation-order moves). Reduction widths pinned as
  bit-identity constants (`tgReduce*`). CUDA carries `TestKernelFMALint` (build fails on any
  bare float MAC).
- **Committed tiny parity fixtures** — `testdata/cohere-tiny/` + `cohere2-tiny/` (656 KB each,
  deterministic random-weight, `scripts/pin_cohere*.py`) are committed via targeted `.gitignore`
  exceptions so the Cohere/Command-R forward-parity gates run in CI on every push, not only
  where someone regenerated the asset (same rationale as `mixtral-tiny`). The committed set is
  now enumerated as chosen policy in `docs/parity-coverage-policy.md`.
- **Test census tool** (`scripts/skip_census.py`) — the release ritual: runs `go test -json`,
  reports PASS/SKIP/FAIL with every skip bucketed by *why* (missing-fixture / missing-golden /
  no-gpu-device / heavy-model / integration-env), so a run that skipped 200 asset-gated tests
  can't be mistaken for one that exercised them. `GOINFER_REQUIRE_FIXTURES=1` turns any
  committed-fixture skip into a hard failure. It also flags native GPU-contention crashes
  (`fault 0x10`) as spurious rather than real.
- **MXFP4 / gpt-oss (CPU)** — bit-exact MXFP4 unpacker vs GGUF on real gpt-oss:20b, CPU
  forward + loader + parity; CUDA/Metal decline gpt-oss at load → CPU (never mis-run).

### Changed
- **Ollama peer re-anchored to v0.32.5** across `benchmarks.md` §B2/§B3/§B4. §B2 (CUDA): 0.5B
  still ~1.7× ahead, 1.5B short-ctx parity (~1.19×), goinfer behind at 2048 ctx and on prefill.
  §B3 (Metal): 0.96× / 0.74× (0.5B / 1.5B). "Peer version is part of the measurement" is now a
  standing method rule.
- **§B4 retracted** — the "peers fail to load the 26B" claim was false and is withdrawn: Ollama
  v0.32.5 loads and runs Gemma-4 26B-A4B via a 42%-GPU/58%-CPU split at ~24.5 tok/s (faster
  than goinfer here). The honest, narrower claim: goinfer runs it *fully GPU-resident* — an
  architecture difference, not a capability peers lack.
- **Batched prefill default flipped to ON (CUDA)** after the contraction fix made it
  bit-identical; **declined by default on Metal** (not bit-identical). Split-KV decode
  attention default-on at ctx ≥ 256.
- **Fast-math stays the Metal default**; `GOINFER_PRECISE_MATH=1` is an opt-in (measured 4–7%
  slower, no CPU-parity gain — the int8→int4 requant is the parity gap, not fast-math). Robustness
  against compiler/OS drift is carried by the snapshot golden, not by strict math.
- **aikit `gpu` module bumped to v0.25.2** — `CompileLibraryPrecise` now self-verifies
  (`setMathMode:MTLMathModeSafe` → `setFastMathEnabled:NO` fallback, reads state back and errors
  if neither selector responds), ViT reduction width pinned.

### Fixed
- **Batched-prefill / spec-decode were not bit-identical to sequential decode (CUDA) — 84%
  token-stream divergence on real weights** (invisible on uniform fixtures). Root cause:
  compiler **FMA contraction** (`facc += p*s` = mul+add / 2 roundings in decode vs fma / 1
  rounding in the batched kernel), ~1 ULP, data-dependent. Fix: explicit **`__fmaf_rn`** in
  both paths → `TestPrefillDivergenceRate` 0/50, decode speed unchanged; this is what unblocked
  lossless spec-decode. Durable guard: `TestKernelFMALint`.
- **As-cap overflow (Qwen3/Mistral):** `head_dim` independent of `hidden` (`nH·hd ≠ H`)
  overflowed a hardcoded activation-staging buffer, which would have silently broken every real
  Qwen3/Mistral size. Fixed on Metal with dynamic threadgroup memory (bit-exact to K=4096);
  CUDA audited immune.
- **Phi-3 dropped `sliding_window` on every backend (CPU included)** — `phi3Architecture` never
  set it, so Phi-3 ran full attention and diverged from HF past 2047 tokens. Now honored;
  Metal windowing works as a result.
- **`lmHeadN` dropped `LogitScale` on the batched-forward path** — surfaced by Cohere (the first
  forwardN-eligible logit-scale family); also closed 3 gemma4_text merge gaps.
- **Metal Gemma correctness:** GELU-tanh argument clamp (tanh overflow → NaN on the sink's large
  gate); prefill LM head pinned to the int8 path (was NaN on the f16-MMA path).
- **Security hardening (all shipped):** resident-KV context-cap DoS / OOB KV writes (C3, CUDA +
  Metal), speculative-rollback sliding-window leak (C1), PrefillLast unified-memory leak (C5),
  discarded CUDA launch errors + mixed-quant fuseQKV guard (M23), prompt-injection via
  special-token surface forms (M25), GGUF/VL untrusted-input hardening.

### Findings (no API change)
- **Metal decode is dispatch-/issue-bound, and the long-context gap is structural.** The
  short-context GEMV is already at the peer's effective-bandwidth band (no DP4A ⇒ integer decode
  is issue-bound). The long-context deficit (~4.2×@4000 vs Ollama's flash attention) is priced
  out by the bit-identity contract — four independent bit-identical dedup attempts (split-KV,
  two grouped, staged) were built and lost. **Decision (M1 = M-A):** stay bit-identical, accept
  the depth floor; an opt-in FA-style throughput mode (M-B) is scoped and deferred, not rejected
  (`docs/completed/metal-verdict.md`).
- **CUDA graphs are a measured null on real models** (1.01×; the ~1.4–1.7× was a
  tiny-model/dispatch-dominated artifact). Only a safe-gate shipped
  (`GOINFER_CUDA_GRAPHS=1`, promotes to live under EXCLUSIVE_PROCESS/MPS + a startup
  bit-exactness self-test); default declines.
- **Rotation + per-row scales + IMMA (tensor cores) deferred** — the cheap path (per-row scale
  search) is measured dead (per-row perplexity 108 vs per-group 28.5; the 1.24× weight-space
  error compounds ~4× at the output), and the expensive path buys only a prefill-only ~3× on an
  already-past-threshold TTFT. Format stays group-scaled int4 (`docs/completed/task-rotation-perrow-imma.md`,
  `ollama-chase.md` §7).
- **EAGLE-3 and Stage-B GPU verify are built-and-parked** — EAGLE-3 is lossless but a CPU
  wall-clock loss (needs GPU); Stage-B M=k GEMM verify is a NO-GO on small models, conditional-GO
  only for ~70B-class + short linear drafts. Both wait on GPU throughput they don't yet have
  (`docs/spec/`).

## [v0.8.0] — 2026-06-20

Theme: **the GPU resident-decode path expands from "dense Qwen2/Llama only" to most
families served, and gains a Mamba-2 SSM engine for hybrids.** (See
`docs/completed/decode-residency-campaign.md` for the full arc, scorecard, and dead ends.)

### Added
- **Resident decode for most mainstream families** (the C-lever ladder — bounded
  eligibility widenings, existing kernels reused). MoE: Mixtral / qwen2_moe / **GLM-4.5/4.6**
  (partial-RoPE) / **DeepSeek-V2/V3 + Kimi-K2** via a new **MLA latent-attention** residency
  bridge (rank-space attention + latent KV store + per-head absorb/lift kernels). **Mistral**
  (sliding-window residency) and **Mellum** (per-layer-RoPE residency). Most served models now
  decode pure-GPU instead of staged (~3× the per-token speed where it applies).
- **Resident Mamba-2 SSM decode engine** for hybrid families — the reframe that *decode is a
  bounded per-token recurrence, not the prefill scan*, so Mamba state slots onto the
  `DecodeRunner` like a KV cache (`mambaConv`/`mambaSSM`/`mambaGatedNorm` kernels, build-once
  persistent {conv-ring, ssm} state, drift-gated to 2k tokens).
- **Nemotron-H resident, DEFAULT-on at int4** — the dense squared-ReLU hybrid (Mamba-2 /
  NoPE-GQA / non-gated relu² MLP, single-op-per-block + a `relu2Quant` kernel). Near-lossless
  (perplexity 1.677 vs f32 1.695, KL 0.058; the ~7.5% greedy disagreements are 100% benign —
  99.6% top-2 agreement, every divergence at a near-tied position), ~13× the f32 CPU path.
  Guarded: default-on only at int4; int8 opt-in behind `GOINFER_SSM_RESIDENT`.
- **Granite-4.0-H resident** (Mamba-2 + attention + MoE-every-layer + the 4 Granite multipliers),
  **opt-in** — a 10× greedy speedup, but int8-quality-limited (below).
- **Decode kernel fusion** — fused q-rope + k-rope-store + v-store into one dispatch (+1.5%);
  q/k/v bias folded into the GEMV epilogue for bias models (+2.3% real Qwen2.5).
- **Mellum2 fast-load (and any safetensors MoE): prequant → int4 `.giw` + direct upload.**
  `cmd/prequant` now accepts a safetensors **directory** (not just a GGUF), producing a
  resident-loadable int4 bundle (`decoder.Load` + `SerializeWeightsTo`; tokenizer carried as the
  dir's `tokenizer.json`, loaded via `tokenizer.LoadJSONBytes`). And the resident int4 upload
  skips the per-element unpack + `packNibbles` repack: the decoder's int4 storage is
  byte-identical to the GPU packed layout for K%32==0 (`TestInt4LayoutMatch`), so it
  `CreateBufferInit`s the decoder bytes straight. Mellum2's 12B int4 resident load **~66 s →
  ~13 s warm** (the bundle skips the requant; the direct upload skips the repack); benefits every
  int4 resident load, `.giw` and direct alike. Gate: `gpu.TestGIWInt4_resident`.

### Changed
- The mmap/madvise/span-residency weight substrate moved to `aikit/mmap` (shared primitive).
- **Parity manifest: `serialize.go` split into its own `serialize` deps set** — serialize-only
  edits (a new `.giw` quant layout, the safetensors dir-input path) no longer re-stale every
  forward-parity row; the one place serialize affects numerics (the int4 deserialize→resident
  seam) keeps its own gate (`TestGIWInt4_resident`). Policy: a bare `deps_hash` re-hash of a
  validated family that changed a forward/core file is now forbidden (`parity-coverage-policy.md`).
- **`Model.Quant()` reports `int4mix` for a mixed bundle** (int4 experts + an int8-kept
  embedding/LM head) instead of mislabeling it `int8` — it scans all weight kinds. The `.giw`
  format tag (`quantMode`) is untouched, so existing bundles still load. (Heads-up: this changes
  the `.giw-kv` warm-snapshot fingerprint for mixed bundles → one-time cold prefill on upgrade.)
- **wgpu-native's benign warnings silenced** — `gpu.New()` sets `LogLevelError`, so "No
  windowing system present / No config found" no longer spams stderr on headless GPU runs.

### Fixed
- **GGUF→`.giw` dropped `rope_parameters` for MLA/YaRN families.** A nil `json.RawMessage` config
  field marshals to the literal `null` (4 bytes), which on the `.giw` round-trip
  (`json.Marshal(Cfg)` → reload) re-fired an "is it present?" check on an absent field — so a
  GGUF DeepSeek bundle failed self-check with "rope_parameters: rope_theta must be >0". `,omitempty`
  on the optional Config RawMessage fields keeps nil truly absent (`TestConfig_giwRoundTrip_nilRawMessage`).

### Findings (no API change)
- **qwen3_5_moe numbers shifted slightly under the forward refactors — re-validated, still
  gate-backed.** The v0.8.0 §1 re-run at HEAD (vs the `e3eb033` baseline) moved its int8-vs-bf16
  Gate-2 from argmax 74/80, cosine_min 0.99466 → **66/80, 0.99333**. Benign: the mean barely
  moved (0.99837), and *every* argmax divergence is a proven near-tie (worst gap 0.0045 of
  range), so the forward is sound — the flips are coin-flips on tied tokens, amplified by the
  `forward_qwen35.go` refactors (MoE demand-paging / WeightMat migration / scratch-reuse). The
  bf16 Gate-2's enforced bar is **cosine_min ≥ 0.98 + all-near-tie**, both cleared; 0.99466 was
  the *achieved* number that run, not a floor (the 66/80 + 0.9943 figure is the *separate* Q8_0
  GGUF gate's relaxed bar). deepseek_v2/v3 re-ran clean to argmax 100% / cosine 0.999, confirming
  the re-validation discriminates.
- **Granite int8 resident is quality-limited and stays opt-in/greedy-only** — characterized as a
  *fundamental* cliff (not a bug): its 64-expert top-6 MoE router turns chaotic f32-reduction-order
  perturbations into discrete expert-selection flips. Proven precision-invariant (int8 ≈ f16 ≈
  W8A16) and NOT a GPU-kernel bug (the SSM kernels are bit-correct). Nemotron-H, having no router,
  does not hit this — which is why it's default-on. Full write-up: `docs/ssm-int8-quality.md`.
- **No "wgpu-native v29 decode penalty"** — measured ≈ cogentcore/v22 (gemv + per-dispatch record);
  the real binding blocker is the go-webgpu *goffi* (zero-CGO) Go-1.26 crash, not v29. Staying on
  `cogentcore/webgpu`. (`docs/completed/gpu-gowebgpu-migration-assessment.md`.)

## [v0.7.0] — 2026-06-15

### Added
- **Qwen2.5-VL — a second vision-language family (image→text, pure Go).** goinfer's
  vision path now generalizes beyond Gemma 3 / SigLIP. The whole pipeline is gated
  against HuggingFace: HF-exact preprocessing (smart-resize + a PIL-bicubic port +
  the spatial-merge patchify), the aikit Qwen2.5-VL ViT + patch merger (dynamic
  resolution), **m-RoPE** (3D temporal/height/width positions — `applyMRoPE` + a port
  of `get_rope_index`, prefill *and* decode), and the decoder image path (merged-
  feature injection, causal attention). `serve` accepts image requests for a
  Qwen2.5-VL `--model` (OpenAI + Anthropic), validated end-to-end on the real
  Qwen2.5-VL-3B. Text decode for every other model stays byte-identical (m-RoPE
  reduces to scalar RoPE when the three position components are equal). New API:
  `decoder.GenerateQwenVL`; `cmd/serve` family auto-detection + routing.
- **Compute-time multi-adapter LoRA (`serve --adapter <name>=<base>=<dir>`) — N
  fine-tunes on one resident base.** Instead of merging a LoRA into the weights (a
  full base copy per adapter), the low-rank `A`/`B` are applied in the forward
  (`Y = W·x + s·B(A·x)`), so N adapters of one base cost ≈ base + N small deltas — the
  multi-tenant footprint win. Each adapter is a served model that shares the base's
  resident weights but keeps its own KV sessions; requests route via the OpenAI
  `model` field. Merged `--lora` stays the faster single-fine-tune default. Safetensors
  base, dense gated-MLP archs; an active adapter takes the sequential prefill path.
- **`--quant int4mix`: per-tensor mixed precision (idea #5).** A calibration spike
  found the int4→int8 quality loss is concentrated in **attention** (promoting
  `attn_output` alone recovered >half the gap), while the **FFN bulk is int4-tolerant**
  — and attention is the *cheaper* tensors. So int4mix keeps attention (q/k/v/o) +
  embed/head at int8 and the FFN (gate/up/down/experts) at int4: **near-int8 quality
  below int8 RAM** (≈0.5–0.8× int8, model-dependent on the FFN ratio). It's a
  load-time policy keyed on llama.cpp tensor names (`matmulQuant`); the resident
  weights and `.giw` carry the resolved per-tensor int8/int4 kinds (the format already
  stores per-`weightMat` kind, so a mixed model round-trips). No new kernels, no format
  change, zero decode cost. GGUF load path only. `Model.Quant()` now reports the
  requested quant for direct loads so int4/int4mix/int8 don't collide in the KV
  fingerprint. Gated by `TestInt4MixMode`.
- **Per-model `serve` overrides — a heterogeneous model zoo.** `--model` now takes
  comma-separated per-model overrides of the server-global defaults:
  `--model big=moe.giw,stream,weight-cache=16,quant=int4 --model fast=small.giw`
  streams the big MoE while the small one stays resident — the case the old flat
  global config (the `// per-model overrides are a follow-on` TODO) couldn't serve.
  Keys: `quant,lora,kv,kv-quant,stream,weight-cache,embed-int4`; overrides are
  pointer-typed so "inherit the default" stays distinct from a real `""` (f32).
  Backward compatible — no comma suffix inherits the globals. Paths may not contain
  commas.
- **`decoder.Options.Validate()`** checks the stringly-typed knobs (`Quant`,
  `Backend`, `KVPrecision`, `KVQuant`) against their allowed values, so an invalid
  enum (e.g. `-kv-quant=int8` instead of `i8`) is a clear load-time error instead of
  a silent fall-through to the default. serve calls it once per resolved model.
- **`--embed-int4`: relax the int8 embed/head pin to int4 (idea #3, opt-in lossy).**
  In int4 mode the token-embedding / LM-head table is pinned to int8 because it's
  logit-critical; for a big-vocab small model that pinned table is the single largest
  resident tensor. `--embed-int4` (decoder `Options.EmbedInt4`) stores it at int4 too,
  halving it, for ~2.3 pts top-1 (a 1.5B Q4_K_M spike — ≈0 on frequent tokens, ~3 on
  rare). Default off keeps the bit-exact int8 pin. GGUF direct-load path only (not the
  `--stream-weights` `.giw` cache — prequant with the knob to bake it). The doc's
  stronger "row-blocking" variant (b) was spiked and shelved: the int4 damage is
  entirely on tail rows, which tiering keeps at int4, so it's dominated by full-int4.
- **`serve --stream-weights` now works on a plain `.gguf` (transparent `.giw` cache,
  idea #1 "D").** Streaming needs the read-only mmap that only `.giw` provides; rather
  than make users run `prequant` by hand, serve now transcodes a `.gguf` to a sidecar
  `<model>.<quant>.giw` once (streamed, ~model-size peak RAM — no OOM) and loads that,
  reusing it on later runs and rebuilding it if the `.gguf` changes. The one-time
  transcode is logged. No per-token cost (resident bytes stay the dequant-once
  int8/int4); it's the convenience floor of #1. The transcode core moved to
  `internal/prequant` (shared by `cmd/prequant` and serve).
- **Dense weight streaming (`serve --stream-weights` on a dense `.giw`) — run a
  model bigger than RAM.** The companion to MoE expert paging for dense models
  (Llama / Qwen2 / Qwen3 / Mistral): because the transformer layer loop is
  sequential and known in advance, a sliding-window pager prefetches the next
  layer's weights (`MADV_WILLNEED`) while the current layer computes — overlapping
  the fault — and releases the layer that slides out the back (`MADV_DONTNEED`).
  Resident weight RAM is bounded to **floor + window** (sized by `--weight-cache`)
  instead of the whole model, so a model too big for RAM still runs (floored by
  NVMe bandwidth). The floor is non-zero: only the per-layer projections stream;
  embed / final-norm / LM-head stay resident (multi-GB for big-vocab models — the
  complementary lever is sub-int8 embed/head). Bit-exact by the same read-only-re-fault property as expert
  paging — validated byte-identical over a decode with a 3-layer window evicting
  and re-faulting most layers every token. Same `--stream-weights` flag, which now
  picks expert paging for MoE and layer streaming for dense; no-op when the model
  fits the budget.
- **`.giw` now round-trips the `qwen3_5_moe` DeltaNet-hybrid family (format v2).**
  The prequant `.giw` serializer dropped the hybrid's per-layer `delta` (Gated
  DeltaNet) and `qattn` (gated-softmax) tensor sets, so a `.giw`-loaded 35B-A3B
  segfaulted on the first forward (nil delta). v2 appends a one-byte-per-layer
  hybrid tail carrying those f32 tensors; v1 blobs are rejected by the version
  guard and rebuilt from the GGUF (a `.giw` is a regenerable cache). This is what
  lets MoE expert demand-paging (below) actually run its headline 35B-A3B — now
  validated end-to-end: a 512 MB expert cache against 16 GB of experts evicted and
  re-faulted 5k+ in-use experts over a decode with byte-identical output.
- **Streaming `.giw` serialization (`prequant` no longer OOMs on big models).**
  `decoder.SerializeWeightsTo(io.Writer)` + `giw.WriteStream` write the bundle
  straight to disk with a running CRC and a seek-back length patch, so peak RAM is
  ~the resident weight size instead of 2×+ (resident + full blob + bundle copy). A
  35B int4 now prequantizes at ~20 GB peak instead of thrashing into swap; the
  streamed bytes are byte-identical to the in-memory path.
- **MoE expert demand-paging (`serve --stream-weights` + `--weight-cache <GB>`) —
  run a big MoE on less RAM.** A sparse MoE (e.g. Qwen3-A3B class) resides at tens
  of GB of experts but activates only K·L per token. With `--stream-weights`, a
  `.giw` MoE model keeps its experts in the (now mmap'd, idea-Inc-1) read-only
  mapping and pages them on demand: the router's top-k selection drives an LRU
  bounded by `--weight-cache` GB (0 = auto, ~½ available RAM), releasing the tail
  with `MADV_DONTNEED` and faulting misses with `MADV_WILLNEED`. **Bit-exact** —
  the mapping is read-only and file-backed, so an evicted-then-reused expert simply
  re-faults from disk (identical bytes); the cost is the cold-miss fault, ~+24 ms/
  token at a 16 GB budget on a measured 35B-A3B (≈2× RAM reduction; see the spike
  in `decoder/moepaging_spike_test.go`). Opt-in, CPU `.giw` MoE only; a no-op for
  non-MoE / non-`.giw` / sub-page-expert models. Page-granular eviction, so it
  caps RAM on Linux firmly and best-effort on other unixes.
- **`.giw` weights are now mmap'd (pageable residency).** The prequant `.giw` fast
  path already aliased its int8/int4 weights with no per-tensor copy, but read the
  bundle with `os.ReadFile` (heap, not pageable). It now maps the file read-only
  (`MAP_PRIVATE`), so the aliased weights are views into the OS page cache —
  faulted in lazily, evictable, and shared across processes mapping the same file.
  Bit-exact and lower load time; released by `Model.Close`. The substrate the
  expert paging above (and future weight streaming) builds on. Windows falls back
  to the prior heap read.
- **Tiered KV cache (`serve --kv-idle-demote`) — demote idle warm sessions RAM →
  NVMe.** `--kv-sessions` pins RAM for every warm conversation; tiered KV adds a
  policy over the existing `--session-dir` `.giw-kv` persistence so a small-RAM box
  can hold many intermittent chats. A session untouched for `--kv-idle-demote`
  (e.g. `10m`) is snapshotted to disk and its RAM freed by a background sweep;
  capacity evictions tier the coldest session to disk instead of discarding it; the
  next request whose prompt extends a demoted session faults it back transparently.
  The fault-back continuation is **byte-identical** to a cold prefill (exact
  `.giw-kv` restore). The on-disk tier is bounded by `--kv-demoted-max` (default 64)
  and is in-process scratch (the resident tier is what survives a restart). Off by
  default; needs `--session-dir` and `--kv-sessions > 0`. Pure serve-layer policy —
  no decoder changes.

### Changed
- **aikit `v1.7.3` → `v1.8.1`.** Adds the pure-Go Qwen2.5-VL vision tower
  (`vision.LoadQwenVisionEncoder` / `Forward` / `ForwardViT`) — RMSNorm ViT, windowed
  + full attention, 2D rotary, the spatial-merge patch merger — parity-gated against
  HuggingFace. Bumped in both the root and `gpu` modules.

### Fixed
- **darwin (Apple-silicon) build break.** The MoE-paging madvise helper called
  `syscall.Madvise` under `//go:build unix`, but darwin has no `syscall.Madvise`
  (it lives in `golang.org/x/sys/unix`), so the root module — and everything
  downstream — failed to compile on macOS. Split per-platform: Linux/BSD keep
  `syscall` + `MADV_DONTNEED` (firm RAM cap, unchanged); darwin uses `x/sys/unix`
  for the `MADV_WILLNEED` prefetch and no-ops eviction (no macOS syscall reclaims a
  read-only file-backed mapping, so the `--weight-cache` cap is best-effort on
  darwin — the OS reclaims the clean, re-faultable pages under memory pressure).
  Adds `golang.org/x/sys` as a direct root dependency. (CI now runs darwin/arm64
  jobs to catch this class of platform gap.)

## [v0.6.0] — 2026-06-13

### Added
- **GPU int8 KV cache (`--kv i8`, opt-in `-tags gpu`) — 4× vs f32, ~64k context on
  8 GB.** The full-residency decode path (dense Qwen2/Llama) gains an int8 KV cache
  alongside f32 (16k ctx) and f16 (32k): per-(position, KV-head) symmetric int8,
  written and read by on-device kernels (RoPE-store / V-store quantize per head;
  attention unpacks ×scale), so decode and prefill stay on the GPU. ~6.9 GiB peak for
  a 7B int4 model + 64k KV. Lossy but argmax-faithful (≥0.99 cosine vs the f32 cache).
  The f32 and f16 KV paths are unchanged. Selected by `serve --kv i8`.

### Changed
- **aikit dependency consolidated and bumped `v1.3.0` → `v1.7.3`.** Three surfaces
  goinfer had open-coded moved onto aikit's shared types — pure de-duplication, no
  behaviour change: (1) the SigLIP vision encoder now lives in `aikit/vision` (goinfer
  keeps only the Gemma projector + soft-token glue, as package `multimodal`); (2) the
  shape-checked safetensors weight reads collapse onto
  `embed.SafetensorsFile.TensorF32` / `TensorI32`; (3) the decoder's three-precision
  quantized-weight matrix (f32 / per-row int8 / group-wise int4) is now
  `linalg.WeightMat`, with goinfer retaining only its matmul backend-routing policy —
  the `.giw` zero-copy load is preserved via aikit's `WrapInt8` / `WrapInt4`. 1.7.3
  also makes `linalg.MatmulBT` M-invariant (a row computed alone is bit-identical to
  the same row inside a batch) and fixes an amd64-only AVX2 reduction bug on
  odd-length-`K` shapes.

### Fixed
- **`--backend webgpu` falls back to CPU when the GPU device fails to initialize,
  instead of panicking.** The webgpu backend factory returned a typed-nil
  `*webgpuBackend` on adapter/device failure, which auto-converts to a *non-nil*
  `Backend` interface — so `Model.withResidency` saw a "real" backend, type-asserted
  it, and dereferenced a nil receiver (`BuildResident` → nil mutex). The factory now
  returns a literal `nil` interface on error, so a headless box (or GPU exhaustion)
  cleanly uses the CPU path with a note, as intended. `-tags gpu` only.
- **Same-model speculative decoding is now bit-exact with plain greedy.** Dense decode
  computed attention with a scalar kernel that was not bit-identical to the batched
  kernel the speculative *verify* pass uses (cosine ≥0.99, not exact), so the target
  rejected ~11% of its own draft tokens (acceptance ~0.89) and the streamed output
  could drift from greedy. Decode now runs the same batched attention as
  prefill/verify, with f64 accumulation, so decode == prefill == verify exactly —
  speculative output is token-identical to greedy and acceptance is ~1.0. This also
  removes the decode↔prefill numerics seam for all dense models; combined with aikit
  1.7.3's M-invariant `MatmulBT` it holds across f32/int8/int4. (int4 greedy decode
  now tracks the higher-precision reference one token further as a side effect.)

### Added
- **Multimodal vision input (Gemma 3 VL) — image→text end to end, pure Go.** An
  image now flows through `vision` (preprocess → SigLIP encoder → projector) into
  the text decoder's embed-by-vector seam (`decoder.GenerateVL`), and the serve
  surface accepts it on **both** the OpenAI `/v1/chat/completions` (`image_url`
  content parts) and Anthropic `/v1/messages` (`image` blocks) APIs —
  **base64/data-URI only** (a remote URL is never fetched; SSRF guard). Start with
  `--vision <dir>` (auto-discovered when the `--model` dir is a Gemma 3 VL
  checkpoint). Image tokens (256/image) count in `usage`. `demo/agent` (the web UI)
  also gains image input: drop, paste, or pick an image and the agent answers it
  via the same path. Numerics are HF-parity-gated (encoder/projector/end-to-end
  goldens). Loading a real `google/gemma-3-4b-it` now works directly (sharded +
  prefixed VL safetensors, nested `vision_config`, and the Gemma3-text class
  defaults the minimal `text_config` omits). **Caveat (CPU):** the SigLIP prefill
  is heavy on CPU (~171 s/image at 896², 4096 patches) — correct but slow. The GPU
  encoder below is the fix.
- **Resident GPU SigLIP encoder (`-tags gpu`, opt-in) — ~9× faster image
  prefill.** `--backend webgpu` runs the whole vision tower on the GPU: the tower
  uploads once, the `[4096, hidden]` activation stays on-device through all 27
  layers (patch-embed → LayerNorm → int8 qkv → bidirectional attention → gelu-tanh
  MLP → residuals → final LN), and there is one readback — paying WebGPU's
  submit/sync cost ~27× instead of the ~162× a per-op offload would (a measured
  dead end). On an RTX 2070 SUPER: **gemma-3-4b-it image prefill 171 s → 18.8 s**,
  parity **cosine 1.000000** vs the CPU W8A8 encoder (0.999959 vs the HF golden).
  New WGSL kernels (batched LayerNorm, gelu-tanh, row softmax, bias/residual
  add, per-head gather/scatter) join the existing tiled W8A8 GEMM. The pure-Go
  default build is untouched (`vision.Encoder` delegates to the device only when a
  resident backend is attached). `demo/agent` (the web UI) gets it too via
  `--vision-backend webgpu` — dropped/pasted image captions go ~9× faster. The
  attention matmuls still use a naive f32 kernel — a tiled GEMM there is the next
  lever toward the ~8–12 s estimate (`docs/completed/task-gpu-vision-tower.md`).
- **SigLIP attention vectorized** — QKᵀ/scores·V moved onto the SIMD A·Bᵀ kernels
  (QKᵀ f64-accumulating for parity), >2× faster vision prefill (>400 s → ~190 s),
  bit-faithful (encoder golden cosine 1.0).

## [v0.5.0] — 2026-06-11

_A **minor bump** per SemVer: `constrain` schema validation carries a
user-visible behavior change (under Changed) — shipped alongside the Anthropic
Messages API (Claude Code can point at a pure-Go runtime), the f16 GPU KV cache,
the ~2.4× sparse-MoE / ~3.4× dense prefill speedups, and the now soak-verified
untrusted-input fuzzing hardening._

### Changed
- **`constrain` rejects unenforceable / unsatisfiable JSON Schemas at compile**
  instead of silently accepting them. Schemas that previously compiled but could
  never be enforced now return an error: a `required` entry naming a property
  absent from `properties`, an array with `maxItems` < `minItems`, and
  negative / non-integer array bounds. **Behavior change** — a caller that relied
  on the old silent-accept (and the non-conforming output it produced) now gets a
  compile error instead. (`3cb27e6`)
- **aikit `v1.1.1` → `v1.3.0`** — a hardened `embed.parseGGUF` (overflow-safe
  length checks, map/array pre-sizing capped to the remaining input, so a hostile
  GGUF header errors instead of panicking / OOM-ing one import down) and the
  scores·V attention vectorization (`v1.2.1`), plus `MatmulBTAcc64` — an
  f64-accumulating A·Bᵀ matmul (bit-identical to a sequential-order f64 reduction)
  that the MoE attention path needs (`v1.3.0`). Bumped in both the root and `gpu`
  modules. (`b77922c`)
- **MoE attention now runs through the f64-accumulating matmul** (decode AND
  prefill). It is more accurate than — and may differ at routing near-ties from —
  the prior f32/scalar path, but stays parity-gated against the HF bf16 oracle
  (Mellum2 logit/window parity unchanged). The discrete top-k router amplifies any
  attention reassociation, so the precision is load-bearing, not cosmetic.

### Added
- **Anthropic Messages API** (`POST /v1/messages`, `POST /v1/messages/count_tokens`)
  alongside the OpenAI surface — point **Claude Code** (or any tool that speaks
  `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN` + `ANTHROPIC_MODEL`) at a pure-Go
  single-binary runtime. The second de-facto-standard chat surface, served by the
  same edge-translation trick llama.cpp/Ollama/LM Studio use: the request is
  mapped into the existing internal path (system + turns + sampling + tools) and
  the result mapped back out — `drive`/`prepare` unchanged. Honors `system`
  (string or text-block array), content blocks (`text`, plus `tool_use`/
  `tool_result` conversation replay), `tools` (`input_schema`) and `tool_choice`
  (`auto`/`any`/`tool` — `any`/`tool` reuse the constrained-decoding path, so a
  malformed tool call is physically impossible), `stop_sequences`, and the named-
  event streaming SSE protocol (`message_start` → `content_block_*` →
  `message_delta` → `message_stop`, no `[DONE]`). Compatible-not-full-spec (the
  llama.cpp bar): image blocks 400; `thinking` / `cache_control` / `metadata`
  accepted and ignored (Claude Code sends `cache_control` on every request).
  Pure stdlib `net/http`, no new deps. (`d0b0f66`)
- **`demo/agent`: a fully-local stdlib RAG coding agent** over goinfer + the
  `ken` MCP retrieval server — a CLI and a single-binary web UI, kept in its own
  module so its MCP dependency stays out of the goinfer root graph. (`36eae14`)
- **f16 GPU KV cache** (`--kv f16`, opt-in; default `f32` stays bit-exact) — halves
  per-token KV bytes on the full-residency path, unlocking **32k context for a
  7B-int4 on an 8 GB card** (32k f16 fits in the same VRAM as 16k f32 — measured
  6912 vs 6926 MiB on an RTX 2070 SUPER). Manual WGSL f16 via the core
  `pack2x16float`/`unpack2x16float` builtins (no `shader-f16` device feature, so the
  CI software adapter still compiles). Decode parity vs an f32 cache: argmax
  preserved, full-logit cosine ≥0.998 over an 8000-key context. (`138d5e0`,
  `b40d8dd`)
- **Chunked-parallel Gated DeltaNet scan kernel** (`deltanet_chunked.go`) — the
  reformulation the `qwen3_5_moe` perf rewrite needs, unrolling the gated
  delta-rule recurrence over a chunk into the matmul-friendly form. Proven
  algebraically equivalent to the sequential recurrence over random
  inputs/chunk sizes (`TestGatedDeltaNet_chunkedMatchesSequential`; self-contained,
  no checkpoint/torch). Not yet on the hot path — the forward is still
  single-token streaming — so it's a zero-regression-risk reference. (`750b4ac`)

### Security
- **Hostile model files / request bodies now error, never panic.** A fuzzing pass
  over the untrusted-input surface (Go native fuzzing, CI-enforced via committed
  seed corpora) found and fixed five panic/OOM vectors, each turned into a typed
  error with a regression test:
  - GGUF: a metadata `block_count` ≥ 2³¹ overflowed `int` to a negative
    `NumLayers` → `make([]LayerWeights, …)` panic. (`9cdf98d`)
  - `.giw` bundle: a near-`maxint64` v2 length overflowed the bound check in
    `cur.take` → slice-bounds panic. (`92f0d83`)
  - `tokenizer.json`: a hostile token id overflowed / OOM'd / negative-indexed the
    `idToPiece` allocation. (`8e0b8bd`)
  - GPTQ/AWQ: dims not a multiple of 8 slipped past the integer-division shape
    check → dequant indexed out of bounds. (`aebbd45`)
  - Serialized `.giw` weights: a corrupt blob could drive a multi-GB allocation;
    the layer/expert count gates were tightened to sane bounds. (`c6b5ff2`)
  Fuzz targets now cover `constrain`, the GGUF / serialized-weights / GPTQ-AWQ
  loaders, the `.giw` frame, `tokenizer.json`, and the serve request shapers, and a
  `-race` serve soak/chaos test exercises multi-model + admin + sessions under
  concurrency (zero goroutine leaks, byte-identical warm-KV restore). The GGUF
  interpretation fuzzer was re-enabled after the aikit hardening landed (`e3bc98d`).

### Performance
- **~3.4× prompt prefill** — vectorized the prefill attention (QKᵀ + scores·V)
  onto the SIMD path. (`7fa82c2`)
- **~1.7× Gemma 4 prefill** — the same treatment for gemma4 attention. (`88b7aaa`)
- `qwen3_5_moe`: softmax attention reuses the cache scratch for scores
  (`4fcc069`), and its M=1 projections route through the SIMD A·Bᵀ kernel
  (`443ab7a`).
- **~2.4× sparse-MoE prompt prefill** (Mellum2 12B-A2.5B: 3.36 → 8.11 tok/s at a
  1024-token context). `canBatchN` now admits standard sparse-MoE (Mellum / Mixtral),
  so their prefill batches the attention onto the SIMD A·Bᵀ kernel like the dense
  families — a CPU profile put the scalar per-token attention at ~83% of MoE prefill,
  the expert matmuls only ~17% (those stay per-token: the router picks different
  experts per row). The batched attention uses the f64-accumulating `MatmulBTAcc64`
  and decode is routed through the same kernel, so the result is **bit-identical to
  the sequential forward** (the discrete router won't tolerate an f32 matmul's ~1e-6
  reassociation). The qwen3_5_moe DeltaNet hybrid and Gemma 4 keep their own forwards.

## [v0.4.0] — 2026-06-09

### Added
- **GPU full-residency decode (W4A8 int4) — run bigger models pure-GPU.** Real
  int4 `.giw` models now decode entirely on the GPU through `decoder.Generate` on
  the `webgpu` backend (dense Qwen2/Llama): the full-token forward is the resident
  DecodeRunner, not the per-matmul staged path. The win is **footprint, not a
  speed record** — int4 halves resident weights, so a **7B int4 fits and decodes
  at ~51 tok/s on an 8 GB card** (the model class that does NOT fit at int8), at
  **~71% of llama.cpp-CUDA (q4) at equal 4-bit quant** (51.7 vs 72.8 tok/s; greedy
  output matches the CPU decode bit-for-bit on the first tokens). int8 residency
  peaks ~89.7 tok/s on the 1.5B (3.5× the staged hybrid; **61% of Ollama-q8** at
  equal int8 quant, 89.7 vs 147). *(Peer figures as measured for v0.5.0, 2026-06,
  on the WebGPU backend vs then-current llama.cpp / Ollama; these are not current —
  the cgo-free CUDA backend + the Ollama v0.32.5 re-anchor in `docs/benchmarks.md`
  §B2 supersede them.)* v1 limits: **stateless `Generate` only**
  (`Session`/prefix-reuse/`GenerateSpeculative` fall back to the staged path),
  **16k context cap** (f32 KV), **eligible archs only** (dense Qwen2/Llama;
  MoE/Gemma/hybrid → staged). See `docs/completed/gpu-assessment.md` §0.0 + the §1 decision
  matrix. (The `.giw` bundle's weights length is now u64 — v2 — so int4 models
  past 4 GiB, i.e. the 7B+ class, serialize without truncation; v1 bundles still
  load.)
- **cmd/serve: multi-model + admin + Responses API.** `--model` is now repeatable
  as `name=path` to serve a model zoo from one process; requests route on the
  OpenAI `model` field (exact match, or the sole model for single-model compat),
  unknown → an OpenAI-shaped 404, and `/v1/models` lists all. Each model has its
  own mutex (distinct models run in parallel) and warm-KV dir
  (`--session-dir/<fp>/`). **Admin API** (gated behind `--allow-admin`, default
  off — RCE-adjacent): `POST /admin/models/{load,unload}`, with unload refusing a
  busy model (409) and snapshotting its warm KV. **`/v1/responses`** (OpenAI
  Responses API): `input`/`instructions`/`text.format`(→constrain)/`tools`,
  streaming event shapes, and `store`/`previous_response_id` (an in-memory ring
  that rides the per-model sessionLRU for warm KV). **Backpressure**: a bounded
  per-model queue (`--max-queue`, default 8) returns 429 + Retry-After when full
  (single decode worker per model; not continuous batching). Internally the
  generative half is a `loadedModel` registry. Pure stdlib `net/http`, no deps.
- **Qwen3.5/3.6-MoE (`qwen3_5_moe`)** — the hybrid linear/softmax-attention MoE.
  Most layers are **Gated DeltaNet** (linear attention with a recurrent matrix
  state — short causal conv + gated delta rule + gated RMSNorm, its own forward
  primitive), the rest gated softmax attention (double-width q_proj → query‖gate,
  QK-norm, partial RoPE, output gate), over a 256-expert + shared MoE on every
  layer. A **hybrid cache** holds KV for the softmax layers + a fixed-size
  `deltaState` per linear layer; prefix-reuse / speculative fall back for the
  hybrid (recurrent state isn't position-truncatable). Loads from safetensors,
  bit-exact vs the HF oracle: the DeltaNet primitive op-for-op (cosine 1.0,
  `deltanet_test.go`) and the full model argmax + cosine 1.0
  (`qwen35_forward_test.go`). **Loads from both safetensors and GGUF** — the
  `qwen3_5_moe` loader reverses llama.cpp's fused/stacked transform back to the
  per-expert layout — with **real-checkpoint int8 parity on the 35B-A3B** (Gate 2:
  argmax **74/80**, sample cosine **0.99466** vs the banked HF bf16 golden), and the
  GGUF path proven by weight-diff against the safetensors load. **Honest scope:**
  this is the **text decoder of the Qwen3-VL 35B-A3B** model (the language tower),
  and the hybrid arch runs the **staged path — not GPU residency**. Parity-first f32
  forward. See `docs/completed/qwen3_5_moe.md`.
- **Mellum2 chat template** — `chat.Mellum2()` (a named ChatML alias) + a `Detect`
  fingerprint (its distinctive `normalize_content` macro) so JetBrains Mellum2 is
  identified as `mellum2` by `cmd/serve` / `demo/chat` rather than falling through
  to generic ChatML. Its template is ChatML byte-for-byte (`<|im_start|>`/
  `<|im_end|>` turns, stop `<|im_end|>` = EOS id 28, Hermes `<tool_call>` tools),
  verified against HF `apply_chat_template` (`testdata/chat_goldens/mellum2.json`:
  system+user, multi-turn, no-system) — the same byte-exact gate as the other five
  families. Tools ride the existing ChatML Hermes `RenderTools`/`ParseToolCalls`.

### Changed
- **Mellum2 parity-gated** — Mellum2 is no longer the README family list's parity
  exception. `TestMellum2_logitParity` pins the forward (MoE 64/top-8, 3:1
  sliding/full interleave, YaRN-on-full RoPE, QK-norm) against the HF bf16 oracle
  on a chat-templated prompt: argmax exact (`Paris`), sample-256 cosine **0.99955**
  (int8int8 vs bf16). The sliding-window EVICTION path — untested when validation
  stayed under the 1024 window — now has a model-free unit proof
  (`TestMellum2_slidingWindowEviction`: a sliding layer's output is invariant to an
  out-of-window key, a full layer's isn't) plus a real-checkpoint past-window point
  (`TestMellum2_windowParity`: 1441-token prompt, cosine **0.99636**).
- **CPU int4 decode is now usable** — the `decoder.Generate` int4 path moved onto
  aikit v1.1.1's `MatmulBTW4A8` (int4×int8 integer decode) from the f32-activation
  `MatmulBTQ4`, which was dequant-bound at M=1. CPU int4 goes from **~20–45× slower
  than int8 to ~1.4–1.9× int8** (arm64 + amd64), so int4 is now a real CPU
  footprint option, not only a GPU one.
- **aikit → v1.1.1** — adds the `MatmulBTW4A8` CPU int4 kernel above (the
  `embed`/`linalg` deps; both modules track it).

## [v0.3.0] — 2026-06-07

### Added
- **Embeddings endpoint** — `cmd/serve` serves OpenAI `/v1/embeddings` from an
  `--embed-model` CodeRankEmbed encoder (`--embed-quant f32|q8`), alongside or
  instead of the generative `--model`; endpoints register for whatever loaded.
  Honors `input` (string|array), `encoding_format` (`float`|`base64`), and
  `dimensions` (truncate + renormalize); vectors are L2-normalized. An optional
  `input_type` (`query`|`document`, default document — the Cohere/Voyage
  convention) selects the encoder's asymmetric query instruction prefix.
  `usage.prompt_tokens` is counted via the encoder's tokenizer; the encoder is
  goroutine-safe, so embeddings serve without the decoder's lock. Rides aikit
  v1.0.0's frozen `encoder` API (`Encode`/`EncodeBatch`/`HiddenDim`).
- **Prompt-prefix KV caching / cross-call session reuse** — `decoder.Session`
  pairs a KV cache with the tokens materialized in it and reuses the KV of the
  longest token prefix a new prompt shares, prefilling only the divergent suffix
  (exact — bit-identical to a cold prefill). `cmd/serve` layers a session LRU
  (`--kv-sessions`, default 4; 0 disables) so a continuing chat — or an agent
  loop with a fixed system prompt + tool specs — skips re-encoding the whole
  history; `--session-dir` persists warm sessions to CRC+identity-guarded
  `.giw-kv` snapshots and restores them across restarts. Fixes
  `KVCache.TruncateTo` to derive each layer's stride from what it holds, so it is
  correct on Gemma 4's per-layer KV widths and KV-shared tail layers. Reuse
  parity is gated id-for-id vs a cold prefill (Qwen 2.5 + Gemma 4 E2B).
- **LoRA adapter loading** — `decoder.Options.LoRA` merges a PEFT adapter
  (`adapter_config.json` + `adapter_model.safetensors`) into the base weights at
  load: W′ = W + (α/r)·B·A (α/√r under rslora), applied to the f32 weight *before*
  quantization, so a merged model costs nothing extra at decode. Targets the
  per-layer attention/MLP projections; an unsupported target (e.g. `embed_tokens`)
  or a GGUF base is a loud error. `demo/chat` and `cmd/serve` gain `--lora`.
- **Tool calling** — composes chat templates + JSON-Schema constraint + a
  per-family parser (parse against the model's template, not a naive JSON scan).
  `chat.Template.RenderTools` declares tools in each family's syntax and
  `ParseToolCalls` recovers structured calls; supported: ChatML/Qwen (Hermes
  `<tool_call>`), Mistral (`[TOOL_CALLS]`), Llama-3 (bare `{name,parameters}`),
  and Gemma 4's bespoke `<|tool_call>` micro-language (incl. its declaration
  format, byte-exact). `constrain.ToolCallGrammar` constrains a call to a tool's
  schema (the family wrapper around `{"name":const,…:<args schema>}`). `cmd/serve`
  honors OpenAI `tools` / `tool_choice`: renders declarations, constrains the call
  when unambiguous (one tool or a forced function — Gemma 4 is parse-only, no
  logit constraint), and returns `tool_calls` with `finish_reason:"tool_calls"`.
  Tested: per-family parse + round-trip, the tool-grammar property (every
  constrained generation is a valid, schema-conforming call), and a server
  integration call (Qwen → `get_weather(...)`).
- **OpenAI-compatible HTTP server** (`cmd/serve`) — pure stdlib `net/http`, no
  deps. `/v1/chat/completions`, `/v1/completions`, `/v1/models`; streaming via
  SSE; the sampling knobs (temperature/top_p/top_k/seed/frequency_penalty/
  presence_penalty/stop/logprobs) map onto goinfer's sampler; and
  **`response_format`** (`json_object` / `json_schema`) rides the constrain
  grammar for output the model cannot violate. Chat templates auto-detected per
  model (the `chat` package). Point Open WebUI / LangChain / the OpenAI SDKs at
  `http://host:8080/v1`. (Its own release; depends on the chat-template,
  sampling, and JSON-Schema work above.)
- **K-quant coverage confirmed: Q6_K and Q4_K_S** now have dedicated logit-parity
  tests (TinyLlama, same harness as the other GGUF quant tests), alongside the
  existing Q2_K/Q3_K_M/Q4_K_M/Q5_K_M. The dequant paths (via `aikit/embed`) were
  already present — most HF repos ship Q5_K_M/Q6_K next to Q4_K_M and goinfer
  loads them all; these tests pin per-quant parity (argmax exact; cosine-floored).
- **JSON Schema constrained decoding** (the v0.2 flagship) — `constrain.JSONSchema`
  compiles a JSON Schema into the existing incremental byte-level `Grammar`, so the
  streaming logit masker drives it unchanged: the model **physically cannot** emit
  non-conforming JSON (invalid tokens are −∞, i.e. unreachable). Supported subset:
  objects (required + optional, `additionalProperties:false`), arrays
  (`items`/`minItems`/`maxItems`), `string`/`number`/`integer`/`boolean`/`null`,
  `enum`/`const`, arbitrary nesting; unsupported keywords are a loud compile error.
  **`constrain.GrammarFromStruct(v)`** derives the schema from a Go struct's json
  tags — "a struct the model cannot violate": constrain → `json.Unmarshal` always
  succeeds. `demo/chat --schema <file.json>` constrains the demo. A property-based
  test asserts every constrained generation validates against its schema; the
  unconstrained path is untouched (purely additive).
- **`chat` package** — chat templating as a library feature (no Jinja engine).
  `chat.Detect(meta)` fingerprints the GGUF/HF `tokenizer.chat_template` string
  (falling back to a vocab-marker heuristic for bare checkpoints) and returns a
  `Template`; `Template.Render(system, turns)` produces the exact prompt string
  and `Template.Stops()` the turn-stop markers. Native Go renderers for **Gemma 3,
  Gemma 4, ChatML (Qwen), Llama-3, and Mistral**, each **byte-exact against HF
  `apply_chat_template`** (golden fixtures in `testdata/chat_goldens`). An
  unrecognized template is an explicit `ErrUnknownTemplate` (caller falls back to
  raw completion). New tokenizer accessors `ChatTemplate()`, `Has()`, `TokenID()`.
- **Sampling completeness** in `SamplingParams` / `Sampler` — the standard
  controls a llama.cpp/Ollama/vLLM user expects:
  - **min-p** (`MinP`) — keep tokens with prob ≥ min-p·max-prob (a relative
    floor), composable with top-k/top-p.
  - **repetition controls** — llama.cpp-style `RepeatPenalty` (scales repeated
    tokens' logits) plus OpenAI-style `PresencePenalty` and `FrequencyPenalty`,
    over a `RepeatLastN` window (the prompt is seeded so it counts). `Generate`
    wires the history automatically.
  - **`LogitBias`** — per-token logit offsets (force or ban specific tokens).
  - **logprobs out** — `Sampler.SampleWithInfo` and `SamplingParams.Logprobs` /
    `TopLogprobs` report the chosen token's log-probability and the top
    alternatives; `Generation.Logprobs` collects them per emitted token.
  - `Seed` (already present) gives reproducible draws.
  `Sample(logits)` and the greedy parity path are unchanged. `demo/chat` gains
  `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`,
  `--repeat-last-n`.

### Changed
- Depends on **aikit v1.0.0** (was v0.5.2): its now-frozen Hard tier covers the
  embedding encoder behind `/v1/embeddings`. The `goinfer/gpu` submodule is
  bumped to match, so both modules ship against the same published aikit.
- `cmd/serve` `--model` is now optional when `--embed-model` is given (and vice
  versa); at least one is required. The single-model flag set moved to a config
  struct as the server grew a generative and an embedding half.
- `demo/chat` and `demo/gemma-web` now render prompts via the `chat` package
  (was duplicated per-demo). The Gemma 4 demo render matches HF exactly,
  including the `<|channel>thought` scaffold (so the model may emit reasoning).

### Removed
- `tokenizer.ChatStyle` (enum + method, shipped in v0.2.0) — superseded by
  `chat.Detect`, whose fallback subsumes the old vocab-marker heuristic.

## [v0.2.0] — 2026-06-06

### Added
- **Gemma 4 support** (HF `model_type` `gemma4_unified_text`; GGUF arch
  `gemma4`) — the **E2B** and **E4B** "E-models" plus the **12B dense**, all
  parity-gated against the HF bf16 oracle. Gemma 4 is a meaningfully new
  architecture on top of the Gemma 3 stack, driven entirely through the
  `Architecture` descriptor:
  - per-layer **head_dim** (256 local / 512 global) and per-layer **KV-head
    count**, scale-less **v-norm**, **proportional (partial-rotary) RoPE** on the
    global layers, dual-base RoPE, and the final-logit softcap (30);
  - the E-model additions — **Per-Layer Embeddings (PLE)** branch, **cross-layer
    KV sharing**, variable per-layer **FFN width**, and a per-layer output
    scalar (no AltUp/Laurel — those are Gemma 3n);
  - the 12B's **`attention_k_eq_v`** (V reuses K's projection on the global
    layers).

  Greedy generation is coherent ("Paris"). Gates: `TestGemma4_logitParity`
  (E2B, sample-256 cosine **0.99938** vs HF bf16) and `TestGemma4_12B_logitParity`
  (12B, argmax exact + cosine **0.990**). Out of scope: the 26B-A4B MoE and 31B
  multimodal vision towers (text-only runtime).
- **Gemma 4 chat template** in the tokenizer + `demo/chat` — Gemma 4 replaced
  Gemma 3's `<start_of_turn>`/`<end_of_turn>` with new `<|turn>`/`<turn|>`
  markers. `Tokenizer.ChatStyle` now detects them (`ChatStyleGemma4`), the GGUF
  loader resolves the turn-stop token, and the demo renders the right template
  so replies are clean and stop correctly.

## [v0.1.3] — 2026-06-05

### Added
- **`decoder.LoadGGUFBytes`** / **`tokenizer.LoadGGUFBytes`** — load a GGUF model
  and its tokenizer from an in-memory `[]byte`, touching no filesystem. The
  shared GGUF build core is reused by the path-based `Load` / `LoadGGUF` (both
  unchanged); EOS ids resolve from the GGUF's own metadata.
- **`decoder.SerializeWeights` / `LoadSerializedWeights`** + `Model.Weights()` /
  `Model.Quant()` / `NewModel` — a versioned binary format (`.giw`: magic +
  version + config + quant guard + CRC, lazy fallback like ken's index) for an
  already-quantized weight bundle. On load the big int8/int4 arrays are **aliased
  zero-copy** out of the blob (float scales are copied for alignment), so a
  prequant build skips dequant+requant *and* the resident-weight heap copy.
- **`cmd/prequant`** — build-time generator: turns a GGUF into a `.giw` bundle
  (serialized int8 weights + a metadata-only GGUF carrying the tokenizer).
- **`decoder.GenerateSpeculative`** + **`demo/chat --draft <gguf>`** — greedy
  speculative decoding: a small draft model proposes K tokens, the target
  verifies them in one batched pass (`forwardN`), keeping the matching prefix.
  Output is **token-identical to plain target greedy** (gated by
  `TestSpeculativeGreedyParity`); `cache.TruncateTo` does the KV rollback. On the
  pure-Go CPU int8 kernel it's ~break-even (decode is ~half compute, which
  doesn't amortize at M=K), so it's a forward-looking / bandwidth-bound-backend
  feature — correct and exact, not a CPU speedup.
- **`decoder.SetDecodeParallelThreshold`** / `DefaultDecodeParallelThreshold` —
  goinfer-owned tuning of aikit's matmul parallelism crossover for batch=1
  decode (the demo sets it; aikit's library default stays conservative).

### Changed
- **Faster decode (~48 → ~70 tok/s on the 0.5B, +42%; ~36 on the 1.5B; M-series
  CPU)** via aikit v0.5.x: a per-stream `Workspace` makes steady-state decode
  **zero-alloc** (4660 → 19 allocs/op), q/k/v and gate/up run as **batched**
  matmuls, and a decode-tuned parallelism threshold parallelizes the per-token
  weight matmuls. Numerics bit-identical (`TestDecodeParity`).
- **Batched prompt prefill** — the prompt now runs through one `M=len(prompt)`
  pass instead of sequential single-token forwards, **~1.9–2.9× faster
  time-to-first-token** on the 1.5B (e.g. ~2.7 s → ~1.3 s for an 80-token
  prompt). Seed token bit-identical.
- Requires **aikit ≥ v0.5.2** (the `Workspace` / batched / `Into` W8A8 matmul API
  and the column-blocked W8A8 kernel that reuses weights across M>1 rows).
- `demo/chat` (embed build) loads the baked-in model **from memory by default** —
  no temp file, so the single-file binary runs on a read-only / `FROM scratch`
  filesystem. `--model-tmp` / `GOINFER_MODEL_TMP=1` opts back into a temp-file +
  mmap load (lower peak RAM for large models; tmpfs caveat documented). Load
  progress prints to stderr.
- `demo/chat` gains a **`-tags prequant`** build (now `build-embed.sh`'s default)
  that embeds a `.giw` bundle and maps the int8 weights from the binary image.
  Measured on the 0.5B (Qwen2.5-Coder, M-series CPU): cold start **2.3 s → 0.48 s**
  and resident heap (`phys_footprint`) **772 MB → 78 MB**. The win scales with
  model size — a 4B int8 model no longer needs a ~5 GB weight heap per launch.
  Quant is fixed at bundle-build time; the runtime `--quant` flag and the GGUF
  fallback apply only to the `--model <gguf>` path.
- The embed build now bakes the GGUF **uncompressed** (dropping zstd — q4 weights
  are high-entropy, so it shaved only ~3% while costing inflate time + a
  full-size heap buffer). Removes the `klauspost/compress` dependency; the
  default module graph is back to `aikit` + `x/text`.
- `demo/chat` now ships in **two size tiers** built from the same program:
  Qwen2.5-Coder **0.5B** (~617 MB, ~57 tok/s — the headline) and **1.5B**
  (~1.7 GB, ~26 tok/s — bigger, smarter, still one file). `build-embed.sh --name`
  parameterizes the output basename so the tiers build side by side without
  clobbering. Prequant keeps the 1.5B's resident heap at ~87 MB (≈ the 0.5B), and
  the 1.5B binary stays under GitHub's 2 GiB asset cap.

## [v0.1.2] — 2026-06-04

### Added
- **`demo/chat`** — "an entire LLM in one file": an interactive REPL with a
  zstd-`//go:embed`-ed Qwen2.5-Coder-0.5B-Instruct model baked into a static,
  no-cgo, cross-compiled binary (macOS / Linux / Windows × amd64/arm64).
  Defaults to the fast int8×int8 (W8A8) kernel; ships live prompt-tuning
  slash-commands and canned `/demo` prompts.

### Changed
- Requires `aikit ≥ v0.4.1`, which platform-guards the embed loader's mmap so the
  decoder (and the demo binary) cross-compiles to `windows/amd64`.

## [v0.1.1] — 2026-06-04

### Added
- **`decoder`** — generic decoder-only forward pass with HuggingFace logit
  parity: Gemma 3, Qwen 2.5/3, Llama 2/3, Mistral, Mixtral, GPT-2, Mellum.
  Loads safetensors (single or sharded), GGUF, GPTQ, and AWQ checkpoints;
  f32/bf16/f16 plus int8 (weight-only and W8A8) and group-wise int4
  quantization; KV-cache; the standard samplers; and a pluggable matmul
  `Backend` (default pure-Go SIMD).
- **`tokenizer`** — byte-level BPE and SentencePiece byte-fallback tokenizers
  for the decoder LLMs, from `tokenizer.json` or a bare `.gguf`, id-exact
  against HuggingFace.
- **`constrain`** — constrained / structured decoding via a logit mask that
  forces output to satisfy a grammar; ships a streaming JSON grammar.
- **`gpu`** (opt-in submodule, `-tags gpu`) — WebGPU compute backend
  (Metal / Vulkan / DX12) that registers a resident-weight matmul into both
  the goinfer `decoder` and the aikit `encoder`. The cgo
  `github.com/cogentcore/webgpu` dependency is confined to this submodule;
  the default goinfer build is pure Go, no cgo.
- `demo/gemma` and `demo/gemma-web` — CLI and HTTP examples wiring tokenizer +
  decoder with optional sampling and JSON-constrained output.

### Notes
- goinfer is extracted from [`aikit`](https://github.com/townsendmerino/aikit)'s
  `decoder` / `tokenizer` / `constrain` packages so the LLM runtime can release
  on its own cadence, independent of aikit's stable retrieval core. It depends
  inward on `aikit/embed` + `aikit/linalg` (≥ v0.4.0, which promoted `linalg`
  to public and gave `encoder` a pluggable GPU `Backend`). The split is tracked
  in `aikit/docs/aikit-module-split-plan.md`. Pre-extraction history for these
  packages lives in the aikit repository.
