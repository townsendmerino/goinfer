# Model interpretability instrumentation plan

> **Status: Stage 0 (`MI-0a`, `74710a2a5`) and `Gate 0` (`MI-0b`, 2026-12-23) complete; Stage 1 (`MI-1`) active; Stage 2 and Stage 3 parked per `Gate 0`.**
> Current confidence and hidden-state capabilities are owned by [`use-from-go.md`](use-from-go.md), [`server.md`](server.md), and
> [`ARCHITECTURE.md`](ARCHITECTURE.md). Every seam here preserves goinfer's standing contract: **zero added
> unarmed allocations, unchanged GPU fast-path kernel dispatch census, zero added resident bytes, and bit-identical
> output (both unarmed and for read-only taps)**, verified structurally by Tier-0 tests rather than timing claims.

---

## TL;DR — Possible user-facing features

goinfer already reports **per-field output confidence** (`constrain/confidence.go:Masker.FieldConfidence` and
`internal/decide/decide.go:Request`) on OpenAI JSON Schema requests, measuring how sharply the final logits favored a
grammar-legal scalar option. Today, however, `goinfer_confidence` is refused when tools are present and absent on
`/v1/messages`, and logit confidence alone cannot explain *why* an option won or catch **high-confidence mistakes**
(`0.90+`) driven by spurious context cues or pretrained priors.

Opening targeted, opt-in instrumentation across goinfer's grammar engine, GPU post-layer capture seams, and CPU walker
enables six user-facing capabilities, sequenced behind an **offline replay stop/park gate (`Gate 0`)**:

| # | User feature | What the user gets | Go library & CLI / HTTP surface | Runs on resident GPU? | Stage |
|---|---|---|---|---|---|
| **1** | **Tool-Vote & Argument Confidence** *(grammar-constrained tool calls)* | Exact probability distribution over offered tool names (`edit: 0.44, read: 0.41`), grammar-level `exclude_tool_calls`, and enum/boolean/integer tool arguments | `constrain`: `Masker.ToolVotes`, `ExcludeToolCalls`; `infer`: `Model.ConstrainedToolVotes`; `/v1/messages` `"goinfer_interp"` | **Yes, immediately** (host logit readout at deciding tokens; all 72 families) | **Stage 0 / 1** |
| **2** | **Layer Logit Lens & Sublayer Attribution** *(candidate localizer)* | Per-layer trajectory ($\langle \text{FinalNorm}(h_l), W_U[a] - W_U[b] \rangle$) on GPU/CPU plus CPU per-head/MLP Direct Logit Attribution over $2\dots 16$ competing tokens | `decoder`: `Model.PromptLogitLens`, `Model.AttributeStep`; `/v1/messages` `"goinfer_interp"` `block_salience` & `top_spans` | **Layer-level & full-attn salience: Yes** (`SetBatchedCapture` + Q/K projection); **per-head/neuron DLA: CPU or offline replay** | **Stage 0 / 1** |
| **3** | **Span Knockout & Counterfactual Replay** *(causal verification)* | Masks a prompt key span `[tokLo, tokHi)` or mutes a head/neuron/expert from a cloned KV + recurrent state to test whether the decision flips without re-prefilling from scratch | `decoder/interp/`: `AblationSpec{MaskKeySpans: ...}`; `Model.ReplayCounterfactual` | **CPU + GPU post-layer / KV-slot replay** (declines uncheckpointed recurrent states) | **Stage 0** |
| **4** | **Sparse Neuron, Attention & MoE Router Taps** | Top-$K$ post-activation MLP neuron spikes, per-head attention top-$M$ positions + entropy (on full-attention layers), and per-cache MoE router top-$k$ boundary margins | `decoder/interp/`: `TraceSpec`; `Model.ForwardTrace` | **CPU walker + offline replay** | **Stage 0** |
| **5** | **Chain-Preserving GPU Cognitive Probes** *(parked at Gate 0)* | Evaluates digest- and quant-pinned mid-layer linear probes into an on-device ring buffer read once at turn end, preserving `GreedyChain` / `SampleChain` | `decoder.Options.ProbeBundle`; `goinfer-serve --probes` | **Yes** (CUDA, Metal, CPU) | **Stage 2 (Parked)** |
| **6** | **Prefix-Safe Ephemeral Steering** *(parked at Gate 0)* | Applies server-registered named steering/erasure vectors on decode tokens only (`--allow-interventions`), excluding steered rows from unsteered KV prefix reuse | `decoder`: `SamplingParams.Interventions`; `/v1/messages` named `interventions` | **Yes** (CUDA, Metal, CPU) | **Stage 2 (Parked)** |

---

## 1. Architectural constraints and review-driven invariants

1. **Structural proof of zero unarmed cost (not timing assertions).**
   - Unarmed `Forward` and `Generate` must pass four Tier-0 structural checks: (a) `0` extra heap allocations
     (`testing.AllocsPerRun`), (b) identical GPU fast-path selection and kernel-launch census in
     `decoder/generate_run.go:genRun.chooseFastPaths`, (c) `0` extra host or device bytes reserved in
     `internal/runtime/memprice/` and `decoder/memgate_testhooks.go`, and (d) `math.Float32bits` output identity.
   - **Armed read-only taps must also preserve bit-identity:** Enabling `TraceSpec` must never alter output tokens or
     logits (`ArmedLogits == UnarmedLogits` bit-for-bit, verified across multi-worker `AttendBatchedHeadsKV` shapes).
2. **Hybrid recurrent architectures (`qwen3_5_moe`, DeltaNet, Mamba-2, KDA) are first-class constraints.**
   - On hybrid models such as `Qwen3.6-35B-A3B` (`qwen3_5_moe`), three of every four layers are recurrent Gated DeltaNet
     mixers with no attention matrix and non-truncatable recurrent state.
   - Attention-weight summaries (`TopAttn`, `block_salience`) explicitly report `attn_layers_covered` (the 1/4
     full-attention retrieval layers) rather than implying whole-network coverage, and return empty on pure-recurrent
     models.
   - Single-step counterfactual replay copies recurrent state explicitly (`cpuengine.CopyDeltaStates` on CPU, as in
     `decoder/prefix_share.go:KVCache.copyStateFrom`; `SaveRecurrentCheckpoint` / `RestoreRecurrentCheckpoint` on
     resident GPUs when `RecurrentCheckpointBytes() > 0`) and returns a typed decline error on architectures without
     state cloning.
   - Sublayer additive capture (`TraceSpec.Sublayers`) explicitly declines `OpQwen4`, `SenseNovaMHC`, and layers carrying
     `SlotFinal` norms (`internal/runtime/program/methods.go:Program.SubCaptureUncovered`), while covering Pre-2,
     Sandwich-4, parallel `Res.Two`, `Res.Scale`, DeltaNet + `OpGatedAttn`, Gemma 4 PLE, and Gemma 4 parallel dense+MoE.
3. **Direct Logit Attribution (DLA) is a first-order localizer, paired with span knockout.**
   - DLA measures direct linear writes to the final unembedding contrast and does not capture multi-layer mediated paths
     (e.g., an attention head at layer 16 writing a feature amplified by layer 24's MLP). The plan therefore omits
     unvalidated `"grounding_ratio"` percentages and pairs DLA with **causal span knockout** (`MaskKeySpans`) to test
     whether an input span actually drives a decision.
4. **KV prefix-reuse safety under steering (`resident_reuse.go` Rule 4).**
   - Modifying hidden states at step $t$ alters the $K, V$ and recurrent state written at position $t$ in all downstream
     layers.
   - **Ephemeral decode steering:** Prompt prefill `[0, promptLen)` runs unsteered (reusing 100% of cached unsteered
     prefix blocks). Steering applies only at decode positions `pos >= promptLen`, and steered decode positions are
     **never published** to the unsteered block pool (`residentForgetIDs` past `promptLen`), so the next turn reuses
     `[0, promptLen)` warm and re-prefills only the short assistant turn unsteered.
   - **Persistent session steering:** Keys the prefix root by `(adapterID, interventionDigest)` (`hColdOnMismatch`),
     matching `stateAdapter` in `decoder/cachestate.go:kvCacheFieldState`.
5. **Leaf package boundary, per-cache scoping, and HTTP security.**
   - Public types live in `decoder/interp/` (`interp-leaf` in `internal/layout/imports.json`), per-cache state hangs off
     `Interp *CacheInterp` on `internal/runtime/cpuengine/cache_diag.go:CacheDiag`, and zero new `GOINFER_*` production
     env vars are added (`testdata/env_reads.txt`).
   - Over HTTP, steering is disabled unless `--allow-interventions` is passed to `goinfer-serve`, accepts only
     server-loaded vector names from `--probes`, and clamps `|scale|` to the bundle's `max_scale`.

---

## 2. Existing goinfer seams vs. gaps

| Existing declaration | What it already provides | Gap to close |
|---|---|---|
| `constrain/confidence.go:Masker.CaptureConfidence` & `Masker.FieldConfidence` | Records restricted log-normalizer and top legal logits at deciding JSON Schema tokens on GPU and CPU | Refused with tools in `internal/app/serveapp/openai_generate.go` and unwired on `/v1/messages` |
| `backend/cuda/resident.go:cudaResident.SetHiddenCapture`, `backend/cuda/drafter.go:cudaResident.SetBatchedCapture` & `backend/metal/recurrent_spec.go:metalResident.SetBatchedCapture` | Captures post-layer device residuals at named layer taps on CUDA and Metal across dense, MoE, and DeltaNet layers | Not yet wired to a host Logit Lens / offline replay helper using `Model.OutputEmbeddingRow` |
| `decoder/model_forward.go:Model.ForwardCapture`, `Model.ForwardSubCapture` & `decoder/prompt_hidden_all.go:Model.OutputEmbeddingRow` | Per-layer CPU residuals, sublayer splits, and single-row LM-head extraction without full `VocabSize` matmuls | Needs linearized final-norm DLA helper, span-knockout `MaskKeySpans`, and Gemma 4 MoE / PLE / `Res.Scale` sublayer closure |
| `internal/runtime/cpuengine/routercapture.go:RouterCapture` & `internal/runtime/cpuengine/mlp.go:MoESelTrace` | MoE top-$k$ expert IDs, weights, and boundary margins | Package-global state; needs zero-unarmed-alloc per-cache scoping |
| `decoder/prefix_share.go:KVCache.copyStateFrom` & `decoder/resident/subsystems.go:KVSubsystem` | Deep-copies CPU KV + `Delta` state (`CopyDeltaStates`) and GPU KV blocks / recurrent checkpoints | Needs single-step counterfactual wrapper (`ReplayCounterfactual`) with clean decline on non-copyable recurrent families |

---

## 3. Phased execution plan (gated by Stage 0 offline replay)

### Stage 0 — GPU tool-vote confidence, CPU/GPU offline replay, and `Gate 0`

#### Slice `MI-0a` — Draft fixes, tool-grammar `CaptureConfidence`, GPU Logit Lens, and span knockout
- **Scope:**
  1. **Zero-alloc & bit-identity hardening (`decoder/interp/`, `internal/runtime/cpuengine/`, `decoder/`):**
     - Ensure `routeExpertsWithScores` performs zero slice clones when `cache.wantRouter(layer)` is false; verify zero
       extra allocations via `testing.AllocsPerRun` when `TraceSpec` is zero.
     - Assert `ForwardTrace` bit-identity against `Forward` (`math.Float32bits`) across `llama-tiny`, `gemma2-tiny`,
       `cohere-tiny`, `granite-dense-tiny`, `mixtral-tiny`, `qwen3_5_moe-tiny`, synthetic Gemma 4 PLE, Gemma 4 MoE, and
       multi-worker grouped-attention key lengths (`nKeys >= AttnGroupedMinKeys`), plus explicit decline tests for
       `OpQwen4` and `SenseNovaMHC`.
  2. **Tool-call `CaptureConfidence` (`constrain/`):**
     - Support tool-name deciding positions and enum/boolean/integer argument fields on union tool grammars built by
       `chat` (`ToolGrammar`), returning normalized probabilities over offered tool names (`tool_vote`).
  3. **Targeted DLA, GPU post-layer Logit Lens, and `MaskKeySpans`:**
     - Compose `OutputEmbeddingRow` + frozen `FinalNorm` scale for $2\dots 16$ candidate tokens over CPU `Sublayers` and
       over CUDA/Metal post-layer residuals (`SetBatchedCapture` / `SetHiddenCapture`).
     - Add `AblationSpec` (`MaskKeySpans [][2]int`, head zeroing, neuron clamping, expert masking) and
       `Model.ReplayCounterfactual` (using `CopyDeltaStates` on CPU and `SaveRecurrentCheckpoint` when available on GPU).

#### Slice `MI-0b` — Offline replay on logged agent failures (`Gate 0`, completed 2026-12-23)
- **Provenance:** Measured 2026-12-23 at goinfer `74710a2a5` under the exclusive timing lock on a Ryzen 9 5900XT (16 cores)
  with an NVIDIA GeForce RTX 2070 SUPER (8 GB, driver `620.70.06`, start GPU temperature `49.2 °C`, 1-minute load average
  `0.08`, `MemAvailable` `59.7 GiB`, plugged in, warm), reading local NVMe checkpoints
  `~/models/qwen3-8b-gguf/Qwen3-8B-Q4_K_M.int4.cuda.v19.giw` (`--ctx 16384`) and
  `~/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` (`--ctx 16384`), greedy decode (fixed seed) with `T=0.7` and `T=1.0`
  restricted tool-vote readouts across `199` stratified post-retrieval decision turns (`110` on `Qwen3-8B`, `89` on
  `Qwen3.6-35B-A3B`) drawn from `828` logged `16k` agent runs.
- **Measured `Gate 0` outcomes against pre-registered bars:**
  1. *Track A — Retrieval-layer attention salience vs. deterministic compaction (`>= 20%` false-eviction reduction):*
     **Passed on `Qwen3.6-35B-A3B` via per-token density (`salience / tokens`).** Across `20` cliff-edit turns (`4/10`
     full-attention layers sampled, `47` causally-needed older blocks), full cliff stubbing evicted `47`, matched 50%
     byte-budget oldest-first evicted `32`, raw unnormalized `salience_sum` evicted `37` (`-15.6%` worse because long
     200-line blocks accumulate higher raw mass), and per-token density `salience / tokens` evicted **`21` (`+34.4%`
     reduction vs. oldest-50%**, `+55.3%` vs. full cliff stubbing; on `Qwen3-8B`, `+10.7%` vs. oldest-50% and `-57.1%`
     for raw `salience_sum`). Decision (2026-12-23): ship `/v1/messages` `block_salience` with per-block `tokens` so
     clients rank compaction candidates by per-token salience density.
  2. *Track B — Missed-clause `done` detection (`d >= 0.15` and Leave-One-Task-Out accuracy `>= 65%`):* **Killed.** On
     `Qwen3.6-35B-A3B`, post-retrieval `done_bad` turns accounted for only `4` of `241` failed runs (`1.7%`; `87.6%` of
     failures stalled in read/search repeats after already retrieving the gold symbol), and LOTO classification accuracy
     missed the `65%` bar on all three signals (salience sum: `d = +0.455`, LOTO `48.3%`; relative density: `d = -0.048`,
     LOTO `37.9%`; GPU task-clause knockout $\Delta P(\text{done})$: `d = +0.665`, LOTO `62.1%`). Decision (2026-12-23):
     kill `done`-salience gating because the target failure mode is `1.7%` of failures and sub-threshold on held-out tasks.
  3. *Track C — Stage 2 GPU probes & ephemeral steering (`AUROC >= 0.75` over `tool_vote`, or `>= 15%` stall `edit`
     hesitation):* **Parked.** Runner-up `edit`/`write` probability `>= 0.20` on post-retrieval stalls was `0/40`
     (`0.0%`) at `T=0.7` on both `Qwen3-8B` and `Qwen3.6-35B-A3B` (`1/40 = 2.5%` at `T=1.0` on `Qwen3.6-35B-A3B`), because
     thinking-enabled turns commit to the action inside `<think>...</think>` before `<tool_call>` opens (handled
     deterministically instead via `constrain/exclude.go:ExcludeToolCalls`). Held-out-task LOTO linear probes across 8
     captured GPU residual layers scored at most `0.426` AUROC on `Qwen3-8B` (`-0.003` vs. `tool_vote`'s `0.429`), while
     on `Qwen3.6-35B-A3B` zero-kernel `tool_vote` (`1 - P(done)`) already scored `0.840` AUROC (`0.870` best probe at
     layer 34, `+0.030` on `N_bad = 4`). Decision (2026-12-23): park Stage 2 and Stage 3 until a non-thinking model or a
     failure cohort with `> 10%` incidence shows held-out-task residual lift over `tool_vote`.

---

### Stage 1 — `/v1/messages` wire contract, Go library, and grammar exclusion (`MI-1`)

*(Scoped strictly to `tool_vote`, `exclude_tool_calls`, and Track A's `block_salience` / `top_spans`.)*

#### Slice `MI-1` — Provenance spans, `/v1/messages` `"goinfer_interp"`, and `ExcludeToolCalls`
- **Scope:**
  1. **Block provenance (`tokenizer/offsets.go:Tokenizer.EncodeSegmentsWithOffsets`, `chat/provenance.go:Template.LocateTurnSpans`, `internal/app/serveapp/carriedids/offsets.go:PromptEncoding.TokenOffsets`):**
     Map prompt token positions to `(msg_index, block_index, utf16_lo, utf16_hi)` and `tool_use_id`
     (`internal/app/serveapp/anthropicapi/provenance.go:LocateRequestBlocks`) without altering `tokenizer.Segment`
     comparability or BPE piece boundaries.
  2. **`/v1/messages` (`internal/app/serveapp/anthropicapi/provenance.go:InterpReq`, `InterpOut`):**
     - Accept optional `"goinfer_interp"` (`tool_vote`, `block_salience`, `top_spans`, `max_attn_layers`, and
       dead-end-free grammar retry exclusion `exclude_tool_calls` via `constrain/exclude.go:ExcludeToolCalls`).
     - Emit `"interp"` beside `"timings"` and `"kv"` on non-streamed responses and streamed `message_delta` events with
       `tool_vote`, `attn_layers_covered`, `total_layers`, per-block `salience` + `tokens`
       (`decoder/interp.go:PromptSalienceAndResiduals`), and UTF-16 `top_spans`. When omitted, wire output is
       byte-identical (`TestTurnWire_golden`).
  3. **Per-request `infer` options (`infer/chat.go:Options`, `GenerateStructWithConfidence`, `Model.ConstrainedToolVotes`):**
     Expose per-call structured field confidence and grammar-constrained tool-vote probability readout from Go without
     mutating model-wide settings.

---

### Stage 2 — Chain-preserving GPU probes and prefix-safe ephemeral steering *(Parked at Gate 0)*

*(Parked on 2026-12-23 per `Gate 0` Track C above.)*

#### Slice `MI-2a` — Digest- & quant-pinned `ProbeBundle` and `--allow-interventions`
- **Scope:**
  - Load `interp_config.json` + safetensors validating `model_type`, `hidden_size`, `num_layers`, **checkpoint weight
    digest**, and **delivered quant mode**; price host and device bytes in `internal/runtime/memprice/` and
    `decoder/fit/`; register in `decoder/optiongrid.go`.
  - Gate HTTP interventions behind `--allow-interventions` on `goinfer-serve`, restricted to server-loaded vector names
    with `|scale| <= max_scale`.

#### Slice `MI-2b` — Device-ring probe accumulation and ephemeral decode steering
- **Scope:**
  - Extend `decoder/resident/subsystems.go:RuntimeSubsystem` (`InterpAvailable`, `SetInterp`, `ReadProbeRing`).
  - **Preserve device chains:** Tapped layers write `[P]` probe scores into a pre-allocated device ring
    `[maxDecodeSteps, nTaps, P]` inside `GreedyChain` / `SampleChain` without per-token host sync, read once at turn end.
  - **Enforce KV reuse Rule 4:** Ephemeral steering runs only at `pos >= promptLen` and calls `residentForgetIDs` past
    `promptLen` so unsteered prefix blocks remain valid and exact for subsequent turns.
  - Verify `< 2%` active ring overhead in interleaved ABBA timing, with host/device byte deltas and max-fitting context
    impact recorded in the PR.

---

### Stage 3 — Open-checkpoint Sparse Autoencoders *(Parked)*

- **Status: Parked.** Public wide-dictionary SAEs (`32k–131k` features; `~256–512 MB` per layer even at `int4`/`int8`)
  exist only for select dense checkpoints (such as Gemma Scope and Llama 3.1) and do not exist for hybrid MoE models
  such as `Qwen3.6-35B-A3B`. Curated subsets of 16–64 SAE feature rows run directly as Stage 2 linear probes at `< 1 MB`;
  full dictionary residency is deferred unless exploratory feature discovery on supported dense checkpoints is requested.
