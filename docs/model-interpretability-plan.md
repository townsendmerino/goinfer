# Model interpretability instrumentation plan

> **Status: design and execution plan (v2, revised post-review; proposed, not yet shipped).** Current confidence and
> hidden-state capabilities are owned by [`use-from-go.md`](use-from-go.md), [`server.md`](server.md), and
> [`ARCHITECTURE.md`](ARCHITECTURE.md). Every seam proposed here preserves goinfer's standing contract: **zero added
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
| **1** | **Tool-Vote & Argument Confidence** *(grammar-constrained tool calls)* | Exact probability distribution over offered tool names (`edit: 0.44, read: 0.41`) and enum/boolean/integer tool arguments on agent turns | `constrain`: `Masker.FieldConfidence` extended to tool grammars; `/v1/messages` `"interp.tool_vote"` | **Yes, immediately** (host logit readout at deciding tokens; all 71 families) | **Stage 0 / 1** |
| **2** | **Layer Logit Lens & Sublayer Attribution** *(candidate localizer)* | Per-layer trajectory ($\langle \text{FinalNorm}(h_l), W_U[a] - W_U[b] \rangle$) on GPU/CPU plus CPU per-head/MLP Direct Logit Attribution over $2\dots 16$ competing tokens | `decoder`: `Model.ForwardTrace`; `infer`: `ChatOptions`; `/v1/messages` & `goinfer-chat --explain` | **Layer-level: Yes** (`SetBatchedCapture` / `SetHiddenCapture`); **per-head/neuron: CPU or offline replay** | **Stage 0 / 1** |
| **3** | **Span Knockout & Counterfactual Replay** *(causal verification)* | Masks a prompt key span `[tokLo, tokHi)` or mutes a head/neuron/expert from a cloned KV + recurrent state to test whether the decision flips without re-prefilling from scratch | `decoder/interp/`: `AblationSpec{MaskKeySpans: ...}`; `Model.ReplayCounterfactual` | **CPU + GPU post-layer / KV-slot replay** (declines uncheckpointed recurrent states) | **Stage 0 / 1** |
| **4** | **Sparse Neuron, Attention & MoE Router Taps** | Top-$K$ post-activation MLP neuron spikes, per-head attention top-$M$ positions + entropy (on full-attention layers), and per-cache MoE router top-$k$ boundary margins | `decoder/interp/`: `TraceSpec`; `Model.ForwardTrace` | **CPU walker + offline replay** | **Stage 0 / 1** |
| **5** | **Chain-Preserving GPU Cognitive Probes** *(gated on Gate 0 AUROC >= 0.75)* | Evaluates digest- and quant-pinned mid-layer linear probes into an on-device ring buffer read once at turn end, preserving `GreedyChain` / `SampleChain` | `decoder.Options.ProbeBundle`; `goinfer-serve --probes` | **Yes** (CUDA, Metal, CPU) | **Stage 2** |
| **6** | **Prefix-Safe Ephemeral Steering** *(gated on Gate 0 & deterministic baseline)* | Applies server-registered named steering/erasure vectors on decode tokens only (`--allow-interventions`), excluding steered rows from unsteered KV prefix reuse | `decoder`: `SamplingParams.Interventions`; `/v1/messages` named `interventions` | **Yes** (CUDA, Metal, CPU) | **Stage 2** |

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

#### Slice `MI-0b` — Offline replay on logged agent failures (`Gate 0`)
- **Scope:**
  - Replay `N >= 60` post-retrieval decision requests from existing on-disk agent session logs on `Qwen3-8B` and
    `Qwen3.6-35B-A3B` (zero `/v1/messages` wire, UI, or client protocol edits).
  - **Pre-registered stop/park rules (`Gate 0`):**
    1. *Attention salience / span knockout:* Kill downstream compaction-salience work if full-attention-layer salience
       reduces false evictions over deterministic recency/version masking by `< 20%`.
    2. *Missed-clause `done` detection:* Kill downstream `done`-salience gating if missed-requirement `done` turns show
       `< 0.15` effect size ($d$) or `< 65%` classification accuracy vs. valid `done` turns.
    3. *Stage 2 GPU probes & steering:* **Park all of Stage 2 and Stage 3** if held-out-task (strictly cross-task split)
       linear probes on captured GPU residuals achieve `AUROC < 0.75` over `tool_vote` confidence alone **and**
       `edit` runner-up hesitation (`>= 0.20` mass) appears on `< 15%` of post-retrieval stall turns.

---

### Stage 1 — `/v1/messages` wire contract (`G12`), Go library, and CLI

*(Scoped strictly to `tool_vote` plus whichever Stage 0 tracks cleared `Gate 0`.)*

#### Slice `MI-1` — Provenance-carrying `chat` segments and `/v1/messages` `"interp"` output
- **Scope:**
  1. **Block provenance (`internal/chat/chatcore/`, `chat/`, `tokenizer/`):** Carry optional `(MsgIndex, BlockIndex, ByteLo, ByteHi)`
     provenance spans through segment rendering and `EncodeSegments` so attended token positions map deterministically to
     `(msg_index, block_index, utf16_lo, utf16_hi)` without string-matching heuristics.
  2. **`/v1/messages` first (`internal/app/serveapp/anthropicapi/`, `wirecore/`):**
     - Accept optional `"goinfer_interp"` on `/v1/messages`. When requested, emit `"interp"` beside `"timings"` and
       `"kv"` (`internal/app/serveapp/wirecore/types.go:KVBlock`) with `tool_vote` (avoiding collision with request
       `tool_choice`), `attn_layers_covered`, and (if cleared by `Gate 0`) `block_salience` / `top_spans`. When omitted,
       wire output is byte-identical (`TestTurnWire_golden`).
  3. **Library & CLI:** Add per-request options on `infer.ChatOptions` (`infer/chat.go`), `goinfer-chat --explain`, and
     a runnable example under `apps/examples/`.

---

### Stage 2 — Chain-preserving GPU probes and prefix-safe ephemeral steering

*(Executed **only** if Stage 0's `Gate 0` Track C passed.)*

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
