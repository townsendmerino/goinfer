# Next model families — the breadth backlog, and what became of the last list

> **Audience:** internal planning. Renamed from `post-v1.0-models.md` on 2026-09-12: v1.0 has not
> been cut (the latest tag is v0.17.2), the "post-v1.0" backlog got built anyway, and the old name
> answered a question nobody was asking. What has *landed* is never read from here —
> [`docs/capability-matrix.md`](capability-matrix.md) (families, generated from the registry) and
> [`docs/hardware-matrix.md`](hardware-matrix.md) (which backend runs each resident, generated from
> the admission predicate) are the truth. This doc is for *which family next, and why*.
> Field checks: 2026-10-15, 2026-10-26, 2026-11-03, 2026-12-01, 2026-12-19 and 2027-01-01.
> Current status and ranking: "Status and next up — 2026-12-19"; the families llama.cpp v1.3.0 added are in
> "Field check — 2027-01-01", the first section below.

## Where the 2026-08-17 list ended up (status 2026-09-12)

| # | item | status | record |
|---|---|---|---|
| 1 | Nemotron 3 Nano (`G4`) | **landed**, T3'd on a real checkpoint; Nemotron 3.5 Lightning confirmed config-identical, no registry change | [`completed/task-families-2026-09.md`](completed/task-families-2026-09.md) F2 |
| 2 | Qwen3-Next (`G5`) | **landed**, resident on WebGPU, CUDA and Metal | matrix |
| 3 | Laguna (`G6`) | **landed**, CPU, CUDA and Metal-resident (softplus attention gating and per-layer RoPE scales were the new primitives, as scoped) | matrix |
| 4 | gpt-oss residency (`G7`) | **landed**, resident on all three backends. The one real forward its gate demanded found three silent wiring defects that a 100%-green kernel suite could not see — the lesson `G8` now rests on | [`completed/queue-correctness.md`](completed/queue-correctness.md) |
| 5 | DeepSeek V4-Flash (`G8`) | **PARKED — unvalidatable here.** 0.16 TB against 62 GB of host RAM; no configuration runs one whole forward on hardware this project has. The fp8 prerequisite is half lifted: e4m3 with blockwise f32 scales reads (`decoder/quant/fp8.go`), V4's `ue8m0` scale format does not | a private queue |

From the watch list: **Ling 3.0 landed** as `bailing_hybrid` (v0.17.0) — KDA became the fifth
sequence-mixing family, the exact thing the old text said would be "natural" and told us to
verify the weights for first. **Qwen3.8** (the dense 27B) landed. From Tier B, **InternLM2** and
**`qwen3_moe`** landed. Of the seven families in v0.17.0 (`qwen3_moe`, dense Granite, Ministral 3,
SmolLM3, Olmo 3, Olmo Hybrid — where Metal is int4 only and WebGPU is read only on the M1 Pro's adapter — and Ling 3.0), none came from this doc's tiers — they came from
`docs/completed/task-families-2026-09.md` and the G-series. That is the actual finding of the period: this doc
stopped being where families came from once the axes were covered, which is what it predicted.

## Field check — 2027-01-01 (the families in llama.cpp v1.3.0)

> Scoping only, except BitNet, whose first CPU forward was built the same day (entry 1). llama.cpp v1.3.0 (2026-12-31) added NemoChonk Nano/Flash, GLM-5.4, BitNet
> b1.58 2B4T, Quark, MiniCPM-o 5.5, Muse Glimmer 1.5 and Granite Docling V2, plus DFly2 drafting for HY4 Flash.
> This section asks of each one the questions an entry here always asks: license, size, what is new against the
> families goinfer already has, which reference could serve the oracle gate, and a cost.
> - Read from each release's posted `config.json` / `params.json`, its model card and the llama.cpp v1.3.0 source
>   (`f1abd29b`).
> - BitNet's Gate 0 was answered on the real checkpoint, on the CPU of the Intel Linux laptop (i5, 16 GB).
> - GLM-5.4 is out by rule 2 (about 780 GB of weights).
>
> **Summary.**
> - **CHEAP:** BitNet b1.58 2B4T for a first forward. Its Gate 0 passes, but it needs goinfer's first ternary format and
>   a per-token int8 activation quantizer as part of the model.
> - **Already served or already ranked:** Granite Docling V2 (landed) and Muse Glimmer 1.5 (ranked first on 2026-12-19;
>   its config is now diffed against 1.0).
> - **MEDIUM:** Quark, three new primitives on a 150M model.
> - **CHEAP for text, if taken on the Linux box:** MiniCPM-o 5.5's text tower, which is `qwen3_5_moe_text`.
> - **Still no oracle:** NemoChonk. Its trigger fired for llama.cpp but not for transformers, so it stays on watch.

### 1. BitNet b1.58 2B4T (Microsoft, MIT) — Gate 0 PASSES on the 2B checkpoint; CHEAP to a first forward

> **First CPU forward built, 2027-01-01** (`internal/runtime/families/arch_bitnet.go`, family `bitnet`). The packed codes
> load as int8 weights with one scale, so the int8 matmul goinfer already had runs them; there is no ternary kernel. On the
> released 2B checkpoint the argmax matches transformers at all 44 teacher-forced positions and the 24-token greedy
> continuation matches (`decoder/bitnet_real_test.go`). Not built: a native ternary kernel, any GPU backend, the `i2_s`
> GGUF, a `.giw` bundle, any `--quant` choice. The notes below are the scoping as it was written.

- **Repos:** `microsoft/bitnet-b1.58-2B-4T`:
  - packed `model.safetensors`, 1.18 GB (sha256 `8143ae11…73975b`);
  - a `-bf16` master, 4.83 GB;
  - a `-gguf` in bitnet.cpp's `i2_s`, 1.19 GB.
- **Config:** `model_type: bitnet`, `BitNetForCausalLM`. 30 layers, hidden 2,560, intermediate 6,912, 20 query / 5 KV
  heads, the Llama 3 tokenizer (vocab 128,256), RoPE θ 5e5, 4,096 context, tied embeddings,
  `quantization_config.quant_method: bitnet` (`autobitlinear`, `offline`).
- **New against goinfer:**
  1. **Ternary weights.** Every projection is U8 with four values per byte: 210 tensors. The packing is done along the
     output rows: byte row r of band i holds output row `i·(N/4)+r` in bits `2i..2i+1`, value minus 1. Each projection
     carries one BF16 `weight_scale`, and the output is multiplied by it. goinfer has no ternary format today; the GGUF
     `TQ1_0`/`TQ2_0` names appear only in the tensor-quant test's table.
  2. **Per-token absmax int8 activation quantization is part of the model.** `ActQuant` quantizes every projection's
     input (scale 127/max|x| per token, round, clamp) and dequantizes it again. The model was trained W1.58A8. A
     float-activation forward is not the reference, so the quantizer belongs to the family, not to a precision choice.
  3. **Sub-norms.** An RMSNorm on the attention output before `o_proj` (`attn_sub_norm`), and one on the gated product
     before `down_proj` (`ffn_sub_norm`).
  4. **A gated relu².** `down(subnorm(relu²(gate·x) ⊙ up·x))`. `ActReLU2` exists in `internal/runtime/program` for
     non-gated MLPs only.
- **Gate 0 — loadable and diffable** (the question of `completed/task-ternary-weights.md`, asked of this checkpoint):
  **passes on all three counts.**
  - **Loadable:** stock safetensors, BF16 and U8, with nothing custom.
  - **Layout documented well enough to transcribe:** yes. transformers' BitNet `unpack_weights`
    specifies it in its docstring and code. An independent numpy unpack written from that description agrees with it
    bit for bit on `layers.0.mlp.down_proj` (2,560 × 6,912; values {−1, 0, 1}; 38.2% zeros). There is no rotation and
    no vendor-only kernel: this is the difference from the Bonsai format that failed on 2026-09-21.
  - **Reference forward:** yes, in stock transformers. `BitNetForCausalLM` is in transformers 5.11, with no
    `trust_remote_code`. On CPU it answered "What is the capital of France?" greedily with "The capital of France is
    Paris." then `<|eot_id|>`, at 5.9 GB peak RSS and 15 s wall, on the 16 GB Intel laptop.
  - **Two loader caveats in transformers 5.11, for whoever writes the golden:**
    1. `from_pretrained` leaves the packed U8 weights unconverted on CPU and fails in the first matmul. Its other path
       ran out of memory at 12.6 GB RSS, because `AutoBitLinear` builds f32 weights.
    2. The working route builds the model on the meta device, applies `replace_with_bitnet_linear` (keeping `lm_head`
       unconverted), casts to BF16, loads the state dict so that `AutoBitLinear.load_hook` unpacks, and rebuilds the
       rotary buffer.
    
    BitNet's `post_quant_process` is `torch.compile`d, so set `TORCHDYNAMO_DISABLE=1` where Python headers are absent.
  - **llama.cpp mainline** has `LLM_ARCH_BITNET`, a second implementation (not the oracle).
- **Gate 1 (retention)** does not apply in the Bonsai sense. This checkpoint is trained ternary, not compressed from a
  float model, so there is no retention claim to check. Its quality is the model's own.
- **Cost:** **CHEAP to a first CPU forward**: a ternary weight kind that dequantizes at load, the `ActQuant` step,
  sub-norms, and a gated relu². A native ternary kernel (the point of the format: 1.18 GB for 2.4B parameters) is
  separate and **MEDIUM** work for aikit, judged by the usual speed bars.
- **Fit:** every box.
- **Why take it:** it is the cheapest way to own a ternary path, with an oracle that the Bonsai line never had.

### 2. Muse Glimmer 1.5 (Meta, Apache-2.0) — already ranked first (2026-12-19); two facts added

- **Identical to 1.0 on the text side.** A flattened diff of `meta-models/Muse-Glimmer-1.5-30B` against
  `meta-models/Muse-Glimmer-30B` `config.json` differs in four keys only:
  - `text_config.max_position_embeddings`: 131,072 → 1,048,576;
  - `text_config.pad_token_id`: null → 200,018;
  - `vision_config.use_ij_pos_encoding` (new);
  - `vision_config.video_compression_ratio` (new).
  
  BF16 is 59.58 GB, the same parameter count as 1.0. llama.cpp v1.3.0's changes for it are all vision, video, chat and
  tool parsers, and DFlash-2 plumbing (#35153, #35170, #35195, #35283, #35590, #35795, #35226, #35371, #35642); none
  touches the text graph.
- **The INT4 checkpoint's format is specified** (`-INT4`, 16.05 GB):
  - `quant_method: fractional_q4`, group 256, over the 418 language-model modules including embeddings and `lm_head`;
  - tensors `weight_packed` U8 [N, K/2] (low nibble = even column), `weight_scale` and `weight_offset` F16 [N, K/256];
  - dequant `(q + offset)·scale`, with q/k rows in HF `rotate_half` order.
  
  That is a loader transcription, not new arithmetic. Only the intended runtime is new: W4 with dynamic per-token int8
  activations, and int4 g32 global KV.
  
  The `-NVFP4` checkpoint (17.43 GB) is ModelOpt `MIXED_PRECISION`:
  - MLP W4A4 with static input scales;
  - attention, embeddings and `lm_head` W4A16;
  - vision MXFP8.
- **Reference:** `muse_glimmer` is in upstream transformers (the 1.5 config was written by 5.15.0.dev0), not in the
  5.11 on the laptop.
- **Cost unchanged: CHEAP** for the text weights through the existing adapter, plus the `fractional_q4` read.

### 3. Granite Docling V2 (IBM, Apache-2.0) — already served

The text backbone (`granite_docling` → `granite`) and the vision tower landed and were verified on 2026-12-20 (see
"Status and next up — 2026-12-19", item 5). llama.cpp v1.3.0 reaching the same model adds nothing to do here.

### 4. Quark 150M (empero-ai, Apache-2.0) — MEDIUM; three new primitives on a tiny model

- **Repos:** `empero-ai/Quark-150M-*`: 32K, 128K and 1M context; Raw, Base, Zero, SFT and RL; VL and OCR variants.
  165M parameters, F32 safetensors, 0.66 GB.
- **Config:** `model_type: quark`, via `auto_map`. 16 layers: 12 `hybrid_sliding` and 4 `full_attention`, every
  fourth. Hidden 768, 12 heads of 64, 4 KV heads global and 12 local (`num_local_key_value_heads`), window 256, conv
  kernel 4, vocab 32,896, tied. RoPE 1e4 local and 4e6 global, with YaRN ×8 to 1M; `value_residual_lambda` 0.5.
- **New against goinfer** (read from llama.cpp's `src/models/quark.cpp`):
  1. **Blended local mixer.** A local layer lerps, per channel (`local_mix`), between SWA attention with per-head sinks
     and an LFM2-style gated short conv. Both halves exist (sinks; `arch_lfm2`'s short conv); the blend is new.
  2. **A value residual from layer 1 on:** `v' = 2σ(z_g)·v + Σ_h (tanh(z_mix)+λ)·v0[h]`, with `z = W_z·x/√d`. This is a
     different form from Ripple's (2026-11-03, MEDIUM), so it is not one primitive shared by both.
  3. **Depth-scaled residual adds:** `x·√((n−1)/n) + y/√n`, with n = 2·layer+2 for the mixer and 2·layer+3 for the
     MLP. Plus an embedding norm, q/k RMSNorm, pre and post norms, and a gated relu² MLP.
- **Reference:** `trust_remote_code` only (`modeling_quark.py` in the repo); not in transformers. llama.cpp PR
  #34041 reports logits matching PyTorch F32 to about 1e-4. A remote-code reference is acceptable for the oracle gate
  under `parity-coverage-policy.md`, with its revision pinned.
- **Fit:** trivial on every box; the full 16-layer oracle runs on CPU in seconds.
- **Why it ranks low anyway:** a 150M model from a small org. Its value to goinfer is the value residual, if a larger
  family adopts this form. Park behind BitNet.

### 5. MiniCPM-o 5.5 (OpenBMB, Apache-2.0) — text tower CHEAP on the Linux box; omni parts out of first scope

- **Repos:** `openbmb/MiniCPM-o-5_5`: 35.94B parameters, BF16 71.89 GB. `-gguf`: LLM Q8_0 36.9 GB, Q4_K_M 21.2 GB,
  mix_q3 15.5 GB; vision 1.11 GB, audio 0.63 GB, TTS 0.84 GB, token2wav about 0.9 GB. AWQ, GPTQ and int4 repos exist.
- **Config:** outer `model_type: minicpmo` (`trust_remote_code`) with `text_model_type: qwen3_5_moe_text`. That is the
  35B-A3B shape: 40 layers at 3 linear to 1 full, hidden 2,048, 256 experts top-8 plus a shared expert, attention output
  gate, partial rotary 0.25, interleaved M-RoPE [11, 11, 10]. The other towers:
  - vision `minicpmv4_7_vision` (SigLIP, 27 × 1,152, window attention);
  - a Whisper-medium audio encoder;
  - a 20-layer Llama-style TTS model and a CosyVoice-style token2wav.
  
  The config declares one MTP layer; llama.cpp PR #35686 says the checkpoint has no MTP weights.
- **New against goinfer:** none for text, if an outer-key unwrap to the registered Qwen 3.5 MoE text family is all it
  takes (as `minicpm_ocr` → `qwen3_5` was on 2026-12-20). The vision route needs "canvas" M-RoPE (`mrope_canvas.py`;
  llama.cpp sets section order `zyxt`) and a new projector. Audio in and speech out are a different product surface.
  llama.cpp v1.3.0 covers text and vision only.
- **Reference:** the wrapper is remote code; the text tower is stock `qwen3_5_moe` in transformers 5.11.
- **Fit:** the Linux box at Q4 or Q8 (62 GB RAM), through the expert cache. Not the 16 GB Mac or the laptop.
- **Cost:** **CHEAP** for text: an unwrap, a tensor-prefix map, and a layer slice against stock `qwen3_5_moe`.
  **MEDIUM** for vision. Audio and TTS are out of scope.

### 6. NemoChonk Nano / Flash (Mistral, Mistral 5 Ecosystem Open-Weight License) — stays on watch; trigger half-fired

- **Repos:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B, 6.7B active) and `-Flash-422B-A24B-Preview`.
  - Both are posted in **Mistral-native format only**: `consolidated-*.safetensors` plus `params.json` and
    `tekken.json`. There is no HF `config.json` and no BF16 release.
  - Routed experts are MXFP4. Nano's other weights are FP8 e4m3, block 1×32, with UE8M0 scales.
  - Sizes: Nano 63.3 GB native; ggml-org's GGUF is MXFP4 53.4 GB and Q2_K 44.2 GB, with a 3.5 GB MTP head.
- **The trigger** ("revisit when transformers or mainline llama.cpp supports it"):
  - **Fired for llama.cpp.** PR #35028 (2026-12-17) added `src/models/nemochonk.cpp`, then MTP (#35052) and recurrent
    rollback (#35206).
  - **Not fired for transformers.** PR #52217 is an open draft (last updated 2026-12-25) and 5.11 has no `nemochonk`.
  - The model's own reference is Mistral's vLLM fork. llama.cpp's graph is a second implementation with no logit-parity
    report (#35028 reports only vision NMSE), so it is not yet an oracle under `parity-coverage-policy.md`.
- **What is new, from llama.cpp's graph:**
  1. a Gated Delta**Product** mixer: 3 Householder delta substeps per token, decay on the first, readout on the last,
     v zero-padded to a square state;
  2. 3-stream hyper-connection residuals, with a 3×3 mix per sublayer;
  3. MQA (1 KV head, NoPE) with a DeepSeek-style lightning indexer and top-2,048 sparse attention past 2,048 tokens;
  4. a latent-space MoE: routed experts in a 768-wide latent, squared-ReLU without a gate and a tanh clamp at 16,
     sigmoid-normalized routing with bias and scale 3.16, a separate router stream and a shared expert;
  5. FP8 UE8M0 block weights;
  6. the Mistral consolidated format.
  
  Six primitives, where `qwen3_5` needed one.
- **Fit:** Nano MXFP4 53.4 GB only on the Linux box, tight in 62 GB RAM. Flash fits nowhere (out by rule 2).
- **Cost: EXPENSIVE** (weeks), for a preview model.
- **Revisit** when transformers merges #52217, which gives a stock reference, or when Mistral posts an HF-format
  checkpoint.

### Not families

- **DFly2 for HY4 Flash:** a 3.12B block drafter, `AngelSlim/Hy4-flash-DFly2-B6`. Its GGUF is 0.9 GB because it shares
  the target's embeddings and head. It is bound to HY4 Flash, which goinfer does not serve. The PR author reports 2.0×
  at one slot, and greedy output that matched target-only decoding on only 6 to 12 of 12 completions. Out of scope
  until the target is.
- **GLM-5.4:** out by rule 2.

**For the maintainer (`LC7`):** which of these to build, and in which release:
- BitNet (cheap; goinfer's first ternary path);
- the MiniCPM-o 5.5 text tower (cheap, Linux box);
- Quark (medium, low reach).

NemoChonk stays on watch.

## Status and next up — 2026-12-19

> Read 2026-12-19 from `docs/capability-matrix.json` on `main` (a3963fa98) and from each release's posted `config.json`
> or model card (page summaries, not byte-for-byte reads; every candidate's Gate 0 re-reads its config). goinfer now
> registers **71 families**, up from 45 on 2026-12-01.

### What landed since the 2026-12-01 check

- **Qwen4-35B-A3B** (`qwen4_moe`): CPU, CUDA, and Metal-resident (PT9c, `50deae726` / `a11916012`), with `qwen4exp` GGUF
  loading and demand-paged PLE (PT9b, `fece4c882`), a 4-layer real-weight slice check on both safetensors BF16->f32 and
  GGUF Q4_K_M (PT9a, `5bd5a2757`), tiktoken tokenizer parity (`2f5e3aa07`), and `encoding_qwen4.py` chat/tool-call
  encoding (`6180c05f5`). Promoted to `validated` (`layer-slice`, 2026-12-21); the capability matrix lists
  `safetensors, GGUF`.
- **New families:** Muse Glimmer 30B (`muse_glimmer`, full-oracle, GGUF), MiniCPM5-15B-A2.5B (`minicpm5_moe`,
  tiny-oracle, GGUF), Nanbeige4.3-3B (`nanbeige`, full-oracle, GGUF), plus a back catalogue — `arcee`, `ernie4_5`,
  `exaone4`, `glm4`, `glm`, `helium`, `hunyuan_v1_dense`, `hunyuan_v1_moe`, `llama-nsa`, `olmo`, `olmo2`, `olmoe`, `qwen`,
  `seed_oss`, `stablelm`, `gpt_bigcode`, `starcoder2`, `dots1`, `granitemoe`.
- **Promoted to a real-weight oracle:** Olmicro, Aion 1.0 2.3B and LFM3 (full-oracle); `bailing_hybrid` (real-oracle).
- **Guard:** a `mistral3` wrapper with a `mistral4` text config now declines (`decoder/config/config.go`).

### Next up, ranked

1. **Muse Glimmer 1.5 (Meta, 2026-12-18, Apache-2.0) — CHEAP; the most valuable release of the period.** Meta calls it
   "the same 30B architecture" as 1.0, and the config agrees: `muse_glimmer` / `muse_glimmer_text`, 52 layers, hidden
   6,656, 32 query / 2 KV heads, 39 sliding layers (window 2,048) and 13 full NoPE layers, `final_logit_softcapping` 20,
   `output_multiplier` 0.196, `qk_scale_factor` 3.87 — the shape goinfer's adapter already runs at full-oracle.
   `max_position_embeddings` is 1,048,576 with plain RoPE (theta 5e5, no scaling key). What changed: the weights, a new
   chat template (dev.meta.ai: the Muse Spark Open chat format), a new vision tower (`muse_glimmer_vision`, 50 layers,
   window attention, video — out of first scope), QAT INT4 and NVFP4 checkpoints, and DFlash-2 drafters. Gate 0: load
   the real weights through the existing adapter, check the new template renders, and check the INT4 checkpoint's
   layout (NVFP4 reads today; the INT4 QAT format is unchecked). Int4 is ~15–16 GB of text weights: the Linux box, or
   tight on the 16 GB Mac.
2. **Qwen4-35B-A3B follow-ups (optional; text/GGUF/vision/MTP/CUDA/Metal/WebGPU are done).** The 4-layer real-weight
   slice check, `qwen4exp` GGUF loading, vision tower (`b848b73b1`), tokenizer, chat encoding, built-in MTP head
   speculation, and CUDA + Metal + WebGPU residency have all landed (so Clef 2 below is unblocked on the text backbone),
   and the family is promoted to `validated` (`layer-slice`, 2026-12-21). Remaining Qwen 4 item: an optional full-depth
   oracle if one is ever run via disk offload. Qwen4-27B is still unreleased;
   transformers' docs have referenced `Qwen/Qwen4-27B` since 2026-12-03.
3. **Clef 2 (Cloudflare, 2026-12-12, Apache-2.0) — code ready; real-weight check on Linux box open.** The same release
   shape and `/v1/systemone` surface as Clef 1 (`joint_head.safetensors`, `joint_schema_model.py`, the identical system
   prompt), on a Qwen4-35B-A3B (`qwen4_moe`, `hidden_size: 2048`) backbone. Code changes landed:
   `internal/clef/head.go:LoadHead` accepts the optional `dropout` key (inert at inference), `TestHead_matchesReference`
   reads `head.Cfg.HiddenSize` instead of hardcoding 4096, and Qwen 4's `last_hidden_state` is confirmed to be the
   `FinalMixer`-collapsed `[hidden_size]` vector (`PromptHiddenAll` + `TestPipeline_qwen4BackboneClef2`). Remaining:
   real-weight check on the Linux box (`int8int8`, ~57 GB). Images (up to 32 per request) are a later phase.
4. **Nemotron 3.5 Decision 8B (NVIDIA, 2026-12-15, OpenMDW-1.1) — code + real 2-layer BF16 slice checked.** Per NVIDIA's
   `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` checkpoint, a Ministral 3 dense transformer (`model_type: ministral3`,
   `is_causal: false`) with **bidirectional** attention that returns a probability per option without generating text;
   up to 512 questions with 256 options each, 128K context (`decision.json`, `decision_template.jinja`,
   `modeling_nemotron_decision.py`). Code landed: `is_causal: false` / `Architecture.Bidirectional` + `FeatBidirectional`
   on `ministral3Architecture` and `cpuengine` `RunLayersFromEmbedNFloor`, `internal/nemotrondecision` encoder & `lm_head`
   option scorer, and `/v1/systemone` `route: "nemotron-decision"` wiring in `serveapp`. Real-weight 2-layer BF16 slice
   checked (`internal/nemotrondecision/real_slice_test.go:TestNemotronDecision_realSliceOracle`, darwin/arm64 CPU vs
   PyTorch `Ministral3ForCausalLM` `is_causal=False` fp32): token-for-token prompt & candidate ID match (175 + 152 tokens),
   f32 `maxAbsProbDiff=1.272e-07` (`choice`) / `3.672e-08` (`noul`); `int8int8` argmax exact (`maxAbsProbDiff=5.484e-02`).
5. **Real-weight checks for the cheap tiny-oracle families.**
   - **MiniCPM5-15B-A2.5B (`minicpm5_moe`, 2026-12-20, real 2-layer BF16 slice checked):** verified
     `openbmb/MiniCPM5-15B-A2.5B` layers 0–1 (leading dense layer + 160-expert top-16 sigmoid-routed MoE + embed + norm +
     `lm_head`) against `refforward@v0.26.0` f64 (`decoder/minicpm5_slice_test.go:TestMiniCPM5Slice_realWeightOracle`,
     darwin/arm64 CPU): f32 `argmax=80981` (exact), 6/6 continuation tokens exact, `cosine=1.00000000`, `maxAbs=1.335e-05`;
     `int8int8` `argmax=80981` (exact), `cosine=0.995826`; `int4` `cosine=0.972118`. Real GGUF header
     (`openbmb/MiniCPM5-15B-A2.5B-GGUF` `Q4_K_M`) also matches `internal/runtime/ggufconfig/minicpm5.go` key-for-key.
     Promoted to `validated` (`layer-slice`, 2026-12-21).
   - **IBM Granite Docling v2 (500M / 2B, Apache-2.0, `granite_docling`, 2026-12-20 text backbone landed & verified):**
     `ibm-granite/granite-docling-v2-500m` and `2b` carry outer `model_type: "granite_docling"` with
     `text_config.model_type: "granite_docling_text"` (dense Granite, `residual_multiplier=0.263`, weights under
     `model.text_model.*`). Unwrapped to `"granite"` in `decoder/config/config.go`, enabled `residual_multiplier != 1.0`
     via `GraniteParams.ResidMul` in `internal/runtime/families/arch_granite.go`, and added `model.text_model.` prefix
     detection in `internal/runtime/wbuild/weights.go`. Full 28-layer real `ibm-granite/granite-docling-v2-500m` verified
     against `refforward@v0.26.0` f64 (`decoder/real_slice_oracle_test.go:TestRealSlice_realWeightOracle`, darwin/arm64
     CPU): f32 `argmax=479` (exact), **6/6** continuation exact, `cosine=1.00000000`, `maxAbs=1.383e-05`; `int8int8`
     `argmax=479` (exact), `cosine=0.99669649`. Vision tower (`internal/vision/granite_docling_encoder.go:GraniteDoclingVisionEncoder`:
     12L ViT + density router + `coarse`/`fine` pixel-shuffle connectors + rolled 2D sinusoidal pos-embed + 3
     `deepstack_mergers`) verified on real `ibm-granite/granite-docling-v2-500m` weights vs PyTorch fp32
     (`internal/vision/granite_docling_real_test.go:TestGraniteDoclingVision_realWeightOracle`, darwin/arm64 CPU):
     `cosine=1.00000000` on `coarse`/`fine` `pooler_output` (`maxAbs=3.624e-05` / `4.101e-05`) and all 6 `deepstack`
     outputs, density router `diff=3.353e-08`. Multimodal 1-D causal VL prefill + packed DeepStack injection wired in
     `3a98b1d0f` (2026-12-20).
   - **15 back-catalogue experimental families (2026-12-20, real-weight slices checked):** 14 BF16 safetensors slices via
     `decoder/real_slice_oracle_test.go:TestRealSlice_realWeightOracle` (f32 CPU vs `refforward@v0.26.0` f64, darwin/arm64, 6/6
     continuation tokens exact and `cosine=1.00000000` on every family):
     - `helium` (`kyutai/helium-1-preview-2b`, 2L): `argmax=16125`, `maxAbs=7.868e-06`.
     - `glm` (`THUDM/glm-4-9b-chat-hf`, 2L): `argmax=261`, `maxAbs=1.287e-05`.
     - `seed_oss` (`ByteDance-Seed/Seed-OSS-36B-Instruct`, 2L): `argmax=196`, `maxAbs=6.676e-06`.
     - `mixtral` (`mistralai/Mixtral-8x7B-v0.1`, 2L): `argmax=15738`, `maxAbs=8.106e-06`.
     - `olmoe` (`allenai/OLMoE-1B-7B-0924`, 2L): `argmax=1528`, `maxAbs=5.722e-06` (caught & fixed missing per-expert
       `ExpertGate`/`ExpertUp`/`ExpertDown` templates in `internal/runtime/families/arch_wave9_moe.go`).
     - `qwen` (`Qwen/Qwen-1_8B`, 2L): `argmax=29515`, `maxAbs=1.669e-05`.
     - `gpt_bigcode` (`bigcode/gpt_bigcode-santacoder`, 2L): `argmax=46954`, `maxAbs=5.245e-06`.
     - `qwen3_vl_moe` (`Qwen/Qwen3-VL-30B-A3B-Instruct`, 2L): `argmax=27817`, `maxAbs=7.272e-06`.
     - `glm4_moe` (`zai-org/GLM-4.5-Air`, 2L: dense + 128-expert MoE): `argmax=42000`, `maxAbs=5.424e-06`.
     - `hunyuan_v1_moe` (`tencent/Hunyuan-A13B-Instruct`, 1L MoE): `argmax=39867`, `maxAbs=3.433e-05` (caught & fixed
       missing per-expert templates in `arch_wave9_moe.go`; uniform per-layer config lists collapsed for
       `refforward@v0.26.0`, already accepted natively by `goinfer`).
     - `dots1` (`rednote-hilab/dots.llm1.inst`, 2L: dense + 128-expert MoE): `argmax=49855`, `maxAbs=3.815e-06` (caught &
       fixed missing per-expert templates in `arch_wave9_moe.go`).
     - `llama-nsa` (`zen-E/NSA-1B`, 2L): `argmax=93789`, `maxAbs=5.722e-06`.
     - `flint` (`RecursiveSI/flint`, 3L BF16: layers 0–1 dense full/NoPE + layer 2 256-expert sliding-window MoE with
       attention sinks): `argmax=27609`, 6/6 continuation exact, `cosine=1.00000000`, `maxAbs=3.815e-05`.
     - `llama4_text` (`unsloth/Llama-4-Scout-17B-16E-Instruct`, 1L BF16, `int8int8` CPU vs `refforward` `llama3` RoPE
       scaling branch f64): `argmax=17867` (exact), `cosine=0.99974112`, 4/6 continuation exact (caught & fixed composite
       `"llama4"` -> `"llama4_text"` unwrapping in `decoder/config/config.go` and `language_model.` tensor prefix
       detection in `internal/runtime/wbuild/weights_families.go`).
     - `inkling2_loop` (`ggml-org/Inkling-2-Mini-GGUF` `Inkling-2-Mini-Q8_0.gguf`, 4L real-weight Q8_0 slice: layers
       `[0, 5, 6, 11]` -> `[0, 1, 2, 3]`, `block_size=2`, `loop=[2,4) x 2` = 6 visits covering SWA, full attention,
       looped SWA/full + cross-pass controllers, 128-expert top-8 SITU MoE, attention residuals, short convs, softcap
       30.0, unpadded vocab 200058; `decoder/inkling2_real_test.go:TestInkling2Real_dump` at `int8` `DirectLoad: true`
       vs `llama.cpp` 1.2.0 CPU, darwin/arm64): `argmax=137949` (exact), **6/6** greedy continuation tokens exact
       (`137949 31512 34672 21820 18178 23643`), `cosine=0.99853432` across all 200,058 logits.
     - All **17 of 17** previously experimental families (`qwen4_moe`, `minicpm5_moe`, and the 15 above) are now
       `validated` in `testdata/parity/*.json` (`71/71` validated, 2026-12-21): `gpt_bigcode`, `qwen`, `llama-nsa`, and
       `helium` via full-model `full-forward-oracle` gates (`decoder/real_oracle_test.go:TestGPTBigCodeReal_gate`,
       `decoder/real_oracle_test.go:TestQwen1Real_gate`, `decoder/real_oracle_test.go:TestLlamaNSAReal_gate`,
       `decoder/real_oracle_test.go:TestHeliumReal_gate` on released checkpoints at f32 vs `refforward` float64,
       `cosine=1.000000` and 8/8 greedy continuation exact), and the remaining 13 families via `layer-slice`.

### Releases 2026-12-04 – 12-19, filtered

- **Watch — Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 2026-12-17, Mistral 5 Ecosystem
  Open-Weight License): co-pretrained with NVIDIA; per its card, 72 sublayers in a "GDP linear-attention hybrid" with
  sparse-MQA attention, 512 routed experts top-10 plus a shared expert ("shortcut MoE"), and MTP. MXFP4 weights only,
  served by Mistral's own vLLM fork; no transformers reference, so it fails the oracle gate today. Revisit when
  transformers or mainline llama.cpp supports it. (2027-01-01: mainline llama.cpp does; transformers does not yet. See "Field check —
  2027-01-01", item 6.)
- **Out by rule 2:** Mistral 5 Flash Preview (422B-A24B), DeepSeek-V4.1-Flash-1214 (552B), Ling 3.2 Flash (560B-A25B),
  Kimi K3.1 Pro.
- **Already served (fine-tunes of shipped families):** SmolSwarm-9B (Qwen3.5-9B), SLM4ALL-v1 (134.5M, llama), Inkling
  2 Mini Base (`inkling2_loop`). TÜBİTAK's Bilge 9B / 27B not checked.
- **Low-bit:** Loyal 6GB (Loyal AI, 2026-12-17, Apache-2.0) is another ternary Qwen3.8-27B GGUF (6.16 GB); its format
  was not checked — the Hadamard guard declines it only if it carries the `prism.hadamard.` marker. The ggml IQ / TQ
  types are still unread.
- **Low priority:** Ai2's Molmo 3 4B / 8B (2026-12-03, Apache-2.0) — a vision-language model for 3D grounding with
  custom code (Molmo 2 was Qwen3-4B + SigLIP 2); backbone not checked; the multimodal track's call.
- **Out of scope:** Qwen-Image-2.1 (image generation), TranscribePsy2 (speech), Kumo-Labs TLP (a tabular encoder + LoRA
  on Nemotron 3 Nano).

## Top of the list — Qwen4-35B-A3B (2026-12-04)

> Read 2026-12-04 from the posted `config.json`, the model card, the repo's file listing and the Hugging Face launch post.
> This overtakes the 2026-12-01 check's "no open-weight Qwen4 exists yet", written three days earlier.

> **Status 2026-12-21:** the forward, 4-layer real-weight slice check (`validated` via `layer-slice`), GGUF loader,
> vision tower (`b848b73b1`), tokenizer, chat encoding, built-in MTP speculative loop, and CUDA + Metal + WebGPU
> residency have landed — see the 2026-12-19 section above.

**The first mid-size checkpoint of the Qwen4 architecture, under Apache-2.0, and the trigger the Qwen3.8-Flash-Next
scoping note was waiting for.** `Qwen/Qwen4-35B-A3B` (2026-12-04): `model_type` `qwen4_moe`
(`Qwen4MoeForConditionalGeneration`), text `qwen4_moe_text`, vision `qwen4_moe_vision`. Not registered in goinfer today;
an unregistered `model_type` declines at load. Day-0 support in transformers (loads through `AutoModelForMultimodalLM`
with no remote code and no `modeling_*.py` in the repo), llama.cpp, vLLM, SGLang and oMLX; GGUF Q4_K_M / Q6_K / Q8_0
and an FP8 build exist. The early r/LocalLLaMA reaction is strong (fast, thinks less than Qwen3.8-27B).

**Shape (config):** hidden 2,048, 40 layers = 10 × (3 Gated DeltaNet → MoE, then 1 Qwen Sparse Attention → MoE),
vocab 248,320, untied head, 1M context, m-RoPE (interleaved, sections 11/11/10, partial 0.25, theta 1e7). ~35B
backbone with ~3.8B active, plus a ~20.5B n-gram embedding table, ~56–57B on disk (BF16 repo 114 GB).

| piece | config | goinfer today |
|---|---|---|
| Gated DeltaNet (30 layers) | 16 K / 32 V linear heads, head_dim 128, conv kernel 4, `output_gate_type` `sigmoid` | shipped (`internal/runtime/families/arch_qwen3_5_moe.go:qwen35Architecture`); read the gate from the modeling code — `internal/runtime/families/arch_qwen3_5.go:qwen35DenseArchitecture` records that Qwen 3.5's config said `swish` while its code used sigmoid |
| MoE | 256 experts, top-8, 1 shared, expert dim 512 | shipped — the same 256-expert shape as `qwen3_5_moe`, streamed by the expert pager (`internal/runtime/paging/moepaging.go`) |
| Vision tower | depth 27, hidden 1,152, patch 16, out 2,048 | likely the Qwen3.5/3.8 tower; confirm by tensor names |
| **Qwen Sparse Attention** (10 layers) | 16 Q / 2 KV heads, head_dim 256; indexer 4 heads + 1 KV head, head_dim 128, blocks of 4, budget 2,048 tokens | **new** — learned block-sparse selection over the model's own context |
| **4-stream gated residual** | `hc_count` 4, `hc_lowrank` 256 (= hidden/8) | **new** — widens the single residual stream the shared forward spine (`internal/runtime/cpuengine/forwardn.go`) assumes; blast radius over every family's parity hash |
| **n-gram embedding** | layer 2 only (`ple_layer_ids` [2]), trigram hashing, 8 heads per n-gram, 10M-entry base vocab, a short conv of kernel 4 | **new** table, but the lookup is sparse (the launch post says 16 rows per token) and fits disk-resident paging; the conv may reuse LFM2's short-conv mixer (`decoder/arch/features.go:FeatShortConv`) |
| MTP | 1 full-attention layer | optional, later — llama.cpp reports +22% decode with it |

**Hardware:** int4 experts are ~18–20 GB, so the 16 GB Mac needs expert streaming (as Qwen3.6-35B-A3B already does)
with the n-gram table left on disk; the 62 GB Linux box holds it at int4. **Oracle:** native transformers is the
house-standard reference, but a full BF16 forward (114 GB) does not fit the 62 GB box — the Qwen3-Next G5 precedent
(a 4-layer slice oracle) applies, alongside a tiny synthetic golden.

**Cost:** weeks, not days — QSA (L) and the gated residual (M–L, mostly blast radius) dominate; n-gram embedding (M);
MoE and DeltaNet ride shipped code. The private Qwen3.8-Flash-Next scoping note carries the full breakdown, updated
2026-12-04 against this config.

## Next up — 2026-10-15 field check

A sweep of open-weight releases from mid-August to 2026-10-15, filtered by the selection rule
below. Every config fact here was read from the posted `config.json` or model card on
2026-10-15, not from coverage. The field's headline releases this period are 300B–1T and fail
rule 2 outright (listed under Watching). What is left is short:

1. **Muse Glimmer 30B (Meta, 2026-08-10, Apache 2.0) — the one new family worth building.**
   `model_type` `muse_glimmer`, text `muse_glimmer_text`. Dense, 52 layers, 32 query / 2 KV
   heads, head_dim 128, vocab 202,048, untied head. `layer_types` is three
   `sliding_attention` (window 2,048) to one `full_attention`, and `layer_rope_theta` is 0 on
   the full layers — NoPE globals, the interleave Command-R7B and SmolLM3 already run. Also in
   the config: `final_logit_softcapping` 20 (Gemma 2 has the softcap), `output_multiplier`
   0.196 (a logit scale, like Command-R's), `qk_scale_factor` 3.87 and a separate
   `post_norm_eps` (suggests sandwich norms; verify). Meta's blog describes **gated** GQA and
   per-head QK RMSNorm, and neither appears in the config — the modeling file
   (`modeling_muse_glimmer.py`) is the source for both before any estimate. If the gate is the
   sigmoid head-wise output gate Spark-X2.5 already has, this is adapter composition, not new
   kernels. Why it ranks first: GGUF and llama.cpp support from day 0, an official DFlash
   block-diffusion drafter (block 16) that is the vendor-blessed demo
   [`spec/08-dspark-dflash.md`](spec/08-dspark-dflash.md) wanted (Laguna's was the last), and
   Meta positions it for local always-on agents, which is this engine's lane. **Hardware:**
   int4 is ~15–16 GB, so not resident on the 16 GB M1 Pro; the Linux box runs it. An HF
   reference forward at bf16 is ~60 GB against 62 GB of host RAM — plan the oracle (layer
   streaming, or the llama.cpp route in
   a private task doc I2) before estimating.
   Text decoder first; the 2B Perception Encoder tower follows [`multimodal.md`](multimodal.md)'s
   policy.

2. **Low-bit read formats — a format bet, not a family bet.** goinfer reads 15 ggml types
   ([`quantization.md`](quantization.md)); it does not read `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`,
   `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, or NVFP4. That now blocks real files, not hypothetical
   ones: Nemotron 3.5 Bolt's official 24 GB build (experts at IQ2_XXS, Mamba layers NVFP4,
   embeddings and head Q8_0), and Unsloth's dynamic quants, which mix the IQ types. NVFP4 was
   already flagged as L-08 in [`completed/audit-2026-09-02.md`](completed/audit-2026-09-02.md);
   the MXFP4 and fp8 e4m3 readers are two-thirds of it. Reading a low-bit file is policy-clean
   here — quantization.md reads Q2_K for the GLM-4.5-Air and Llama-4-Scout gates and declines
   only to *recommend* it. **One cheap guard first, independent of the rest:** PrismML's
   Ternary Bonsai 2 27B (a `qwen35` GGUF — Qwen3.8-27B, an architecture goinfer already runs —
   at 1.75 bits/weight, 5.95 GB) ships in fork-only packings `PTQ1_0` and `PQ2_0` that the GGUF
   metadata labels `TQ1_0` and `Q2_0`, and its card warns stock llama.cpp loads the `Q2_0`-labelled
   file silently into garbage. Check what goinfer does with those two files today, and make it a
   named decline if it is anything else. Supporting PrismML's packings themselves means chasing
   a fork; wait until they are upstreamed.

3. **Mistral Small 4 (119B-A6.5B, Apache 2.0) — a routing guard now, an adapter later.** The
   checkpoint's outer `model_type` is `mistral3` (`Mistral3ForConditionalGeneration`) and its
   `text_config.model_type` is **`mistral4`**: MLA (`kv_lora_rank` 256, `q_lora_rank` 1024),
   128 routed experts top-4, `first_k_dense_replace` 0, 36 layers. goinfer resolves the outer
   key (`internal/runtime/families/arch_mistral3.go:ministral3Architecture` documents that loadConfig re-applies it
   last), so this checkpoint is handed to the dense Ministral 3 adapter. The guard: decline a
   `mistral3` wrapper whose text config is `mistral4`, with a message that says so. The
   adapter is DeepSeek-V3-shaped substrate (MLA + routed MoE) — verify router scoring and
   tensor names before calling it an alias. Int4 is ~60 GB: Linux box with expert streaming
   only. Mistral Large 4 (2026-10-06) is likely the same text type — check its config at
   pickup, not before.

4. **Nemotron 3.5 Bolt 74B-A9B (NVIDIA, 2026-10-15, OpenMDW-1.1) — watch.** A Mamba-2 /
   attention hybrid with **LatentMoE** (top-9) and a C-RADIO v4-H vision tower. LatentMoE is
   the primitive this doc already deferred for Nemotron Super; the 24 GB build needs item 2's
   formats; a BF16 checkpoint exists. Ships its own DFlash drafter. Re-rank if item 2 lands.

**Already served by an existing adapter (no work, confirmed by config):** MiniCPM5-2B is a
plain `LlamaForCausalLM`; Gemma 4 12B is `gemma4_unified_text`, registered under
`internal/runtime/families/arch_gemma4.go:Gemma4Architecture`; Mistral Medium 3.5 (below). Xiaomi's
MiMo-V2.6-Distill-Qwen-9B is a Qwen3.5-9B fine-tune, so expected to be `qwen3_5` — not checked.

## Field check — 2026-10-26 (an Ollama engineer's list of releases, 2026-10-11 to 10-25)

Read from the list and the sources named here, 2026-10-26. Nothing new to build now; the owner keeps new work behind the
current tracks.

- **Already handled:**
  - EmbeddingGemma-2: shipped in v0.22.0.
  - Flint: `completed/task-flint-2026-10.md`, shipped (F0–F5).
  - Clef-flash: route C.
  - Nemotron 3.5 Bolt E4B: NVIDIA's post-training of Gemma 4 E4B (8B total, 4B effective, 64K context, Q4_K_M GGUF of
    6.18 GB). Expected to be a `gemma4` checkpoint swap; its Gate 0 checks the architecture, the license and the chat
    template's reasoning toggle and tool format. Its DFlash drafter is a candidate windowed target for SP0
    (`completed/task-forward-architecture-2026-10.md` §6a).
  - Bolt 74B-A9B: item 4 above, unchanged.
- **Out:**
  - Nemotron 3.5 Super (120B-A12B, vision, ~76 GB in NVFP4): rule 2.
  - Phonon (Gradium, a 40M text-to-speech model): speech output is out of scope.
  - Cloud-only on Ollama: Beam, Muse-spark-open, MiniMax M3.1 Flash, Mistral Large 4, DeepSeek V4.1 Flash. No action;
    Mistral Large 4's config check stays at pickup (item 3 above).
- **Bonsai-2: the format question changed (item 2's guard).**
  - Ollama serves PrismML's 2B, 4B, 9B and 27B as `qwen35` GGUFs in `Q2_0` only.
  - OrcaRouter reads upstream llama.cpp as running `Q2_0` and rejecting `PQ2_0` and `PTQ1_0`.
  - Item 2 says PrismML's `PQ2_0` files carry a `Q2_0` label and load silently into garbage. Whether Ollama's files are a
    true upstream `Q2_0` or the relabelled `PQ2_0` is what the guard must check first.
  - The other reason `completed/task-ternary-weights.md` closed (quality figures that are PrismML's own, unreproduced)
    still stands.
- **Decision models: 11 of the 17 local releases.** Ollama 0.35 serves `/v1/systemone`. The facts, and the owner's call
  to keep the work parked until the current tracks are done, are in `tasks/parked/task-constrained-confidence.md`
  (2026-10-26 note). For this backlog:
  - most are Qwen3.5 or Gemma 4 E-model recipes on families goinfer runs;
  - Laya, NLI, Decima and Largha need an encoder family (ModernBERT, DeBERTa or mmBERT) goinfer did not have then
    (2026-12-20..21: ModernBERT and DeBERTa-v2/v3 `/v1/rerank` cross-encoders and Clairic `/v1/systemone` typed
    extraction landed; mmBERT and System-One NLI/Laya/Decima/Largha head wiring remain open);
  - d1 needs `lfm2` on a GPU.

## Field check — 2026-11-03 (releases 2026-10-26 to 11-03)

> Drafted by Gemini from posted config.json files and model cards, 2026-11-03, and read by the coordinator; not
> independently re-fetched. Each candidate's Gate 0 re-reads its config before any estimate.
> Summary: CHEAP: LFM3-1.7B (new `lfm3`, the `lfm2` family plus sliding attention, partial RoPE, a head-wise gate and
> sandwich norms; CPU until a GPU has short-conv), Nanbeige4.3-33B (plain `llama`, nobara only), the MiniCPM-OCR-1.0
> text decoder (`qwen3_5_text` behind a new outer key), Nemotron 3.5 Bolt E4B (confirmed `gemma4`). EXPENSIVE:
> SenseNova-Loop-9B (looped layers with per-pass cache state, plus mHC). Mistral Large 4 posted and is out by rule 2;
> the Mistral Small 4 guard stands. The Bonsai-2 guard must key on its Hadamard-rotated weights, not only the tensor types.

Field check for this doc covering open-weight releases from **2026-10-26 to 2026-11-03** and updates to **Next up** (2026-10-15 and 2026-10-26) and **Watching**. Selection rule (this doc): (1) weights and `config.json` posted, not announced; (2) fits the **16 GB M1 Pro** or **8 GB RTX 2070 SUPER** at int4 (or 62 GB host RAM for an HF oracle forward), or is a new version of a family `goinfer` already runs ([`internal/runtime/families/registry.go`](../internal/runtime/families/registry.go)). All config facts below come from the posted `config.json`, `modeling_*.py`, or model card.

---

## Releases passing the selection rule (2026-10-26 – 2026-11-03)

### 1. LFM3-1.7B / LFM3-1.7B-Base and LFM3-VL-2B

- **Name:** `LiquidAI/LFM3-1.7B` ([HF card](https://huggingface.co/LiquidAI/LFM3-1.7B)), `LiquidAI/LFM3-1.7B-Base` ([HF card](https://huggingface.co/LiquidAI/LFM3-1.7B-Base)), `LiquidAI/LFM3-VL-2B` ([HF card](https://huggingface.co/LiquidAI/LFM3-VL-2B)); Ollama `lfm3` ([library](https://ollama.com/library/lfm3)) and `lfm3-vl` ([library](https://ollama.com/library/lfm3-vl)).
- **Maker:** Liquid AI ([LiquidAI org](https://huggingface.co/LiquidAI)).
- **Date:** 2026-10-27 ([HF card](https://huggingface.co/LiquidAI/LFM3-1.7B), [Ollama v0.40.11–v0.40.13](https://github.com/ollama/ollama/releases)).
- **License:** LFM Open License v1.0 (`lfm1.0`; free for research/personal and commercial under $10M annual revenue; [LICENSE](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)).
- **`model_type` / `architectures` (`config.json`):**
  - Text ([`LFM3-1.7B/config.json`](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json)): `"model_type": "lfm3"`, `"architectures": ["Lfm3ForCausalLM"]`; 24 layers (`hidden_size: 2048`, `intermediate_size: 7680`, `num_attention_heads: 16`, `num_key_value_heads: 4`, `head_dim: 128`, `vocab_size: 128000`, `norm_eps: 1e-05`, `tie_word_embeddings: true`, `use_sandwich_norm: true`, `conv_L_cache: 7`, `conv_bias: false`, `sliding_window: 256`); tri-hybrid `layer_types` with 13 `"conv"`, 5 `"sliding_attention"`, and 6 `"full_attention"` layers; `rope_parameters` sets `full_attention` (`rope_theta: 1000000.0`, `partial_rotary_factor: 0.5`) and `sliding_attention` (`rope_theta: 10000.0`, full rotary).
  - VL ([`LFM3-VL-2B/config.json`](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/main/config.json)): outer `"model_type": "lfm3_vl"`, `"architectures": ["Lfm3VlForConditionalGeneration"]`, nested `text_config.model_type: "lfm3"`, plus 14-layer hybrid conv/attention `vision_config`.
- **Size:** 1.73B text (~1.0 GB int4, ~3.5 GB BF16) and 2.0B VL (~1.3 GB int4) ([HF card](https://huggingface.co/LiquidAI/LFM3-1.7B), [Ollama `lfm3`](https://ollama.com/library/lfm3)). Fits both the 8 GB RTX 2070 SUPER and 16 GB M1 Pro, and is the new version of the shipped `lfm2` family ([`internal/runtime/families/arch_lfm2.go`](../internal/runtime/families/arch_lfm2.go)).
- **Existing `goinfer` adapter check:** **No.** [`internal/runtime/families/registry.go`](../internal/runtime/families/registry.go) registers `"lfm2"` and `"lfm2_vl"`, not `"lfm3"` or `"lfm3_vl"`, and, as of 2026-11-03, `validateLFM2` in `decoder/config.go` rejected any `layer_types` entry outside `"conv"` and `"full_attention"` (that check moved with the adapters in 716e0443b; re-read it at Gate 0).
- **New primitives needed:** **None (composition over shipped primitives + 1 program hook).** Per [`modeling_lfm3.py`](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/modeling_lfm3.py), LFM3's four deltas over `lfm2` ([`internal/runtime/families/arch_lfm2.go`](../internal/runtime/families/arch_lfm2.go)) already exist in `decoder`: (1) `"sliding_attention"` layers (`SlidingWindow: 256`, `IsGlobalLayer`); (2) per-layer-type RoPE theta and `partial_rotary_factor: 0.5` (`parseRopeParameters`, `RotaryDim`/`RotaryDimLocal` as in [`internal/runtime/families/arch_laguna.go`](../internal/runtime/families/arch_laguna.go) and [`internal/runtime/families/arch_spark2_5.go`](../internal/runtime/families/arch_spark2_5.go)); (3) head-wise sigmoid attention gate `gate_proj: Linear(2048, 16, bias=False)` (`AttnGate: GateSigmoid` as in [`internal/runtime/families/arch_spark2_5.go`](../internal/runtime/families/arch_spark2_5.go)); (4) `NormSandwich4` (`operator_norm`, `post_operator_norm`, `ffn_norm`, `post_ffn_norm`), where [`decoder/program.go`](../decoder/program.go) (`a.isConvLayer(l)`) currently hardcodes `NormPre2` on conv layers and needs to emit `slotPostAttn`/`slotPostMLP` when `NormSandwich4` is active. (Like `lfm2`, `lfm3` stays CPU-only until a GPU backend implements `FeatShortConv`.)
- **Cost class:** **CHEAP** (days — adapter wiring, conv-layer `NormSandwich4` emission in [`decoder/program.go`](../decoder/program.go), and tensor-name mapping; VL vision encoder follows [`docs/multimodal.md`](multimodal.md)).

### 2. MiniCPM-OCR-1.0 and MiniCPM-OCR-Jev

- **Name:** `openbmb/MiniCPM-OCR-1.0` ([HF card](https://huggingface.co/openbmb/MiniCPM-OCR-1.0)) and `openbmb/MiniCPM-OCR-Jev` ([HF card](https://huggingface.co/openbmb/MiniCPM-OCR-Jev)).
- **Maker:** OpenBMB ([openbmb org](https://huggingface.co/openbmb)).
- **Date:** 2026-10-28 ([OCR-1.0 card](https://huggingface.co/openbmb/MiniCPM-OCR-1.0), [OCR-Jev card](https://huggingface.co/openbmb/MiniCPM-OCR-Jev)).
- **License:** Apache-2.0 ([OCR-1.0 README](https://huggingface.co/openbmb/MiniCPM-OCR-1.0/blob/main/README.md), [OCR-Jev README](https://huggingface.co/openbmb/MiniCPM-OCR-Jev/blob/main/README.md)).
- **`model_type` / `architectures` (`config.json`):**
  - `MiniCPM-OCR-1.0` ([`config.json`](https://huggingface.co/openbmb/MiniCPM-OCR-1.0/blob/main/config.json)): outer `"model_type": "minicpm_ocr"`, `"architectures": ["MiniCPMOcrForConditionalGeneration"]`; nested `text_config` has `"model_type": "qwen3_5_text"`, 24 layers (`hidden_size: 1024`, `intermediate_size: 3584`, `head_dim: 256`, `full_attention_interval: 4`, `linear_conv_kernel_dim: 4`, `linear_key_head_dim: 128`, `attn_output_gate: true`, 3:1 `"linear_attention"` / `"full_attention"` Gated DeltaNet hybrid); `vision_config` has `"model_type": "minicpm_ocr_vision"` (SigLIP + window-attention resampler with `insert_layer_id: 6`).
  - `MiniCPM-OCR-Jev` ([`config.json`](https://huggingface.co/openbmb/MiniCPM-OCR-Jev/blob/main/config.json)): outer `"model_type": "qwen3_5"`, `"architectures": ["Qwen3_5ForConditionalGeneration"]`, `"problem_type": "single_label_classification"`; nested `text_config` has `"model_type": "qwen3_5_text"`, 24 layers (`hidden_size: 2048`, `intermediate_size: 6144`, `head_dim: 256`, `full_attention_interval: 4`, `linear_conv_kernel_dim: 4`).
- **Size:** 1.3B (`MiniCPM-OCR-1.0`, ~0.8 GB int4 / ~2.6 GB BF16) and 2.0B (`MiniCPM-OCR-Jev`, ~1.2 GB int4 / ~4.0 GB BF16) ([OCR-1.0 card](https://huggingface.co/openbmb/MiniCPM-OCR-1.0), [OCR-Jev card](https://huggingface.co/openbmb/MiniCPM-OCR-Jev)). Both fit the 8 GB RTX 2070 SUPER and 16 GB M1 Pro, and both text decoders are `qwen3_5_text` ([`internal/runtime/families/arch_qwen3_5.go`](../internal/runtime/families/arch_qwen3_5.go)).
- **Existing `goinfer` adapter check:**
  - `MiniCPM-OCR-1.0`: **Text backbone landed & verified (2026-12-20); full VLM open.** `decoder/config/config.go` unwraps outer `"model_type": "minicpm_ocr"` with nested `"text_config.model_type": "qwen3_5_text"` to `"qwen3_5"` (tensors under `model.language_model.*`). Full 24-layer real `openbmb/MiniCPM-OCR-1.0` text decoder verified against `refforward@v0.26.0` f64 (`decoder/real_slice_oracle_test.go:TestRealSlice_realWeightOracle`, darwin/arm64 CPU): f32 `argmax=900` (exact), **6/6** continuation exact, `cosine=1.00000000`, `maxAbs=4.840e-05`; `int8int8` `argmax=900` (exact), `cosine=0.95749450`.
  - `MiniCPM-OCR-Jev`: Outer `"model_type": "qwen3_5"` **is** registered ([`internal/runtime/families/registry.go`](../internal/runtime/families/registry.go)), **but** it replaces `lm_head` with a binary classification head (`problem_type: "single_label_classification"`) for OCR quality scoring (`0..1`), making it a trained-head verifier ([`docs/tasks/parked/task-constrained-confidence.md`](tasks/parked/task-constrained-confidence.md) Route B/C).
- **New primitives needed:** None for the `qwen3_5_text` decoder; `MiniCPM-OCR-1.0` needs the SigLIP + mid-layer window-attention resampler (`insert_layer_id: 6`, `4x` token compression) in `aikit` for vision-in OCR, and `MiniCPM-OCR-Jev` needs its binary classifier readout head.
- **Cost class:** **CHEAP** for text-decoder / verifier-head wiring on `qwen3_5` (days); vision encoder + resampler follows [`docs/multimodal.md`](multimodal.md).

### 3. SenseNova-Loop-9B-Preview

- **Name:** `sensenova/SenseNova-Loop-9B-Preview` ([HF card](https://huggingface.co/sensenova/SenseNova-Loop-9B-Preview)).
- **Maker:** SenseTime / SenseNova ([sensenova org](https://huggingface.co/sensenova)).
- **Date:** 2026-10-30 ([HF card](https://huggingface.co/sensenova/SenseNova-Loop-9B-Preview)).
- **License:** Apache-2.0 ([README](https://huggingface.co/sensenova/SenseNova-Loop-9B-Preview/blob/main/README.md)).
- **`model_type` / `architectures` (`config.json`):** Outer `"model_type": "sensenova_loop"`, `"architectures": ["SenseNovaLoopForConditionalGeneration"]` ([`config.json`](https://huggingface.co/sensenova/SenseNova-Loop-9B-Preview/blob/main/config.json)); `text_config` has 32 physical layers (`hidden_size: 4096`, `intermediate_size: 12288`, `num_attention_heads: 16`, `num_key_value_heads: 4`, `head_dim: 256`, `linear_conv_kernel_dim: 4`, `attn_output_gate: true`, `full_attention_interval: 4`, 3:1 `"linear_attention"` / `"full_attention"` Gated DeltaNet hybrid, `max_position_embeddings: 262144`) plus `loop_settings: {"counts": [2], "start": 4, "end": 28, "eval_count": 2}` (physical layers 4..27 execute twice in sequence for 56 effective layer steps).
- **Size:** 9B parameters (~5.5 GB int4, ~18 GB BF16) ([HF card](https://huggingface.co/sensenova/SenseNova-Loop-9B-Preview)). Fits both the 16 GB M1 Pro and 8 GB RTX 2070 SUPER at int4, and 62 GB host RAM at BF16.
- **Existing `goinfer` adapter check:** **No.** `"sensenova_loop"` is not registered in [`internal/runtime/families/registry.go`](../internal/runtime/families/registry.go).
- **New primitives needed:** While per-layer mixers match `qwen3_5` ([`internal/runtime/families/arch_qwen3_5.go`](../internal/runtime/families/arch_qwen3_5.go)), [`modeling_sensenova_loop.py`](https://huggingface.co/sensenova/SenseNova-Loop-9B-Preview/blob/main/modeling_sensenova_loop.py) introduces two architectural primitives `goinfer` lacks:
  1. **Looped layer schedule with per-visit cache state:** 32 physical weight layers unroll to 56 execution steps (`loop_settings`), with distinct KV and Gated DeltaNet recurrent slots per loop pass — breaking the 1:1 physical-layer-to-cache-slot invariant in `kvgeometry.go`, `statebytes.go`, and the runners.
  2. **2-stream Manifold-Constrained Hyper-Connections (mHC):** Sinkhorn / log-space row-column doubly-stochastic mixing across two parallel residual streams in the looped block (the same hyper-connection primitive family noted on DeepSeek V4-Flash and GLM-5.3-Flash in this doc).
- **Cost class:** **EXPENSIVE** (weeks — decoupled weight-layer vs. state-slot indexing + 2-stream mHC residual mixer).

### 4. Nanbeige4.3-33B / Nanbeige4.3-33B-Base

- **Name:** `Nanbeige/Nanbeige4.3-33B` ([HF card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)) and `Nanbeige/Nanbeige4.3-33B-Base` ([HF card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-Base)).
- **Maker:** Nanbeige LLM Lab / BOSS Zhipin ([Nanbeige org](https://huggingface.co/Nanbeige)).
- **Date:** 2026-10-25/26 ([HF card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)).
- **License:** Apache-2.0 ([README](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/main/README.md)).
- **`model_type` / `architectures` (`config.json`):** `"model_type": "llama"`, `"architectures": ["LlamaForCausalLM"]` ([`config.json`](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/main/config.json)); 52 layers, `hidden_size: 7168`, `intermediate_size: 22016`, `num_attention_heads: 56`, `num_key_value_heads: 8` (`head_dim: 128`), `vocab_size: 166912`, `rms_norm_eps: 1e-05`, `rope_theta: 120000000`, `max_position_embeddings: 524288`, `attention_bias: false`, `mlp_bias: false`, `hidden_act: "silu"`.
- **Size:** 33B dense (~17 GB int4, ~66 GB BF16) ([HF card](https://huggingface.co/Nanbeige/Nanbeige4.3-33B)). Above the 8 GB card and tight on the 16 GB M1 Pro at int4 (fits the 62 GB Linux host at int4), **and** passes as a new checkpoint on a family `goinfer` already runs (`"llama"`).
- **Existing `goinfer` adapter check:** **Yes.** Directly served by `"llama": llamaArchitecture` ([`internal/runtime/families/arch_llama.go`](../internal/runtime/families/arch_llama.go), [`internal/runtime/families/registry.go`](../internal/runtime/families/registry.go)).
- **New primitives needed:** **None** (verify chat template and `eos_token_id: [2, 166101]` at Gate 0).
- **Cost class:** **CHEAP** (days — zero-code checkpoint swap on `llama`).

---

## Inspected releases in window filtered out by scope

- **`DiffuSpace/Clover-35B-A3B-Preview`** (DiffuSpace, 2026-10-28, Apache-2.0; [`config.json`](https://huggingface.co/DiffuSpace/Clover-35B-A3B-Preview/blob/main/config.json)): `"model_type": "clover_moe"`, `"architectures": ["CloverMoeModelLM"]`, 40 layers, 256 experts top-8 + 1 shared (35B total / 3B active, converted from `Qwen3.6-35B-A3B`). Per [`modeling_clover_moe.py`](https://huggingface.co/DiffuSpace/Clover-35B-A3B-Preview/blob/main/modeling_clover_moe.py) and [`llama.cpp` PR #31306](https://github.com/ggml-org/llama.cpp/pull/31306), it is a **block-diffusion LM** — excluded by this doc ("Explicitly out of scope: Diffusion LMs").
- **`tencent/Hy-SimulMT-30B-A3B`** (Tencent Hunyuan, 2026-10-26, Apache-2.0; [`config.json`](https://huggingface.co/tencent/Hy-SimulMT-30B-A3B/blob/main/config.json)): `"model_type": "hy_v3"`, `"architectures": ["HYV3SpeechForCausalLM"]`. Speech/voice-cloning simultaneous translation — audio/speech output is out of scope (this doc).
- **`LiquidAI/LFM3-Audio-2B` & `LiquidAI/LFM3-Omni-2B`** (Liquid AI, 2026-10-27, `lfm1.0`; [Audio](https://huggingface.co/LiquidAI/LFM3-Audio-2B), [Omni](https://huggingface.co/LiquidAI/LFM3-Omni-2B), [Ollama `lfm3-audio`](https://ollama.com/library/lfm3-audio), [Ollama `lfm3-omni`](https://ollama.com/library/lfm3-omni)) and **`MayaResearch/Maya-2-Native`** ([HF card](https://huggingface.co/MayaResearch/Maya-2-Native)): speech/audio generation — out of scope (this doc).

---

## Changes to items already in "Next up" and "Watching"

1. **Mistral Large 4 ("Le Chonk", `mistralai/Mistral-Large-4-1T-A52B`) — weights posted 2026-10-29; refutes the `mistral4` alias hypothesis ("Next up" #3 & 2026-10-26 check):**
   - **Update:** Open weights dropped 2026-10-29 at [`mistralai/Mistral-Large-4-1T-A52B`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) ([`config.json`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/config.json), [Ollama `mistral-large-4`](https://ollama.com/library/mistral-large-4)) under the **Mistral Ecosystem Open-Weight License** (MIT-derived with a MaaS restriction, not Apache-2.0).
   - **Config check:** Outer `"model_type": "mistral_large4"` (`"architectures": ["MistralLarge4ForConditionalGeneration"]`) and `text_config.model_type: "mistral_large4"` (`"architectures": ["MistralLarge4ForCausalLM"]`). Unlike Mistral Small 4 (`119B-A6.5B`, outer `"mistral3"` / inner `"mistral4"`), Large 4 **does not** hit the `"mistral3"` outer-key collision in [`internal/runtime/families/arch_mistral3.go`](../internal/runtime/families/arch_mistral3.go); `resolveArchitecture` cleanly rejects `"mistral_large4"`. Architecturally it is **not** plain `mistral4`: its 72-layer `text_config` (`hidden_size: 6144`, `kv_lora_rank: 512`, `q_lora_rank: null`, 128 routed experts top-4 + 1 shared) adds **DeepSeek Sparse Attention (DSA)** with a 32-head (`head_dim: 128`) top-2048 token-selection `indexer` (`"full"` and `"shared"` indexer modes after 17 dense layers, NoPE every 4th layer), **cross-layer KV sharing** (every 4th layer from layer 39 reuses layer 35's KV latent), and **LeRoPE** + YaRN to 1M context ([`config.json`](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/config.json)). Moves to **Out by rule 2** (1.05T total / 52B active), and item 3's `mistral3` -> `mistral4` guard only needs to cover Mistral Small 4.
2. **Ternary Bonsai 2 (`PrismML/Ternary-Bonsai-2-*`) — 2026-10-26 `Q2_0` guard question resolved ("Next up" #2 & 2026-10-26 check):**
   - **Update:** PrismML ships three GGUF packings (`PTQ1_0` ~1.75–1.83 bpw, `PQ2_0` ~2.13–2.20 bpw, and standard `Q2_0` ~2.28–2.33 bpw; [`PrismML/Bonsai-2-27B-GGUF`](https://huggingface.co/PrismML/Bonsai-2-27B-GGUF), [prismml.com](https://prismml.com)). Even standard `Q2_0` files output gibberish on stock `llama.cpp` prior to [`b11556`](https://github.com/ggml-org/llama.cpp/releases/tag/b11556) because Bonsai-2 folds a **blockwise Hadamard rotation** into the weights that requires a matching runtime Hadamard activation transform on every forward pass. Item 2's GGUF guard must decline Bonsai-2 / Hadamard-rotated GGUFs via metadata, not only `TQ1_0`/`PQ2_0` tensor types.
3. **Nemotron 3.5 Bolt E4B (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`) — Gate 0 config and license verified (2026-10-26 check):**
   - **Update:** [`config.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/blob/main/config.json) (and [`Bolt-E4B-4GB`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB), featured in NVIDIA's 2026-10-30 [Halloween post](https://huggingface.co/blog/nvidia/nemotron-halloween)) has outer `"model_type": "gemma4"`, `"architectures": ["Gemma4ForConditionalGeneration"]`, and `text_config` (`hidden_size: 2560`, `num_hidden_layers: 42`, `enable_moe_block: false`) under **NVIDIA OpenMDW-1.1** — confirming it resolves directly through `"gemma4": gemma4Architecture` ([`internal/runtime/families/arch_gemma4.go`](../internal/runtime/families/arch_gemma4.go)) as a **CHEAP** checkpoint swap.
4. **Decision models (`d1` and `d3`) — new 2B `d1` on LFM3 and `d3` on Qwen3.5 (2026-10-26 check):**
   - **Update:** On 2026-10-27 Liquid AI posted smaller 2B decision models [`LiquidAI/d1-2B`](https://huggingface.co/LiquidAI/d1-2B/blob/main/config.json) (`"model_type": "lfm3_vl"`, `"architectures": ["D1Model"]`) and [`LiquidAI/d1-Omni-2B`](https://huggingface.co/LiquidAI/d1-Omni-2B/blob/main/config.json) ([Ollama `d1`](https://ollama.com/library/d1), [Ollama v0.40.12](https://github.com/ollama/ollama/releases)), moving `d1` from 3B `lfm2` to 2B `lfm3_vl` + `D1Model` head. `vllm-sr` posted `d3-nano`/`mini`/`flash`/`ultra` (2B/4B/9B/27B; [`vllm-sr`](https://huggingface.co/vllm-sr), [Ollama `d3`](https://ollama.com/library/d3), [Ollama v0.40.11](https://github.com/ollama/ollama/releases)) with `"model_type": "qwen3_5"` (`Qwen3_5Model`, served by `qwen35DenseArchitecture` in [`internal/runtime/families/arch_qwen3_5.go`](../internal/runtime/families/arch_qwen3_5.go)).
5. **Watching & Out-by-rule-2 items (2026-10-26 – 2026-11-03):**
   - **Kimi K3 / Kimi K3.1 Pro:** Moonshot announced **Kimi K3.1 Pro** (same 2.8T total / 104B active `kimi_k3` hybrid: 69 KDA + 24 gated-MLA layers, 896 routed + 2 shared LatentMoE experts top-16; [`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3), [kimi.ai](https://kimi.ai)) with weights scheduled for 2026-11-04. Still out by rule 1 (until posted) and rule 2 (size), with no smaller KDA+MLA checkpoint released.
   - **DeepSeek V4.1 Flash:** NVIDIA posted [`nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4) on 2026-10-30; still 552B/763B causal encoder-decoder MoE, out by rule 2 with no Lite checkpoint posted.
   - **GLM-5.x (`zai-org`), Qwen 4 (`Qwen`), Muse Glimmer 30B (`meta-models`), Xiaomi MiMo-V3 (`XiaomiMiMo`):** No change — `GLM-5.3-FlashX` is an API tier of the 320B-A18B [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (still no Air-class checkpoint); Qwen 4 remains in training with no smaller open-weight carrier after [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next); [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) has no smaller size; [`XiaomiMiMo`](https://huggingface.co/XiaomiMiMo) MiMo-V3 (HySparse2) remains paper-only.

## Field check — 2026-12-01 (releases 2026-11-03 to 12-01)

> Config facts read 2026-12-01 from each repo's posted `config.json`, model card and, where named, `modeling_*.py`, by two
> research agents and read by Cowork; values came through page summaries, not byte-for-byte reads, so each candidate's
> Gate 0 re-reads its config before any estimate. **Summary:** CHEAP: Olmicro (Ai2's new tiny Gated DeltaNet hybrid) and
> Aion 1.0 2.3B (Microsoft, llama-style composition). MEDIUM: Ripple-65B (value residuals are new; Linux box only).
> ALIAS-CHECK: Ling 3.2 Air (text is `bailing_hybrid`) and Sarvam-105B (DeepSeek-shaped MLA). SenseNova Loop-9B moves
> from EXPENSIVE toward MEDIUM because looped layers landed with Inkling 2 Mini. No open-weight Qwen4 exists yet.

### What landed since the 2026-11-03 check

- **Inkling 2 Mini** (`inkling2_loop`, 26B-A3.4B) — landed 2026-11-26 (8762f4ba5), CPU only: attention-residual blocks,
  relative-bias attention with sinks and short convolutions, sigmoid-routed SITU MoE, and a looped core of layers run three
  passes with per-pass cache state. That last primitive is the one 2026-11-03's SenseNova entry priced as weeks of work.
- **Recursive Flint** (`flint`, 36B-A3B) — landed with the NVFP4 and MLX safetensors loaders, 2026-11-11 (251184470).
- **The Bonsai guard** — a GGUF carrying any `prism.hadamard.` metadata key now declines by name
  (`internal/runtime/ggufconfig/ggufconfig.go:ggufHadamardKey`). PrismML's Ternary Bonsai 2.5 27B (2026-11-24, Qwen3.8-27B
  base) still folds a blockwise Hadamard rotation into its weights and still ships `PTQ1_0` / `PQ2_0` / `Q2_0` (plus
  `-MTP` variants with a one-layer draft head); confirm its files carry the same marker before calling it covered.
- **Not landed from earlier checks:** LFM3-1.7B (`lfm3`), Nanbeige4.3-33B (plain `llama`), the MiniCPM-OCR-1.0 text
  decoder (alias), Nemotron 3.5 Bolt E4B (`gemma4` checkpoint swap), the Mistral Small 4 `mistral3`→`mistral4` guard,
  and Muse Glimmer 30B. All still pass the selection rule; the first four and the guard are each days, not weeks.
- **Low-bit formats:** NVFP4 now reads (above). The ggml `IQ2_XXS` / `IQ2_XS` / `IQ3_XXS` / `IQ1_*` / `TQ*` types are still
  unread ([`quantization.md`](quantization.md) lists 15 ggml types) and are planned in the private low-bit ledger
  (LB0a–LB7). New this period: mixed NVFP4 + MXFP8 `compressed-tensors` checkpoints (Sarvam-105B, Inkling 2) — whether
  goinfer reads the MXFP8 half was not checked.

### Releases passing the selection rule (2026-11-03 – 12-01)

1. **Olmicro 275M / 450M / 810M / 1.4B / 2.7B base (Ai2, ~2026-11-30, Apache-2.0) — CHEAP, and the best parity
   target in the window.** `model_type` `olmicro` (`OlmicroForCausalLM`, custom code), not `olmo3` or `olmo_hybrid`.
   `layer_types` is four `linear_attention` (Gated DeltaNet) to one `full_attention`, `rope_theta` null (NoPE
   everywhere), `use_attention_gate` true, `use_head_qk_norm` true, an `embed_scale` and an embedding norm; linear
   heads `linear_key_head_dim` 128 / `linear_value_head_dim` 256, conv kernel 4. That is `olmo_hybrid`'s shape (Gated
   DeltaNet + full attention, no RoPE) at a 4:1 ratio with an attention gate. The one flag to read in
   `modeling_olmicro.py` first is `linear_allow_neg_eigval` true — a negative-eigenvalue variant of the DeltaNet update
   that no shipped family uses. Why it ranks first: every size fits every box, so the oracle is a **full-oracle on the
   real weights** at BF16, and Ai2 publishes data, code and 327 intermediate checkpoints. No GGUF; safetensors only.
   The oracle needs transformers >=5.12,<5.16 and flash-linear-attention 0.5.2.
2. **Aion 1.0 Instruct 2.3B (Microsoft, ~2026-11-19, MIT) — CHEAP, on-device lane.** `model_type` `aion_instruct`
   (custom code), 28 layers, 24 query / 8 KV heads, head_dim 128, vocab 200,029, tied embeddings, 32K context.
   Llama-style (pre-norm, SwiGLU) plus per-head QK RMSNorm, and an **irregular** `layer_types`: 21 sliding layers (window
   2,048) and 7 full layers at 3, 4, 5, 10, 14, 16, 17 (1-indexed) — read from the list, never from a ratio. RoPE is per
   layer type: YaRN (factor 16, original 2,048) on full layers, default on sliding, both theta 32,000. Per-layer-type
   RoPE and `layer_types`-driven windows already exist (Laguna, Spark-X2.5, Ministral 3's YaRN), so this is composition.
   GGUF and ONNX listed.
3. **Ripple-65B-Preview (ricursiveAI, ~2026-11-04, Apache-2.0) — MEDIUM; Linux box only.** `model_type` `ricursive`
   (custom code), dense 65B: 80 layers, 80 query / 8 KV heads, head_dim 128, vocab 100,352. `layer_types` is four
   sliding (window 1,024) to one full; RoPE (theta 1e4) on sliding layers only, so the globals are NoPE. From
   `modeling_*.py`: an **elementwise** sigmoid gate on the attention output before `o_proj` (heads × head_dim wide — not
   the head-wise gate Spark-X2.5 and LFM3 use), per-head QK RMSNorm, sandwich norms, an `embed_scale`, an FFN clamp
   (threshold 20), and **value residuals** — V's input is a learned per-layer blend of the layer-0 scaled embeddings and
   the current hidden state. Value residuals are the new primitive; the layer-0 embedding must stay live for the whole
   forward. Trending on HF in November and in Ollama (`ripple-preview:65b`). **Hardware:** int4 is ~33 GB, so the Linux
   box; an HF BF16 reference is ~130 GB and fails rule 2's oracle clause — plan a GGUF-side oracle before estimating.
4. **Ling 3.2 Air (inclusionAI, ~2026-11-24, MIT) — an alias check, not a build.** Outer `model_type`
   `bailing_moe_v3_vl`; **`text_config.model_type` is `bailing_hybrid`**, the family goinfer already runs (experimental,
   tiny-oracle only). 124B-A5.5B per the card (Hub metadata says 128B): 42 layers in groups of 6 (35 KDA + 7 gated MLA),
   2 dense layers, 512 experts top-8 + 1 shared, sigmoid routing with expert bias, MTP 1, 262K context, a
   `qwen3_moe_vit` vision tower. Gate 0 must diff the KDA keys against the shipped adapter — `no_kda_lora`,
   `kda_safe_gate`, `kda_lower_bound` -5.0 and the absence of `layer_types` are not in Ling 3.0's config. The main repo
   is fp8 e4m3 with 128×128 blocks (the form `decoder/quant/fp8.go:FP8Reconstruct` reads), ~129 GB: fails rule 2 for an
   oracle, but it would be the first real `bailing_hybrid` checkpoint above the tiny golden — via expert streaming only.
5. **Sarvam-105B-1711 (Sarvam AI, ~2026-11-17, Apache-2.0) — an alias check.** `model_type` `sarvam_mla`
   (custom code), 105B-A10.3B: MLA (`kv_lora_rank` 512, qk_nope 128 / qk_rope 64, v_head 128), 128 experts top-8 + 1
   shared, `first_k_dense_replace` 1, `deepseek_yarn` factor 40, `routed_scaling_factor` 2.5 — DeepSeek-V3-shaped
   substrate. Verify router scoring and tensor names before calling it an alias. Int4 ~53 GB: Linux box with expert
   streaming. The NVFP4 repo carries a `dspark/` drafter (5.5 GB).

**Decision / extraction — Cloudflare Clairic (added 2026-12-01; missed by the trackers this check read).** Cloudflare
posted open weights for **Clairic** (27B) and **Clairic-flash** (9B) on 2026-11-18 (Apache-2.0, BF16 safetensors), an
extraction model that reads text, images and PDF pages into typed fields. Both backbones are stock `qwen3_5`
(`Qwen3_5ForConditionalGeneration`, no `auto_map`): Clairic is a Qwen3.8-27B fine-tune (64 layers, hidden 5,120),
Clairic-flash a Qwen3.5-9B-shaped one (32 layers, hidden 4,096), both 3:1 Gated DeltaNet / full attention with
`mtp_num_hidden_layers` 0. So the forward already runs. What is new is the side-car: `clair_head.safetensors` +
`clair_head_config.json` (`readout` "lexical", `bins` 256, `pointer_width` 256, `route_layers` 2 / `route_heads` 8 /
`route_width` 1,024, `slot_rank` 32, `answer_slots` and `answer_slot_routing` true, `number_pointer`, `number_groups`),
xgrammar schema constraints, and a `systemone(model, processor, request)` entry point that returns typed answers with
`valid`, `complete`, `confidence` and `p_null`. That is the same vendor and the same `/v1/systemone` surface as the Clef
models goinfer already serves (Route C, `internal/clef`, the `joint_head.safetensors` load in serveapp) — a sibling
head loader, not a new family. **2026-12-20 scoping check:** `clairic_runtime/` is 70+ Python files (~450 KB, including
`model.py` 110 KB, `backend.py` 72 KB, `receipt_totals.py` 21 KB, `table_rows.py` 20 KB, `grounding.py` 16 KB,
`image_ragged_rows.py` 14 KB) combining a 2-layer TransformerDecoder routing head with domain-specific extraction
heuristics and AR fallback — parked as its own dedicated multi-week task rather than a small `internal/clef` loader. Two
cautions carried from Clef: D13 found no quantized arm met the
registered 98% top-1 bar on Clef-flash, and Clef's route refuses images until P8a — Clairic's main inputs are images
and PDF pages. Held with the parked decision-model work; when that un-parks, this is its most direct next item.
Sources: Cloudflare's blog post `open-clairic` and the two Hugging Face repos `Cloudflare/clairic` and `Cloudflare/clairic-flash`.

**Drafters for [`spec/08-dspark-dflash.md`](spec/08-dspark-dflash.md):** Tencent's
`Qwen3.8-27B-DSpine-b16` (~2026-11-07, Apache-2.0, ~2B) is a DFlash-family parallel block drafter for Qwen3.8-27B, a
target goinfer runs: `DSpineDraftModel` with `model_type` `qwen3`, 5 sliding layers (window 8,192), and a `dflash_config`
of block 16 reading target layers [1, 16, 31, 46, 61]. Its card reports acceptance length 7.20 vs DFlash2's 5.69 on GSM8K
(vendor figure). Sarvam's `dspark/` drafter and Bonsai 2.5's MTP heads are the other two this period.

**Already served by an existing adapter (no work, by config):** Xiaomi MiMo V2.6 9B in Ollama is
MiMo-V2.6-Distill-Qwen-9B (`qwen3_5`, confirmed on HF this time); NousResearch Arete-27B (Qwen3.8-27B fine-tune); IBM
Granite 4.1 3B/8B LLMON previews (`granite` — but they take LLMON prompts in place of a chat template, so the template
path, not the forward, is the question); Strands Decider v2 (E2B/E4B/12B/26B-A4B/31B) and Baseten's bison-1 /
groundhog-1 — Gemma 4 decision models, held with the parked decision-model work.

**Re-ranked from 2026-11-03:** SenseNova Loop-9B (final weights ~2026-11-17, ~4.9 GB official 4-bit) priced EXPENSIVE
for two primitives — the looped schedule with per-pass cache state, and 2-stream mHC. The first now exists in
`inkling2_loop`; if that machinery generalizes from Inkling's fixed core to SenseNova's `loop_settings`, only mHC is new
and the item drops to MEDIUM. Check the generalization before re-estimating.

### Filtered out (2026-11-03 – 12-01)

- **Out by rule 2 (weights posted):** Inkling 2 Small (`inkling2`, 594B-A17B), StepFun Step 5 Preview (`step5`,
  600B-A27B, sparse GQA with a compressed indexer on full layers), Tencent Hy4 (`hy_v4`, ~770B-A49B) and Hy4 flash
  (`hy_v4_flash`, 220B-A12B; MLA + DSA + SWA-512, Engram n-gram embeddings), Kimi K3.1 Pro (2.8T, posted 2026-11-02).
- **API-only:** Qwen4-Max (2026-11-16, 2.4T-A71B). Alibaba says smaller open Qwen4 models are coming, with no date;
  third-party `tiny-random-Qwen4Exp*` test fixtures suggest a `Qwen4Exp` class is landing in transformers.
- **Out of scope:** pi-H3 1.0 (few-step adapters for a video+audio generator), Mistral Multimodal Embed 1B (a
  text/image/video embedding encoder — the multimodal track's call, not this backlog's), AMD Nitro-P (text-to-image),
  Kyutai AURA (audio-driven animation), Duplex v0 (speech turn controller). Reson8's Rumble-2-Flash (0.5B
  speech-to-text) was not config-checked; `qwen3_asr` and `voxtral` are the precedent if it ever matters.

## Watching — current list

- **Kimi K3** — reportedly ~3–4T params; *not* a K2.x point release (K2 through K2.7-Code are
  DeepSeek-V3-shaped and already run as `kimi_k2`). Phase-0 scoping
  ([`completed/task-model-family-deepseek-v4-kimi-k3.md`](completed/task-model-family-deepseek-v4-kimi-k3.md))
  found MLA on only 24 of 93 layers, the other 69 a KDA mixer — which `bailing_hybrid` now
  implements — plus a latent-MoE wrapper, a new activation, and MLA-with-NoPE + output gate. Weights
  ship `mxfp4-pack-quantized` in a `compressed-tensors` layout not yet confirmed to match the
  MXFP4 packing goinfer reads (that reader moved to aikit in 7a8e38150). Same hardware wall as V4-Flash (1.56 TB). Re-check when weights drop. 2026-12-01: Kimi K3.1 Pro's weights posted
  2026-11-02 (2.8T-A104B); still rule 2, and still no smaller KDA + MLA checkpoint.
- **GLM-5.x** — still no Air-class size. GLM-5.3-Flash (weights posted, MIT) turned out to be
  320B-A18B with a sparse + linear attention hybrid and Manifold-Constrained Hyper-Connections,
  not the Air-class model this entry was waiting for. Shares the native-sparse-attention
  direction with V4-Flash; if the DSA path is ever built, evaluate against it.
- **MiniMax M3** — 428B MoE, ~22B active, natively multimodal. Too big for the niche, and the
  multimodal training makes text-only support less compelling than the size alone suggests.
- **Qwen3.8-Flash-Next (Qwen4 architecture preview)** — `qwen4_exp`, 125B on disk / ~6B active:
  Gated DeltaNet + a new sparse-attention mixer (QSA) + a 4-branch gated residual + an n-gram
  embedding + native MTP. Doesn't fit either rig. Scoped in
  a private planning note. As of 2026-10-15 Alibaba says
  Qwen 4 is "in training" with no sizes or date; no smaller carrier of the architecture exists.
  Qwen3.8-27B remains the newest open-weight Qwen that fits. 2026-12-01: unchanged — Qwen4-Max (2026-11-16) is
  API-only and no open Qwen4 repo exists. **2026-12-04: trigger fired** — Qwen4-35B-A3B shipped open
  (Apache-2.0); it is now the top of this doc, and this entry stays only for the 125B preview itself.
- **Mistral Medium 3.5 (128B dense) — config check done 2026-10-15.** Outer `mistral3`, text
  `ministral3`: 88 layers, 96 query / 8 KV heads, head_dim 128, no sliding window, YaRN
  (factor 64, `llama_4_scaling_beta` 0). That is exactly what
  `internal/runtime/families/arch_mistral3.go:ministral3Architecture` already expresses — a config alias, no new
  forward. Two blockers, neither architectural: the safetensors ship per-tensor static fp8
  (`weight_block_size` null), which `decoder/quant/fp8.go:FP8Reconstruct` does not read (it needs
  block-wise `weight_scale_inv`), so GGUF is the load route; and 128B dense fails rule 2 except at
  Q2_K–Q3_K (~45–55 GB) on the Linux box. Parked on hardware, not on code.
- **Out by rule 2 (released this period, weights posted, far past both rigs):** Meta's Muse
  Spark Open (816B-A42B, 2026-10-15; GQA + attention output gate + learned residual gate,
  BF16 and NVFP4), DeepSeek V4.1 Flash (552B; a causal encoder-decoder, so *not* a V4-Flash
  delta), Xiaomi MiMo-V2.6 Flash (309B-A15B) and Pro (~1T), and inclusionAI's Ling 3.1 Flash
  (560B-A25B, MIT; architecture not checked against `bailing_hybrid`).
- **Qwen3.8-Max** — no open-weight repo found on 2026-10-15; treat as API-only until one appears.
- **Mamba-1 hybrids (Jamba, Falcon Mamba, Hunyuan-TurboS)** — unchanged: confirm Mamba-1 vs
  Mamba-2 before estimating; Mamba-1 is a new scan kernel + parity, not a config alias. Only on
  concrete demand.
- **Gated Residual — a primitive bet, not a family bet.** The 4-branch gated-residual mixer
  scoped for Qwen3.8-Flash-Next (above) is now shared by **three** families: this one, DeepSeek
  V4-Flash, and Tencent Hy4-preview — `docs/audit-2026-09-10.md`'s **L-02**. Fully specified
  (a private planning note §"What's genuinely new" item 2): ~3 days on CPU with a
  tiny golden, no kernel novelty. The risk is blast radius, not the math —
  `decoder/forwardn.go` is in the core hashed-file set, so the edit re-stales every family's
  `deps_hash`, the same cost `docs/completed/scoping-lfm2.md` §G paid for a much smaller change.
  Watching, not queued: no single family here is worth building for yet, but the primitive
  itself is a plumbing change one of the three could unlock. (Muse Spark Open's learned
  residual gate is a fourth gated-residual design; whether it is the same primitive was not
  checked. 2026-12-01: the posted Hy4 configs name their mechanism iHC — `enable_ihc`, `hc_mult` 4 residual streams —
  hyper-connections rather than a field called a gated residual; same primitive or not is unchecked.)

## Explicitly out of scope (not "families")

- **Diffusion LMs** (LLaDA / Mercury / Gemini-Diffusion class) — a different decode loop, a
  second engine, and a compute-bound play against goinfer's lane. Revisit only as a separate
  initiative if ever.
- **Full multimodal early-fusion / vision-out / audio** — text-decoder plus vision-in stays the
  policy ([`multimodal.md`](multimodal.md)); the rest is its own track.
- **A sixth recurrent mixer (RWKV / RetNet / lightning-attention)** — gated-linear, state-space,
  latent-KV and KDA are covered; another is diminishing returns on the axis. Only on strong,
  specific demand.

## Selection rule

Popularity is the tiebreaker, not the lead, and "rides a shipped path" beats "prestigious but
new primitive." Two rules earned since the 2026-08-17 list, both from this doc's own items:

1. **Weights posted, not announced** — scope from a config file, never from a press release
   (DeepSeek V4, Kimi K3 and Ling 3.0 each moved on this).
2. **A whole forward must be runnable on hardware this project has** — kernel-level gates all
   green is not evidence for a family (`G7`), and a family that cannot get one end-to-end run here
   is parked, not queued (`G8`).

Then: MLA-shaped and DeltaNet/KDA-shaped MoEs on shipped substrate > dense fillers > Mamba-1
hybrids (gated on the variant cost) > out of scope. Every one goes through
[`parity-coverage-policy.md`](parity-coverage-policy.md)'s definition of done before it earns a
matrix row — especially the cheap ones.

<details>
<summary>Historical — the 2026-08-17 list and framing, as written (citations de-lined 2026-09-12 so archived reasoning stops drifting the lint)</summary>

Archived docs cite this block by section number ("Next up §1–§5"); the numbering is preserved.
Read it for the reasoning, not the status — the table at the top of this doc is the status.

### Next up — 2026-08-17 priority list (build these first)

Superseding the Tier A/B/C ordering below for near-term work. Read through
`docs/capability-matrix.md` first before picking one up — it's the source of truth for what's
actually landed, not this doc. Filtered for goinfer's niche: single-user, batch-1, consumer
hardware, text-only, parity-gateable against HF, weights in safetensors/GGUF. Queued as
`G7`/`G8` in a private queue; `G4`-`G6` closed and archived to
`docs/completed/queue-correctness.md` on 2026-08-31.

1. **Nemotron 3 Nano (30B-A3B) — best payoff per unit of work (`G4`).** Hybrid Mamba-Transformer
   (Nemotron-H shape) with the FFN layers replaced by sparse MoE: sigmoid-gated router, shared
   experts, squared-ReLU activation, no positional embeddings, RMSNorm, untied embeddings. Every
   ingredient already exists: the Mamba-2 single-op blocks (`decoder/forward_nemotron.go`,
   `nemotronhArchitecture` in `decoder/registry.go`), squared-ReLU + sigmoid/shared-expert
   routing (from `deepseekArchitecture`/`glm4moeArchitecture`, `decoder/registry.go`), and
   NoPE (`cohere2Architecture`, `decoder/registry.go`). Mostly adapter composition, not new
   kernels. 3.2B active fits the 8 GB expert-streaming path and the 16 GB Mac rig; 1M context lines
   up with the long-context work already measured to 32k. NVIDIA is shipping weights, training
   software, recipes, and most of the training data — real community traction, friendly license.
   (Nemotron Super 120B-A12B adds LatentMoE + MTP — skip until Nano lands and only revisit if
   demand shows up.)

2. **Qwen3-Next / Qwen3-Coder-Next (80B-A3B) — closes the gap in goinfer's strongest family (`G5`).**
   `qwen35Architecture` (`decoder/registry.go`, forward pass `decoder/forward_qwen35.go`) already
   implements Gated DeltaNet + softmax + MoE; Qwen3-Next is that architecture's direct ancestor —
   likely a config-mapping delta, not a new forward path (verify before estimating further, same
   discipline the DeepSeek-V4 scoping below learned the hard way). Qwen3-Coder-Next is the
   recommended agentic coding model for 64GB-class systems and shows up on most "best local coder
   2026" lists — coding + structured output is goinfer's positioning (same reason Mellum2 was
   added). Apache 2.0, GGUF everywhere. **Caveat:** 80B total won't fit the M1 Pro 16 GB rig even at
   int4 — this is a WebGPU/CUDA-streaming showcase, not a laptop one; scope the residency story
   accordingly.

3. **Laguna XS 2.1 (33B-A3B) and Laguna S 2.1 (118B-A8.5B) — new family, strategic tie-in with P10
   (`G6`).** Poolside's MoE, open weights, landed hard in the agentic-coding niche (Terminal-Bench
   2.1 thinking-mode 70.2%, ahead of open models several times its size). Architecturally
   softmax-GQA territory: mixed SWA/global attention in a 3:1 ratio (the interleave pattern already
   handled for Gemma/Mellum2/gpt-oss) — softplus attention gating and per-layer RoPE scales are the
   genuinely new primitives. Two reasons it ranks this high: (a) official GGUF conversions ship
   alongside **official DFlash draft models** — P10 (now owned by `docs/spec/08-dspark-dflash.md`; the performance queue closed 2026-08-31) just queued
   DSpark/DFlash block drafters, and Laguna would be the flagship demo with vendor-blessed
   drafters instead of self-trained ones; (b) XS 2.1 (33B/3B active) is the consumer-hardware entry
   point, S 2.1 (118B/8.5B active) targets the 96–128 GB Mac crowd, so one family covers two
   hardware tiers.

4. **gpt-oss residency upgrade — not a new family, higher user impact than #3 above might suggest
   (`G7`).** Already in (`docs/capability-matrix.md`: `gpt_oss`, real-oracle parity), but
   **GGUF-only, CPU-only** (`decoder/registry.go`'s own comment: "MXFP4 experts; CPU-only").
   gpt-oss-20b remains one of the most-run local models in 2026 guides. The MXFP4 *reader* already
   exists (`decoder/mxfp4.go`, GGML quant type 39, verified bit-for-bit against the reference
   `gguf` Python library) — it was built for the GGUF path. The upgrade is two pieces: (a) a
   safetensors loader for gpt-oss's native MXFP4-packed weights (HF ships these directly, not just
   GGUF), and (b) Metal/CUDA GPU residency, which nothing in `gpt_oss`'s current path has. Worth
   weighing against #1-3 above precisely because it's an upgrade to an already-popular family, not
   a new one — likely to move more real users than a new exotic family would.

5. **DeepSeek V4-Flash (repo `DeepSeek-V4-Flash`, 0.16 TB) — strategic, not urgent (`G8`).**
   **Scoping already done and refuted the easy path** — see
   `docs/completed/task-model-family-deepseek-v4-kimi-k3.md`'s Phase 0 verdict: V4 is
   **not** a `deepseekArchitecture` alias. Eight new primitives (DSA sparse attention over a
   learned Indexer, strided KV compression, sliding-window + attention sink, grouped low-rank
   output projection, hash routing on early layers, `sqrtsoftplus` router scoring,
   hyper-connections, clamped SwiGLU) — a new architecture that happens to share q-LoRA and a
   shared expert with V3, not a config delta. **Concrete blocker in front of the primitive work:**
   V4-Flash ships **fp8 e4m3 blockwise-quantized weights** (`weight_block_size: [128,128]`,
   `scale_fmt: "ue8m0"`) and **there is no fp8 support anywhere in the tree today** — reading the
   weights at all is a prerequisite to streaming them, and that wasn't in the original estimate
   either. MIT license, DeepSeek's brand pulls the whole local community, and native sparse
   attention is where the field is converging (V3.2, GLM-5.1, and V4 have all moved to it) —
   building the DSA/compressor path once plausibly buys the next several Chinese frontier releases.
   File as **post-1.0 architecture work**, not a near-term ship: it needs fp8 support built first,
   which is its own prerequisite task, not a subtask of this one.

#### Watching (don't build yet)

- **GLM-5.x** — the ~753B flagship is out of scope; wait for an Air-class size. Shares the
  native-sparse-attention direction with DeepSeek V4-Flash above (#5) — if V4-Flash's DSA path ever
  gets built, re-evaluate GLM-5.x against it rather than from scratch.
- **MiniMax M3** — 428B MoE, ~22B active, GQA backbone with MiniMax Sparse Attention layered on
  top, natively multimodal. Too big for the niche, and the multimodal training makes text-only
  support less compelling than the size alone would suggest.
- **Kimi Linear / Ling (KDA)** — KDA would be a natural fifth sequence-mixing family next to
  DeltaNet, but Ling 3.0's weights were announced Apache 2.0 without actually being posted as of
  late July 2026 — **verify weight availability before scoping**, same lesson the DeepSeek-V4/K3
  doc already learned about assuming a shape from an announcement rather than a config.
- **Mistral Medium 3.5 (128B dense)** — if it's a plain Mistral-shaped dense stack it may already
  load or need only a config alias. A five-minute config check earns this a real queue entry;
  don't scope further until that check is done.
- **Watch — Kimi K3** (reportedly ~3-4T params, "the next major architecture jump"). *Not* a Kimi
  K2.x point release — K2 through K2.7-Code are the same DeepSeek-V3 arch and already supported via
  `kimi_k2` (no work; shared-path parity in `docs/capability-matrix.md`). K3 itself is
  **PARTIAL per the same Phase-0 scoping doc as V4-Flash**: MLA is genuinely ours, but it runs on
  only 24 of 93 layers — the other 69 are a KDA (Kimi Delta Attention) mixer, closer to
  `qwen3_5_moe`'s DeltaNet family than to anything MLA-shaped, plus a latent-MoE wrapper, a new
  activation, and MLA-with-NoPE + output gate. Also blocked on unread weights today: K3 ships
  `mxfp4-pack-quantized` in a `compressed-tensors` layout that has not been confirmed to match
  `decoder/mxfp4.go`'s (gpt-oss-derived) packing. Re-check the arch when weights actually drop;
  default assumption is DeepSeek-V3-shaped (alias-first) only until proven otherwise.

- **Qwen3.8-Flash-Next (Qwen4 architecture preview)** — 180B on disk / 6B active, explicitly
  previews Qwen4's shape: Gated DeltaNet + a new sparse-attention mixer (QSA) + a 4-branch gated
  residual stream + a 20M-entry n-gram embedding table + a native MTP head. The checkpoint itself
  doesn't fit either rig — bigger than `Qwen3-Next-80B-A3B`, which already can't get a full
  reference forward on the 62GB box (G5). Scoped in
  a private planning note: the GDN and
  MoE-expert-paging pieces ride substrate already shipped and parity-gated; QSA, the gated
  residual, and the n-gram embed are the real new work, sized there for a synthetic-tiny bring-up
  rather than the 180B itself. Revisit when a real Qwen4 checkpoint ships at a size that fits.

### The framing: families are no longer the high-leverage work

*(Historical — the two action items below predate this doc's 2026-08-17 update and are believed
resolved: GLM/Granite/Nemotron-H/DeepSeek-V2/V3/gpt-oss/Llama-4/Qwen3.5 all show current
`parity_manifest.json` rows in `docs/capability-matrix.md` today, and downstream docs reference a
landed v1.0 — **that second claim was wrong: no v1.0 tag exists; the latest is v0.17.2 as of
2026-09-12, and item 2 below is still open.** Left in place rather than deleted so the reasoning stays visible — verify before
citing either as still-open.)*

With the axes covered, the marginal family is a descriptor + loader + golden on an
*existing* path. That's cheap, but it's no longer where the leverage is. Two things
matter more than a sixth/seventh family and should land **before** this backlog:

1. **Validate what just shipped.** GLM, Granite, Nemotron-H, DeepSeek-V2/V3 arrived
   fast. Each needs its `parity_manifest.json` row + T1 golden + capability-matrix
   entry (`completed/task-parity-coverage.md`, `completed/task-capability-matrix.md`), or the support
   claims are unbacked and green CI is hiding asset-skips. Backfilling those five is
   worth more than any new family.
2. **Cut v1.0.** The roadmap's v1.0 trigger was "a second hybrid family survives the
   hybrid-cache abstraction." We now have *two* Mamba-2 hybrids **and** MLA — the
   abstraction absorbed far more than the bar. The evidence is overwhelming; freeze
   v1.0 and ship the capability matrix. **This backlog is explicitly post-v1.0.**

### The backlog (ordered by popularity-per-effort, all post-v1.0)

#### Tier A — ride a just-built path for nearly free

DeepSeek-V4 and Kimi-K3 (formerly here) moved to the "Next up" priority list at the top of this
doc (`G8` for V4-Flash; Kimi K3 stays a watch item there) once real scoping work existed for them.
The generalized lesson from that scoping is worth keeping visible regardless of where the specific
items live:

- **"De facto standard" MoE shapes are diverging, not converging — verify every time.** Both 2026
  DeepSeek-family flagships moved off the V3 shape within one generation (V4 replaced the KV
  latent outright; K3 demoted MLA to a quarter of its layers). "Alias-first" is still the right
  *starting hypothesis* — cheap, and sometimes right (Kimi-K2 was) — but it's a hypothesis to
  config-verify every time, never an estimate to fund. The `scoring_func`-keying gotcha
  generalized in an unexpected direction too: K3 renames the key entirely
  (`moe_router_activation_func`), V4 introduces a third value.

#### Tier B — cheap dense/MoE on existing rails (popularity filler)

- **Phi (Phi-4 / Phi-MoE)** — dense + MoE, no new primitive; popular for the
  on-device / efficient-deployment crowd. Pure descriptor + golden.
- **Newer Qwen dense/MoE** — the Qwen ecosystem keeps shipping; new dense or
  standard-MoE Qwen variants are descriptor-close to what we already run. (Qwen
  *hybrid* variants would ride DeltaNet/Mamba — also cheap.)
- **Yi / InternLM / other Llama-shaped families** — mostly `llama`-shaped; add only
  on concrete demand.

#### Tier C — more Mamba hybrids, with a real caveat

These compound the Granite/Nemotron machinery (hybrid cache + per-layer-kind + MoE),
**but most use Mamba-1, not Mamba-2**, so they are *not* automatically free:

- **Jamba** (AI21, Apache-2.0, Mamba + attention + MoE, 256K ctx) and **Falcon
  Mamba** (pure SSM) — both **Mamba-1**. Riding them needs a **Mamba-1 scan variant**
  alongside `mamba2.go` (a small new primitive, not a descriptor add). Worth it only
  if a Mamba-1 family is actually in demand.
- **Hunyuan-TurboS** and other Mamba-Transformer hybrids — check the Mamba version
  first; Mamba-2 ones are near-free (Nemotron-class), Mamba-1 ones carry the variant
  cost above.

Decision rule for Tier C: **confirm Mamba-1 vs Mamba-2 before estimating** — it's
the difference between "alias + config" and "a new scan kernel + parity."

### Explicitly out of scope (not "families")

- **Diffusion LMs** (LLaDA/Mercury/Gemini-Diffusion class) — a different *decode
  loop* (parallel iterative refinement, bidirectional attention), not a registry
  adapter. It'd be a second decode engine and a GPU/compute-bound play — squarely
  against goinfer's CPU single-binary lane. Not a family; revisit only as a separate
  initiative if ever.
- **Full multimodal early-fusion / vision-out / audio** — the text-decoder-only call
  (drop the vision tower) stays the policy; full multimodal is its own track.
- **A third linear primitive (RWKV / RetNet / lightning-attention)** — we already
  cover gated-linear + state-space; a third recurrent mixer is diminishing returns on
  the axis. Only on strong, specific community demand.

### Selection rule going forward

Popularity is now the tiebreaker, not the lead — and "rides a shipped path" beats
"prestigious but new primitive." Concretely: **MLA-shaped MoEs (Tier A) > dense
fillers (Tier B) > Mamba-1 hybrids (Tier C, gated on the variant cost) >
out-of-scope.** And every one of them goes through the `parity-coverage-policy.md`
definition of done before it earns a README support row — no exceptions, especially
for the cheap ones.

</details>
