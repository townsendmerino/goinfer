package families

import (
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"

	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// Adapter resolves a parsed config.json into the family-agnostic
// Architecture descriptor + the family's tensor-name schema, both consumed by
// the generic forward pass / loader.
type Adapter func(*Config) (*darch.Architecture, *archparts.TensorSchema, error)

// ErrUnsupportedModel — ErrUnsupportedModel: Registry maps config.json model_type → its adapter. Adding a family
// is a new entry here plus its tensor schema — the
// forward pass itself doesn't change.
// ErrUnsupportedModel is returned by Resolve when cfg.ModelType is not in Registry.
var ErrUnsupportedModel = errors.New("decoder: unsupported model")

// Registry maps config.json model_type to its Adapter.
var Registry = map[string]Adapter{
	"gemma":               gemmaArchitecture,  // Gemma 1 and CodeGemma: pre-norm, √hidden embed scale, (1+w) RMSNorm, GeGLU, tied head (gemma12.go)
	"gemma2":              gemma2Architecture, // Gemma 2: gemma3's sandwich norms without QK-norm, sliding/full alternating, attention + final softcaps (gemma12.go)
	"gemma3":              gemma3Architecture,
	"gemma3_text":         gemma3Architecture,         // the 270M/1B text checkpoints
	"gemma4":              Gemma4Architecture,         // Gemma 4 top-level model_type for the "gemma4" family wrapper (E2B/E4B/26B-A4B/31B — real vision+audio towers, not built here)
	"gemma4_text":         Gemma4Architecture,         // that family's text_config.model_type
	"gemma4_unified_text": Gemma4Architecture,         // the separate "gemma4_unified" family's text_config.model_type (12B-it: encoder-free multimodal wrapper, no PLE/MoE in its text decoder; K=V globals, model.language_model.* prefix)
	"qwen3":               qwen3Architecture,          // Qwen3 dense (0.6B/1.7B/4B/8B/…)
	"aion_instruct":       aionInstructArchitecture,   // Microsoft Aion 1.0 Instruct (2.3B): Qwen3-shaped GQA + per-head QK-norm + irregular sliding/full schedule + per-layer-type YaRN RoPE
	"qwen2":               qwen2Architecture,          // Qwen2/Qwen2.5 dense (llama + q/k/v bias)
	"qwen2_5_vl":          qwen2_5_vlArchitecture,     // Qwen2.5-VL text decoder (qwen2 + m-RoPE; nested rope_parameters)
	"voxtral":             voxtralArchitecture,        // Voxtral Mini's text decoder: exactly Llama (nested text_config, tensors under language_model.*, head_dim 128 != hidden/heads); the audio tower and projector are aikit/audio.VoxtralAudio
	"qwen3_asr":           qwen3_asrArchitecture,      // Qwen3-ASR's text decoder: exactly Qwen3 (nested thinker_config.text_config, tensors under thinker.*); the audio encoder is aikit/audio
	"qwen3_vl":            Qwen3VLArchitecture,        // Qwen3-VL TEXT decoder only (qwen3 + interleaved m-RoPE; nested text_config/rope_parameters)
	"qwen2_moe":           qwen2MoeArchitecture,       // Qwen-MoE/Qwen2-MoE (qwen2 + sparse MoE + shared expert)
	"qwen3_moe":           qwen3MoeArchitecture,       // Qwen3-30B-A3B / Qwen3-Coder-30B-A3B: qwen3's attention (QK-norm, no bias) + a sparse MoE on every layer, NO shared expert
	"qwen3_vl_moe":        qwen3VLMoeArchitecture,     // Qwen3-VL-30B-A3B: qwen3_moe + qwen3_vl's interleaved m-RoPE; DeepStack images through the dense Qwen3-VL's path
	"llama":               llamaArchitecture,          // Llama-2/3 dense (single-base RoPE, no QK-norm)
	"llama-nsa":           llamaNSAArchitecture,       // Native Sparse Attention / MoBA over Llama (zen-E/NSA-1B, zen-E/MoBA-1B)
	"llama_nsa":           llamaNSAArchitecture,       // underscore alias for llama-nsa
	"smollm3":             smollm3Architecture,        // SmolLM3-3B: llama dense + per-layer NoPE (no_rope_layers) on every 4th layer, tied embeddings
	"olmo2":               olmo2Architecture,          // Olmo 2 (1B/7B/13B/32B): NormPostOnly + whole-vector QK-norm + full attention + standard RoPE
	"olmo3":               olmo3Architecture,          // Olmo 3 (7B/32B): NormPostOnly (no pre-norm at all) + whole-vector QK-norm + sliding/full 3:1 + YaRN
	"exaone4":             exaone4Architecture,        // EXAONE 4.0 (1.2B/32B): NormPostOnly + per-head QK-norm + optional 3:1 sliding/NoPE-full hybrid
	"glm4":                glm4Architecture,           // GLM-4 dense (9B/32B-0414): Sandwich4 RMSNorm + fused gate_up_proj + QKV bias + partial pairwise RoPE
	"bitnet":              bitnetArchitecture,         // Microsoft BitNet b1.58 (2B): ternary projections with int8 inputs, ReLU²-gated MLP, and an RMSNorm before o_proj and down_proj
	"arcee":               arceeArchitecture,          // Arcee AFM (4.5B): RMSNorm + GQA + NeoX RoPE + non-gated ReLU² MLP
	"seed_oss":            seedOssArchitecture,        // ByteDance Seed-OSS (36B): RMSNorm + GQA with QKV biases + NeoX RoPE + SwiGLU MLP
	"ernie4_5":            ernie45Architecture,        // Baidu ERNIE-4.5 dense (0.3B): RMSNorm + GQA + pairwise RoPE + SwiGLU MLP
	"helium":              heliumArchitecture,         // Kyutai Helium-1 (2B): RMSNorm (1e-8) + GQA + pairwise RoPE + SwiGLU MLP
	"stablelm":            stablelmArchitecture,       // Stability AI StableLM-2 (1.6B/12B): LayerNorm with biases + GQA + partial RoPE + SwiGLU MLP
	"olmo":                olmoArchitecture,           // Ai2 OLMo 1 (1B/7B): parameter-free LayerNorm + MHA/GQA + NeoX RoPE + SwiGLU MLP
	"hunyuan_v1_dense":    hunyuanV1DenseArchitecture, // Tencent Hunyuan-V1 dense (0.5B-7B): RMSNorm + GQA + post-RoPE per-head QK-norm + SwiGLU MLP
	"hunyuan_v1_moe":      hunyuanV1MoeArchitecture,   // Tencent Hunyuan-V1 MoE (Hunyuan-A13B): RMSNorm + GQA + post-RoPE per-head QK-norm + top-k SwiGLU MoE + ungated shared MLP
	"olmoe":               olmoeArchitecture,          // Ai2 OLMoE (1B-7B): Pre2 RMSNorm + GQA + whole-vector QK-norm + top-k SwiGLU MoE
	"dots1":               dots1Architecture,          // RedNote dots.llm1 (142B-A14B): Pre2 RMSNorm + GQA + per-head QK-norm + dense prefix + sigmoid/bias/group MoE + ungated shared expert
	"glm":                 glmArchitecture,            // THUDM GLM-4-9B-Chat: Pre2 RMSNorm + GQA with QKV biases + 50% partial pairwise RoPE + fused gate_up_proj SwiGLU
	"olmo_hybrid":         olmoHybridArchitecture,     // Olmo Hybrid (7B): qwen3_5's Gated DeltaNet (3:1) + olmo3's own full-attention shape, mixed NormPlacement per layer kind, NoPE (rope_theta null)
	"olmicro":             olmicroArchitecture,        // Olmicro (Ai2, 275M-2.7B): Gated DeltaNet + NoPE full attention with per-head QK-norm, elementwise sigmoid attention gate, peri-norm on both layer kinds, and post-scale embedding RMSNorm
	"muse_glimmer":        museGlimmerArchitecture,    // Meta Muse-Glimmer-30B text decoder: weightless embed & QK RMSNorm, 4-norm centered sandwich with post_norm_eps, sliding/full NoPE hybrid, sigmoid attention output gate, output_multiplier + final softcap
	"muse_glimmer_text":   museGlimmerArchitecture,    // standalone text_config form of muse_glimmer
	"nanbeige":            nanbeigeArchitecture,       // Nanbeige4.3-3B: looped Llama (Pre2 RMSNorm + GQA + NeoX RoPE + SwiGLU) repeated num_loops times with FinalNorm between loops
	// InternLM3 is llama-shaped to the tensor name: self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj,
	// input_layernorm/post_attention_layernorm, embed_tokens/lm_head, no biases, no QK-norm. Its only
	// config departure is rope_scaling type "dynamic", which is exactly identity within the trained
	// window (see rope.ParseScaling). So it is a registry ALIAS, not an adapter — the honest expression
	// of "this is a llama". InternLM2 is NOT an alias: it renames every tensor and fuses qkv.
	"internlm3":          llamaArchitecture,         // InternLM3 (llama-shaped; dynamic-NTK rope is in-window identity)
	"internlm2":          internlm2Architecture,     // InternLM2 (llama math; renamed tensors + GROUPED fused wqkv, split at load)
	"mistral":            mistralArchitecture,       // Llama + all-layer sliding-window attention
	"mistral3":           ministral3Architecture,    // Ministral 3 (3B/8B/14B): Mistral GQA + YaRN + Llama4-style attention-temperature tuning on every layer, text_config extracted from the Mistral3ForConditionalGeneration VL wrapper
	"ministral3":         ministral3Architecture,    // the nested text_config's own model_type (a plain, unwrapped Ministral3Config save carries this directly, not "mistral3")
	"gpt2":               gpt2Architecture,          // GPT-2: LayerNorm, learned pos, non-gated GELU MLP, fused QKV
	"gpt_bigcode":        gptBigCodeArchitecture,    // StarCoder 1 / SQLCoder: LayerNorm, learned pos, MQA fused c_attn (nn.Linear), non-gated GELU-tanh MLP
	"starcoder2":         starcoder2Architecture,    // StarCoder2 (3B/7B/15B): LayerNorm, GQA, sliding window, QKV/O/MLP biases, non-gated GELU-tanh MLP
	"qwen":               qwen1Architecture,         // Qwen 1 (1.8B–72B): RMSNorm, MHA fused c_attn+bias, NeoX RoPE, SwiGLU (w2 gate, w1 up, intermediate_size/2)
	"cohere":             cohereArchitecture,        // Cohere / Command-R (+ Aya): bias-free LayerNorm + parallel attn/MLP block + logit_scale + GPT-J interleaved RoPE
	"cohere2":            cohere2Architecture,       // Cohere2 / Command-R7B (+ Command-A): cohere1 stack + interleaved sliding-window + NoPE on the global layers, no QK-norm
	"mixtral":            mixtralArchitecture,       // Llama + sparse MoE FFN (router + top-k experts)
	"mellum":             mellumArchitecture,        // JetBrains Mellum2: MoE + sliding/full interleave + YaRN
	"qwen3_5_moe":        qwen35Architecture,        // Qwen3.5/3.6-MoE: Gated DeltaNet (linear) + softmax hybrid + MoE
	"qwen3_5_moe_text":   qwen35Architecture,        // the text-only checkpoint's model_type
	"qwen4_moe":          qwen4Architecture,         // Qwen4-MoE (e.g. Qwen4-35B-A3B): 4-stream gated residual, 3:1 Gated DeltaNet + QSA block-sparse attention, SparseMoE, and PLE n-gram layers
	"qwen4_moe_text":     qwen4Architecture,         // the text-only Qwen4-MoE checkpoint's model_type
	"qwen3_5":            qwen35DenseArchitecture,   // Qwen3.8 dense (Gated DeltaNet + softmax hybrid, plain SwiGLU FFN)
	"sensenova_loop":     senseNovaLoopArchitecture, // SenseNova-Loop-9B: looped qwen3_5 core + 2/4-stream mHC residual mixer
	"qwen3_5_text":       qwen35DenseArchitecture,   // the text_config's own model_type, for text-only checkpoints
	"qwen3_next":         qwen3NextArchitecture,     // Qwen3-Next: same DeltaNet/softmax/MoE hybrid shape as qwen3_5_moe, but layer_types is COMPUTED (full_attention_interval) and partial_rotary_factor is a top-level field, not nested
	"glm4_moe":           glm4moeArchitecture,       // GLM-4.5/4.6: DeepSeek-style MoE (sigmoid routing + bias) + dense prefix + QK-norm + partial RoPE
	"minicpm5_moe":       minicpm5MoeArchitecture,   // MiniCPM5-15B-A2.5B: gated GQA (sigmoid output gate) + DeepSeek-style MoE + dense prefix
	"laguna":             LagunaArchitecture,        // Laguna (poolside) XS-2.1 / XS.2 / M.1: sigmoid-routed MoE + shared expert + softplus attention output gating + per-layer query heads
	"inkling2_loop":      inkling2Architecture,      // Inkling-2-Mini (thinkingmachines): attention-residual blocks, relative-bias attention with per-token sinks and short convolutions, SITU MoE, a core of layers visited three times
	"inkling2_loop_text": inkling2Architecture,      // standalone text_config form of inkling2_loop
	"flint":              flintArchitecture,         // Flint (Cognichip): hybrid sliding-window + NoPE full attention with per-head attention sinks + dense prefix + sigmoid-routed MoE + ungated shared expert
	"spark2_5":           spark25Architecture,       // Spark-X2.5 (XHToken): fused QKV, sigmoid head-wise attention output gate, 1:3 full/sliding (512) with layer-dependent partial RoPE, gated exact-GELU MLP, plain sequential (non-parallel) block
	"granitemoehybrid":   graniteArchitecture,       // Granite-4.0-H: Mamba-2 + attention hybrid + MoE-on-every-layer + Granite multipliers
	"granitemoe":         granitemoeArchitecture,    // Granite 3.0/3.1 MoE (1B/3B): GQA + routed SwiGLU MoE + Granite multipliers (no Mamba, no shared expert)
	"granite":            graniteDenseArchitecture,  // Granite 4.2 (3B/8B/30B) dense: llama skeleton + Granite's four scalar multipliers
	"lfm2":               lfm2Architecture,          // LFM2 / LFM2.5: gated short-conv + GQA hybrid (layer_types), tied head, per-head RMSNorm QK-norm
	"lfm2_vl":            lfm2Architecture,          // LFM2-VL / LFM2.5-VL: the lfm2 decoder of an Lfm2VlForConditionalGeneration, text_config extracted; its SigLIP2 tower is multimodal/aikit's
	"lfm3":               lfm3Architecture,          // LFM3: tri-hybrid (gated short-conv + sliding GQA + full GQA), head-wise sigmoid attn gate, zero-tail partial RoPE, sandwich norms
	"lfm3_vl":            lfm3Architecture,          // LFM3-VL: the lfm3 text decoder extracted from Lfm3VlForConditionalGeneration
	"nemotron_h":         NemotronHArchitecture,     // Nemotron-H: single-op-per-block hybrid (mamba | NoPE-attention | relu² MLP)
	"deepseek_v2":        deepseekArchitecture,      // DeepSeek-V2 (MLA + DeepSeekMoE; softmax routing, V2-Lite has no q-LoRA)
	"deepseek_v3":        deepseekArchitecture,      // DeepSeek-V3 (MLA + DeepSeekMoE; sigmoid + e_score_correction_bias group-limited routing)
	"kimi_k2":            deepseekArchitecture,      // Kimi K2/K2.x (architectures=DeepseekV3ForCausalLM): MLA + DeepSeekMoE, "basically V3" — 64 heads / 384 experts, config scalars only
	"bailing_hybrid":     bailingHybridArchitecture, // Ling 3.0 (inclusionAI): MLA (DeepSeek-shaped, reused) alternating with KDA (Kimi Delta Attention, per-channel-decay delta rule) every layer_group_size-th layer, over a DeepSeekMoE FFN
	"phi3":               phi3Architecture,          // Phi-3 / Phi-4 dense: llama skeleton + fused qkv_proj / gate_up_proj (split at load) + partial rotary
	"glm_ocr":            glmOcrArchitecture,        // GLM-OCR (zai-org, 0.9B document OCR) VL wrapper: the text decoder via the flattened text_config (top-level model_type wins)
	"glm_ocr_text":       glmOcrArchitecture,        // GLM-OCR text decoder: Sandwich4 RMSNorm (names reversed vs Gemma's), fused gate_up_proj, explicit head_dim 128, pairwise m-RoPE [16,24,24], untied head, MTP layer skipped
	"llama4_text":        llama4Architecture,        // Llama 4 (Scout/Maverick) text decoder: iRoPE (RoPE/NoPE interleave) + L2 QK-norm + attn-temp + dense/MoE interleave (top-1 sigmoid + shared)
	"gpt_oss":            gptOssArchitecture,        // gpt-oss (20b/120b): sparse MoE + per-head attention sinks + clamped interleaved-SwiGLU + alternating sliding/full + YaRN (MXFP4 experts)
}

// Resolve picks the adapter for cfg.ModelType and builds the
// descriptor + schema. An unknown model_type is a loud error, not a silent
// wrong load.
func Resolve(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	adapter, ok := Registry[cfg.ModelType]
	if !ok {
		return nil, nil, fmt.Errorf("%w: unsupported model_type %q (have: %s)", ErrUnsupportedModel, cfg.ModelType, KnownModelTypes())
	}
	// Bound the config before the adapter runs: several adapters allocate NumLayers-sized slices with only a `> 0` check and loadConfig has no
	// bound, so a hostile config (num_hidden_layers: 68719476736) is a fatal out-of-memory that no recover() catches, not the typed error
	// LoadSerializedWeights promises. Here, because this is the single point every path reaches (.giw, safetensors, GGUF and whatever is added
	// next); at the callers it would be the "one predicate, N consumers" shape. The GGUF paths bound some of these already; re-checking costs a
	// handful of comparisons once per load.
	if err := ValidateConfigBounds(cfg); err != nil {
		return nil, nil, err
	}
	if err := checkRopeTypes(cfg); err != nil {
		return nil, nil, err
	}
	arch, schema, err := adapter(cfg)
	if err != nil {
		return nil, nil, err
	}
	arch.FinalizeRoPE()                       // precompute inv-freq tables (base + scaling + rotary dim)
	arch.KVRowPadAlign = kvRowPadAlignDefault // the CPU cache pads its rows where kvRowPad allows
	if err := arch.ValidateResolved(); err != nil {
		return nil, nil, err
	}
	return arch, schema, nil
}

// maxHeadDim bounds every per-head width a config states (head_dim and its per-family spellings). FinalizeRoPE allocates
// an inverse-frequency table from it before validateResolved runs. The largest real head dimension is 512 (Gemma 4's
// global_head_dim), so 1024 refuses nothing real. It is a guard threshold: changing it needs the maintainer's word.
const maxHeadDim = 1024

// ValidateConfigBounds rejects config dimensions that are implausible by orders of magnitude,
// before any adapter allocates from them. The ceilings are the maxGGUF* ones — named for GGUF
// because that is where they were first needed, but they are generic magnitude limits (largest
// open models: ~120 layers, hidden ~16K, vocab ~256K) and apply to any source of config JSON.
//
// Zero is left to validateResolved, which reports it per-field AFTER the adapter has filled in
// what the config omitted (HeadDim is derived per family, and several MoE checkpoints leave
// IntermediateDim at zero legitimately). A negative value is refused here: no field means
// anything below zero, and validateResolved does not check every width (IntermediateDim among
// them), so a negative one would reach a make() at the first decode.
func ValidateConfigBounds(cfg *Config) error {
	for _, d := range []struct {
		name string
		v    int
		max  int
	}{
		{"num_hidden_layers", cfg.NumLayers, maxGGUFLayers},
		{"hidden_size", cfg.HiddenDim, maxGGUFHidden},
		{"num_attention_heads", cfg.NumHeads, maxGGUFHeads},
		{"num_key_value_heads", cfg.NumKVHeads, maxGGUFHeads},
		{"n_layer", cfg.NLayer, maxGGUFLayers},
		{"n_embd", cfg.NEmbd, maxGGUFHidden},
		{"n_head", cfg.NHead, maxGGUFHeads},
		{"n_inner", cfg.NInner, maxGGUFIntermediate},
		{"vocab_size", cfg.VocabSize, maxGGUFVocabSize},
		{"num_experts", cfg.NumExperts, maxGGUFExperts},
		// num_local_experts and n_routed_experts are the same kind of value as num_experts under other families' spellings. The .giw reader's own
		// caps already stop a hostile config becoming an OOM at allocation time, so this is defense in depth: refuse here, before any allocation.
		{"num_local_experts", cfg.NumLocalExperts, maxGGUFExperts},
		{"n_routed_experts", cfg.NRoutedExperts, maxGGUFExperts},
		// The feed-forward widths: newDecodeScratch allocates IntermediateDim-sized vectors for every family, MoE ones included.
		{"intermediate_size", cfg.IntermediateDim, maxGGUFIntermediate},
		{"moe_intermediate_size", cfg.MoeIntermediateSize, maxGGUFIntermediate},
		{"shared_expert_intermediate_size", cfg.SharedExpertIntermediateSize, maxGGUFIntermediate},
		{"moe_shared_expert_intermediate_size", cfg.MoeSharedExpertIntermediateSize, maxGGUFIntermediate},
		{"intermediate_size_mlp", cfg.IntermediateSizeMLP, maxGGUFIntermediate},
		{"shared_intermediate_size", cfg.SharedIntermediateSize, maxGGUFIntermediate},
		{"head_dim", cfg.HeadDim, maxHeadDim},
		{"global_head_dim", cfg.GlobalHeadDim, maxHeadDim},
		{"qk_rope_head_dim", cfg.QKRopeHeadDim, maxHeadDim},
		{"qk_nope_head_dim", cfg.QKNopeHeadDim, maxHeadDim},
		{"v_head_dim", cfg.VHeadDim, maxHeadDim},
		{"attention_head_dim", cfg.AttentionHeadDim, maxHeadDim},
		{"mamba_head_dim", cfg.MambaHeadDim, maxHeadDim},
		{"linear_key_head_dim", cfg.LinearKeyHeadDim, maxHeadDim},
		{"linear_value_head_dim", cfg.LinearValueHeadDim, maxHeadDim},
	} {
		if d.v > d.max {
			return fmt.Errorf("decoder: %s %d exceeds the %d ceiling — refusing before it is "+
				"allocated from (a hostile or corrupt config, not a real model)", d.name, d.v, d.max)
		}
		if d.v < 0 {
			return fmt.Errorf("decoder: %s %d is negative (a hostile or corrupt config, not a real model)", d.name, d.v)
		}
	}
	for i, v := range cfg.FFNPerLayer {
		if v < 0 {
			return fmt.Errorf("decoder: per-layer feed_forward_length[%d] %d is negative (a hostile or corrupt config, not a real model)", i, v)
		}
		if v > maxGGUFIntermediate {
			return fmt.Errorf("decoder: per-layer feed_forward_length[%d] %d exceeds the %d ceiling — refusing before it is "+
				"allocated from (a hostile or corrupt config, not a real model)", i, v, maxGGUFIntermediate)
		}
	}
	return nil
}

// KnownModelTypes returns the sorted, comma-separated list of registered model_type keys.
func KnownModelTypes() string {
	return strings.Join(slices.Sorted(maps.Keys(Registry)), ", ")
}

// backfillFlatRope fills the flat rope_theta / rope_scaling fields from transformers >=5.10's rope_parameters object, for the single-base
// architectures that read only the flat fields (llama, mistral, qwen3 and others).
//
// transformers moved RoPE config out of top-level rope_theta/rope_scaling into rope_parameters ({"rope_theta": 1e4, "rope_type": "default"},
// with linear/yarn/llama3 scaling inside the same object), so an arch that reads only the flat fields rejects any checkpoint saved by a
// current transformers with "rope_theta must be >0". One helper rather than a copy per architecture.
func backfillFlatRope(cfg *Config, arch string) error {
	if cfg.RoPEGlobalBase != 0 || len(cfg.RopeParameters) == 0 {
		return nil // already flat (older config, or a GGUF) — nothing to backfill
	}
	spec, _, err := rope.ParseFlat(cfg.RopeParameters)
	if err != nil {
		return fmt.Errorf("decoder(%s): rope_parameters: %w", arch, err)
	}
	cfg.RoPEGlobalBase = spec.Base
	// Scaling may now live inside rope_parameters; hand it to the flat field the caller's
	// rope.ParseScaling already understands. Never clobber an explicit rope_scaling.
	if spec.Scaling != nil && len(cfg.RopeScaling) == 0 {
		cfg.RopeScaling = cfg.RopeParameters
	}
	return nil
}

// ropeBaseFlatOrNested reads a single-base RoPE config in EITHER spelling: transformers
// >=5.10's nested rope_parameters object, or the top-level rope_theta + rope_scaling that
// every checkpoint saved before it carries. backfillFlatRope is the same accommodation for
// the archs that read only the flat fields; this is the mirror, for archs that read only
// the nested object. deepseekArchitecture and phi3Architecture inline this if/else; they
// are left alone deliberately — converting them is a no-op refactor that would re-run two
// validated families' oracles for no behaviour change.
func ropeBaseFlatOrNested(cfg *Config, arch string) (base float64, scaling *rope.Scaling, err error) {
	if len(cfg.RopeParameters) > 0 {
		spec, _, perr := rope.ParseFlat(cfg.RopeParameters)
		if perr != nil {
			return 0, nil, fmt.Errorf("decoder(%s): %w", arch, perr)
		}
		return spec.Base, spec.Scaling, nil
	}
	sc, perr := rope.ParseScaling(cfg.RopeScaling)
	if perr != nil {
		return 0, nil, fmt.Errorf("decoder(%s): %w", arch, perr)
	}
	return cfg.RoPEGlobalBase, sc, nil
}
