package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// starcoder2Architecture expresses BigCode StarCoder2 (model_type "starcoder2": 3B, 7B, 15B):
// LayerNorm with bias, GQA, optional sliding window, NeoX RoPE, QKV+O+MLP biases (when use_bias),
// and a non-gated GELU-tanh MLP (c_fc -> gelu_pytorch_tanh -> c_proj).
func starcoder2Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if cfg.HiddenDim <= 0 || cfg.NumLayers <= 0 || cfg.NumHeads <= 0 || cfg.IntermediateDim <= 0 || cfg.VocabSize <= 0 {
		return nil, nil, fmt.Errorf("decoder(starcoder2): invalid dims hidden=%d layers=%d heads=%d inter=%d vocab=%d",
			cfg.HiddenDim, cfg.NumLayers, cfg.NumHeads, cfg.IntermediateDim, cfg.VocabSize)
	}
	kvHeads := cfg.NumKVHeads
	if kvHeads <= 0 {
		kvHeads = cfg.NumHeads
	}
	hd := cfg.EffectiveHeadDim()
	base, scaling, err := ropeBaseFlatOrNested(cfg, "starcoder2")
	if err != nil {
		return nil, nil, err
	}
	if base <= 0 {
		base = 10000
	}
	eps := cfg.LayerNormEpsilon
	if eps <= 0 {
		eps = 1e-5
	}
	useBias := cfg.AttentionBias
	return &darch.Architecture{
		Name:            "starcoder2",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      kvHeads,
		HeadDim:         hd,
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		MaxPositions:    cfg.MaxPositions,
		Norm:            darch.NormLayer,
		NormEps:         eps,
		NormPlacement:   darch.NormPre2,
		Act:             darch.ActGeluTanh,
		NonGatedMLP:     true,
		QKVBias:         useBias,
		OutBias:         useBias,
		SlidingWindow:   cfg.SlidingWindow,
		AttnScale:       math.Pow(float64(hd), -0.5),
		RoPELocalBase:   base,
		RoPEGlobalBase:  base,
		RoPEScaling:     scaling,
		TiedLMHead:      false, // finalized from lm_head.weight presence by loadLMHead
	}, &LlamaTensorSchema, nil
}

// granitemoeArchitecture expresses IBM Granite 3.0/3.1 MoE (model_type "granitemoe": 1B-A400M, 3B-A800M):
// pure GQA attention + routed SwiGLU MoE on every layer (no Mamba layers, no shared expert), plus
// Granite's four scalar multipliers (embedding_multiplier, residual_multiplier, attention_multiplier,
// logits_scaling). Reuses buildGraniteWeights and graniteLayerOps.
func granitemoeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if cfg.HiddenDim <= 0 || cfg.NumLayers <= 0 || cfg.NumHeads <= 0 || cfg.IntermediateDim <= 0 || cfg.VocabSize <= 0 {
		return nil, nil, fmt.Errorf("decoder(granitemoe): invalid dims hidden=%d layers=%d heads=%d inter=%d vocab=%d",
			cfg.HiddenDim, cfg.NumLayers, cfg.NumHeads, cfg.IntermediateDim, cfg.VocabSize)
	}
	if cfg.NumLocalExperts <= 0 || cfg.NumExpertsPerTok <= 0 {
		return nil, nil, fmt.Errorf("decoder(granitemoe): need num_local_experts>0 and num_experts_per_tok>0, got %d/%d",
			cfg.NumLocalExperts, cfg.NumExpertsPerTok)
	}
	base, scaling, err := ropeBaseFlatOrNested(cfg, "granitemoe")
	if err != nil {
		return nil, nil, err
	}
	if base <= 0 {
		base = 10000
	}
	kvHeads := cfg.NumKVHeads
	if kvHeads <= 0 {
		kvHeads = cfg.NumHeads
	}
	hd := cfg.EffectiveHeadDim()
	one := func(v float64) float32 {
		if v == 0 {
			return 1
		}
		return float32(v)
	}
	attnMul := cfg.AttentionMultiplier
	if attnMul == 0 {
		attnMul = math.Pow(float64(hd), -0.5)
	}
	logitScale := cfg.LogitsScaling
	if logitScale == 0 {
		logitScale = 1
	}
	eps := cfg.RMSNormEps
	if eps <= 0 {
		eps = 1e-6
	}
	return &darch.Architecture{
		Name:            "granitemoe",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      kvHeads,
		HeadDim:         hd,
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		Norm:            darch.NormRMS,
		NormEps:         eps,
		NormPlacement:   darch.NormPre2,
		Act:             darch.ActSiLU,
		MoE: &MoEConfig{
			NumExperts:      cfg.NumLocalExperts,
			TopK:            cfg.NumExpertsPerTok,
			NormTopKProb:    true,
			IntermediateDim: cfg.IntermediateDim,
		},
		AttnScale:      attnMul,
		RoPELocalBase:  base,
		RoPEGlobalBase: base,
		RoPEScaling:    scaling,
		LayerNoPE:      nopePredicate(cfg.PositionEmbeddingType),
		TiedLMHead:     false, // finalized from lm_head.weight presence by loadLMHead
		LogitScale:     logitScale,
		Granite: &archparts.GraniteParams{
			EmbMul:   one(cfg.EmbeddingMultiplier),
			ResidMul: one(cfg.ResidualMultiplier),
		},
	}, &GraniteTensorSchema, nil
}

// gptBigCodeArchitecture expresses StarCoder 1 / SantaCoder / SQLCoder (model_type "gpt_bigcode"):
// GPT-2-style LayerNorm + learned absolute position embeddings + non-gated GELU-tanh MLP + fused
// c_attn with MQA (num_kv_heads=1 when multi_query=true, the default) and standard nn.Linear [out, in]
// weight layout (not GPT-2's transposed Conv1D).
func gptBigCodeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	switch {
	case cfg.NEmbd == 0 || cfg.NLayer == 0 || cfg.NHead == 0:
		return nil, nil, fmt.Errorf("decoder(gpt_bigcode): missing required dim (n_embd=%d n_layer=%d n_head=%d)", cfg.NEmbd, cfg.NLayer, cfg.NHead)
	case cfg.NEmbd%cfg.NHead != 0:
		return nil, nil, fmt.Errorf("decoder(gpt_bigcode): n_embd %d not divisible by n_head %d", cfg.NEmbd, cfg.NHead)
	case cfg.VocabSize == 0 || cfg.NPositions == 0 || cfg.LayerNormEpsilon <= 0:
		return nil, nil, fmt.Errorf("decoder(gpt_bigcode): invalid vocab=%d n_positions=%d eps=%v", cfg.VocabSize, cfg.NPositions, cfg.LayerNormEpsilon)
	case cfg.ActivationFunction != "" && cfg.ActivationFunction != "gelu_new" && cfg.ActivationFunction != "gelu_pytorch_tanh" && cfg.ActivationFunction != "gelu":
		return nil, nil, fmt.Errorf("decoder(gpt_bigcode): activation_function=%q unsupported", cfg.ActivationFunction)
	}
	hd := cfg.NEmbd / cfg.NHead
	inter := cfg.NInner
	if inter == 0 {
		inter = 4 * cfg.NEmbd
	}
	kvHeads := cfg.NumKVHeads
	if kvHeads <= 0 {
		kvHeads = 1 // GPTBigCodeConfig defaults multi_query=True
	}
	cfg.HiddenDim, cfg.NumLayers, cfg.NumHeads = cfg.NEmbd, cfg.NLayer, cfg.NHead
	cfg.NumKVHeads, cfg.HeadDim, cfg.IntermediateDim = kvHeads, hd, inter
	cfg.MaxPositions = cfg.NPositions
	return &darch.Architecture{
		Name:            "gpt_bigcode",
		HiddenDim:       cfg.NEmbd,
		NumLayers:       cfg.NLayer,
		NumHeads:        cfg.NHead,
		NumKVHeads:      kvHeads,
		HeadDim:         hd,
		IntermediateDim: inter,
		VocabSize:       cfg.VocabSize,
		MaxPositions:    cfg.NPositions,
		Norm:            darch.NormLayer,
		NormEps:         cfg.LayerNormEpsilon,
		NormPlacement:   darch.NormPre2,
		Act:             GPT2Act(cfg.ActivationFunction),
		NonGatedMLP:     true,
		QKVBias:         true,
		OutBias:         true,
		LearnedPosEmbed: true,
		AttnScale:       math.Pow(float64(hd), -0.5),
		TiedLMHead:      false, // finalized from lm_head.weight presence by loadLMHead
	}, &gpt2TensorSchema, nil
}

// qwen1Architecture expresses Alibaba Qwen 1 (model_type "qwen": 1.8B, 7B, 14B, 72B):
// RMSNorm (layer_norm_epsilon), MHA with fused c_attn QKV+bias and bias-free c_proj, NeoX RoPE
// (rotary_emb_base), and SwiGLU MLP where config.intermediate_size is 2*ffn_dim (w2 is gate, w1 is up).
func qwen1Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if cfg.HiddenDim <= 0 || cfg.NumLayers <= 0 || cfg.NumHeads <= 0 || cfg.IntermediateDim <= 0 || cfg.VocabSize <= 0 {
		return nil, nil, fmt.Errorf("decoder(qwen): invalid dims hidden=%d layers=%d heads=%d inter=%d vocab=%d",
			cfg.HiddenDim, cfg.NumLayers, cfg.NumHeads, cfg.IntermediateDim, cfg.VocabSize)
	}
	if cfg.IntermediateDim%2 != 0 {
		return nil, nil, fmt.Errorf("decoder(qwen): intermediate_size must be even (2*ffn_dim), got %d", cfg.IntermediateDim)
	}
	inter := cfg.IntermediateDim / 2
	hd := cfg.HiddenDim / cfg.NumHeads
	eps := cfg.LayerNormEpsilon
	if eps <= 0 {
		eps = cfg.RMSNormEps
	}
	if eps <= 0 {
		eps = 1e-6
	}
	base := cfg.RoPEGlobalBase
	if base <= 0 {
		base = 10000
	}
	return &darch.Architecture{
		Name:            "qwen",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      cfg.NumHeads,
		HeadDim:         hd,
		IntermediateDim: inter,
		VocabSize:       cfg.VocabSize,
		MaxPositions:    cfg.MaxPositions,
		Norm:            darch.NormRMS,
		NormEps:         eps,
		NormPlacement:   darch.NormPre2,
		Act:             darch.ActSiLU,
		QKVBias:         true,
		AttnScale:       math.Pow(float64(hd), -0.5),
		RoPELocalBase:   base,
		RoPEGlobalBase:  base,
		TiedLMHead:      false, // finalized from lm_head.weight presence by loadLMHead
	}, &LlamaTensorSchema, nil
}
