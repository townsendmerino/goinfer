package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

var olmoeTensorSchema = func() archparts.TensorSchema {
	s := LlamaTensorSchema
	s.QNorm = "self_attn.q_norm.weight"
	s.KNorm = "self_attn.k_norm.weight"
	s.Router = "mlp.gate.weight"
	s.ExpertGate = "mlp.experts.%d.gate_proj.weight"
	s.ExpertUp = "mlp.experts.%d.up_proj.weight"
	s.ExpertDown = "mlp.experts.%d.down_proj.weight"
	return s
}()

var dots1TensorSchema = func() archparts.TensorSchema {
	s := LlamaTensorSchema
	s.QNorm = "self_attn.q_norm.weight"
	s.KNorm = "self_attn.k_norm.weight"
	s.Router = "mlp.gate.weight"
	s.RouterBias = "mlp.gate.e_score_correction_bias"
	s.ExpertGate = "mlp.experts.%d.gate_proj.weight"
	s.ExpertUp = "mlp.experts.%d.up_proj.weight"
	s.ExpertDown = "mlp.experts.%d.down_proj.weight"
	s.SharedGate = "mlp.shared_experts.gate_proj.weight"
	s.SharedUp = "mlp.shared_experts.up_proj.weight"
	s.SharedDown = "mlp.shared_experts.down_proj.weight"
	return s
}()

var hunyuanMoeTensorSchema = func() archparts.TensorSchema {
	s := LlamaTensorSchema
	s.QNorm = "self_attn.query_layernorm.weight"
	s.KNorm = "self_attn.key_layernorm.weight"
	s.Router = "mlp.gate.wg.weight"
	s.ExpertGate = "mlp.experts.%d.gate_proj.weight"
	s.ExpertUp = "mlp.experts.%d.up_proj.weight"
	s.ExpertDown = "mlp.experts.%d.down_proj.weight"
	s.SharedGate = "mlp.shared_mlp.gate_proj.weight"
	s.SharedUp = "mlp.shared_mlp.up_proj.weight"
	s.SharedDown = "mlp.shared_mlp.down_proj.weight"
	return s
}()

// olmoeArchitecture implements AllenAI OLMoE (model_type "olmoe": OLMoE-1B-7B):
// Pre2 RMSNorm, GQA with whole-vector pre-RoPE QK-norm, NeoX RoPE, and standard
// softmax top-k SwiGLU MoE on every layer.
func olmoeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "olmoe", 10000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	nExperts := cfg.NumExperts
	if nExperts == 0 {
		nExperts = cfg.NumLocalExperts
	}
	if nExperts <= 0 || cfg.NumExpertsPerTok <= 0 {
		return nil, nil, fmt.Errorf("decoder(olmoe): need num_experts>0 and num_experts_per_tok>0, got %d/%d",
			nExperts, cfg.NumExpertsPerTok)
	}
	normTopK := cfg.NormTopKProb != nil && *cfg.NormTopKProb
	a.QKNorm = true
	a.QKNormWhole = true
	a.MoE = &MoEConfig{
		NumExperts:      nExperts,
		TopK:            cfg.NumExpertsPerTok,
		NormTopKProb:    normTopK,
		IntermediateDim: cfg.IntermediateDim,
	}
	return &a, &olmoeTensorSchema, nil
}

// dots1Architecture implements RedNote dots.llm1 (model_type "dots1": 142B-A14B):
// Pre2 RMSNorm, GQA with per-head pre-RoPE QK-norm, NeoX RoPE, first_k_dense_replace
// dense prefix, and DeepSeek-V3-style sigmoid + bias + group-routed SwiGLU MoE with
// ungated shared experts.
func dots1Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "dots1", 10000, 1e-6)
	if err != nil {
		return nil, nil, err
	}
	nExperts := cfg.NRoutedExperts
	if nExperts == 0 {
		nExperts = cfg.NumExperts
	}
	if nExperts <= 0 || cfg.NumExpertsPerTok <= 0 || cfg.MoeIntermediateSize <= 0 {
		return nil, nil, fmt.Errorf("decoder(dots1): invalid MoE dims experts=%d topk=%d moe_inter=%d",
			nExperts, cfg.NumExpertsPerTok, cfg.MoeIntermediateSize)
	}
	routedScale := cfg.RoutedScalingFactor
	if routedScale == 0 {
		routedScale = 1
	}
	normTopK := cfg.NormTopKProb == nil || *cfg.NormTopKProb
	a.QKNorm = true
	a.FirstKDense = cfg.FirstKDenseReplace
	a.MoE = &MoEConfig{
		NumExperts:            nExperts,
		TopK:                  cfg.NumExpertsPerTok,
		NormTopKProb:          normTopK,
		IntermediateDim:       cfg.MoeIntermediateSize,
		RouterSigmoid:         true,
		RoutedScale:           routedScale,
		NGroup:                cfg.NGroup,
		TopkGroup:             cfg.TopkGroup,
		SharedIntermediateDim: cfg.NSharedExperts * cfg.MoeIntermediateSize,
		SharedUngated:         true,
	}
	return &a, &dots1TensorSchema, nil
}

// glmArchitecture implements THUDM GLM-4-9B-Chat (model_type "glm"):
// Pre2 RMSNorm, GQA with QKV biases, 50% partial pairwise RoPE, and fused gate_up_proj
// SwiGLU MLP (split at load by buildGlmOcrWeights).
func glmArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "glm", 10000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	partial := cfg.PartialRotaryFactor
	if partial <= 0 {
		partial = 0.5
	}
	rotDim := int(math.Round(float64(a.HeadDim) * partial))
	if rotDim <= 0 || rotDim > a.HeadDim || rotDim%2 != 0 {
		return nil, nil, fmt.Errorf("decoder(glm): invalid rotary_dim %d (head_dim=%d partial_rotary_factor=%v)", rotDim, a.HeadDim, partial)
	}
	a.RotaryDim = rotDim
	a.RoPEInterleave = true
	a.QKVBias = cfg.AttentionBias
	return &a, &LlamaTensorSchema, nil
}

// hunyuanV1MoeArchitecture implements Tencent Hunyuan-V1 MoE (model_type "hunyuan_v1_moe":
// Hunyuan-A13B): Pre2 RMSNorm, GQA with post-RoPE per-head QK-norm, NeoX RoPE on an alpha-rescaled base
// (applyHunyuanRoPEAlpha), softmax top-k SwiGLU MoE (norm_topk_prob=true), and ungated shared_mlp.
func hunyuanV1MoeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "hunyuan_v1_moe", 10000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	if err := applyHunyuanRoPEAlpha(cfg, &a); err != nil {
		return nil, nil, err
	}
	nExperts := cfg.NumExperts
	if nExperts == 0 {
		nExperts = cfg.NumLocalExperts
	}
	moeInter := cfg.IntermediateDim
	if nExperts <= 0 || cfg.NumExpertsPerTok <= 0 || moeInter <= 0 {
		return nil, nil, fmt.Errorf("decoder(hunyuan_v1_moe): invalid MoE dims experts=%d topk=%d moe_inter=%d",
			nExperts, cfg.NumExpertsPerTok, moeInter)
	}
	a.QKNorm = true
	a.QKNormPostRoPE = true
	a.MoE = &MoEConfig{
		NumExperts:            nExperts,
		TopK:                  cfg.NumExpertsPerTok,
		NormTopKProb:          true,
		IntermediateDim:       moeInter,
		SharedIntermediateDim: cfg.NSharedExperts * cfg.IntermediateDim,
		SharedUngated:         true,
	}
	return &a, &hunyuanMoeTensorSchema, nil
}
