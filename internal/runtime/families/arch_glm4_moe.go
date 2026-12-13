package families

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"strconv"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// glm4moeArchitecture expresses GLM-4.5/4.6 (model_type glm4_moe): qwen3-like softmax attention (per-head QK-norm, partial RoPE, NO q/k/v
// bias) over a DeepSeek-style MoE. The MoE differs from Qwen2-MoE on three axes, all carried by MoEConfig: experts are scored by per-expert
// sigmoid (not softmax), an e_score_correction_bias steers the top-k SELECTION while the weights stay the un-biased sigmoid scores, the
// routed weights are scaled by routed_scaling_factor, and the always-on shared expert is added UNGATED. first_k_dense_replace layers at the
// top are plain dense MLPs (no router), handled by the loader populating Experts only on i ≥ FirstKDense. The num_nextn_predict_layers MTP
// head is dropped (only num_hidden_layers load). The tensor schema is Glm4MoETensorSchema.
func glm4moeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateGlm4Moe(); err != nil {
		return nil, nil, err
	}
	spec, partialRotary, err := glm4moeRoPE(cfg)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(glm4_moe): %w", err)
	}
	hd := cfg.EffectiveHeadDim()
	rotaryDim := 0
	if partialRotary > 0 && partialRotary < 1 {
		rotaryDim = int(partialRotary * float64(hd))
	}
	normTopK := true // HF Glm4MoeConfig default
	if cfg.NormTopKProb != nil {
		normTopK = *cfg.NormTopKProb
	}
	return &darch.Architecture{
		Name:            "glm4_moe",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      cfg.NumKVHeads,
		HeadDim:         hd,
		IntermediateDim: cfg.IntermediateDim, // dense width — used by the first_k_dense_replace prefix layers
		VocabSize:       cfg.VocabSize,
		Norm:            darch.NormRMS,
		RMSAddOne:       false,
		NormEps:         cfg.RMSNormEps,
		NormPlacement:   darch.NormPre2,
		Act:             darch.ActSiLU,
		QKVBias:         cfg.AttentionBias, // GLM-4.5/4.6 carry q/k/v bias (o_proj biasless); the tiny synthetic turns it off
		QKNorm:          cfg.UseQKNorm,     // use_qk_norm: true on the tiny synthetic, FALSE on the real GLM-4.5-Air/4.6
		FirstKDense:     cfg.FirstKDenseReplace,
		MoE: &MoEConfig{
			NumExperts:            cfg.NRoutedExperts,
			TopK:                  cfg.NumExpertsPerTok,
			NormTopKProb:          normTopK,
			IntermediateDim:       cfg.MoeIntermediateSize,
			SharedIntermediateDim: cfg.NSharedExperts * cfg.MoeIntermediateSize, // shared expert(s) at moe_intermediate_size each
			RouterSigmoid:         true,
			RoutedScale:           cfg.RoutedScalingFactor,
			SharedUngated:         true,
		},
		AttnScale:      math.Pow(float64(hd), -0.5),
		SlidingWindow:  0, // full attention
		LayerIsGlobal:  nil,
		RoPELocalBase:  spec.Base,
		RoPEGlobalBase: spec.Base, // single base (rope_parameters.rope_theta)
		RoPEScaling:    spec.Scaling,
		RotaryDim:      rotaryDim, // partial_rotary_factor · head_dim
		EmbedScale:     0,
		TiedLMHead:     false, // finalized from lm_head.weight presence at load
	}, &Glm4MoETensorSchema, nil
}

// glm4moeRoPE reads GLM's RoPE as HF's Glm4MoeConfig does (convert_rope_params_to_dict): the rope object is rope_scaling
// when set, else rope_parameters; rope_theta and partial_rotary_factor inside it win, else the top-level keys the released
// GLM-4.5 to 4.7 configs carry, else 1e4 and 0.5.
func glm4moeRoPE(cfg *Config) (*rope.LayerSpec, float64, error) {
	raw := cfg.RopeScaling
	if len(raw) == 0 || string(raw) == "null" {
		raw = cfg.RopeParameters
	}
	obj := map[string]json.RawMessage{}
	if len(raw) > 0 && string(raw) != "null" {
		if err := json.Unmarshal(raw, &obj); err != nil {
			return nil, 0, fmt.Errorf("rope_parameters: %w", err)
		}
	}
	if _, ok := obj["rope_type"]; !ok {
		if t, ok := obj["type"]; ok {
			obj["rope_type"] = t
		} else {
			obj["rope_type"] = json.RawMessage(`"default"`)
		}
	}
	if _, ok := obj["rope_theta"]; !ok {
		obj["rope_theta"] = json.RawMessage(strconv.FormatFloat(cmp.Or(cfg.RoPEGlobalBase, 10000), 'g', -1, 64))
	}
	if _, ok := obj["partial_rotary_factor"]; !ok {
		obj["partial_rotary_factor"] = json.RawMessage(strconv.FormatFloat(cmp.Or(cfg.PartialRotaryFactor, 0.5), 'g', -1, 64))
	}
	merged, err := json.Marshal(obj)
	if err != nil {
		return nil, 0, err
	}
	return rope.ParseFlat(merged)
}
