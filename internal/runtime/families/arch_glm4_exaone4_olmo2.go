package families

import (
	"fmt"
	"math"
	"slices"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// glm4Architecture implements Zhipu GLM-4 dense (model_type "glm4": GLM-4-9B-0414, GLM-4-32B-0414).
// Sandwich4 RMSNorm (post_self_attn_layernorm / post_attention_layernorm / post_mlp_layernorm),
// fused mlp.gate_up_proj (split at load by buildGlmOcrWeights), optional Q/K/V bias, and partial
// GPT-J pairwise RoPE (default partial_rotary_factor 0.5).
func glm4Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	base := cfg.RoPEGlobalBase
	var scaling *rope.Scaling
	partial := cfg.PartialRotaryFactor
	if len(cfg.RopeParameters) > 0 {
		spec, p, err := rope.ParseFlat(cfg.RopeParameters)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(glm4): %w", err)
		}
		if spec.Base > 0 {
			base = spec.Base
		}
		scaling = spec.Scaling
		if p > 0 {
			partial = p
		}
		cfg.RoPEGlobalBase = base
	} else if len(cfg.RopeScaling) > 0 {
		sc, err := rope.ParseScaling(cfg.RopeScaling)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(glm4): %w", err)
		}
		scaling = sc
	}
	cfgCheck := *cfg
	cfgCheck.AttentionBias = false
	if err := cfgCheck.ValidateLlama(); err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	if partial <= 0 {
		partial = 0.5 // HF Glm4Config default partial_rotary_factor
	}
	rotDim := int(math.Round(float64(hd) * partial))
	if rotDim <= 0 || rotDim > hd || rotDim%2 != 0 {
		return nil, nil, fmt.Errorf("decoder(glm4): invalid rotary_dim %d (head_dim=%d partial_rotary_factor=%v)", rotDim, hd, partial)
	}
	return &darch.Architecture{
		Name:            "glm4",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      cfg.NumKVHeads,
		HeadDim:         hd,
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		Norm:            darch.NormRMS,
		NormEps:         cfg.RMSNormEps,
		NormPlacement:   darch.NormSandwich4,
		Act:             darch.ActSiLU,
		QKVBias:         cfg.AttentionBias,
		AttnScale:       math.Pow(float64(hd), -0.5),
		RoPELocalBase:   base,
		RoPEGlobalBase:  base,
		RotaryDim:       rotDim,
		RoPEScaling:     scaling,
		RoPEInterleave:  true,  // Glm4 apply_rotary_pos_emb interleaves cos/sin pairwise
		TiedLMHead:      false, // finalized from lm_head.weight presence at load
	}, &GlmOcrTensorSchema, nil
}

// exaone4Architecture implements LG AI Research EXAONE 4.0 (model_type "exaone4": 1.2B, 32B).
// NormPostOnly (post_attention_layernorm / post_feedforward_layernorm), per-head QK-norm,
// SwiGLU MLP, and optional sliding/full hybrid attention where global layers use NoPE when
// sliding_window is set (EXAONE-4.0-32B) and standard RoPE on all layers when sliding_window is 0 (1.2B).
func exaone4Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	base := cfg.RoPEGlobalBase
	var scaling *rope.Scaling
	if len(cfg.RopeParameters) > 0 {
		spec, _, err := rope.ParseFlat(cfg.RopeParameters)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(exaone4): %w", err)
		}
		if spec.Base > 0 {
			base = spec.Base
		}
		scaling = spec.Scaling
		cfg.RoPEGlobalBase = base
	} else if len(cfg.RopeScaling) > 0 {
		sc, err := rope.ParseScaling(cfg.RopeScaling)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(exaone4): %w", err)
		}
		scaling = sc
	}
	cfgCheck := *cfg
	cfgCheck.AttentionBias = false
	if err := cfgCheck.ValidateLlama(); err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	var isGlobal, isNoPE func(int) bool
	if cfg.SlidingWindow > 0 {
		layerTypes := slices.Clone(cfg.LayerTypes)
		pattern := cfg.SlidingWindowPattern
		isGlobal = func(i int) bool {
			if i >= 0 && i < len(layerTypes) {
				return layerTypes[i] == "full_attention"
			}
			if pattern <= 0 {
				return true
			}
			return (i+1)%pattern == 0
		}
		// Exaone4Attention: "We use global NoPE for hybrid attention model".
		isNoPE = isGlobal
	}
	return &darch.Architecture{
		Name:            "exaone4",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      cfg.NumKVHeads,
		HeadDim:         hd,
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		Norm:            darch.NormRMS,
		NormEps:         cfg.RMSNormEps,
		NormPlacement:   darch.NormPostOnly,
		Act:             darch.ActSiLU,
		QKNorm:          true,
		AttnScale:       math.Pow(float64(hd), -0.5),
		SlidingWindow:   cfg.SlidingWindow,
		LayerIsGlobal:   isGlobal,
		LayerNoPE:       isNoPE,
		RoPELocalBase:   base,
		RoPEGlobalBase:  base,
		RoPEScaling:     scaling,
		TiedLMHead:      false, // finalized from lm_head.weight presence at load
	}, &olmo3TensorSchema, nil
}

// olmo2Architecture implements Ai2 OLMo 2 (model_type "olmo2": 1B, 7B, 13B, 32B).
// NormPostOnly (post_attention_layernorm / post_feedforward_layernorm), whole-vector QK-norm
// (QKNormWhole), full attention on every layer with standard NeoX RoPE, and SwiGLU MLP.
func olmo2Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	base := cfg.RoPEGlobalBase
	var scaling *rope.Scaling
	if len(cfg.RopeParameters) > 0 {
		spec, _, err := rope.ParseFlat(cfg.RopeParameters)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(olmo2): %w", err)
		}
		if spec.Base > 0 {
			base = spec.Base
		}
		scaling = spec.Scaling
		cfg.RoPEGlobalBase = base
	} else if len(cfg.RopeScaling) > 0 {
		sc, err := rope.ParseScaling(cfg.RopeScaling)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(olmo2): %w", err)
		}
		scaling = sc
	}
	cfgCheck := *cfg
	cfgCheck.AttentionBias = false
	if err := cfgCheck.ValidateLlama(); err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	return &darch.Architecture{
		Name:            "olmo2",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      cfg.NumKVHeads,
		HeadDim:         hd,
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		Norm:            darch.NormRMS,
		NormEps:         cfg.RMSNormEps,
		NormPlacement:   darch.NormPostOnly,
		Act:             darch.ActSiLU,
		QKNorm:          true,
		QKNormWhole:     true,
		AttnScale:       math.Pow(float64(hd), -0.5),
		RoPELocalBase:   base,
		RoPEGlobalBase:  base,
		RoPEScaling:     scaling,
		TiedLMHead:      false, // finalized from lm_head.weight presence at load
	}, &olmo3TensorSchema, nil
}
