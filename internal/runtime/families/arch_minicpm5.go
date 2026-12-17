package families

import (
	"cmp"
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// minicpm5MoeArchitecture expresses OpenBMB MiniCPM5-MoE (model_type minicpm5_moe, e.g.
// MiniCPM5-15B-A2.5B): standard RMSNorm, full NEOX RoPE, GQA with a per-element sigmoid
// attention output gate (AttnGate: GateSigmoid), leading dense SwiGLU layers
// (FirstKDenseReplace or mlp_layer_types), and DeepSeek/GLM-4-style MoE (sigmoid router with
// e_score_correction_bias, top-k renormalization with routed_scaling_factor, and an
// ungated shared expert).
func minicpm5MoeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateMiniCPM5(); err != nil {
		return nil, nil, err
	}
	firstK, err := cfg.MiniCPM5FirstKDense()
	if err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	base := cmp.Or(cfg.RoPEGlobalBase, 5_000_000)
	var scaling *rope.Scaling
	if len(cfg.RopeParameters) > 0 && string(cfg.RopeParameters) != "null" {
		spec, _, err := rope.ParseFlat(cfg.RopeParameters)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(minicpm5_moe): rope_parameters: %w", err)
		}
		if spec.Base > 0 {
			base = spec.Base
		}
		scaling = spec.Scaling
	}
	normTopK := true
	if cfg.NormTopKProb != nil {
		normTopK = *cfg.NormTopKProb
	}
	scale := cfg.RoutedScalingFactor
	if scale == 0 {
		scale = 3.66
	}
	return &darch.Architecture{
		Name:            "minicpm5_moe",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      cfg.NumKVHeads,
		HeadDim:         hd,
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		Norm:            darch.NormRMS,
		RMSAddOne:       false,
		NormEps:         cfg.RMSNormEps,
		NormPlacement:   darch.NormPre2,
		Act:             darch.ActSiLU,
		AttnGate:        darch.GateSigmoid,
		FirstKDense:     firstK,
		MoE: &MoEConfig{
			NumExperts:            cfg.NRoutedExperts,
			TopK:                  cfg.NumExpertsPerTok,
			NormTopKProb:          normTopK,
			IntermediateDim:       cfg.MoeIntermediateSize,
			SharedIntermediateDim: cfg.NSharedExperts * cfg.MoeIntermediateSize,
			RouterSigmoid:         true,
			RoutedScale:           scale,
			SharedUngated:         true,
			NGroup:                cfg.NGroup, // scored by a group's two best experts, as DeepSeek-V3's noaux_tc
			TopkGroup:             cfg.TopkGroup,
		},
		AttnScale:      math.Pow(float64(hd), -0.5),
		RoPELocalBase:  base,
		RoPEGlobalBase: base,
		RoPEScaling:    scaling,
		TiedLMHead:     false,
	}, &MiniCPM5MoeTensorSchema, nil
}
