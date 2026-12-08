package families

import (
	"fmt"
	"math"
	"slices"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// aionInstructArchitecture expresses Microsoft Aion 1.0 Instruct (model_type "aion_instruct"):
// Llama/Qwen3 pre-norm SwiGLU skeleton with per-head QK RMSNorm, tied embeddings, an irregular
// per-layer sliding/full schedule read from layer_types, and per-layer-type RoPE (YaRN on
// full_attention layers, default RoPE on sliding_attention layers). Tensor names match
// qwen3TensorSchema.
func aionInstructArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if len(cfg.LayerTypes) != cfg.NumLayers {
		return nil, nil, fmt.Errorf("decoder(aion_instruct): layer_types length %d != num_hidden_layers %d", len(cfg.LayerTypes), cfg.NumLayers)
	}
	for i, lt := range cfg.LayerTypes {
		if lt != "sliding_attention" && lt != "full_attention" {
			return nil, nil, fmt.Errorf("decoder(aion_instruct): layer_types[%d] = %q unsupported (want sliding_attention or full_attention)", i, lt)
		}
	}
	full, sliding, err := rope.ParseParameters(cfg.RopeParameters)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(aion_instruct): %w", err)
	}
	if full == nil {
		return nil, nil, fmt.Errorf("decoder(aion_instruct): rope_parameters.full_attention is required")
	}
	if sliding == nil {
		return nil, nil, fmt.Errorf("decoder(aion_instruct): rope_parameters.sliding_attention is required")
	}
	cfg.RoPEGlobalBase = full.Base
	if err := cfg.ValidateLlama(); err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	layerTypes := slices.Clone(cfg.LayerTypes)
	isGlobal := func(i int) bool {
		return i >= 0 && i < len(layerTypes) && layerTypes[i] == "full_attention"
	}
	return &darch.Architecture{
		Name:             "aion_instruct",
		HiddenDim:        cfg.HiddenDim,
		NumLayers:        cfg.NumLayers,
		NumHeads:         cfg.NumHeads,
		NumKVHeads:       cfg.NumKVHeads,
		HeadDim:          hd,
		IntermediateDim:  cfg.IntermediateDim,
		VocabSize:        cfg.VocabSize,
		Norm:             darch.NormRMS,
		RMSAddOne:        false,
		NormEps:          cfg.RMSNormEps,
		NormPlacement:    darch.NormPre2,
		Act:              darch.ActSiLU,
		QKVBias:          cfg.AttentionBias,
		QKNorm:           true,
		AttnScale:        math.Pow(float64(hd), -0.5),
		SlidingWindow:    cfg.SlidingWindow,
		LayerIsGlobal:    isGlobal,
		RoPEGlobalBase:   full.Base,
		RoPELocalBase:    sliding.Base,
		RoPEScaling:      full.Scaling,
		RoPEScalingLocal: sliding.Scaling,
		TiedLMHead:       true, // finalized from lm_head.weight presence at load
	}, &qwen3TensorSchema, nil
}
