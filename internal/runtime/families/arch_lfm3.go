package families

import (
	"fmt"
	"math"
	"slices"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// lfm3Architecture expresses Liquid AI LFM3 (model_type "lfm3" / "lfm3_vl"): a tri-hybrid
// stacking gated short convolutions ("conv"), sliding-window GQA ("sliding_attention"), and
// full GQA ("full_attention") with per-head QK RMSNorm, a head-wise sigmoid attention output
// gate (gate_proj), zero-tail partial RoPE on full layers, and sandwich RMSNorms when
// use_sandwich_norm is true.
func lfm3Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateLFM3(); err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	full, sliding, err := rope.ParseParameters(cfg.RopeParameters)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(lfm3): %w", err)
	}
	if full == nil {
		return nil, nil, fmt.Errorf("decoder(lfm3): rope_parameters.full_attention is required")
	}
	localBase := full.Base
	var localScaling *rope.Scaling
	var localPartial float64
	if sliding != nil {
		localBase = sliding.Base
		localScaling = sliding.Scaling
		localPartial = sliding.Partial
	}
	rotaryOf := func(p float64) int {
		if p > 0 && p < 1 {
			return int(p * float64(hd))
		}
		return 0
	}
	rotaryGlobal := rotaryOf(full.Partial)
	rotaryLocal := rotaryOf(localPartial)
	if rotaryLocal == rotaryGlobal {
		rotaryLocal = 0
	} else if rotaryLocal == 0 {
		rotaryLocal = hd
	}
	placement := darch.NormPre2
	if cfg.UseSandwichNorm {
		placement = darch.NormSandwich4
	}
	types := slices.Clone(cfg.LayerTypes)
	return &darch.Architecture{
		Name:             "lfm3",
		HiddenDim:        cfg.HiddenDim,
		NumLayers:        cfg.NumLayers,
		NumHeads:         cfg.NumHeads,
		NumKVHeads:       cfg.NumKVHeads,
		HeadDim:          hd,
		IntermediateDim:  cfg.IntermediateDim,
		VocabSize:        cfg.VocabSize,
		Norm:             darch.NormRMS,
		NormEps:          cfg.NormEps,
		AttnScale:        math.Pow(float64(hd), -0.5),
		NormPlacement:    placement,
		Act:              darch.ActSiLU,
		QKNorm:           true,
		AttnGate:         darch.GateSigmoid,
		SlidingWindow:    cfg.SlidingWindow,
		LayerIsGlobal:    func(i int) bool { return i >= 0 && i < len(types) && types[i] == "full_attention" },
		LayerIsConv:      func(i int) bool { return i >= 0 && i < len(types) && types[i] == "conv" },
		RoPEGlobalBase:   full.Base,
		RoPELocalBase:    localBase,
		RoPEScaling:      full.Scaling,
		RoPEScalingLocal: localScaling,
		RotaryDim:        rotaryGlobal,
		RotaryDimLocal:   rotaryLocal,
		RoPEZeroTail:     true,
		TiedLMHead:       true,
		LFM2:             &archparts.LFM2Params{ConvDim: cfg.HiddenDim, ConvLCache: cfg.ConvLCache},
	}, &lfm3TensorSchema, nil
}
