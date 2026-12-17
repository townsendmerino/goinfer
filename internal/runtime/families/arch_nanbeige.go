package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// nanbeigeArchitecture expresses Nanbeige4.3-3B (model_type nanbeige): a standard Llama Pre2 RMSNorm
// + GQA + NeoX RoPE + SwiGLU decoder whose physical layer stack is looped num_loops times (NumLayers =
// physicalLayers * numLoops), with each loop visit owning its own KV cache slot and sharing the physical
// layer weights. When skip_loop_final_norm is false, model.norm runs at the end of every loop. Linear rope_scaling is
// applied; dynamic is refused by checkRopeTypes (it is not listed in ropeTypesReadBy).
func nanbeigeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := backfillFlatRope(cfg, "nanbeige"); err != nil {
		return nil, nil, err
	}
	if err := cfg.ValidateNanbeige(); err != nil {
		return nil, nil, err
	}
	scaling, err := rope.ParseScaling(cfg.RopeScaling)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(nanbeige): %w", err)
	}
	hd := cfg.EffectiveHeadDim()
	ropeBase := cfg.RoPEGlobalBase
	if ropeBase == 0 {
		ropeBase = 120000000
	}
	loops := cfg.FullAttentionInterval
	skipNorm := false
	if loops < 0 {
		skipNorm = true
		loops = -loops
	}
	if loops == 0 {
		loops = 1
	}
	loopLayers := 0
	totalLayers := cfg.NumLayers
	if loops > 1 {
		loopLayers = cfg.NumLayers
		totalLayers = cfg.NumLayers * loops
	}
	return &darch.Architecture{
		Name:              "nanbeige",
		HiddenDim:         cfg.HiddenDim,
		NumLayers:         totalLayers,
		LoopLayers:        loopLayers,
		SkipLoopFinalNorm: skipNorm,
		NumHeads:          cfg.NumHeads,
		NumKVHeads:        cfg.NumKVHeads,
		HeadDim:           hd,
		IntermediateDim:   cfg.IntermediateDim,
		VocabSize:         cfg.VocabSize,
		Norm:              darch.NormRMS,
		RMSAddOne:         false,
		NormEps:           cfg.RMSNormEps,
		NormPlacement:     darch.NormPre2,
		Act:               darch.ActSiLU,
		AttnScale:         math.Pow(float64(hd), -0.5),
		RoPELocalBase:     ropeBase,
		RoPEGlobalBase:    ropeBase,
		RoPEScaling:       scaling,
		TiedLMHead:        false, // finalized from lm_head.weight presence at load
	}, &LlamaTensorSchema, nil
}
