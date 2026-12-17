package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// nanbeigeArchitecture expresses Nanbeige4.3-3B (model_type nanbeige): a standard Llama Pre2 RMSNorm
// + GQA + NeoX RoPE + SwiGLU decoder whose physical layer stack runs cfg.Loops() times (darch.Loop), each visit
// with its own KV cache slot and sharing the physical layer weights. When skip_loop_final_norm is false,
// model.norm runs at the end of every loop. HF's Nanbeige reads two rope_scaling types: linear, applied here, and dynamic
// NTK, which is the identity inside max_position_embeddings (ropeTypesReadBy); any other type is refused by name.
func nanbeigeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	types, err := rope.Types(cfg.RopeScaling, cfg.RopeParameters)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(nanbeige): %w", err)
	}
	for _, t := range types {
		if t != "" && t != "default" && t != "linear" && t != "dynamic" {
			return nil, nil, fmt.Errorf("decoder(nanbeige): rope type %q is not read by Nanbeige (it reads linear and dynamic)", t)
		}
	}
	if err := backfillFlatRope(cfg, "nanbeige"); err != nil {
		return nil, nil, err
	}
	if err := cfg.ValidateNanbeige(); err != nil {
		return nil, nil, err
	}
	scaling, err := rope.ParseScaling(cfg.RopeScaling) // dynamic resolves to nil: no scaling inside the trained window
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(nanbeige): %w", err)
	}
	hd := cfg.EffectiveHeadDim()
	ropeBase := cfg.RoPEGlobalBase
	if ropeBase == 0 {
		ropeBase = 120000000
	}
	var loop *darch.Loop
	if n := cfg.Loops(); n > 1 {
		loop = &darch.Loop{PhysLayers: cfg.NumLayers, SkipFinalNorm: cfg.SkipLoopFinalNorm}
	}
	return &darch.Architecture{
		Name:            "nanbeige",
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers * cfg.Loops(),
		Loop:            loop,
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
		AttnScale:       math.Pow(float64(hd), -0.5),
		RoPELocalBase:   ropeBase,
		RoPEGlobalBase:  ropeBase,
		RoPEScaling:     scaling,
		TiedLMHead:      false, // finalized from lm_head.weight presence at load
	}, &LlamaTensorSchema, nil
}
