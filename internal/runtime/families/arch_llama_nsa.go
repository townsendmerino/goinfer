package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// LlamaNSATensorSchema matches LlamaTensorSchema plus self_attn.g_proj.weight ([num_heads*3, hidden_size])
// for the 3-way sigmoid gate (g_cmp, g_slc, g_swa) used by zen-E/NSA-1B and zen-E/MoBA-1B.
var LlamaNSATensorSchema = func() archparts.TensorSchema {
	s := LlamaTensorSchema
	s.GProj = "self_attn.g_proj.weight"
	return s
}()

// llamaNSAArchitecture expresses Native Sparse Attention / MoBA over a Llama skeleton (model_type "llama-nsa":
// zen-E/NSA-1B with window_size > 0, and zen-E/MoBA-1B with window_size == 0).
func llamaNSAArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := backfillFlatRope(cfg, "llama-nsa"); err != nil {
		return nil, nil, err
	}
	if err := cfg.ValidateLlama(); err != nil {
		return nil, nil, err
	}
	if cfg.BlockSize <= 0 {
		return nil, nil, fmt.Errorf("decoder(llama-nsa): block_size must be >0, got %d", cfg.BlockSize)
	}
	if cfg.BlockCounts <= 0 {
		return nil, nil, fmt.Errorf("decoder(llama-nsa): block_counts must be >0, got %d", cfg.BlockCounts)
	}
	if cfg.WindowSize < 0 {
		return nil, nil, fmt.Errorf("decoder(llama-nsa): window_size must be >=0, got %d", cfg.WindowSize)
	}
	scaling, err := rope.ParseScaling(cfg.RopeScaling)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(llama-nsa): %w", err)
	}
	hd := cfg.EffectiveHeadDim()
	return &darch.Architecture{
		Name:            "llama-nsa",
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
		QKNorm:          false,
		AttnScale:       math.Pow(float64(hd), -0.5),
		SlidingWindow:   0,
		LayerIsGlobal:   nil,
		RoPELocalBase:   cfg.RoPEGlobalBase,
		RoPEGlobalBase:  cfg.RoPEGlobalBase,
		RotaryDim:       cfg.RotaryDim(),
		RoPEScaling:     scaling,
		EmbedScale:      0,
		TiedLMHead:      false, // finalized from lm_head.weight presence at load
		NSA: &archparts.NSAParams{
			BlockSize:   cfg.BlockSize,
			BlockCounts: cfg.BlockCounts,
			WindowSize:  cfg.WindowSize,
		},
	}, &LlamaNSATensorSchema, nil
}
