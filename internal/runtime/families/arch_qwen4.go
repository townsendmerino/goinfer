package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// qwen4Architecture expresses Alibaba Qwen4-MoE (model_type qwen4_moe / qwen4_moe_text, e.g. Qwen4-35B-A3B):
// 4-stream gated residual hyper-connections, 3:1 Gated DeltaNet (with configurable sigmoid/silu output gate) +
// Qwen Sparse Attention (QSA) indexer and block-sparse gated attention, 256-expert SparseMoE with sigmoid-gated
// shared expert, and Per-Layer Embedding (PLE) hashed n-gram tables + dilated depthwise convolution.
func qwen4Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateQwen4(); err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	q4 := cfg.Qwen4

	// Resolve RoPE theta and partial rotary factor from rope_parameters (or flat fields).
	base := cfg.RoPEGlobalBase
	partial := cfg.PartialRotaryFactor
	var mropeSection []int
	var mropeInterleaved bool
	if len(cfg.RopeParameters) > 0 {
		var rp struct {
			RopeTheta           *float64 `json:"rope_theta"`
			PartialRotaryFactor *float64 `json:"partial_rotary_factor"`
			MRopeSection        []int    `json:"mrope_section"`
			MRopeInterleaved    bool     `json:"mrope_interleaved"`
		}
		if err := rope.Reread("qwen4_moe", cfg.RopeParameters, &rp); err != nil {
			return nil, nil, err
		}
		if rp.RopeTheta != nil {
			base = *rp.RopeTheta
		}
		if rp.PartialRotaryFactor != nil {
			partial = *rp.PartialRotaryFactor
		}
		mropeSection = rp.MRopeSection
		mropeInterleaved = rp.MRopeInterleaved
	}
	if base <= 0 {
		return nil, nil, fmt.Errorf("decoder(qwen4_moe): rope_theta must be >0, got %v", base)
	}
	rotaryDim := 0
	if partial > 0 && partial < 1 {
		rotaryDim = int(partial * float64(hd))
	}

	eosID := q4.PLEEOSTokenID
	if eosID == 0 {
		if ids := cfg.EOSIDs(); len(ids) > 0 {
			eosID = ids[0]
		}
	}

	normTopK := true
	if cfg.NormTopKProb != nil {
		normTopK = *cfg.NormTopKProb
	}

	return &darch.Architecture{
		Name:             "qwen4_moe",
		HiddenDim:        cfg.HiddenDim,
		NumLayers:        cfg.NumLayers,
		NumHeads:         cfg.NumHeads,
		NumKVHeads:       cfg.NumKVHeads,
		HeadDim:          hd,
		IntermediateDim:  cfg.MoeIntermediateSize,
		VocabSize:        cfg.VocabSize,
		Norm:             darch.NormRMS,
		RMSAddOne:        true,
		NormEps:          cfg.RMSNormEps,
		NormPlacement:    darch.NormPre2,
		Act:              darch.ActSiLU,
		QKNorm:           true,
		AttnScale:        math.Pow(float64(hd), -0.5),
		RotaryDim:        rotaryDim,
		RoPELocalBase:    base,
		RoPEGlobalBase:   base,
		MRopeSection:     mropeSection,
		MRopeInterleaved: mropeInterleaved,
		LayerIsGlobal: func(i int) bool {
			return i >= 0 && i < len(cfg.LayerTypes) && cfg.LayerTypes[i] != "linear_attention"
		},
		LayerIsLinear: cfg.IsLinearLayer,
		TiedLMHead:    false, // finalized from lm_head.weight presence at load
		MoE: &MoEConfig{
			NumExperts:            cfg.NumExperts,
			TopK:                  cfg.NumExpertsPerTok,
			NormTopKProb:          normTopK,
			IntermediateDim:       cfg.MoeIntermediateSize,
			SharedIntermediateDim: cfg.SharedExpertIntermediateSize,
		},
		Qwen35: &archparts.Qwen35Params{
			ConvKernel:    cfg.LinearConvKernelDim,
			KeyHeadDim:    cfg.LinearKeyHeadDim,
			ValueHeadDim:  cfg.LinearValueHeadDim,
			NumKeyHeads:   cfg.LinearNumKeyHeads,
			NumValueHeads: cfg.LinearNumValueHeads,
			AttnGate:      true,
		},
		Qwen4: &archparts.Qwen4Params{
			HCCount:              q4.HCCount,
			HCLowrank:            q4.HCLowrank,
			PLELayerIDs:          append([]int(nil), q4.PLELayerIDs...),
			PLEEmbedDim:          q4.PLEEmbedDim,
			PLEConvKernelSize:    q4.PLEConvKernelSize,
			NgramSize:            q4.NgramSize,
			HeadsPerNgram:        q4.HeadsPerNgram,
			NgramVocabSizeBase:   q4.NgramVocabSizeBase,
			NgramVocabDivisor:    q4.MakeNgramVocabSizeDivisibleBy,
			Seed:                 q4.Seed,
			IndexerNHeads:        q4.IndexerNHeads,
			IndexerKVHeads:       q4.IndexerKVHeads,
			IndexerHeadDim:       q4.IndexerHeadDim,
			IndexerBudget:        q4.IndexerBudget,
			IndexerCompressRatio: q4.IndexerCompressRatio,
			OutputGateSigmoid:    q4.OutputGateType == "sigmoid",
			EOSTokenID:           eosID,
		},
	}, &Qwen35TensorSchema, nil
}
