package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// senseNovaLoopArchitecture expresses SenseNova-Loop (model_type sensenova_loop,
// e.g. SenseNova-Loop-9B-Preview): a dense qwen3_5_text Gated-DeltaNet / full-attention
// hybrid whose core layers [LoopStart, LoopEnd) execute LoopPasses times with independent
// per-visit cache state and optional 2/4-stream Manifold-Constrained Hyper-Connections (mHC).
func senseNovaLoopArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateQwen35Dense(); err != nil {
		return nil, nil, err
	}
	snCfg := cfg.SenseNovaLoop
	if snCfg == nil {
		return nil, nil, fmt.Errorf("decoder(sensenova_loop): missing loop_settings configuration")
	}
	sn := &archparts.SenseNovaLoopParams{
		PhysLayers:       cfg.NumLayers,
		LoopStart:        snCfg.LoopStart,
		LoopEnd:          snCfg.LoopEnd,
		LoopPasses:       snCfg.LoopPasses,
		MHCEnabled:       snCfg.MHCEnabled,
		MHCStart:         snCfg.MHCStart,
		MHCEnd:           snCfg.MHCEnd,
		MHCStreams:       snCfg.MHCStreams,
		MHCIterations:    snCfg.MHCIterations,
		MHCFixedIdentity: snCfg.MHCFixedIdentity,
		MHCPreScale:      snCfg.MHCPreScale,
	}
	if err := sn.Validate(); err != nil {
		return nil, nil, err
	}
	spec, partialRotary, err := rope.ParseFlat(cfg.RopeParameters)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(sensenova_loop): %w", err)
	}
	rotaryDim := 0
	if partialRotary > 0 && partialRotary < 1 {
		rotaryDim = int(partialRotary * float64(cfg.HeadDim))
	}
	visits := sn.Visits()
	isGlobal := func(visit int) bool {
		if visit >= 0 && visit < len(visits) {
			return cfg.IsGlobalLayer(visits[visit].Phys)
		}
		return cfg.IsGlobalLayer(visit)
	}
	isLinear := func(visit int) bool {
		if visit >= 0 && visit < len(visits) {
			return cfg.IsLinearLayer(visits[visit].Phys)
		}
		return cfg.IsLinearLayer(visit)
	}
	arch := &darch.Architecture{
		Name:             "sensenova_loop",
		HiddenDim:        cfg.HiddenDim,
		NumLayers:        len(visits),
		NumHeads:         cfg.NumHeads,
		NumKVHeads:       cfg.NumKVHeads,
		HeadDim:          cfg.HeadDim,
		IntermediateDim:  cfg.IntermediateDim,
		VocabSize:        cfg.VocabSize,
		Norm:             darch.NormRMS,
		RMSAddOne:        true,
		NormEps:          cfg.RMSNormEps,
		NormPlacement:    darch.NormPre2,
		Act:              darch.ActSiLU,
		QKNorm:           true,
		AttnScale:        math.Pow(float64(cfg.HeadDim), -0.5),
		LayerIsGlobal:    isGlobal,
		LayerIsLinear:    isLinear,
		RoPELocalBase:    spec.Base,
		RoPEGlobalBase:   spec.Base,
		RoPEScaling:      spec.Scaling,
		RoPEScalingLocal: spec.Scaling,
		RotaryDim:        rotaryDim,
		TiedLMHead:       false,
		Qwen35: &archparts.Qwen35Params{
			ConvKernel:    cfg.LinearConvKernelDim,
			KeyHeadDim:    cfg.LinearKeyHeadDim,
			ValueHeadDim:  cfg.LinearValueHeadDim,
			NumKeyHeads:   cfg.LinearNumKeyHeads,
			NumValueHeads: cfg.LinearNumValueHeads,
			AttnGate:      true,
		},
		SenseNovaLoop: sn,
	}
	arch.MRopeSection, arch.MRopeInterleaved = rope.ParseMRoPEFlat(cfg.RopeParameters)
	return arch, &qwen35DenseTensorSchema, nil
}
