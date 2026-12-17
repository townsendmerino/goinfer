package families

import (
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// museGlimmerArchitecture expresses Meta Muse-Glimmer-30B (model_type muse_glimmer / muse_glimmer_text):
// dense 52-layer text decoder with weightless embedding RMSNorm, 4-norm centered sandwich RMSNorm
// (1+w folded into the 4 layer norms at load time; post_norm_eps=1e-8 on post-attn/post-MLP norms;
// standard w on final norm), weightless QK RMSNorm with qk_scale_factor folded into AttnScale,
// 3-sliding + 1-full hybrid attention with NoPE on global layers, per-element sigmoid attention
// output gate (self_attn.gate_proj.weight), and output_multiplier before final_logit_softcapping.
func museGlimmerArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateMuseGlimmer(); err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	ropeBase := cfg.RoPEGlobalBase
	attnScale := math.Pow(float64(hd), -0.5)
	if cfg.AttentionMultiplier > 0 {
		attnScale *= cfg.AttentionMultiplier
	}
	var logitScale float64
	if cfg.LogitScale > 0 && cfg.LogitScale != 1 {
		logitScale = 1.0 / cfg.LogitScale
	}
	postNormEps := cfg.NormEps
	if postNormEps == 0 {
		postNormEps = cfg.RMSNormEps
	}

	// Without layer_types, MuseGlimmerTextConfig makes every 4th layer counted back from the last full attention.
	isGlobal := func(i int) bool {
		if i >= 0 && i < len(cfg.LayerTypes) {
			return cfg.LayerTypes[i] == "full_attention"
		}
		return (cfg.NumLayers-1-i)%4 == 0
	}
	isNoPE := func(i int) bool {
		if i >= 0 && i < len(cfg.NoRopeLayers) {
			return cfg.NoRopeLayers[i] == 0
		}
		return isGlobal(i)
	}

	return &darch.Architecture{
		Name:              "muse_glimmer",
		HiddenDim:         cfg.HiddenDim,
		NumLayers:         cfg.NumLayers,
		NumHeads:          cfg.NumHeads,
		NumKVHeads:        cfg.NumKVHeads,
		HeadDim:           hd,
		IntermediateDim:   cfg.IntermediateDim,
		VocabSize:         cfg.VocabSize,
		Norm:              darch.NormRMS,
		RMSAddOne:         false, // +1 folded into the 4 centered layer norms at load; final norm is standard w
		NormEps:           cfg.RMSNormEps,
		PostNormEps:       postNormEps,
		NormPlacement:     darch.NormSandwich4,
		Act:               darch.ActSiLU,
		QKNorm:            true,
		AttnGate:          darch.GateSigmoid,
		AttnScale:         attnScale,
		SlidingWindow:     cfg.SlidingWindow,
		LayerIsGlobal:     isGlobal,
		LayerNoPE:         isNoPE,
		RoPELocalBase:     ropeBase,
		RoPEGlobalBase:    ropeBase,
		EmbedNormEps:      cfg.RMSNormEps,
		TiedLMHead:        false, // finalized from lm_head.weight presence at load
		LogitScale:        logitScale,
		FinalLogitSoftcap: cfg.FinalLogitSoftcap,
	}, &museGlimmerTensorSchema, nil
}
