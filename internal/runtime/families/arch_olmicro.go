package families

import (
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// olmicroArchitecture expresses Ai2 Olmicro (model_type olmicro): a dense hybrid combining Olmo Hybrid's
// Gated DeltaNet (separate q/k/v projections and convs, negative eigenvalues via linear_allow_neg_eigval,
// o_norm eps 1e-5, o_proj) with NoPE full attention using per-head QK RMSNorm and an elementwise sigmoid
// output gate (self_attn.attn_gate.weight), sandwich (peri-) norms on both linear and full attention layers,
// and an embedding scale followed by a learned embedding RMSNorm (model.embed_norm.weight).
func olmicroArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateOlmicro(); err != nil {
		return nil, nil, err
	}
	hd := cfg.EffectiveHeadDim()
	embedScale := cfg.EmbedScale
	if embedScale == 0 {
		embedScale = math.Sqrt(float64(cfg.HiddenDim))
	}
	attnGate := darch.GateNone
	if cfg.UseAttentionGate {
		attnGate = darch.GateSigmoid
	}
	return &darch.Architecture{
		Name:               "olmicro",
		HiddenDim:          cfg.HiddenDim,
		NumLayers:          cfg.NumLayers,
		NumHeads:           cfg.NumHeads,
		NumKVHeads:         cfg.NumKVHeads,
		HeadDim:            hd,
		IntermediateDim:    cfg.IntermediateDim,
		VocabSize:          cfg.VocabSize,
		Norm:               darch.NormRMS,
		RMSAddOne:          false,
		NormEps:            cfg.RMSNormEps,
		NormPlacement:      darch.NormSandwich4,
		Act:                darch.ActSiLU,
		QKNorm:             cfg.UseHeadQKNorm,
		QKNormWhole:        false,
		AttnGate:           attnGate,
		AttnScale:          math.Pow(float64(hd), -0.5),
		LayerIsGlobal:      cfg.IsGlobalLayer,
		LayerIsLinear:      cfg.IsLinearLayer,
		LayerNoPE:          func(int) bool { return true },
		NoPositionEncoding: true,
		EmbedScale:         embedScale,
		EmbedNormEps:       cfg.EmbeddingNormEps,
		TiedLMHead:         false, // finalized from lm_head.weight presence at load
		Qwen35: &archparts.Qwen35Params{
			ConvKernel:            cfg.LinearConvKernelDim,
			KeyHeadDim:            cfg.LinearKeyHeadDim,
			ValueHeadDim:          cfg.LinearValueHeadDim,
			NumKeyHeads:           cfg.LinearNumKeyHeads,
			NumValueHeads:         cfg.LinearNumValueHeads,
			AttnGate:              false,
			SeparateQKVProj:       true,
			SeparateConv:          true,
			NegEigval:             cfg.LinearAllowNegEigval,
			DeltaNetNormSuffix:    "linear_attn.o_norm.weight",
			DeltaNetOutProjSuffix: "linear_attn.o_proj.weight",
			ONormEps:              1e-5,
			PlainFullAttn:         true,
		},
	}, &olmicroTensorSchema, nil
}
