package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// deepseekArchitecture expresses DeepSeek-V2/V3 (model_type deepseek_v2 / deepseek_v3):
// Multi-head Latent Attention over a DeepSeekMoE FFN. MLA is the new coverage axis —
// latent-KV attention: K/V compress to a shared low-rank latent (kv_lora_rank, the only
// thing cached), per-head K/V are reconstructed via kv_b_proj, and a separate
// qk_rope_head_dim key (shared across heads) carries decoupled RoPE; queries optionally
// route through a q_lora_rank bottleneck. The per-head dims are asymmetric
// (qk_head_dim = qk_nope+qk_rope ≠ v_head_dim), so it runs forward_deepseek.go rather than
// the generic attention. The MoE reuses moeMLP; routing flavor is config-driven —
// V3 scores experts with sigmoid + an e_score_correction_bias and limits selection to
// topk_group of n_group groups (noaux_tc), while V2/V2-Lite use softmax + plain greedy
// top-k. first_k_dense_replace dense-MLP prefix, ungated shared expert (the GLM path).
func deepseekArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	if err := cfg.ValidateDeepseek(); err != nil {
		return nil, nil, err
	}
	// RoPE: the tiny synthetic carries rope_parameters {rope_theta, rope_type}; the real
	// V2-Lite/V3 carry a top-level rope_theta + a rope_scaling yarn object. Accept both.
	var base float64
	var scaling *rope.Scaling
	if len(cfg.RopeParameters) > 0 {
		spec, _, err := rope.ParseFlat(cfg.RopeParameters)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(%s): %w", cfg.ModelType, err)
		}
		base, scaling = spec.Base, spec.Scaling
	} else {
		base = cfg.RoPEGlobalBase
		sc, err := rope.ParseScaling(cfg.RopeScaling)
		if err != nil {
			return nil, nil, fmt.Errorf("decoder(%s): %w", cfg.ModelType, err)
		}
		scaling = sc
	}
	// DeepSeek's YaRN has its own two factors, both from yarn_get_mscale. The cos/sin attention_factor is the ratio at mscale over
	// mscale_all_dim (1.0 when they are equal), overriding the generic one rope.ParseScaling computed. The attention softmax scale is
	// multiplied by the square of the mscale_all_dim one when that knob is set and non-zero, as DeepSeek's modeling code does;
	// transformers releases before yarn_apply_mscale omit it.
	attnMscale := 1.0
	if scaling != nil && scaling.Kind == rope.ScaleYarn {
		raw := cfg.RopeScaling
		if len(cfg.RopeParameters) > 0 {
			raw = cfg.RopeParameters
		}
		var y struct {
			Factor       float64  `json:"factor"`
			Mscale       *float64 `json:"mscale"`
			MscaleAllDim *float64 `json:"mscale_all_dim"`
		}
		if err := rope.Reread(cfg.ModelType, raw, &y); err != nil {
			return nil, nil, err
		}
		if y.Mscale != nil || y.MscaleAllDim != nil {
			m, mAll := 1.0, 1.0
			if y.Mscale != nil {
				m = *y.Mscale
			}
			if y.MscaleAllDim != nil {
				mAll = *y.MscaleAllDim
			}
			scaling.Mscale = rope.YarnGetMscale(y.Factor, m) / rope.YarnGetMscale(y.Factor, mAll)
		}
		if y.MscaleAllDim != nil && *y.MscaleAllDim != 0 {
			attnMscale = rope.YarnGetMscale(y.Factor, *y.MscaleAllDim)
		}
	}

	// Routing flavor. V3 (noaux_tc) scores with sigmoid + e_score_correction_bias and
	// limits to topk_group groups; V2 scores with softmax. Honor explicit scoring_func/
	// topk_method when present, else default by model_type. norm_topk_prob defaults true
	// (HF DeepseekV3Config) but V2-Lite sets it false. Kimi K2 is V3-style (sigmoid +
	// noaux_tc) — its config sets scoring_func="sigmoid", but default it to sigmoid too so
	// a variant that omits the field never silently falls to the softmax (V2) branch.
	sigmoid := cfg.ModelType == "deepseek_v3" || cfg.ModelType == "kimi_k2"
	if cfg.ScoringFunc != "" {
		sigmoid = cfg.ScoringFunc == "sigmoid"
	}
	normTopK := true
	if cfg.NormTopKProb != nil {
		normTopK = *cfg.NormTopKProb
	}
	scale := cfg.RoutedScalingFactor // 0/1 ⇒ no-op (V2-Lite is 1.0)

	qk := cfg.QKNopeHeadDim + cfg.QKRopeHeadDim
	ropeInterleave := true // DeepseekV3Config default
	if cfg.RopeInterleave != nil {
		ropeInterleave = *cfg.RopeInterleave
	}
	return &darch.Architecture{
		Name:            cfg.ModelType,
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      cfg.NumHeads, // MLA reconstructs per-head K/V; the cache is the shared latent
		HeadDim:         qk,           // q·k dot-product width (≠ v_head_dim); forward_deepseek uses mlaParams
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		Norm:            darch.NormRMS,
		RMSAddOne:       false,
		NormEps:         cfg.RMSNormEps,
		NormPlacement:   darch.NormPre2,
		Act:             darch.ActSiLU,
		QKVBias:         false,
		QKNorm:          false,
		FirstKDense:     cfg.FirstKDenseReplace,
		MoE: &MoEConfig{
			NumExperts:            cfg.NRoutedExperts,
			TopK:                  cfg.NumExpertsPerTok,
			NormTopKProb:          normTopK,
			IntermediateDim:       cfg.MoeIntermediateSize,
			SharedIntermediateDim: cfg.NSharedExperts * cfg.MoeIntermediateSize,
			RouterSigmoid:         sigmoid,
			RoutedScale:           scale,
			SharedUngated:         true,
			NGroup:                cfg.NGroup,
			TopkGroup:             cfg.TopkGroup,
			// group_limited_greedy (DeepSeek-V2/V2.5) scores a group by its best expert; noaux_tc (V3), and a config that
			// names no method, by the sum of its best two.
			GroupMaxScore: cfg.TopkMethod == "group_limited_greedy",
		},
		AttnScale:      math.Pow(float64(qk), -0.5) * attnMscale * attnMscale,
		RoPELocalBase:  base,
		RoPEGlobalBase: base,
		RoPEScaling:    scaling,
		RotaryDim:      cfg.QKRopeHeadDim, // RoPE rotates only the rope-carrying dims
		EmbedScale:     0,
		TiedLMHead:     false, // finalized from lm_head.weight presence at load
		MLA: &archparts.MLAParams{
			QLoRARank: cfg.QLoRARank, KVLoRARank: cfg.KVLoRARank,
			QKNopeHeadDim: cfg.QKNopeHeadDim, QKRopeHeadDim: cfg.QKRopeHeadDim,
			VHeadDim: cfg.VHeadDim, RoPEInterleave: ropeInterleave,
		},
	}, &DeepseekTensorSchema, nil
}
