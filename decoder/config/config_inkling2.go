package config

import (
	"encoding/json"
	"fmt"
	"math"
)

// Inkling2Config is the Inkling 2 geometry beyond the flat fields (HiddenDim, NumLayers counts physical layers, heads,
// HeadDim, NumExperts, NumExpertsPerTok, MoeIntermediateSize, SlidingWindow, RMSNormEps, FinalLogitSoftcap,
// MoeRoutedScalingFactor). LoopPasses <= 1 is plain inkling2.
type Inkling2Config struct {
	SWA            []bool  `json:"swa"`
	DRel           int     `json:"d_rel"`
	RelExtent      int     `json:"rel_extent"`
	ConvK          int     `json:"conv_kernel_size"`
	BlockSize      int     `json:"n_layers_per_attn_res_block"`
	QKClip         float64 `json:"qk_l2_clip_threshold"`
	RelClip        float64 `json:"rel_l2_clip_threshold"`
	LogFloor       int     `json:"log_scaling_n_floor"`
	LogAlpha       float64 `json:"log_scaling_alpha"`
	SituBeta       float64 `json:"mlp_gate_softcap"`
	SituLinearBeta float64 `json:"mlp_up_softcap"`
	PaddedVocab    int     `json:"padded_vocab_size"`
	LoopStart      int     `json:"loop_start"`
	LoopEnd        int     `json:"loop_end"`
	LoopPasses     int     `json:"loop_passes"`
	GateRank       int     `json:"loop_gate_rank"`
}

type rawInkling2LoopSubConfig struct {
	CoreStart *int  `json:"core_start"`
	CoreEnd   *int  `json:"core_end"`
	NumPasses *int  `json:"num_passes"`
	GateRank  *int  `json:"gate_rank"`
	IsVarloop *bool `json:"is_varloop"`
}

// rawInkling2Config mirrors Hugging Face Inkling2LoopTextConfig and Thinking Machines' text_config schema; nil fields take
// Inkling2LoopTextConfig defaults.
type rawInkling2Config struct {
	VocabSize              *int                      `json:"vocab_size"`
	UnpaddedVocabSize      *int                      `json:"unpadded_vocab_size"`
	HiddenSize             *int                      `json:"hidden_size"`
	NumHiddenLayers        *int                      `json:"num_hidden_layers"`
	NumAttentionHeads      *int                      `json:"num_attention_heads"`
	NumKeyValueHeads       *int                      `json:"num_key_value_heads"`
	HeadDim                *int                      `json:"head_dim"`
	SWANumAttentionHeads   *int                      `json:"swa_num_attention_heads"`
	SWANumKeyValueHeads    *int                      `json:"swa_num_key_value_heads"`
	SWAHeadDim             *int                      `json:"swa_head_dim"`
	SlidingWindowSize      *int                      `json:"sliding_window_size"`
	SlidingWindow          *int                      `json:"sliding_window"`
	DRel                   *int                      `json:"d_rel"`
	RelExtent              *int                      `json:"rel_extent"`
	LogScalingNFloor       *int                      `json:"log_scaling_n_floor"`
	LogScalingAlpha        *float64                  `json:"log_scaling_alpha"`
	LayerTypes             []string                  `json:"layer_types"`
	LocalLayerIDs          []int                     `json:"local_layer_ids"`
	MaxPositionEmbeddings  *int                      `json:"max_position_embeddings"`
	ModelMaxLength         *int                      `json:"model_max_length"`
	RMSNormEps             *float64                  `json:"rms_norm_eps"`
	ConvKernelSize         *int                      `json:"conv_kernel_size"`
	SConvKernelSize        *int                      `json:"sconv_kernel_size"`
	HiddenAct              *string                   `json:"hidden_act"`
	MoEIntermediateSize    *int                      `json:"moe_intermediate_size"`
	IntermediateSize       *int                      `json:"intermediate_size"`
	NRoutedExperts         *int                      `json:"n_routed_experts"`
	NumLocalExperts        *int                      `json:"num_local_experts"`
	NumExperts             *int                      `json:"num_experts"`
	NumExpertsPerTok       *int                      `json:"num_experts_per_tok"`
	RouteScale             *float64                  `json:"route_scale"`
	RoutedScalingFactor    *float64                  `json:"routed_scaling_factor"`
	MoeRoutedScalingFactor *float64                  `json:"moe_routed_scaling_factor"`
	QKL2ClipThreshold      *float64                  `json:"qk_l2_clip_threshold"`
	RelL2ClipThreshold     *float64                  `json:"rel_l2_clip_threshold"`
	NLayersPerAttnResBlock *int                      `json:"n_layers_per_attn_res_block"`
	MLPGateSoftcap         *float64                  `json:"mlp_gate_softcap"`
	MLPUpSoftcap           *float64                  `json:"mlp_up_softcap"`
	FinalLogitSoftcapping  *float64                  `json:"final_logit_softcapping"`
	ScoringFunc            *string                   `json:"scoring_func"`
	TieWordEmbeddings      *bool                     `json:"tie_word_embeddings"`
	LoopLayerIndexStart    *int                      `json:"loop_layer_index_start"`
	LoopLayerIndexEnd      *int                      `json:"loop_layer_index_end"`
	LoopNumPasses          *int                      `json:"loop_num_passes"`
	LoopGateRank           *int                      `json:"loop_gate_rank"`
	LoopConfig             *rawInkling2LoopSubConfig `json:"loop_config"`
	NSharedExperts         *int                      `json:"n_shared_experts"`
	QBias                  *bool                     `json:"q_bias"`
	OBias                  *bool                     `json:"o_bias"`
	UseValueNormNoGamma    *bool                     `json:"use_value_norm_no_gamma"`
	AttnResNormalizeValues *bool                     `json:"attn_res_normalize_values"`
}

func firstNonNilInt(ps ...*int) *int {
	for _, p := range ps {
		if p != nil {
			return p
		}
	}
	return nil
}

func firstNonNilFloat(ps ...*float64) *float64 {
	for _, p := range ps {
		if p != nil {
			return p
		}
	}
	return nil
}

// parseInkling2Config populates c's flat fields and c.Inkling2 from a Hugging Face Inkling 2 config.json (or its nested
// text_config), applying Inkling2LoopTextConfig defaults for omitted keys and refusing unsupported options.
func parseInkling2Config(src []byte, c *Config) error {
	var raw rawInkling2Config
	if err := json.Unmarshal(src, &raw); err != nil {
		return fmt.Errorf("decoder(inkling2): parse config: %w", err)
	}
	switch {
	case raw.TieWordEmbeddings != nil && *raw.TieWordEmbeddings:
		return fmt.Errorf("decoder(inkling2): tie_word_embeddings=true is not supported")
	case raw.NSharedExperts != nil && *raw.NSharedExperts != 0:
		return fmt.Errorf("decoder(inkling2): n_shared_experts=%d is not supported", *raw.NSharedExperts)
	case raw.QBias != nil && *raw.QBias:
		return fmt.Errorf("decoder(inkling2): q_bias=true is not supported")
	case raw.OBias != nil && *raw.OBias:
		return fmt.Errorf("decoder(inkling2): o_bias=true is not supported")
	case raw.UseValueNormNoGamma != nil && !*raw.UseValueNormNoGamma:
		return fmt.Errorf("decoder(inkling2): use_value_norm_no_gamma=false is not supported")
	case raw.AttnResNormalizeValues != nil && !*raw.AttnResNormalizeValues:
		return fmt.Errorf("decoder(inkling2): attn_res_normalize_values=false is not supported")
	case raw.ScoringFunc != nil && *raw.ScoringFunc != "sigmoid":
		return fmt.Errorf("decoder(inkling2): unsupported scoring_func %q (only sigmoid is supported)", *raw.ScoringFunc)
	case raw.HiddenAct != nil && *raw.HiddenAct != "silu" && *raw.HiddenAct != "situ":
		return fmt.Errorf("decoder(inkling2): unsupported hidden_act %q", *raw.HiddenAct)
	}

	optInt := func(p *int, def int) int {
		if p != nil {
			return *p
		}
		return def
	}
	optFloat := func(p *float64, def float64) float64 {
		if p != nil {
			return *p
		}
		return def
	}

	paddedVocab := optInt(raw.VocabSize, 201024)
	unpaddedDefault := 200058
	if raw.VocabSize != nil {
		unpaddedDefault = paddedVocab
	}
	unpaddedVocab := optInt(raw.UnpaddedVocabSize, unpaddedDefault)
	hidden := optInt(raw.HiddenSize, 2304)
	nLayers := optInt(raw.NumHiddenLayers, 24)
	nHeads := optInt(raw.NumAttentionHeads, 24)
	kvHeads := optInt(raw.NumKeyValueHeads, 8)
	headDim := optInt(raw.HeadDim, 128)
	swaHeads := optInt(raw.SWANumAttentionHeads, nHeads)
	swaKVHeads := optInt(raw.SWANumKeyValueHeads, kvHeads)
	swaHeadDim := optInt(raw.SWAHeadDim, headDim)
	if swaHeads != nHeads || swaKVHeads != kvHeads || swaHeadDim != headDim {
		return fmt.Errorf("decoder(inkling2): sliding head geometry (%d/%d x %d) differs from full (%d/%d x %d); only uniform head geometry is supported",
			swaHeads, swaKVHeads, swaHeadDim, nHeads, kvHeads, headDim)
	}

	maxPos := optInt(firstNonNilInt(raw.MaxPositionEmbeddings, raw.ModelMaxLength), 1048576)
	slidingWindow := optInt(firstNonNilInt(raw.SlidingWindowSize, raw.SlidingWindow), 1024)
	dRel := optInt(raw.DRel, 16)
	relExtent := optInt(raw.RelExtent, 1024)
	logFloor := optInt(raw.LogScalingNFloor, 8192)
	blockSize := optInt(raw.NLayersPerAttnResBlock, 6)
	convK := optInt(firstNonNilInt(raw.ConvKernelSize, raw.SConvKernelSize), 4)
	moeInter := optInt(firstNonNilInt(raw.MoEIntermediateSize, raw.IntermediateSize), 1152)
	nExp := optInt(firstNonNilInt(raw.NRoutedExperts, raw.NumLocalExperts, raw.NumExperts), 128)
	topK := optInt(raw.NumExpertsPerTok, 8)

	rmsEps := optFloat(raw.RMSNormEps, 1e-6)
	qkClip := optFloat(raw.QKL2ClipThreshold, 22.627416997969522)
	relClip := optFloat(raw.RelL2ClipThreshold, 8.0)
	mlpGateCap := optFloat(raw.MLPGateSoftcap, 4.0)
	mlpUpCap := optFloat(raw.MLPUpSoftcap, 25.0)
	finalSoftcap := optFloat(raw.FinalLogitSoftcapping, 30.0)
	routeScale := optFloat(firstNonNilFloat(raw.RouteScale, raw.RoutedScalingFactor, raw.MoeRoutedScalingFactor), 8.0)
	logAlpha := optFloat(raw.LogScalingAlpha, 0.1)

	for _, f := range []struct {
		name string
		v    float64
	}{
		{"rms_norm_eps", rmsEps},
		{"qk_l2_clip_threshold", qkClip},
		{"rel_l2_clip_threshold", relClip},
		{"mlp_gate_softcap", mlpGateCap},
		{"mlp_up_softcap", mlpUpCap},
		{"final_logit_softcapping", finalSoftcap},
		{"route_scale", routeScale},
	} {
		if math.IsNaN(f.v) || math.IsInf(f.v, 0) || f.v <= 0 {
			return fmt.Errorf("decoder(inkling2): %s must be finite and positive, got %g", f.name, f.v)
		}
	}
	if math.IsNaN(logAlpha) || math.IsInf(logAlpha, 0) || logAlpha < 0 {
		return fmt.Errorf("decoder(inkling2): log_scaling_alpha must be finite and non-negative, got %g", logAlpha)
	}
	if nLayers <= 0 {
		return fmt.Errorf("decoder(inkling2): num_hidden_layers must be positive, got %d", nLayers)
	}

	swa := make([]bool, nLayers)
	switch {
	case raw.LayerTypes != nil:
		if len(raw.LayerTypes) != nLayers {
			return fmt.Errorf("decoder(inkling2): layer_types length (%d) != num_hidden_layers (%d)", len(raw.LayerTypes), nLayers)
		}
		for i, lt := range raw.LayerTypes {
			switch lt {
			case "hybrid_sliding":
				swa[i] = true
			case "hybrid":
				swa[i] = false
			default:
				return fmt.Errorf("decoder(inkling2): unsupported layer_type %q at layer %d (want \"hybrid\" or \"hybrid_sliding\")", lt, i)
			}
		}
	case raw.LocalLayerIDs != nil:
		for _, id := range raw.LocalLayerIDs {
			if id < 0 || id >= nLayers {
				return fmt.Errorf("decoder(inkling2): local_layer_ids entry %d out of [0, %d)", id, nLayers)
			}
			swa[id] = true
		}
	default:
		for i := range nLayers {
			swa[i] = (i+1)%6 != 0
		}
	}

	loopStart, loopEnd, loopPasses, gateRank := 0, 0, 0, 0
	if c.ModelType == "inkling2_loop" || c.ModelType == "inkling2_loop_text" {
		loopStart = optInt(raw.LoopLayerIndexStart, 6)
		loopEnd = optInt(raw.LoopLayerIndexEnd, 18)
		loopPasses = optInt(raw.LoopNumPasses, 3)
		gateRank = optInt(raw.LoopGateRank, 64)
		if lc := raw.LoopConfig; lc != nil {
			if lc.IsVarloop != nil && *lc.IsVarloop {
				return fmt.Errorf("decoder(inkling2): loop_config.is_varloop=true is not supported")
			}
			if lc.CoreStart != nil {
				loopStart = *lc.CoreStart
			}
			if lc.CoreEnd != nil {
				loopEnd = *lc.CoreEnd
			}
			if lc.NumPasses != nil {
				loopPasses = *lc.NumPasses
			}
			if lc.GateRank != nil {
				gateRank = *lc.GateRank
			}
		}
	}

	normTopK := true
	c.VocabSize = unpaddedVocab
	c.HiddenDim = hidden
	c.NumLayers = nLayers
	c.NumHeads = nHeads
	c.NumKVHeads = kvHeads
	c.HeadDim = headDim
	c.IntermediateDim = moeInter
	c.MoeIntermediateSize = moeInter
	c.NumExperts = nExp
	c.NumExpertsPerTok = topK
	c.MaxPositions = maxPos
	c.SlidingWindow = slidingWindow
	c.RMSNormEps = rmsEps
	c.FinalLogitSoftcap = finalSoftcap
	c.MoeRoutedScalingFactor = routeScale
	c.NormTopKProb = &normTopK
	c.HiddenAct = "situ"
	c.Inkling2 = &Inkling2Config{
		SWA:            swa,
		DRel:           dRel,
		RelExtent:      relExtent,
		ConvK:          convK,
		BlockSize:      blockSize,
		QKClip:         qkClip,
		RelClip:        relClip,
		LogFloor:       logFloor,
		LogAlpha:       logAlpha,
		SituBeta:       mlpGateCap,
		SituLinearBeta: mlpUpCap,
		PaddedVocab:    paddedVocab,
		LoopStart:      loopStart,
		LoopEnd:        loopEnd,
		LoopPasses:     loopPasses,
		GateRank:       gateRank,
	}
	return nil
}

// ValidateInkling2 checks the flat fields the Inkling 2 forward reads; the geometry itself is checked by the adapter.
func (c *Config) ValidateInkling2() error {
	switch {
	case c.Inkling2 == nil:
		return fmt.Errorf("decoder(inkling2): missing Inkling 2 geometry")
	case c.HiddenDim <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
		return fmt.Errorf("decoder(inkling2): hidden %d, layers %d, heads %d / %d KV heads are invalid", c.HiddenDim, c.NumLayers, c.NumHeads, c.NumKVHeads)
	case c.EffectiveHeadDim() <= 0:
		return fmt.Errorf("decoder(inkling2): head_dim %d must be positive", c.EffectiveHeadDim())
	case c.NumExperts <= 0 || c.NumExpertsPerTok <= 0 || c.NumExpertsPerTok > c.NumExperts || c.MoeIntermediateSize <= 0:
		return fmt.Errorf("decoder(inkling2): %d experts, top %d, width %d are invalid", c.NumExperts, c.NumExpertsPerTok, c.MoeIntermediateSize)
	case c.SlidingWindow <= 0 || !(c.RMSNormEps > 0):
		return fmt.Errorf("decoder(inkling2): sliding_window %d and rms_norm_eps %v must be positive", c.SlidingWindow, c.RMSNormEps)
	case c.VocabSize <= 0 || c.Inkling2.PaddedVocab < c.VocabSize:
		return fmt.Errorf("decoder(inkling2): vocabulary %d with padded tables of %d rows", c.VocabSize, c.Inkling2.PaddedVocab)
	}
	return nil
}
