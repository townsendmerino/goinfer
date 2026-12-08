package families

import (
	"fmt"
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// denseWave4Base validates common dense transformer dimensions and resolves RoPE base/scaling,
// shared by the Wave 4 modern dense families (arcee, seed_oss, ernie4_5, helium).
func denseWave4Base(cfg *Config, name string, defaultBase, defaultEps float64) (darch.Architecture, error) {
	if cfg.HiddenDim <= 0 || cfg.NumLayers <= 0 || cfg.NumHeads <= 0 || cfg.IntermediateDim <= 0 || cfg.VocabSize <= 0 {
		return darch.Architecture{}, fmt.Errorf("decoder(%s): invalid dims hidden=%d layers=%d heads=%d inter=%d vocab=%d",
			name, cfg.HiddenDim, cfg.NumLayers, cfg.NumHeads, cfg.IntermediateDim, cfg.VocabSize)
	}
	kvHeads := cfg.NumKVHeads
	if kvHeads <= 0 {
		kvHeads = cfg.NumHeads
	}
	hd := cfg.EffectiveHeadDim()
	base, scaling, err := ropeBaseFlatOrNested(cfg, name)
	if err != nil {
		return darch.Architecture{}, err
	}
	if base <= 0 {
		base = defaultBase
	}
	eps := cfg.RMSNormEps
	if eps <= 0 {
		eps = defaultEps
	}
	return darch.Architecture{
		Name:            name,
		HiddenDim:       cfg.HiddenDim,
		NumLayers:       cfg.NumLayers,
		NumHeads:        cfg.NumHeads,
		NumKVHeads:      kvHeads,
		HeadDim:         hd,
		IntermediateDim: cfg.IntermediateDim,
		VocabSize:       cfg.VocabSize,
		MaxPositions:    cfg.MaxPositions,
		Norm:            darch.NormRMS,
		NormEps:         eps,
		NormPlacement:   darch.NormPre2,
		Act:             darch.ActSiLU,
		AttnScale:       math.Pow(float64(hd), -0.5),
		RoPELocalBase:   base,
		RoPEGlobalBase:  base,
		RoPEScaling:     scaling,
		TiedLMHead:      false, // finalized from lm_head.weight presence by loadLMHead
	}, nil
}

// arceeArchitecture implements Arcee AFM (model_type "arcee", e.g. AFM-4.5B):
// Pre-norm RMSNorm, GQA, NeoX RoPE, and non-gated ReLU² MLP (up_proj -> relu² -> down_proj).
func arceeArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "arcee", 10000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	a.Act = darch.ActReLU2
	a.NonGatedMLP = true
	a.QKVBias = cfg.AttentionBias
	return &a, &LlamaTensorSchema, nil
}

// seedOssArchitecture implements ByteDance Seed-OSS (model_type "seed_oss", e.g. Seed-OSS-36B):
// Pre-norm RMSNorm (1e-6), GQA with QKV biases (attention_bias: true, attention_out_bias: false),
// NeoX RoPE, and SwiGLU MLP.
func seedOssArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "seed_oss", 10000, 1e-6)
	if err != nil {
		return nil, nil, err
	}
	a.QKVBias = cfg.AttentionBias
	if a.QKVBias {
		return &a, &qwen2TensorSchema, nil
	}
	return &a, &LlamaTensorSchema, nil
}

// ernie45Architecture implements Baidu ERNIE-4.5 dense (model_type "ernie4_5", e.g. ERNIE-4.5-0.3B):
// Pre-norm RMSNorm (1e-5), GQA, pairwise (interleaved) RoPE (default theta 500000), and SwiGLU MLP.
func ernie45Architecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "ernie4_5", 500000, 1e-5)
	if err != nil {
		return nil, nil, err
	}
	a.RoPEInterleave = true
	a.QKVBias = cfg.AttentionBias
	return &a, &LlamaTensorSchema, nil
}

// heliumArchitecture implements Kyutai Helium-1 (model_type "helium", e.g. Helium-1-2B):
// Pre-norm RMSNorm (1e-8), GQA, pairwise (interleaved) RoPE (default theta 100000), and SwiGLU MLP.
func heliumArchitecture(cfg *Config) (*darch.Architecture, *archparts.TensorSchema, error) {
	a, err := denseWave4Base(cfg, "helium", 100000, 1e-8)
	if err != nil {
		return nil, nil, err
	}
	a.RoPEInterleave = true
	a.QKVBias = cfg.AttentionBias
	return &a, &LlamaTensorSchema, nil
}
