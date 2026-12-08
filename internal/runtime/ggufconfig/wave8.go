package ggufconfig

import (
	"github.com/townsendmerino/aikit/v2/gguf"
)

// ggufDenseCommon reads the standard llama.cpp dense metadata keys shared by the
// Wave 8 families (context_length, embedding_length, block_count, head_count,
// head_count_kv, feed_forward_length, optional attention.key_length, and EOS).
func ggufDenseCommon(g *gguf.GGUFFile, prefix, modelType, hiddenAct string, defaultRoPEBase float64) *Config {
	u := ggufUintReader(g, prefix)
	cfg := &Config{
		ModelType:       modelType,
		MaxPositions:    u("context_length"),
		HiddenDim:       u("embedding_length"),
		NumLayers:       u("block_count"),
		NumHeads:        u("attention.head_count"),
		NumKVHeads:      u("attention.head_count_kv"),
		IntermediateDim: u("feed_forward_length"),
		HiddenAct:       hiddenAct,
		VocabSize:       ggufVocabSize(g),
	}
	if kd := u("attention.key_length"); kd > 0 {
		cfg.HeadDim = kd
	}
	if eps, ok := g.Float(prefix + "attention.layer_norm_rms_epsilon"); ok {
		cfg.RMSNormEps = eps
	}
	if eps, ok := g.Float(prefix + "attention.layer_norm_epsilon"); ok {
		cfg.LayerNormEpsilon = eps
	}
	if base, ok := g.Float(prefix + "rope.freq_base"); ok {
		cfg.RoPEGlobalBase = base
	} else {
		cfg.RoPEGlobalBase = defaultRoPEBase
	}
	ggufEOS(g, cfg)
	return cfg
}

// ggufPartialRotary sets PartialRotaryFactor when <prefix>rope.dimension_count
// is present and smaller than the resolved head dimension.
func ggufPartialRotary(g *gguf.GGUFFile, prefix string, cfg *Config) {
	u := ggufUintReader(g, prefix)
	rotDim := u("rope.dimension_count")
	if rotDim <= 0 {
		return
	}
	hd := cfg.HeadDim
	if hd <= 0 && cfg.NumHeads > 0 {
		hd = cfg.HiddenDim / cfg.NumHeads
	}
	if hd > 0 && rotDim <= hd {
		cfg.PartialRotaryFactor = float64(rotDim) / float64(hd)
	}
}

func ggufGlm4Config(g *gguf.GGUFFile) (*Config, error) {
	cfg := ggufDenseCommon(g, "glm4.", "glm4", "silu", 10000)
	ggufPartialRotary(g, "glm4.", cfg)
	if g.Has("blk.0.attn_q.bias") {
		cfg.AttentionBias = true
	}
	return cfg, nil
}

func ggufOlmo2Config(g *gguf.GGUFFile) (*Config, error) {
	return ggufDenseCommon(g, "olmo2.", "olmo2", "silu", 500000), nil
}

func ggufExaone4Config(g *gguf.GGUFFile) (*Config, error) {
	cfg := ggufDenseCommon(g, "exaone4.", "exaone4", "silu", 1000000)
	u := ggufUintReader(g, "exaone4.")
	if sw := u("attention.sliding_window"); sw > 0 {
		cfg.SlidingWindow = sw
	}
	// llama.cpp encodes per-layer sliding window as either a bool pattern or an
	// integer array (>0 sliding, 0 full). Translate into HF layer_types so
	// exaone4Architecture builds the exact per-layer sliding/NoPE schedule.
	if arr, ok := g.Metadata["exaone4.attention.sliding_window"].([]any); ok && len(arr) > 0 {
		lt := make([]string, len(arr))
		for i, v := range arr {
			var n int64
			switch x := v.(type) {
			case uint32:
				n = int64(x)
			case int32:
				n = int64(x)
			case uint64:
				n = int64(x)
			case int64:
				n = x
			}
			if n > 0 {
				lt[i] = "sliding_attention"
				if cfg.SlidingWindow == 0 {
					cfg.SlidingWindow = int(n)
				}
			} else {
				lt[i] = "full_attention"
			}
		}
		cfg.LayerTypes = lt
	} else if pat, ok := g.Metadata["exaone4.attention.sliding_window_pattern"].([]any); ok && len(pat) > 0 {
		lt := make([]string, len(pat))
		for i, v := range pat {
			if b, ok := v.(bool); ok && b {
				lt[i] = "sliding_attention"
			} else {
				lt[i] = "full_attention"
			}
		}
		cfg.LayerTypes = lt
	}
	return cfg, nil
}

func ggufStarcoder2Config(g *gguf.GGUFFile) (*Config, error) {
	cfg := ggufDenseCommon(g, "starcoder2.", "starcoder2", "gelu_pytorch_tanh", 100000)
	u := ggufUintReader(g, "starcoder2.")
	if sw := u("attention.sliding_window"); sw > 0 {
		cfg.SlidingWindow = sw
	}
	if g.Has("blk.0.attn_q.bias") {
		cfg.AttentionBias = true
	}
	return cfg, nil
}

func ggufGraniteMoeConfig(g *gguf.GGUFFile) (*Config, error) {
	u := ggufUintReader(g, "granitemoe.")
	gf := ggufFloatReader(g, "granitemoe.")
	inter := u("expert_feed_forward_length")
	if inter == 0 {
		inter = u("feed_forward_length")
	}
	cfg := &Config{
		ModelType:              "granitemoe",
		MaxPositions:           u("context_length"),
		HiddenDim:              u("embedding_length"),
		NumLayers:              u("block_count"),
		NumHeads:               u("attention.head_count"),
		NumKVHeads:             u("attention.head_count_kv"),
		IntermediateDim:        inter,
		SharedIntermediateSize: u("expert_shared_feed_forward_length"),
		NumLocalExperts:        u("expert_count"),
		NumExpertsPerTok:       u("expert_used_count"),
		HiddenAct:              "silu",
		VocabSize:              ggufVocabSize(g),
		RMSNormEps:             gf("attention.layer_norm_rms_epsilon"),
		RoPEGlobalBase:         gf("rope.freq_base"),
		AttentionMultiplier:    gf("attention.scale"),
		EmbeddingMultiplier:    gf("embedding_scale"),
		LogitsScaling:          gf("logit_scale"),
		ResidualMultiplier:     gf("residual_scale"),
	}
	ggufEOS(g, cfg)
	return cfg, nil
}

func ggufArceeConfig(g *gguf.GGUFFile) (*Config, error) {
	return ggufDenseCommon(g, "arcee.", "arcee", "relu2", 10000), nil
}

func ggufSeedOssConfig(g *gguf.GGUFFile) (*Config, error) {
	cfg := ggufDenseCommon(g, "seed_oss.", "seed_oss", "silu", 10000000)
	if g.Has("blk.0.attn_q.bias") {
		cfg.AttentionBias = true
	}
	return cfg, nil
}

func ggufErnie45Config(g *gguf.GGUFFile) (*Config, error) {
	return ggufDenseCommon(g, "ernie4_5.", "ernie4_5", "silu", 500000), nil
}

func ggufStablelmConfig(g *gguf.GGUFFile) (*Config, error) {
	cfg := ggufDenseCommon(g, "stablelm.", "stablelm", "silu", 10000)
	ggufPartialRotary(g, "stablelm.", cfg)
	if g.Has("blk.0.attn_q.bias") {
		cfg.AttentionBias = true
	}
	return cfg, nil
}

func ggufOlmoConfig(g *gguf.GGUFFile) (*Config, error) {
	return ggufDenseCommon(g, "olmo.", "olmo", "silu", 10000), nil
}

func ggufHunyuanDenseConfig(g *gguf.GGUFFile) (*Config, error) {
	return ggufDenseCommon(g, "hunyuan-dense.", "hunyuan_v1_dense", "silu", 10000), nil
}
