package ggufconfig

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// ggufMiniCPM5MoeConfig builds a minicpm5_moe Config from minicpm5_moe.* GGUF metadata
// (llama.cpp src/models/minicpm5-moe.cpp).
func ggufMiniCPM5MoeConfig(g *gguf.GGUFFile) (*Config, error) {
	u := ggufUintReader(g, "minicpm5_moe.")
	gf := ggufFloatReader(g, "minicpm5_moe.")
	numLayers := u("block_count")
	if numLayers <= 0 || numLayers > MaxLayers {
		return nil, fmt.Errorf("decoder(gguf-minicpm5): bad block_count=%d", numLayers)
	}
	normTopK := true
	if b, ok := g.Metadata["minicpm5_moe.expert_weights_norm"].(bool); ok {
		normTopK = b
	}
	scale := gf("expert_weights_scale")
	if scale == 0 {
		scale = 3.66
	}
	base := gf("rope.freq_base")
	if base == 0 {
		base = 5_000_000
	}
	cfg := &Config{
		ModelType:           "minicpm5_moe",
		MaxPositions:        u("context_length"),
		HiddenDim:           u("embedding_length"),
		NumLayers:           numLayers,
		NumHeads:            u("attention.head_count"),
		NumKVHeads:          u("attention.head_count_kv"),
		HeadDim:             u("attention.key_length"),
		IntermediateDim:     u("feed_forward_length"),
		MoeIntermediateSize: u("expert_feed_forward_length"),
		NRoutedExperts:      u("expert_count"),
		NumExpertsPerTok:    u("expert_used_count"),
		NSharedExperts:      u("expert_shared_count"),
		FirstKDenseReplace:  u("leading_dense_block_count"),
		RoutedScalingFactor: scale,
		NGroup:              u("expert_group_count"),      // absent ⇒ 0 (no group limiting)
		TopkGroup:           u("expert_group_used_count"), // absent ⇒ 0
		NormTopKProb:        &normTopK,
		HiddenAct:           "silu",
		VocabSize:           ggufVocabSize(g),
		RMSNormEps:          gf("attention.layer_norm_rms_epsilon"),
		RoPEGlobalBase:      base,
	}
	ggufEOS(g, cfg)
	return cfg, nil
}
