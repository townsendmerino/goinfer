package ggufconfig

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// ggufNanbeigeConfig builds a Config from a Nanbeige4.3-3B GGUF (general.architecture = "nanbeige").
func ggufNanbeigeConfig(g *gguf.GGUFFile) (*Config, error) {
	const p = "nanbeige."
	u := ggufUintReader(g, p)
	gf := func(k string) float64 {
		v, _ := g.Float(p + k)
		return v
	}

	hidden := u("embedding_length")
	layers := u("block_count")
	heads := u("attention.head_count")
	kvHeads := u("attention.head_count_kv")
	if kvHeads == 0 {
		kvHeads = heads
	}
	headDim := u("attention.key_length")
	if headDim == 0 && heads > 0 {
		headDim = hidden / heads
	}
	inter := u("feed_forward_length")
	rmsEps := gf("attention.layer_norm_rms_epsilon")
	if rmsEps == 0 {
		rmsEps = 1e-5
	}
	ropeBase := gf("rope.freq_base")
	if ropeBase == 0 {
		ropeBase = 120000000
	}
	if layers <= 0 || layers > MaxLayers {
		return nil, fmt.Errorf("decoder(gguf/nanbeige): block_count %d out of range [1,%d]", layers, MaxLayers)
	}
	numLoops := u("num_loops")
	if numLoops < 1 {
		numLoops = 1
	}
	skipNorm := false
	if v, ok := g.Metadata[p+"skip_loop_final_norm"].(bool); ok {
		skipNorm = v
	}
	loopField := numLoops
	if skipNorm {
		loopField = -numLoops
	}

	cfg := &Config{
		ModelType:             "nanbeige",
		HiddenDim:             hidden,
		NumLayers:             layers,
		NumHeads:              heads,
		NumKVHeads:            kvHeads,
		HeadDim:               headDim,
		IntermediateDim:       inter,
		VocabSize:             ggufVocabSize(g),
		MaxPositions:          u("context_length"),
		RMSNormEps:            rmsEps,
		RoPELocalBase:         ropeBase,
		RoPEGlobalBase:        ropeBase,
		FullAttentionInterval: loopField,
		HiddenAct:             "silu",
	}
	ggufEOS(g, cfg)
	return cfg, nil
}
