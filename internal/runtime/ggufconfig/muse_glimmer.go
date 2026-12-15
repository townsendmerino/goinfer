package ggufconfig

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// ggufMuseGlimmerConfig builds a Config from a Meta Muse-Glimmer-30B GGUF
// (general.architecture = "muse-glimmer").
// In llama.cpp's GGUF export, qk_scale_factor (3.87) is baked into blk.{i}.attn_q_norm.weight,
// +1.0 is folded into the 4 centered layer norms, and token_embd.weight remains raw (weightless
// RMSNorm applied at runtime).
func ggufMuseGlimmerConfig(g *gguf.GGUFFile) (*Config, error) {
	const p = "muse-glimmer."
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
		ropeBase = 500000
	}
	sw := u("attention.sliding_window")
	logitScale := gf("logit_scale")
	softcap := gf("final_logit_softcapping")

	if layers <= 0 || layers > MaxLayers {
		return nil, fmt.Errorf("decoder(gguf/muse-glimmer): block_count %d out of range [1,%d]", layers, MaxLayers)
	}
	var layerTypes []string
	var noRope []int
	if a, ok := g.Metadata[p+"attention.sliding_window_pattern"]; ok {
		pat := ggufBoolArray(a)
		if len(pat) == layers {
			layerTypes = make([]string, layers)
			noRope = make([]int, layers)
			for i, isSliding := range pat {
				if isSliding {
					layerTypes[i] = "sliding_attention"
					noRope[i] = 1
				} else {
					layerTypes[i] = "full_attention"
					noRope[i] = 0
				}
			}
		}
	}

	cfg := &Config{
		ModelType:         "muse_glimmer",
		HiddenDim:         hidden,
		NumLayers:         layers,
		NumHeads:          heads,
		NumKVHeads:        kvHeads,
		HeadDim:           headDim,
		IntermediateDim:   inter,
		VocabSize:         ggufVocabSize(g),
		MaxPositions:      u("context_length"),
		RMSNormEps:        rmsEps,
		NormEps:           1e-8, // MuseGlimmerTextConfig post_norm_eps (not emitted in GGUF KV)
		RoPELocalBase:     ropeBase,
		RoPEGlobalBase:    ropeBase,
		SlidingWindow:     sw,
		LayerTypes:        layerTypes,
		NoRopeLayers:      noRope,
		LogitScale:        logitScale,
		FinalLogitSoftcap: softcap,
		HiddenActivation:  "silu",
	}
	ggufEOS(g, cfg)
	return cfg, nil
}
