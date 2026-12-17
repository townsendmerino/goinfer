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
	// The released GGUF carries each of these; a file without one would load with a silent default
	// (no softcap, no output multiplier, every layer global), so a missing key is an error.
	need := func(k string) (float64, error) {
		v, ok := g.Float(p + k)
		if !ok {
			return 0, fmt.Errorf("decoder(gguf/muse-glimmer): missing %s%s", p, k)
		}
		return v, nil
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
	if layers <= 0 || layers > MaxLayers {
		return nil, fmt.Errorf("decoder(gguf/muse-glimmer): block_count %d out of range [1,%d]", layers, MaxLayers)
	}
	rmsEps, err := need("attention.layer_norm_rms_epsilon")
	if err != nil {
		return nil, err
	}
	ropeBase, err := need("rope.freq_base")
	if err != nil {
		return nil, err
	}
	logitScale, err := need("logit_scale")
	if err != nil {
		return nil, err
	}
	softcap, err := need("final_logit_softcapping")
	if err != nil {
		return nil, err
	}
	sw := u("attention.sliding_window")
	if sw <= 0 {
		return nil, fmt.Errorf("decoder(gguf/muse-glimmer): missing %sattention.sliding_window", p)
	}
	pat := ggufBoolArray(g.Metadata[p+"attention.sliding_window_pattern"])
	if len(pat) != layers {
		return nil, fmt.Errorf("decoder(gguf/muse-glimmer): %sattention.sliding_window_pattern has %d entries, want block_count %d",
			p, len(pat), layers)
	}
	// A sliding layer rotates; a full-attention layer is NoPE.
	layerTypes := make([]string, layers)
	noRope := make([]int, layers)
	for i, isSliding := range pat {
		if isSliding {
			layerTypes[i] = "sliding_attention"
			noRope[i] = 1
		} else {
			layerTypes[i] = "full_attention"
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
