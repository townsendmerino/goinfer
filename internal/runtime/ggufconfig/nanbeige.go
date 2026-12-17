package ggufconfig

import (
	"encoding/json"
	"fmt"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/goinfer/decoder/config"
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
	skipNorm, _ := g.Metadata[p+"skip_loop_final_norm"].(bool)

	cfg := &Config{
		ModelType:       "nanbeige",
		HiddenDim:       hidden,
		NumLayers:       layers,
		NumHeads:        heads,
		NumKVHeads:      kvHeads,
		HeadDim:         headDim,
		IntermediateDim: inter,
		VocabSize:       ggufVocabSize(g),
		MaxPositions:    u("context_length"),
		RMSNormEps:      rmsEps,
		RoPELocalBase:   ropeBase,
		RoPEGlobalBase:  ropeBase,
		LoopConfig:      config.LoopConfig{NumLoops: u("num_loops"), SkipLoopFinalNorm: skipNorm},
		HiddenAct:       "silu",
	}
	// llama.cpp's converter writes a linear rope_scaling as these keys and a dynamic one (identity inside the trained window)
	// as none; HF's Nanbeige reads no other type.
	switch kind, _ := g.Str(p + "rope.scaling.type"); kind {
	case "", "none":
		if f := gf("rope.scaling.factor"); f != 0 && f != 1 {
			return nil, fmt.Errorf("decoder(gguf/nanbeige): rope.scaling.factor %v with no rope.scaling.type: refusing to load it unscaled", f)
		}
	case "linear":
		f := gf("rope.scaling.factor")
		if f <= 0 {
			return nil, fmt.Errorf("decoder(gguf/nanbeige): rope.scaling.factor %v must be >0 for linear scaling", f)
		}
		cfg.RopeScaling = json.RawMessage(fmt.Sprintf(`{"rope_type":"linear","factor":%g}`, f))
	default:
		return nil, fmt.Errorf("decoder(gguf/nanbeige): rope.scaling.type %q is not read by this family (want linear or none)", kind)
	}
	ggufEOS(g, cfg)
	return cfg, nil
}
