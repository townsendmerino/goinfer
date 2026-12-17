package ggufconfig

import (
	"encoding/json"
	"maps"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// llama.cpp's converter writes a linear rope_scaling as rope.scaling.type + rope.scaling.factor; the config carries it as
// rope_scaling. Any other scaling type is refused by name (HF's Nanbeige reads only linear and dynamic, and a dynamic config
// converts with no scaling keys), and so is a factor with no type, rather than loading unscaled.
func TestGGUFNanbeigeConfig_ropeScaling(t *testing.T) {
	base := map[string]any{
		"nanbeige.block_count":                      uint32(2),
		"nanbeige.embedding_length":                 uint32(32),
		"nanbeige.attention.head_count":             uint32(4),
		"nanbeige.attention.head_count_kv":          uint32(2),
		"nanbeige.attention.key_length":             uint32(8),
		"nanbeige.feed_forward_length":              uint32(64),
		"nanbeige.rope.freq_base":                   float32(1.2e8),
		"nanbeige.num_loops":                        uint32(2),
		"nanbeige.attention.layer_norm_rms_epsilon": float32(1e-5),
	}
	with := func(kv map[string]any) *gguf.GGUFFile {
		m := maps.Clone(base)
		maps.Copy(m, kv)
		return &gguf.GGUFFile{Metadata: m}
	}

	cfg, err := ggufNanbeigeConfig(with(map[string]any{"nanbeige.rope.scaling.type": "linear", "nanbeige.rope.scaling.factor": float32(4)}))
	if err != nil {
		t.Fatalf("linear: %v", err)
	}
	var sc struct {
		RopeType string  `json:"rope_type"`
		Factor   float64 `json:"factor"`
	}
	if err := json.Unmarshal(cfg.RopeScaling, &sc); err != nil || sc.RopeType != "linear" || sc.Factor != 4 {
		t.Fatalf("linear: rope_scaling %s parses to %+v, %v; want linear factor 4", cfg.RopeScaling, sc, err)
	}

	for _, kv := range []map[string]any{nil, {"nanbeige.rope.scaling.type": "none"}} {
		cfg, err := ggufNanbeigeConfig(with(kv))
		if err != nil {
			t.Fatalf("%v: %v", kv, err)
		}
		if len(cfg.RopeScaling) != 0 {
			t.Errorf("%v: rope_scaling = %s, want none", kv, cfg.RopeScaling)
		}
	}

	for _, kind := range []string{"yarn", "dynamic"} {
		if _, err := ggufNanbeigeConfig(with(map[string]any{"nanbeige.rope.scaling.type": kind, "nanbeige.rope.scaling.factor": float32(4)})); err == nil || !strings.Contains(err.Error(), kind) {
			t.Errorf("%s: err = %v, want a refusal naming it", kind, err)
		}
	}
	if _, err := ggufNanbeigeConfig(with(map[string]any{"nanbeige.rope.scaling.factor": float32(4)})); err == nil || !strings.Contains(err.Error(), "rope.scaling.factor") {
		t.Errorf("a factor with no type: err = %v, want a refusal", err)
	}
}
