package ggufconfig

import (
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// museGlimmerReleasedKVs is the metadata of the released Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf, minus the tokenizer,
// with block_count kept at 52 so the sliding_window_pattern has the released length.
func museGlimmerReleasedKVs() []ggufKV {
	const a = "muse-glimmer."
	pat := make([]bool, 52)
	for i := range pat {
		pat[i] = (i+1)%4 != 0
	}
	return []ggufKV{
		kvStr("general.architecture", "muse-glimmer"),
		kvU32(a+"block_count", 52),
		kvU32(a+"context_length", 131072),
		kvU32(a+"embedding_length", 6656),
		kvU32(a+"feed_forward_length", 19968),
		kvU32(a+"attention.head_count", 32),
		kvU32(a+"attention.head_count_kv", 2),
		kvF32(a+"rope.freq_base", 500000),
		kvF32(a+"attention.layer_norm_rms_epsilon", 1e-5),
		kvU32(a+"attention.key_length", 128),
		kvU32(a+"attention.value_length", 128),
		kvF32(a+"final_logit_softcapping", 20),
		kvF32(a+"logit_scale", 0.1961161345243454),
		kvU32(a+"attention.sliding_window", 2048),
		kvBoolArr(a+"attention.sliding_window_pattern", pat),
		kvU32("tokenizer.ggml.eos_token_id", 200001),
	}
}

func museGlimmerConfigFrom(t *testing.T, kvs []ggufKV) (*Config, error) {
	t.Helper()
	g, err := gguf.OpenGGUFBytes(buildGGUF(kvs, []ggufTensorDecl{embedTensor(8, 32)}))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	defer g.Close()
	return ggufConfig(g)
}

// The released GGUF's keys reach the Config under the names the loader reads: the output multiplier, the final softcap,
// the RoPE base and the 3-sliding + 1-full pattern with NoPE on the full layers.
func TestGGUFMuseGlimmer_releasedKVs(t *testing.T) {
	cfg, err := museGlimmerConfigFrom(t, museGlimmerReleasedKVs())
	if err != nil {
		t.Fatalf("ggufConfig: %v", err)
	}
	if float32(cfg.LogitScale) != 0.1961161345243454 || cfg.FinalLogitSoftcap != 20 {
		t.Errorf("LogitScale=%v FinalLogitSoftcap=%v, want 0.19611613 and 20", cfg.LogitScale, cfg.FinalLogitSoftcap)
	}
	if cfg.RoPEGlobalBase != 500000 || cfg.RoPELocalBase != 500000 || cfg.SlidingWindow != 2048 {
		t.Errorf("rope global=%v local=%v sliding_window=%d, want 500000, 500000, 2048",
			cfg.RoPEGlobalBase, cfg.RoPELocalBase, cfg.SlidingWindow)
	}
	if len(cfg.LayerTypes) != 52 || len(cfg.NoRopeLayers) != 52 {
		t.Fatalf("LayerTypes %d, NoRopeLayers %d entries, want 52", len(cfg.LayerTypes), len(cfg.NoRopeLayers))
	}
	for i := range 52 {
		full := (i+1)%4 == 0
		if (cfg.LayerTypes[i] == "full_attention") != full || (cfg.NoRopeLayers[i] == 0) != full {
			t.Errorf("layer %d: type %q noRope %d, want full=%v", i, cfg.LayerTypes[i], cfg.NoRopeLayers[i], full)
		}
	}
}

// A GGUF missing a key the released file carries is refused, naming the key, rather than loaded with a silent default.
func TestGGUFMuseGlimmer_missingKeyRefuses(t *testing.T) {
	for _, key := range []string{
		"logit_scale",
		"final_logit_softcapping",
		"attention.sliding_window_pattern",
		"attention.sliding_window",
		"rope.freq_base",
		"attention.layer_norm_rms_epsilon",
	} {
		t.Run(key, func(t *testing.T) {
			kvs := slices.DeleteFunc(museGlimmerReleasedKVs(), func(kv ggufKV) bool { return kv.key == "muse-glimmer."+key })
			_, err := museGlimmerConfigFrom(t, kvs)
			if err == nil || !strings.Contains(err.Error(), key) {
				t.Fatalf("ggufConfig without %s: err = %v, want an error naming it", key, err)
			}
		})
	}
	t.Run("short sliding_window_pattern", func(t *testing.T) {
		kvs := museGlimmerReleasedKVs()
		for i, kv := range kvs {
			if kv.key == "muse-glimmer.attention.sliding_window_pattern" {
				kvs[i] = kvBoolArr(kv.key, []bool{true, true, true, false})
			}
		}
		if _, err := museGlimmerConfigFrom(t, kvs); err == nil || !strings.Contains(err.Error(), "sliding_window_pattern") {
			t.Fatalf("err = %v, want a sliding_window_pattern length error", err)
		}
	})
}
