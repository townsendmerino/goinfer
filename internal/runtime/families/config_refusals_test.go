package families

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// A negative dimension means nothing, and validateResolved does not check every width, so ValidateConfigBounds refuses
// it: a qwen3moe GGUF whose feed_forward_length wraps negative otherwise resolves with IntermediateDim < 0 and the decode
// scratch makes a negative-length slice at the first token.
func TestValidateConfigBounds_negativeDimensionsAreRefused(t *testing.T) {
	for name, tc := range map[string]struct {
		mutate func(*Config)
		names  string
	}{
		"intermediate_size":     {func(c *Config) { c.IntermediateDim = -1 }, "intermediate_size"},
		"moe_intermediate_size": {func(c *Config) { c.MoeIntermediateSize = -16 }, "moe_intermediate_size"},
		"num_hidden_layers":     {func(c *Config) { c.NumLayers = -2 }, "num_hidden_layers"},
		"vocab_size":            {func(c *Config) { c.VocabSize = -1 }, "vocab_size"},
		"per-layer ffn":         {func(c *Config) { c.FFNPerLayer = []int{8, -8} }, "feed_forward_length[1]"},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := validLlamaConfig()
			tc.mutate(cfg)
			err := ValidateConfigBounds(cfg)
			if err == nil {
				t.Fatal("a negative dimension passed ValidateConfigBounds")
			}
			if !strings.Contains(err.Error(), tc.names) {
				t.Errorf("error %q does not name %q", err, tc.names)
			}
		})
	}
	if err := ValidateConfigBounds(validLlamaConfig()); err != nil {
		t.Fatalf("a valid config is refused: %v", err)
	}
}

// ministral3Config loads testdata/ministral3-tiny's config.json with its rope_parameters replaced.
func ministral3Config(t *testing.T, ropeParams map[string]any) *Config {
	t.Helper()
	raw, err := os.ReadFile("../../../testdata/ministral3-tiny/config.json")
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	m["rope_parameters"] = ropeParams
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(os.DirFS(dir), "config.json")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// Ministral 3's query scale is 1 + beta·ln(1 + floor(pos/original_max_position_embeddings)): a beta with no positive
// divisor is NaN at position 0 and +Inf after it, so every logit would be NaN. Such a config is refused at Resolve; a
// beta with its divisor still resolves to a finite scale.
func TestMinistral3_attnTempBetaNeedsOrigMaxPos(t *testing.T) {
	_, _, err := Resolve(ministral3Config(t, map[string]any{"rope_theta": 1e6, "rope_type": "default", "llama_4_scaling_beta": 0.1}))
	if err == nil || !strings.Contains(err.Error(), "original_max_position_embeddings") {
		t.Fatalf("llama_4_scaling_beta without original_max_position_embeddings: got %v, want a refusal naming it", err)
	}
	a, _, err := Resolve(ministral3Config(t, map[string]any{"rope_theta": 1e6, "rope_type": "default",
		"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 8}))
	if err != nil {
		t.Fatalf("a beta with its divisor is refused: %v", err)
	}
	tp := program.AttnTempParams{Beta: a.AttnTempBeta, OrigMaxPos: a.AttnTempOrigMaxPos}
	for _, pos := range []int{0, 5, 100} {
		if s := float64(tp.Scale(pos)); math.IsNaN(s) || math.IsInf(s, 0) {
			t.Errorf("query scale at position %d is %v", pos, s)
		}
	}
}

// Llama 4's NoPE layers scale the query by log1p(floor((pos+1)/floor_scale)): a negative floor_scale makes it NaN, so it
// is refused when attention-temperature tuning is on and ignored when it is off.
func TestLlama4_negativeFloorScaleRefusedWithAttnTemp(t *testing.T) {
	for _, tuning := range []bool{true, false} {
		cfg := llama4TestConfig()
		cfg.FloorScale, cfg.AttnTemperatureTuning = -8192, tuning
		_, _, err := Resolve(cfg)
		if tuning && (err == nil || !strings.Contains(err.Error(), "floor_scale")) {
			t.Errorf("attn_temperature_tuning with floor_scale -8192: got %v, want a refusal naming floor_scale", err)
		}
		if !tuning && err != nil {
			t.Errorf("floor_scale is unused without attn_temperature_tuning, yet the config is refused: %v", err)
		}
	}
}

// Gemma 4's global layers attend with group = heads / num_global_key_value_heads over that many KV heads, so a count that
// does not divide the query heads leaves query heads with no attention (8/3) or every head (8/16). validateGemma4 refuses
// it; 0 means "the local count" and stays valid.
func TestGemma4_globalKVHeadsMustDivideHeads(t *testing.T) {
	mk := func(gkv int) *Config {
		return &Config{
			ModelType: "gemma4", HiddenDim: 64, NumLayers: 2, NumHeads: 8, NumKVHeads: 2, HeadDim: 8,
			GlobalHeadDim: 16, NumGlobalKVHeads: gkv, IntermediateDim: 128, VocabSize: 256, RMSNormEps: 1e-6,
			RoPELocalBase: 10000, RoPEGlobalBase: 1000000, SlidingWindow: 8,
			LayerTypes: []string{"sliding_attention", "full_attention"},
		}
	}
	for _, gkv := range []int{3, 16} {
		if _, _, err := Resolve(mk(gkv)); err == nil || !strings.Contains(err.Error(), "num_global_key_value_heads") {
			t.Errorf("8 heads over %d global KV heads: got %v, want a refusal naming num_global_key_value_heads", gkv, err)
		}
	}
	for _, gkv := range []int{0, 1, 2, 4, 8} {
		if _, _, err := Resolve(mk(gkv)); err != nil {
			t.Errorf("8 heads over %d global KV heads is refused: %v", gkv, err)
		}
	}
	// The guard is the decoder/arch chokepoint, not the adapter: a descriptor built any other way is refused too.
	a, _, err := Resolve(mk(2))
	if err != nil {
		t.Fatal(err)
	}
	a.Gemma4.NumGlobalKVHeads = 3
	if err := a.ValidateResolved(); err == nil {
		t.Error("ValidateResolved accepted 8 heads over 3 global KV heads")
	}
}

// inkling2LoopConfig is an inkling2_loop geometry of 8 physical layers with the core [4, 8) visited passes times.
func inkling2LoopConfig(passes int) *Config {
	return &Config{
		ModelType: "inkling2_loop", HiddenDim: 16, NumLayers: 8, NumHeads: 2, NumKVHeads: 1, HeadDim: 8,
		NumExperts: 4, NumExpertsPerTok: 2, MoeIntermediateSize: 16, SlidingWindow: 8, RMSNormEps: 1e-6, VocabSize: 32,
		Inkling2: &config.Inkling2Config{
			SWA: make([]bool, 8), DRel: 4, RelExtent: 4, ConvK: 2, BlockSize: 4, LogFloor: 1,
			QKClip: 1, RelClip: 1, SituBeta: 1, SituLinearBeta: 1, PaddedVocab: 32,
			LoopStart: 4, LoopEnd: 8, LoopPasses: passes, GateRank: 2,
		},
	}
}

// inkling2_loop's NumLayers counts layer visits, the core once per pass, so loop_passes sizes the visit list: it is
// bounded by the layer ceiling before Visits allocates, where ValidateConfigBounds saw only the physical layers.
func TestInkling2_loopPassesBoundedByLayerCeiling(t *testing.T) {
	a, _, err := Resolve(inkling2LoopConfig(3))
	if err != nil {
		t.Fatalf("a 3-pass loop is refused: %v", err)
	}
	if a.NumLayers != 4+3*4 {
		t.Errorf("NumLayers = %d, want 16 visits", a.NumLayers)
	}
	// 4 prelude layers + passes*4 core visits: the largest pass count that fits the ceiling, and one more.
	fit := (maxGGUFLayers - 4) / 4
	if _, _, err := Resolve(inkling2LoopConfig(fit)); err != nil {
		t.Errorf("%d passes (%d visits) is refused: %v", fit, 4+4*fit, err)
	}
	for _, passes := range []int{fit + 1, 1 << 40, math.MaxInt} {
		if _, _, err := Resolve(inkling2LoopConfig(passes)); err == nil || !strings.Contains(err.Error(), "loop_passes") {
			t.Errorf("loop_passes %d: got %v, want a refusal naming loop_passes", passes, err)
		}
	}
}

// llama4TestConfig is TestLlama4_descriptor's four-layer llama4_text config.
func llama4TestConfig() *Config {
	return &Config{
		ModelType: "llama4_text", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 4, HeadDim: 8,
		VocabSize: 128, IntermediateDim: 128, IntermediateSizeMLP: 192, RMSNormEps: 1e-5,
		NumLocalExperts: 4, NumExpertsPerTok: 1, MoeLayers: []int{1, 3}, NoRopeLayers: []int{1, 1, 0, 1},
		UseQKNorm: true, AttnTemperatureTuning: true, FloorScale: 4, AttnScaleL4: 0.1,
		RopeParameters: json.RawMessage(`{"rope_theta":10000.0,"rope_type":"default"}`),
	}
}
