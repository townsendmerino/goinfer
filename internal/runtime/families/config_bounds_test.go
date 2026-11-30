package families

import (
	"strings"
	"testing"
)

// Two unbounded per-layer allocations from UNTRUSTED metadata (M-10). The failure mode is not a panic: a count like
// 68719476736 asks for an allocation under Go's maxAlloc, so the runtime does not reject it: it tries, and the process
// dies with a FATAL "out of memory" that no recover() can catch (the .giw loader has a recover() and its doc promises
// a typed error; neither helps). So the bound has to come before the allocation, not around it.
//
// Checked at Resolve, the single point every source of config reaches (.giw, safetensors, GGUF), rather
// than at the JSON call sites: at the callers it would be the "one predicate, N consumers" shape.
func TestValidateConfigBounds_hostileCountsAreRefusedBeforeAllocation(t *testing.T) {
	for name, tc := range map[string]struct {
		mutate func(*Config)
		names  string
	}{
		// A 300-byte .giw declaring this would be a fatal OOM.
		"num_hidden_layers 2^36": {func(c *Config) { c.NumLayers = 1 << 36 }, "num_hidden_layers"},
		"hidden_size":            {func(c *Config) { c.HiddenDim = 1 << 40 }, "hidden_size"},
		"num_attention_heads":    {func(c *Config) { c.NumHeads = 1 << 30 }, "num_attention_heads"},
		"num_key_value_heads":    {func(c *Config) { c.NumKVHeads = 1 << 30 }, "num_key_value_heads"},
		"vocab_size":             {func(c *Config) { c.VocabSize = 1 << 40 }, "vocab_size"},
		"num_experts":            {func(c *Config) { c.NumExperts = 1 << 30 }, "num_experts"},
		// N-68 (docs/audit-2026-09-10.md): num_experts' other two spellings (mixtral/gpt-oss/llama4's num_local_experts,
		// glm4_moe/deepseek/nemotron_h's n_routed_experts) are bounded too.
		"num_local_experts": {func(c *Config) { c.NumLocalExperts = 1 << 30 }, "num_local_experts"},
		"n_routed_experts":  {func(c *Config) { c.NRoutedExperts = 1 << 30 }, "n_routed_experts"},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := &Config{}
			tc.mutate(cfg)
			err := ValidateConfigBounds(cfg)
			if err == nil {
				t.Fatalf("accepted; an adapter would allocate from this before anything else " +
					"ran, and the result is a fatal OOM rather than an error (M-10)")
			}
			if !strings.Contains(err.Error(), tc.names) {
				t.Errorf("error %q does not name %q", err, tc.names)
			}
		})
	}

	// A real model's dimensions must pass. Deliberately generous — larger than any open model
	// today — so the ceilings police hostile input and not legitimate growth.
	t.Run("a large real model passes", func(t *testing.T) {
		cfg := &Config{NumLayers: 126, HiddenDim: 18432, NumHeads: 128, NumKVHeads: 8,
			VocabSize: 256000, NumExperts: 256}
		if err := ValidateConfigBounds(cfg); err != nil {
			t.Errorf("a 405B-class config is rejected: %v", err)
		}
	})

	// Zero and negative are NOT this function's job — they are validateResolved's, after the
	// adapter has filled in what the config omits. Pinned so a later "tidy-up" that moves them
	// here does not start rejecting the MoE checkpoints that legitimately leave fields at zero.
	t.Run("zero is left to validateResolved", func(t *testing.T) {
		if err := ValidateConfigBounds(&Config{}); err != nil {
			t.Errorf("an all-zero config is rejected here: %v", err)
		}
	})
}

func TestValidateConfigBounds_catchesGPT2Oversized(t *testing.T) {
	cfg := &Config{ModelType: "gpt2", NLayer: maxGGUFLayers + 1}
	if err := ValidateConfigBounds(cfg); err == nil {
		t.Fatal("expected oversized GPT-2 n_layer to be rejected")
	}
	if err := ValidateConfigBounds(&Config{ModelType: "gpt2", NEmbd: maxGGUFHidden + 1}); err == nil {
		t.Fatal("expected oversized GPT-2 n_embd to be rejected")
	}
	if err := ValidateConfigBounds(&Config{ModelType: "gpt2", NLayer: 12, NEmbd: 768, NHead: 12}); err != nil {
		t.Fatalf("valid GPT-2 rejected: %v", err)
	}
}
