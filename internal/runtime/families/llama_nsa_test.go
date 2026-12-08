package families

import (
	"slices"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

func TestLlamaNSA_resolveConfigs(t *testing.T) {
	t.Parallel()
	base := func(win int) *Config {
		return &Config{
			ModelType:       "llama-nsa",
			HiddenDim:       2048,
			IntermediateDim: 8192,
			NumLayers:       16,
			NumHeads:        32,
			NumKVHeads:      2,
			HeadDim:         64,
			VocabSize:       128256,
			RMSNormEps:      1e-5,
			RoPEGlobalBase:  500000,
			BlockSize:       16,
			BlockCounts:     16,
			WindowSize:      win,
		}
	}

	for _, tc := range []struct {
		name string
		win  int
	}{
		{"zen-E/NSA-1B", 128},
		{"zen-E/MoBA-1B", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			arch, schema, err := Resolve(base(tc.win))
			if err != nil {
				t.Fatalf("Resolve(%s): %v", tc.name, err)
			}
			if arch.Name != "llama-nsa" {
				t.Errorf("Name = %q, want llama-nsa", arch.Name)
			}
			if arch.NSA == nil || arch.NSA.BlockSize != 16 || arch.NSA.BlockCounts != 16 || arch.NSA.WindowSize != tc.win {
				t.Fatalf("unexpected NSA params: %+v", arch.NSA)
			}
			if schema.GProj != "self_attn.g_proj.weight" {
				t.Errorf("schema.GProj = %q, want self_attn.g_proj.weight", schema.GProj)
			}
			if !slices.Contains(arch.ResidentFeatures(), darch.FeatNSA) {
				t.Errorf("ResidentFeatures() missing FeatNSA: %v", arch.ResidentFeatures())
			}
		})
	}
}

func TestLlamaNSA_refusals(t *testing.T) {
	t.Parallel()
	mk := func(bs, bc, ws int) *Config {
		return &Config{
			ModelType:       "llama-nsa",
			HiddenDim:       64,
			IntermediateDim: 128,
			NumLayers:       2,
			NumHeads:        4,
			NumKVHeads:      2,
			HeadDim:         16,
			VocabSize:       128,
			RMSNormEps:      1e-5,
			RoPEGlobalBase:  10000,
			BlockSize:       bs,
			BlockCounts:     bc,
			WindowSize:      ws,
		}
	}
	for _, tc := range []struct {
		name       string
		bs, bc, ws int
	}{
		{"zero block_size", 0, 4, 0},
		{"zero block_counts", 16, 0, 0},
		{"negative window_size", 16, 4, -1},
	} {
		if _, _, err := Resolve(mk(tc.bs, tc.bc, tc.ws)); err == nil {
			t.Errorf("%s: expected error, got nil", tc.name)
		}
	}
}
