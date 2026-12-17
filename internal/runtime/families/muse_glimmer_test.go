package families

import "testing"

// Without layer_types or layer_rope_theta, MuseGlimmerTextConfig makes every 4th layer counted back from the last a
// full-attention NoPE layer; with 6 layers those are layers 1 and 5. The RoPE base is the config's.
func TestMuseGlimmerArchitecture_layerFallbackCountsFromEnd(t *testing.T) {
	cfg := &Config{
		ModelType: "muse_glimmer", VocabSize: 128, HiddenDim: 32, NumLayers: 6, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		IntermediateDim: 64, RMSNormEps: 1e-5, RoPEGlobalBase: 12345, RoPELocalBase: 12345, SlidingWindow: 4,
	}
	arch, _, err := museGlimmerArchitecture(cfg)
	if err != nil {
		t.Fatalf("museGlimmerArchitecture: %v", err)
	}
	for i := range cfg.NumLayers {
		want := i == 1 || i == 5
		if arch.LayerIsGlobal(i) != want || arch.LayerNoPE(i) != want {
			t.Errorf("layer %d: global=%v noPE=%v, want %v", i, arch.LayerIsGlobal(i), arch.LayerNoPE(i), want)
		}
	}
	if arch.RoPEGlobalBase != 12345 || arch.RoPELocalBase != 12345 {
		t.Errorf("RoPE bases %v/%v, want 12345", arch.RoPEGlobalBase, arch.RoPELocalBase)
	}
}

// A config with no RoPE base is refused rather than given one.
func TestMuseGlimmerArchitecture_refusesZeroRopeBase(t *testing.T) {
	cfg := &Config{
		ModelType: "muse_glimmer", VocabSize: 128, HiddenDim: 32, NumLayers: 4, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		IntermediateDim: 64, RMSNormEps: 1e-5,
	}
	if _, _, err := museGlimmerArchitecture(cfg); err == nil {
		t.Fatal("museGlimmerArchitecture with RoPEGlobalBase 0: no error")
	}
}
