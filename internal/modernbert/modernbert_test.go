package modernbert

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestIsModernBERT(t *testing.T) {
	dir := t.TempDir()
	if IsModernBERT(dir) {
		t.Fatal("empty dir should not be ModernBERT")
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"modernbert"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if !IsModernBERT(dir) {
		t.Fatal("modernbert config.json should be detected")
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if IsModernBERT(dir) {
		t.Fatal("llama config.json should not be ModernBERT")
	}
}

func TestConfigNormalize(t *testing.T) {
	cfg := Config{
		ModelType:         "modernbert",
		VocabSize:         100,
		HiddenSize:        32,
		IntermediateSize:  64,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		BOSTokenID:        1,
		EOSTokenID:        2,
	}
	if err := cfg.normalize(); err != nil {
		t.Fatalf("normalize: %v", err)
	}
	if cfg.GlobalAttnEveryNLayers != 3 || cfg.LocalAttention != 128 || cfg.GlobalRoPETheta != 160000 || cfg.LocalRoPETheta != 10000 {
		t.Fatalf("unexpected defaults: %+v", cfg)
	}
	if cfg.CLSTokenID != 1 || cfg.SEPTokenID != 2 {
		t.Fatalf("CLS/SEP fallback failed: cls=%d sep=%d", cfg.CLSTokenID, cfg.SEPTokenID)
	}
}

func TestLayerNormNoBiasAndGELU(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	w := []float32{1, 1, 1, 1}
	out := make([]float32, 4)
	layerNormNoBiasInto(out, x, w, 1, 4, 1e-5)
	var sum float64
	for _, v := range out {
		sum += float64(v)
	}
	if math.Abs(sum) > 1e-5 {
		t.Fatalf("mean not zero: sum=%v", sum)
	}
	if math.Abs(float64(geluErfScalar(0))) > 1e-7 {
		t.Fatalf("gelu(0)=%v want 0", geluErfScalar(0))
	}
}
