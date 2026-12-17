//go:build realckpt

package vision

import (
	"os"
	"path/filepath"
	"testing"
)

// TestQwenVideoTower_real is G-S15b on Qwen2.5-VL-3B: an 8-frame clip panned across a committed test image (grid t = 4),
// transformers' pixel_values through goinfer's tower against transformers' features. The artifacts are written by
// scripts/s15_video_hf_reference.py real to ~/goinfer-logs/is-c2/real; the checkpoint is ~/models/qwen2.5-vl-3b.
//
//	go test -tags realckpt ./internal/vision -run TestQwenVideoTower_real -v -timeout 30m
func TestQwenVideoTower_real(t *testing.T) {
	home, _ := os.UserHomeDir()
	ckpt := filepath.Join(home, "models", "qwen2.5-vl-3b")
	if _, err := os.Stat(filepath.Join(ckpt, "config.json")); err != nil {
		t.Skipf("no checkpoint: %v", err)
	}
	var g struct {
		Grid        [3]int `json:"grid"`
		PixelValues string `json:"pixel_values"`
		Features    string `json:"features"`
	}
	readMaybeGzipJSON(t, filepath.Join(home, "goinfer-logs", "is-c2", "real", "golden.json.gz"), &g)
	enc, err := LoadQwenVisionEncoder(ckpt, false)
	if err != nil {
		t.Fatalf("LoadQwenVisionEncoder: %v", err)
	}
	defer enc.Close()
	checkQwenVideoTower(t, enc, videoGoldenF32(t, g.PixelValues), g.Grid, videoGoldenF32(t, g.Features), -1)
}
