//go:build realckpt

// Generic real-weight layer-slice oracle test for experimental families.
//
// Given GOINFER_REAL_SLICE_DIR containing a real-weight N-layer safetensors slice
// (config.json + model.safetensors) and golden.json produced by refforward@v0.26.0,
// verifies f32 CPU argmax, 6-token greedy continuation, logit cosine, and maxAbs.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_NO_FIT_GUARD=1 GOINFER_REAL_SLICE_DIR=/tmp/slice_helium go test -tags realckpt ./decoder/ -run TestRealSlice_realWeightOracle -v
package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

func TestRealSlice_realWeightOracle(t *testing.T) {
	testgate.RequireHeavy(t)
	ckpt := os.Getenv("GOINFER_REAL_SLICE_DIR")
	if ckpt == "" {
		t.Skip("GOINFER_REAL_SLICE_DIR unset")
	}
	if _, err := os.Stat(filepath.Join(ckpt, "model.safetensors")); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no slice checkpoint at %s", ckpt)
	}
	raw, err := os.ReadFile(filepath.Join(ckpt, "golden.json"))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden.json at %s", ckpt)
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load(ckpt, Options{Backend: "cpu", ResidentContext: 256})
	if err != nil {
		t.Fatalf("Load(%s): %v", ckpt, err)
	}
	defer m.Close()

	cache := m.NewCache(len(g.PromptIDs) + len(g.ContinuationIDs))
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, cache)
		if err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
	}
	gotArgmax := argmaxF32(logits)
	cos := cosine32(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - g.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("%s real slice (f32 CPU vs refforward f64): argmax=%d (want %d) cosine=%.8f maxAbs=%.3e",
		m.w.Arch.Name, gotArgmax, g.Argmax, cos, maxAbs)
	if gotArgmax != g.Argmax {
		t.Fatalf("argmax got=%d want=%d (cosine=%.8f maxAbs=%.3e)", gotArgmax, g.Argmax, cos, maxAbs)
	}
	if cos < 0.99999 {
		t.Fatalf("cosine=%.8f < 0.99999", cos)
	}
	if maxAbs > 1e-2 {
		t.Fatalf("maxAbs=%.3e > 1e-2", maxAbs)
	}

	cont := []int{gotArgmax}
	cur := gotArgmax
	for len(cont) < len(g.ContinuationIDs) {
		logits, err = m.forward(cur, cache)
		if err != nil {
			t.Fatalf("decode(%d): %v", cur, err)
		}
		cur = argmaxF32(logits)
		cont = append(cont, cur)
	}
	t.Logf("%s continuation: got=%v want=%v", m.w.Arch.Name, cont, g.ContinuationIDs)
	for i := range g.ContinuationIDs {
		if cont[i] != g.ContinuationIDs[i] {
			t.Fatalf("continuation mismatch at %d: got %v want %v", i, cont, g.ContinuationIDs)
		}
	}
}
