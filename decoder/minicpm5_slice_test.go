//go:build realckpt

// REAL-WEIGHT 2-layer slice oracle for MiniCPM5-15B-A2.5B (openbmb/MiniCPM5-15B-A2.5B).
//
// Layers 0-1 span both layer types: layer 0 is the leading dense SwiGLU block
// (first_k_dense_replace=1) and layer 1 is the 160-expert top-16 sigmoid-routed MoE block
// with e_score_correction_bias, routed_scaling_factor=3.66, ungated shared expert, and
// per-element sigmoid attention output gate fused in q_proj.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_MINICPM5_SLICE=/tmp/minicpm5_real_slice go test -tags realckpt ./decoder/ -run TestMiniCPM5Slice -v
package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

func TestMiniCPM5Slice_realWeightOracle(t *testing.T) {
	testgate.RequireHeavy(t)
	ckpt := os.Getenv("GOINFER_MINICPM5_SLICE")
	if ckpt == "" {
		ckpt = "/tmp/minicpm5_real_slice"
	}
	if _, err := os.Stat(filepath.Join(ckpt, "model.safetensors")); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no real-weight MiniCPM5 slice at %s (set GOINFER_MINICPM5_SLICE)", ckpt)
	}
	raw, err := os.ReadFile(filepath.Join(ckpt, "golden.json"))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no golden.json at %s (run refforward@v0.26.0 decode on the slice)", ckpt)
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

	a := m.w.Arch
	if a.Name != "minicpm5_moe" || a.NumLayers != 2 || a.FirstKDense != 1 || a.AttnGate != darch.GateSigmoid ||
		a.MoE == nil || a.MoE.NumExperts != 160 || a.MoE.TopK != 16 || !a.MoE.RouterSigmoid || !a.MoE.SharedUngated {
		t.Fatalf("unexpected arch: name=%q layers=%d firstK=%d gate=%v moe=%+v",
			a.Name, a.NumLayers, a.FirstKDense, a.AttnGate, a.MoE)
	}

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
	t.Logf("MiniCPM5-15B-A2.5B real 2-layer slice (f32 CPU vs refforward v0.26.0 f64): argmax=%d (want %d) cosine=%.8f maxAbs=%.3e",
		gotArgmax, g.Argmax, cos, maxAbs)
	if gotArgmax != g.Argmax {
		t.Fatalf("argmax got=%d want=%d (cosine=%.8f maxAbs=%.3e)", gotArgmax, g.Argmax, cos, maxAbs)
	}
	if cos < 0.99999 {
		t.Fatalf("cosine=%.8f < 0.99999", cos)
	}
	if maxAbs > 1e-3 {
		t.Fatalf("maxAbs=%.3e > 1e-3", maxAbs)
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
	t.Logf("MiniCPM5 real 2-layer slice continuation: got=%v want=%v", cont, g.ContinuationIDs)
	for i := range g.ContinuationIDs {
		if cont[i] != g.ContinuationIDs[i] {
			t.Fatalf("continuation mismatch at %d: got %v want %v", i, cont, g.ContinuationIDs)
		}
	}

	for _, tc := range []struct {
		quant  string
		minCos float64
	}{
		{"int8int8", 0.99},
		{"int4", 0.95},
	} {
		t.Run(tc.quant, func(t *testing.T) {
			mq, err := Load(ckpt, Options{Backend: "cpu", Quant: tc.quant, ResidentContext: 256})
			if err != nil {
				t.Fatalf("Load(%s, quant=%s): %v", ckpt, tc.quant, err)
			}
			defer mq.Close()
			cq := mq.NewCache(len(g.PromptIDs) + len(g.ContinuationIDs))
			var ql []float32
			for _, id := range g.PromptIDs {
				ql, err = mq.forward(id, cq)
				if err != nil {
					t.Fatalf("forward(%d): %v", id, err)
				}
			}
			qArgmax := argmaxF32(ql)
			qCos := cosine32(ql, g.LastLogits)
			t.Logf("MiniCPM5 real 2-layer slice (%s CPU vs refforward f64): argmax=%d (want %d) cosine=%.6f",
				tc.quant, qArgmax, g.Argmax, qCos)
			if qCos < tc.minCos {
				t.Fatalf("%s cosine=%.6f < %.2f", tc.quant, qCos, tc.minCos)
			}
		})
	}
}
