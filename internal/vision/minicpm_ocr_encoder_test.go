package vision

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestMiniCPMOcrVisionEncoder_matchesPyTorchGolden(t *testing.T) {
	ckpt := filepath.Join("testdata", "minicpm-ocr-vision-tiny")
	goldenPath := filepath.Join("testdata", "minicpm_ocr_vision_tiny_golden.json")

	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		GridH     int       `json:"grid_h"`
		GridW     int       `json:"grid_w"`
		NCHW      []float32 `json:"nchw"`
		OutTokens int       `json:"out_tokens"`
		OutDim    int       `json:"out_dim"`
		Output    []float32 `json:"output"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	enc, err := LoadMiniCPMOcrVisionEncoder(ckpt, false)
	if err != nil {
		t.Fatalf("LoadMiniCPMOcrVisionEncoder: %v", err)
	}
	defer enc.Close()

	got, nTok, err := enc.ForwardSlice(g.NCHW, g.GridH, g.GridW)
	if err != nil {
		t.Fatalf("ForwardSlice: %v", err)
	}
	if nTok != g.OutTokens || len(got) != len(g.Output) {
		t.Fatalf("shape = (%d, %d), want (%d, %d)", nTok, len(got)/max(nTok, 1), g.OutTokens, g.OutDim)
	}
	var dot, na, nb, maxAbs float64
	for i := range got {
		a, b := float64(got[i]), float64(g.Output[i])
		if d := math.Abs(a - b); d > maxAbs {
			maxAbs = d
		}
		dot += a * b
		na += a * a
		nb += b * b
	}
	cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	t.Logf("MiniCPM-OCR vision parity (f32): tokens=%d dim=%d cos=%.10f maxAbs=%.3e", nTok, g.OutDim, cos, maxAbs)
	if cos < 0.999999 || maxAbs > 1e-5 {
		t.Fatalf("parity mismatch: cos=%.10f maxAbs=%.3e", cos, maxAbs)
	}

	// Verify quantized (int8) load also runs cleanly and stays close to f32.
	qEnc, err := LoadMiniCPMOcrVisionEncoder(ckpt, true)
	if err != nil {
		t.Fatalf("LoadMiniCPMOcrVisionEncoder(quant=true): %v", err)
	}
	defer qEnc.Close()
	qGot, qTok, err := qEnc.ForwardSlice(g.NCHW, g.GridH, g.GridW)
	if err != nil {
		t.Fatalf("ForwardSlice(quant=true): %v", err)
	}
	if qTok != g.OutTokens || len(qGot) != len(g.Output) {
		t.Fatalf("quant shape mismatch: %d, %d", qTok, len(qGot))
	}
	var qDot, qNa, qNb float64
	for i := range qGot {
		a, b := float64(qGot[i]), float64(g.Output[i])
		qDot += a * b
		qNa += a * a
		qNb += b * b
	}
	qCos := qDot / (math.Sqrt(qNa) * math.Sqrt(qNb))
	t.Logf("MiniCPM-OCR vision parity (int8): cos=%.6f", qCos)
	if qCos < 0.99 {
		t.Fatalf("int8 cosine %.6f < 0.99", qCos)
	}
}

func TestMiniCPMOcrVisionEncoder_invalidGridRefused(t *testing.T) {
	enc, err := LoadMiniCPMOcrVisionEncoder(filepath.Join("testdata", "minicpm-ocr-vision-tiny"), false)
	if err != nil {
		t.Fatalf("LoadMiniCPMOcrVisionEncoder: %v", err)
	}
	defer enc.Close()
	if _, _, err := enc.ForwardSlice(make([]float32, 3*8*8), 2, 2); err == nil {
		t.Fatal("expected error for grid (2,2) not divisible by 4")
	}
}
