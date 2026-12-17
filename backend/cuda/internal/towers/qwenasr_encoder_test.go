//go:build cuda

package towers

import (
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/goinfer/internal/audio"
)

// TestQwenASRTower_matchesCPU holds the CUDA layer stack, between the host's front end and projector, to the CPU encoder at
// worst row cosine 0.9999 on the committed tiny random encoder (testdata/qwen3asr-tiny), on a clip of two full chunks and a
// partial one so the windows and the packing both bind, and checks the weight bytes are the float32 sum of what it uploads.
func TestQwenASRTower_matchesCPU(t *testing.T) {
	enc, err := audio.LoadQwenASREncoder("../../../../testdata/qwen3asr-tiny")
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	const T, valid = 300, 250
	r := rand.New(rand.NewPCG(7, 11))
	feats := make([]float32, enc.Cfg.MelBins*T)
	for i := range feats {
		feats[i] = float32(r.NormFloat64())
	}
	want, n, err := enc.Forward(feats, T, valid)
	if err != nil {
		t.Fatal(err)
	}
	d, err := NewQwenASRTower(enc, testPTX())
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	w := enc.Weights()
	var wb int64
	for _, l := range w.Layers {
		for _, x := range [][]float32{l.LN1W, l.LN1B, l.LN2W, l.LN2B, l.QW, l.QB, l.KW, l.KB, l.VW, l.VB, l.OW, l.OB, l.FC1W, l.FC1B, l.FC2W, l.FC2B} {
			wb += 4 * int64(len(x))
		}
	}
	wb += 4 * int64(len(w.LNPostW)+len(w.LNPostB))
	if d.WeightBytes() != wb {
		t.Errorf("weight bytes %d, want %d", d.WeightBytes(), wb)
	}
	enc.SetDevice(d)
	got, gn, err := enc.Forward(feats, T, valid)
	if err != nil {
		t.Fatal(err)
	}
	if gn != n {
		t.Fatalf("%d rows on the device, %d on the CPU", gn, n)
	}
	wc := g4Worst(got, want, enc.Cfg.OutputDim)
	t.Logf("tiny Qwen3-ASR encoder, %d rows: CUDA layers against the CPU worst row cosine %.9f", n, wc)
	if wc < 0.9999 {
		t.Errorf("worst row cosine %.9f, under 0.9999", wc)
	}
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	if _, _, err := enc.Forward(feats, T, valid); err == nil {
		t.Error("a clip on a closed device: no error")
	}
}
