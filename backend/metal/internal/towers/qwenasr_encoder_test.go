//go:build darwin

package towers

import (
	"math/rand"
	"testing"

	"github.com/townsendmerino/goinfer/internal/audio"
)

// TestQwenASRTower_matchesCPUAndDefectsAreRed holds the Metal layer stack, between the host's front end and projector, to the
// CPU encoder at worst row cosine 0.9999 on the committed tiny random encoder (testdata/qwen3asr-tiny), on a clip of two full
// chunks and a partial one so the windows and the packing both bind. Planted in the device's layers, an unscaled attention,
// one window over the whole clip and a dropped ln_post each read under the bar. It also checks the weight bytes against the
// float32 sum of the export, and that a clip on a closed device is an error.
func TestQwenASRTower_matchesCPUAndDefectsAreRed(t *testing.T) {
	enc, err := audio.LoadQwenASREncoder("../../../../testdata/qwen3asr-tiny")
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	const T, valid, bar = 300, 250, 0.9999
	rng := rand.New(rand.NewSource(7))
	feats := make([]float32, enc.Cfg.MelBins*T)
	for i := range feats {
		feats[i] = float32(rng.NormFloat64())
	}
	want, n, err := enc.Forward(feats, T, valid)
	if err != nil {
		t.Fatal(err)
	}
	d, err := NewQwenASRTower(enc)
	if err != nil {
		t.Fatal(err)
	}
	w := enc.Weights()
	wb := 4 * int64(len(w.LNPostW)+len(w.LNPostB))
	for _, l := range w.Layers {
		for _, x := range [][]float32{l.LN1W, l.LN1B, l.LN2W, l.LN2B, l.QW, l.QB, l.KW, l.KB, l.VW, l.VB, l.OW, l.OB, l.FC1W, l.FC1B, l.FC2W, l.FC2B} {
			wb += 4 * int64(len(x))
		}
	}
	if d.WeightBytes() != wb {
		t.Errorf("weight bytes %d, want %d", d.WeightBytes(), wb)
	}
	run := func(dev audio.QwenASRDevice) float64 {
		t.Helper()
		enc.SetDevice(dev)
		defer enc.SetDevice(nil)
		got, gn, err := enc.Forward(feats, T, valid)
		if err != nil {
			t.Fatal(err)
		}
		if gn != n {
			t.Fatalf("%d rows on the device, %d on the CPU", gn, n)
		}
		return gvWorst(t, got, want, enc.Cfg.OutputDim)
	}
	c := run(d)
	t.Logf("tiny Qwen3-ASR encoder, %d rows: worst row cosine %.9f", n, c)
	if c < bar {
		t.Errorf("worst row cosine %.9f, under %v", c, bar)
	}
	ones, zeros := make([]float32, enc.Cfg.DModel), make([]float32, enc.Cfg.DModel)
	for i := range ones {
		ones[i] = 1
	}
	for _, p := range []struct {
		name string
		dev  func() audio.QwenASRDevice
	}{
		{"attention unscaled", func() audio.QwenASRDevice { d.g.planted.noScale = true; return d }},
		{"one window", func() audio.QwenASRDevice { return oneWindow{d} }},
		{"ln_post without its weights", func() audio.QwenASRDevice {
			return &QwenASRTower{g: d.g, cfg: d.cfg, lnW: d.g.up(ones), lnB: d.g.up(zeros)}
		}},
	} {
		c := run(p.dev())
		d.g.planted = gvDefect{}
		t.Logf("%s: worst row cosine %.6f", p.name, c)
		if c >= bar {
			t.Errorf("%s stayed green: %.9f", p.name, c)
		}
	}
	if c := run(d); c < bar {
		t.Errorf("after the defects: worst row cosine %.9f", c)
	}
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	enc.SetDevice(d)
	if _, _, err := enc.Forward(feats, T, valid); err == nil {
		t.Error("a clip on a closed device: no error")
	}
}

// oneWindow is the planted defect that ignores the attention windows.
type oneWindow struct{ *QwenASRTower }

func (o oneWindow) Layers(h []float32, n, _ int) ([]float32, error) {
	return o.QwenASRTower.Layers(h, n, n)
}
