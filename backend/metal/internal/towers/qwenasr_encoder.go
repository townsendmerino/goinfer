//go:build darwin

package towers

import (
	"fmt"

	"github.com/townsendmerino/goinfer/internal/audio"
)

// Qwen3-ASR's encoder layer stack and ln_post on Metal (audio.QwenASRDevice), in float32 from the encoder's export:
// audio.QwenASRProgram through gridVAccel.walkBlock, one attention segment per window, then the LayerNorm. The front end,
// the packing and the projector stay on the host (QwenASREncoder.Tower, Forward).

// QwenASRTower is the layer stack on the device. One clip at a time, under the grid tower's lock; its activations grow to
// the longest clip.
type QwenASRTower struct {
	g           *gridVAccel
	cfg         audio.QwenASRConfig
	lnW, lnB    Buffer
	weightBytes int64
}

// QwenASRTowerBytes is the device memory enc's layer weights and ln_post take in float32.
func QwenASRTowerBytes(enc *audio.QwenASREncoder) int64 {
	w := enc.Weights()
	n := len(w.LNPostW) + len(w.LNPostB)
	for _, l := range w.Layers {
		for _, x := range [][]float32{l.LN1W, l.LN1B, l.LN2W, l.LN2B, l.QW, l.QB, l.KW, l.KB, l.VW, l.VB, l.OW, l.OB, l.FC1W, l.FC1B, l.FC2W, l.FC2B} {
			n += len(x)
		}
	}
	return 4 * int64(n)
}

// NewQwenASRTower uploads every layer's weights and ln_post.
func NewQwenASRTower(enc *audio.QwenASREncoder) (*QwenASRTower, error) {
	w := enc.Weights()
	c := w.Cfg
	if len(w.Layers) != c.Layers || len(w.Layers) == 0 {
		return nil, fmt.Errorf("metal: Qwen3-ASR encoder export: %d layers for %d", len(w.Layers), c.Layers)
	}
	var t *QwenASRTower
	err := allocGuard(func() error {
		g, err := newGridVAccel(gvkAudio, c.DModel, c.FFN, c.Heads, 0, float64(w.LayerNormEps))
		if err != nil {
			return err
		}
		t = &QwenASRTower{g: g, cfg: c}
		up := func(v []float32) Buffer {
			t.weightBytes += 4 * int64(len(v))
			return g.up(v)
		}
		p := func(wt, b []float32, out, in int) gvProj { return gvProj{w: up(wt), b: up(b), out: out, in: in} }
		D, F := c.DModel, c.FFN
		for _, l := range w.Layers {
			g.blocks = append(g.blocks, gvBlock{norm1w: up(l.LN1W), norm1b: up(l.LN1B), norm2w: up(l.LN2W), norm2b: up(l.LN2B),
				q: p(l.QW, l.QB, D, D), k: p(l.KW, l.KB, D, D), v: p(l.VW, l.VB, D, D), proj: p(l.OW, l.OB, D, D),
				fc1: p(l.FC1W, l.FC1B, F, D), fc2: p(l.FC2W, l.FC2B, D, F)})
		}
		t.lnW, t.lnB = up(w.LNPostW), up(w.LNPostB)
		return nil
	})
	if err != nil {
		if t != nil {
			_ = t.Close()
		}
		return nil, err
	}
	return t, nil
}

// WeightBytes is the device memory the layer weights and ln_post hold; the activations add about (8·DModel + FFN)·n
// float32 values for the longest clip's n rows, released after an idle spell when they are large (gridVAccel.armRelease).
func (t *QwenASRTower) WeightBytes() int64 { return t.weightBytes }

// Layers is audio.QwenASRDevice: every layer over h [n][DModel], attention within consecutive windows of window positions,
// then ln_post.
func (t *QwenASRTower) Layers(h []float32, n, window int) (out []float32, err error) {
	g, D := t.g, t.cfg.DModel
	g.mu.Lock()
	defer g.mu.Unlock()
	if n <= 0 || len(h) != n*D || window <= 0 {
		return nil, fmt.Errorf("metal: %d values for %d rows of %d, windows of %d", len(h), n, D, window)
	}
	segs := windowSegs(n, window)
	err = allocGuard(func() error {
		if err := g.grow(n, maxSegment(segs)); err != nil {
			return err
		}
		copy(g.x.Floats()[:n*D], h)
		out, err = g.runBlocks(n, func(int) []int { return segs }, audio.QwenASRProgram(t.cfg), gvEnds{
			back: func(e func() *Encoder, mark func(string)) Buffer {
				mark("norm")
				g.layerNorm(e(), g.x, t.lnW, t.lnB, g.xn, n, g.lnEps)
				return g.xn
			}})
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("metal: Qwen3-ASR encoder: %w", err)
	}
	g.armRelease()
	return out, nil
}

// Close frees the layers' device memory; a Layers after it is an error.
func (t *QwenASRTower) Close() error { return t.g.Close() }

// Uploaded is the bytes the constructor wrote to the device, and onClose runs once when Close has freed them.
func (t *QwenASRTower) Uploaded(onClose func()) int64 {
	t.g.mu.Lock()
	defer t.g.mu.Unlock()
	t.g.onClose = onClose
	return t.g.uploaded
}
