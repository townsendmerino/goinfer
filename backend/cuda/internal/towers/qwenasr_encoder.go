//go:build cuda

package towers

import (
	"fmt"
	"sync"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/audio"
)

// Qwen3-ASR's encoder layer stack and ln_post on CUDA (audio.QwenASRDevice), in float32 from the encoder's export: the program
// audio.QwenASRProgram walked by the grid towers' walker (LayerNorm, biased GEMMs, attention per window segment), with the exact
// GELU of audio_encoder.cu. The front end, the packing and the projector stay on the host (QwenASREncoder.Tower, Forward).
// Nothing is quantized: the result is held to the CPU encoder by cosine, not by bits.

// QwenASRTower is the layer stack on the device. One clip at a time (mu): its activations are per call.
type QwenASRTower struct {
	mu          sync.Mutex
	g           *GridTower
	cfg         audio.QwenASRConfig
	layers      []gridBlock
	lnW, lnB    Buffer
	geluErf     Pipeline
	weightBytes int64
}

// NewQwenASRTower uploads every layer's weights and ln_post.
func NewQwenASRTower(enc *audio.QwenASREncoder, ptx PTX) (*QwenASRTower, error) {
	w := enc.Weights()
	c := w.Cfg
	if len(w.Layers) != c.Layers || len(w.Layers) == 0 {
		return nil, fmt.Errorf("cuda: Qwen3-ASR encoder export: %d layers for %d", len(w.Layers), c.Layers)
	}
	g, err := newGridTower(gridSiglip, c.DModel, c.FFN, c.Heads, 0, float64(w.LayerNormEps), ptx)
	if err != nil {
		return nil, err
	}
	t := &QwenASRTower{g: g, cfg: c}
	o := g.ops
	if _, err := g.build(func() error {
		lib, e := o.dev.CompileLibrary(ptx.AudioEncoder)
		if e != nil {
			return fmt.Errorf("compile audio_encoder: %w", e)
		}
		if t.geluErf, e = o.dev.NewComputePipeline(lib, "audio_gelu_erf"); e != nil {
			return e
		}
		up := func(v []float32) Buffer {
			t.weightBytes += 4 * int64(len(v))
			return o.up(v)
		}
		p := func(wt, b []float32, out, in int) gridProj { return gridProj{w: up(wt), b: up(b), out: out, in: in} }
		D, F := c.DModel, c.FFN
		for _, l := range w.Layers {
			t.layers = append(t.layers, gridBlock{norm1w: up(l.LN1W), norm1b: up(l.LN1B), norm2w: up(l.LN2W), norm2b: up(l.LN2B),
				q: p(l.QW, l.QB, D, D), k: p(l.KW, l.KB, D, D), v: p(l.VW, l.VB, D, D), proj: p(l.OW, l.OB, D, D),
				fc1: p(l.FC1W, l.FC1B, F, D), fc2: p(l.FC2W, l.FC2B, D, F)})
		}
		t.lnW, t.lnB = up(w.LNPostW), up(w.LNPostB)
		return nil
	}); err != nil {
		return nil, err
	}
	return t, nil
}

// WeightBytes is the device memory the layer weights and ln_post hold; a clip's activations add (7·DModel + FFN)·n float32
// values per call.
func (t *QwenASRTower) WeightBytes() int64 { return t.weightBytes }

func (t *QwenASRTower) gelu(x Buffer, n int) {
	t.g.ops.launch(t.geluErf, gpu.Grid1D(n, 256), Arg(x), i64(int64(n)))
}

// Layers is audio.QwenASRDevice: every layer over h [n][DModel], attention within consecutive windows of window positions, then
// ln_post.
func (t *QwenASRTower) Layers(h []float32, n, window int) ([]float32, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	D, F := t.cfg.DModel, t.cfg.FFN
	if n <= 0 || len(h) != n*D || window <= 0 {
		return nil, fmt.Errorf("cuda: %d values for %d rows of %d, windows of %d", len(h), n, D, window)
	}
	if t.layers == nil {
		return nil, fmt.Errorf("cuda: the Qwen3-ASR encoder is closed")
	}
	segs := []int{0}
	for lo := window; lo < n; lo += window {
		segs = append(segs, lo)
	}
	segs = append(segs, n)
	var out []float32
	err := t.g.ops.do(func() error {
		o, a := t.g.ops, t.g
		defer o.releaseScratch()
		x, xn := o.af(n*D), o.af(n*D)
		regs := &towerRegs{x: x, xn: xn, q: o.af(n * D), k: o.af(n * D), v: o.af(n * D), ctx: o.af(n * D), tmp: o.af(n * D), mid: o.af(n * F)}
		if e := gpu.Upload(x, h); e != nil {
			return e
		}
		env := &towerWalkEnv{geluErf: t.gelu, segs: segs}
		prog := audio.QwenASRProgram(t.cfg)
		for li := range t.layers {
			if e := a.walkBlock(prog, &t.layers[li], regs, n, env); e != nil {
				return fmt.Errorf("layer %d: %w", li, e)
			}
		}
		o.layerNorm(x, t.lnW, t.lnB, xn, n, D, a.eps)
		if e := o.finish(); e != nil {
			return e
		}
		out = make([]float32, n*D)
		return gpu.Download(xn, out)
	})
	if err != nil {
		return nil, fmt.Errorf("cuda: Qwen3-ASR encoder: %w", err)
	}
	return out, nil
}

// Close releases the device; Layers after it is an error.
func (t *QwenASRTower) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.layers = nil
	return t.g.Close()
}
