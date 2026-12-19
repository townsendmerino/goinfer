//go:build darwin

package towers

import (
	"fmt"
	"math"
	"slices"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/kernels"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// The Whisper decoder on Metal (whisper.DecoderDevice): the layer walk of whisper.State.Forward in float32 over the grid
// towers' operations, with the two one-row kernels of kernels.WhisperDecoderMSL. Nothing is quantized or rounded to f16: it
// is held to the CPU decoder by its logits and by the tokens of whole transcriptions, not by bits.

// The attention kernel's threadgroup-memory ceilings (WD_MAX_KEYS, WD_MAX_HD).
const (
	whisperDecMaxKeys    = 1536
	whisperDecMaxHeadDim = 128
)

// whisperDecGEMMRows is the row count from which a projection runs the towers' tiled GEMM instead of one row per
// threadgroup: the cross keys' 1500 rows, and a long prompt.
const whisperDecGEMMRows = 16

type whisperDecLayer struct {
	saLnW, saLnB, caLnW, caLnB, fLnW, fLnB Buffer
	q, k, v, o, cq, ck, cv, co, fc1, fc2   gvProj
	selfK, selfV                           Buffer // [MaxTarget][D]
	crossK, crossV                         Buffer // [MaxSource][D]
}

// whisperDecDefect is a planted defect; zero in production.
type whisperDecDefect struct {
	noCausal   bool // self-attention sees the rows after its own
	dropSource bool // cross-attention misses the last source position
	noScale    bool
}

// WhisperDecoder holds the decoder's weights and one request's caches on the device, under the grid tower's lock. Begin
// starts the next request in the same buffers.
type WhisperDecoder struct {
	g             *gridVAccel
	cfg           whisper.Config
	linear, attn  Pipeline
	layers        []whisperDecLayer
	lnW, lnB      Buffer
	head          gvProj // the token embedding, [vocab][D]
	src           Buffer // the encoder's hidden state, [MaxSource][D]
	x, h, qr, ctx Buffer // a step's registers, [MaxTarget] rows each
	f, logits     Buffer // [MaxTarget][FFN]; one row of logits
	nSrc          int    // the request's source positions; 0 before Begin
	planted       whisperDecDefect
}

// WhisperDecoderBytes is the device memory NewWhisperDecoder takes for dec: the float32 weights, the caches and the registers.
func WhisperDecoderBytes(dec *whisper.Decoder) int64 {
	w := dec.Weights()
	c := w.Cfg
	n := len(w.Embed) + len(w.LNW) + len(w.LNB)
	for _, l := range w.Layers {
		for _, x := range [][]float32{l.SelfLNW, l.SelfLNB, l.CrossLNW, l.CrossLNB, l.FinalLNW, l.FinalLNB, l.QW, l.QB, l.KW, l.VW, l.VB, l.OW, l.OB,
			l.CrossQW, l.CrossQB, l.CrossKW, l.CrossVW, l.CrossVB, l.CrossOW, l.CrossOB, l.FC1W, l.FC1B, l.FC2W, l.FC2B} {
			n += len(x)
		}
		n += 2 * (c.MaxTarget + c.MaxSource) * c.D
	}
	n += c.MaxSource*c.D + c.MaxTarget*(4*c.D+c.FFN) + c.Vocab
	return 4 * int64(n)
}

// NewWhisperDecoder uploads the weights and allocates the caches and registers, so a device that cannot hold the decoder
// declines here, where the caller can keep the CPU, and not at the first clip.
func NewWhisperDecoder(dec *whisper.Decoder) (*WhisperDecoder, error) {
	w := dec.Weights()
	c := w.Cfg
	if len(w.Layers) != c.Layers || len(w.Embed) != c.Vocab*c.D {
		return nil, fmt.Errorf("metal: Whisper decoder export: %d layers for %d, %d embedding values for %d x %d", len(w.Layers), c.Layers, len(w.Embed), c.Vocab, c.D)
	}
	if hd := c.D / c.Heads; max(c.MaxSource, c.MaxTarget) > whisperDecMaxKeys || hd > whisperDecMaxHeadDim {
		return nil, fmt.Errorf("metal: Whisper decoder with %d source and %d target positions and head dim %d: the attention kernel holds %d keys and head dim %d",
			c.MaxSource, c.MaxTarget, hd, whisperDecMaxKeys, whisperDecMaxHeadDim)
	}
	var t *WhisperDecoder
	err := allocGuard(func() error {
		g, err := newGridVAccel(gvkAudio, c.D, c.FFN, c.Heads, 0, float64(w.LayerNormEps))
		if err != nil {
			return err
		}
		t = &WhisperDecoder{g: g, cfg: c}
		lib, err := g.d.CompileLibraryPrecise(kernels.WhisperDecoderMSL, gpu.MSL3_1)
		if err != nil {
			return fmt.Errorf("metal: compile the Whisper decoder's kernels: %w", err)
		}
		if t.linear, err = g.d.NewComputePipeline(lib, "whisper_linear"); err != nil {
			return err
		}
		if t.attn, err = g.d.NewComputePipeline(lib, "whisper_attn"); err != nil {
			return err
		}
		D, F := c.D, c.FFN
		buf := func(n int) Buffer { return g.d.NewBufferLenOn(mem.LineCompanion, n) }
		p := func(wt, b []float32, out, in int) gvProj { return gvProj{w: g.up(wt), b: g.up(b), out: out, in: in} }
		for _, l := range w.Layers {
			t.layers = append(t.layers, whisperDecLayer{
				saLnW: g.up(l.SelfLNW), saLnB: g.up(l.SelfLNB), caLnW: g.up(l.CrossLNW), caLnB: g.up(l.CrossLNB), fLnW: g.up(l.FinalLNW), fLnB: g.up(l.FinalLNB),
				q: p(l.QW, l.QB, D, D), k: p(l.KW, nil, D, D), v: p(l.VW, l.VB, D, D), o: p(l.OW, l.OB, D, D),
				cq: p(l.CrossQW, l.CrossQB, D, D), ck: p(l.CrossKW, nil, D, D), cv: p(l.CrossVW, l.CrossVB, D, D), co: p(l.CrossOW, l.CrossOB, D, D),
				fc1: p(l.FC1W, l.FC1B, F, D), fc2: p(l.FC2W, l.FC2B, D, F),
				selfK: buf(c.MaxTarget * D), selfV: buf(c.MaxTarget * D), crossK: buf(c.MaxSource * D), crossV: buf(c.MaxSource * D),
			})
		}
		t.lnW, t.lnB, t.head = g.up(w.LNW), g.up(w.LNB), p(w.Embed, nil, c.Vocab, D)
		t.src = buf(c.MaxSource * D)
		t.x, t.h, t.qr, t.ctx = buf(c.MaxTarget*D), buf(c.MaxTarget*D), buf(c.MaxTarget*D), buf(c.MaxTarget*D)
		t.f, t.logits = buf(c.MaxTarget*F), buf(c.Vocab)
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

// Placement says how the weights are held, for the line serve prints.
func (t *WhisperDecoder) Placement() string { return "weights resident" }

// rowsLinear queues out = a x W transposed (+ bias) over m rows, one threadgroup per row and eight outputs.
func (t *WhisperDecoder) rowsLinear(e *Encoder, a Buffer, p *gvProj, out Buffer, m int) {
	g := t.g
	b, hasBias := p.b, uint32(1)
	if b == (Buffer{}) {
		b, hasBias = p.w, 0 // bound but never read
	}
	e.Dispatch2D(t.linear, (p.out+7)/8, m, 256, 1, a, p.w, b, out, g.u32(uint32(p.out)), g.u32(uint32(p.in)), g.u32(hasBias))
}

func (t *WhisperDecoder) proj(e *Encoder, a Buffer, p *gvProj, out Buffer, m int) {
	if m >= whisperDecGEMMRows {
		t.g.linear(e, a, p, out, m)
		return
	}
	t.rowsLinear(e, a, p, out, m)
}

// attend queues the attention kernel over m query rows and n keys; base is the first row's position for causal
// self-attention, -1 for no mask.
func (t *WhisperDecoder) attend(e *Encoder, q, k, v, out Buffer, m, n, base int) {
	g, H := t.g, t.cfg.Heads
	hd := t.cfg.D / H
	scale := float32(1 / math.Sqrt(float64(hd)))
	if t.planted.noScale {
		scale = 1
	}
	e.Dispatch2D(t.attn, H, m, 256, 1, q, k, v, out, g.u32(uint32(H)), g.u32(uint32(hd)), g.u32(uint32(n)), g.u32(uint32(int32(base))), g.f32(scale))
}

// submit runs queue's dispatches in one command buffer and waits for it.
func (t *WhisperDecoder) submit(queue func(e *Encoder)) error {
	t.g.slot = 0
	e := t.g.eg2Ops.q.Begin()
	queue(e)
	e.End()
	return e.Err()
}

// Begin is whisper.DecoderDevice: it computes the cross-attention keys and values of enc ([nSrc][D]) and starts at position 0.
func (t *WhisperDecoder) Begin(enc []float32) error {
	t.g.mu.Lock()
	defer t.g.mu.Unlock()
	t.nSrc = 0
	if err := t.g.open(); err != nil {
		return err
	}
	D := t.cfg.D
	n := len(enc) / D
	if len(enc) == 0 || len(enc)%D != 0 || n > t.cfg.MaxSource {
		return fmt.Errorf("metal: %d encoder values for d_model %d and %d source positions", len(enc), D, t.cfg.MaxSource)
	}
	copy(t.src.Floats()[:len(enc)], enc)
	if err := t.submit(func(e *Encoder) {
		for i := range t.layers {
			l := &t.layers[i]
			t.proj(e, t.src, &l.ck, l.crossK, n)
			t.proj(e, t.src, &l.cv, l.crossV, n)
		}
	}); err != nil {
		return fmt.Errorf("metal: Whisper decoder: %w", err)
	}
	t.nSrc = n
	return nil
}

// Forward is whisper.DecoderDevice: x is the embedded tokens [m][D] at positions pos.., and the result the logits of the
// last row, or of every row when all is set.
func (t *WhisperDecoder) Forward(x []float32, pos int, all bool) (out []float32, err error) {
	g := t.g
	g.mu.Lock()
	defer g.mu.Unlock()
	if err := g.open(); err != nil {
		return nil, err
	}
	D, V := t.cfg.D, t.cfg.Vocab
	m := len(x) / D
	if m == 0 || len(x)%D != 0 || pos < 0 || pos+m > t.cfg.MaxTarget || t.nSrc == 0 {
		return nil, fmt.Errorf("metal: Whisper decoder: %d values at position %d of %d, %d source positions", len(x), pos, t.cfg.MaxTarget, t.nSrc)
	}
	err = allocGuard(func() error {
		rows, res, nOut := t.h.At((m-1)*D*4), t.logits, 1
		if all && m > 1 {
			every := g.d.NewBufferLenOn(mem.LineCompanion, m*V)
			defer g.release(&every)
			rows, res, nOut = t.h, every, m
		}
		copy(t.x.Floats()[:len(x)], x)
		if err := t.submit(func(e *Encoder) { t.step(e, m, pos); t.rowsLinear(e, rows, &t.head, res, nOut) }); err != nil {
			return err
		}
		out = slices.Clone(res.Floats()[:nOut*V])
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("metal: Whisper decoder: %w", err)
	}
	return out, nil
}

// step queues the layers over the m rows in t.x at positions pos.., and the final LayerNorm into t.h.
func (t *WhisperDecoder) step(e *Encoder, m, pos int) {
	g, D := t.g, t.cfg.D
	at, eps := pos*D*4, g.lnEps
	add := func() { e.Dispatch(g.p.add, m*D, 256, t.x, t.h, g.u32(uint32(m*D))) }
	base, keys, nSrc := pos, pos+m, t.nSrc
	if t.planted.noCausal {
		base = -1
	}
	if t.planted.dropSource {
		nSrc--
	}
	for i := range t.layers {
		l := &t.layers[i]
		g.layerNorm(e, t.x, l.saLnW, l.saLnB, t.h, m, eps)
		t.proj(e, t.h, &l.q, t.qr, m)
		t.proj(e, t.h, &l.k, l.selfK.At(at), m)
		t.proj(e, t.h, &l.v, l.selfV.At(at), m)
		t.attend(e, t.qr, l.selfK, l.selfV, t.ctx, m, keys, base)
		t.proj(e, t.ctx, &l.o, t.h, m)
		add()

		g.layerNorm(e, t.x, l.caLnW, l.caLnB, t.h, m, eps)
		t.proj(e, t.h, &l.cq, t.qr, m)
		t.attend(e, t.qr, l.crossK, l.crossV, t.ctx, m, nSrc, -1)
		t.proj(e, t.ctx, &l.co, t.h, m)
		add()

		g.layerNorm(e, t.x, l.fLnW, l.fLnB, t.h, m, eps)
		t.proj(e, t.h, &l.fc1, t.f, m)
		g.geluErf(e, t.f, m*t.cfg.FFN)
		t.proj(e, t.f, &l.fc2, t.h, m)
		add()
	}
	g.layerNorm(e, t.x, t.lnW, t.lnB, t.h, m, eps)
}

// Close frees the decoder's device memory; a Begin or Forward after it is an error.
func (t *WhisperDecoder) Close() error { return t.g.Close() }

// Uploaded is the bytes the constructor wrote to the device, and onClose runs once when Close has freed them.
func (t *WhisperDecoder) Uploaded(onClose func()) int64 {
	t.g.mu.Lock()
	defer t.g.mu.Unlock()
	t.g.onClose = onClose
	return t.g.uploaded
}
