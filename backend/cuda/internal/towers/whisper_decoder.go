//go:build cuda

package towers

import (
	"fmt"
	"math"
	"sync"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"

	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// The Whisper decoder on CUDA (whisper.DecoderDevice): the layer walk of whisper.State.Forward in float32 over the tower base, with the two one-row kernels of
// whisper_decoder.cu. When f16 holds every projection weight and the embedding exactly, and towerOps.loadHalf binds the f16 kernels, they are kept as f16: a step
// computes the same bits from half the memory, and the cross keys and a long prompt run on the tensor cores. Nothing is quantized: it is held to the CPU decoder by its logits' cosine and by the tokens of a whole transcription, not by bits.

// whisper_decoder.cu's shared-memory ceilings (WD_MAX_KEYS, WD_MAX_HD).
const (
	whisperDecMaxKeys    = 1536
	whisperDecMaxHeadDim = 128
)

// whisperDecGEMMRows is the row count from which a projection runs the tower's tiled GEMM instead of one row per block: the cross keys' 1500 rows, and a long prompt.
const whisperDecGEMMRows = 16

type whisperDecLayer struct {
	saLnW, saLnB, caLnW, caLnB, fLnW, fLnB Buffer
	q, k, v, o, cq, ck, cv, co, fc1, fc2   gridProj
	selfK, selfV                           Buffer // [MaxTarget][D]
	crossK, crossV                         Buffer // [MaxSource][D]
}

// WhisperDecoder holds the decoder's weights and one request's caches on the device. Begin starts the next request in the same buffers.
type WhisperDecoder struct {
	g            *GridTower
	cfg          whisper.Config
	linear, attn Pipeline
	geluErf      Pipeline
	layers       []whisperDecLayer
	lnW, lnB     Buffer
	head         Buffer // the token embedding, [vocab][D]
	// a step's registers, [MaxTarget] rows each, and one row of logits
	x, h, qr, ctx, f, logits Buffer
	nSrc                     int
	half                     bool // the projections and the head are f16
	mu                       sync.Mutex
}

// NewWhisperDecoder uploads the weights, allocates the caches and runs one request of the largest size a transcription makes, so a card with no room for its
// scratch buffers fails here, where the caller can keep the CPU, and not at the first clip.
func NewWhisperDecoder(dec *whisper.Decoder, ptx PTX) (*WhisperDecoder, error) {
	t, err := whisperDecoderFrom(dec.Weights(), ptx)
	if err != nil {
		return nil, err
	}
	c := t.cfg
	err = t.Begin(make([]float32, c.MaxSource*c.D))
	if err == nil {
		// a conditioned prompt: half the target positions and the task's tokens
		_, err = t.Forward(make([]float32, min(c.MaxTarget/2+4, c.MaxTarget)*c.D), 0, true)
	}
	if err != nil {
		_ = t.Close()
		return nil, err
	}
	t.nSrc = 0
	return t, nil
}

// Placement says how the weights are held and in which precision, for the line serve prints.
func (t *WhisperDecoder) Placement() string {
	if t.half {
		return "weights resident, f16"
	}
	return "weights resident, f32"
}

func whisperDecHalfHolds(w whisper.DecoderWeights) bool {
	for _, l := range w.Layers {
		if !halfExact(l.QW, l.KW, l.VW, l.OW, l.CrossQW, l.CrossKW, l.CrossVW, l.CrossOW, l.FC1W, l.FC2W) {
			return false
		}
	}
	return halfExact(w.Embed)
}

func whisperDecoderFrom(w whisper.DecoderWeights, ptx PTX) (*WhisperDecoder, error) {
	c := w.Cfg
	if len(w.Layers) != c.Layers || len(w.Embed) != c.Vocab*c.D {
		return nil, fmt.Errorf("cuda: Whisper decoder export: %d layers for %d, %d embedding values for %d x %d", len(w.Layers), c.Layers, len(w.Embed), c.Vocab, c.D)
	}
	if hd := c.D / c.Heads; max(c.MaxSource, c.MaxTarget) > whisperDecMaxKeys || hd > whisperDecMaxHeadDim {
		return nil, fmt.Errorf("cuda: Whisper decoder with %d source and %d target positions and head dim %d: the attention kernel holds %d keys and head dim %d",
			c.MaxSource, c.MaxTarget, hd, whisperDecMaxKeys, whisperDecMaxHeadDim)
	}
	g, err := newGridTower(gridSiglip, c.D, c.FFN, c.Heads, 0, float64(w.LayerNormEps), ptx)
	if err != nil {
		return nil, err
	}
	t := &WhisperDecoder{g: g, cfg: c}
	o := g.ops
	if _, err := g.build(func() error {
		for _, l := range []struct {
			ptx   []byte
			names map[string]*Pipeline
		}{{ptx.AudioEncoder, map[string]*Pipeline{"audio_gelu_erf": &t.geluErf}},
			{ptx.WhisperDecoder, map[string]*Pipeline{"whisper_linear": &t.linear, "whisper_attn": &t.attn}}} {
			lib, e := o.dev.CompileLibrary(l.ptx)
			if e != nil {
				return fmt.Errorf("compile the Whisper decoder's kernels: %w", e)
			}
			for name, dst := range l.names {
				if *dst, e = o.dev.NewComputePipeline(lib, name); e != nil {
					return fmt.Errorf("pipeline %s: %w", name, e)
				}
			}
		}
		D := c.D
		buf := func(n int) Buffer { return gpu.NewBufferLenOfOn[float32](o.dev, mem.LineCompanion, n) }
		t.half = whisperDecHalfHolds(w) && o.loadHalf(ptx, w.StoredF16)
		up := o.up
		if t.half {
			up = func(x []float32) Buffer { return gpu.NewBufferOfOn(o.dev, mem.LineCompanion, toHalf(x)) }
		}
		p := func(wt, b []float32, out, in int) gridProj {
			return gridProj{w: up(wt), b: o.up(b), out: out, in: in, half: t.half}
		}
		for _, l := range w.Layers {
			t.layers = append(t.layers, whisperDecLayer{
				saLnW: o.up(l.SelfLNW), saLnB: o.up(l.SelfLNB), caLnW: o.up(l.CrossLNW), caLnB: o.up(l.CrossLNB), fLnW: o.up(l.FinalLNW), fLnB: o.up(l.FinalLNB),
				q: p(l.QW, l.QB, D, D), k: p(l.KW, nil, D, D), v: p(l.VW, l.VB, D, D), o: p(l.OW, l.OB, D, D),
				cq: p(l.CrossQW, l.CrossQB, D, D), ck: p(l.CrossKW, nil, D, D), cv: p(l.CrossVW, l.CrossVB, D, D), co: p(l.CrossOW, l.CrossOB, D, D),
				fc1: p(l.FC1W, l.FC1B, c.FFN, D), fc2: p(l.FC2W, l.FC2B, D, c.FFN),
				selfK: buf(c.MaxTarget * D), selfV: buf(c.MaxTarget * D), crossK: buf(c.MaxSource * D), crossV: buf(c.MaxSource * D),
			})
		}
		t.lnW, t.lnB, t.head = o.up(w.LNW), o.up(w.LNB), up(w.Embed)
		t.x, t.h, t.qr, t.ctx = buf(c.MaxTarget*D), buf(c.MaxTarget*D), buf(c.MaxTarget*D), buf(c.MaxTarget*D)
		t.f, t.logits = buf(c.MaxTarget*c.FFN), buf(c.Vocab)
		return nil
	}); err != nil {
		return nil, err
	}
	return t, nil
}

// rowsLinear is out = a · wᵀ + b over m rows, one block per row and eight outputs.
func (t *WhisperDecoder) rowsLinear(a Buffer, w, b, out Buffer, m, N, K int) {
	bias := ArgNull()
	if b.Len() > 0 {
		bias = Arg(b)
	}
	k := t.linear
	if t.half {
		k = t.g.ops.rowsHalf
	}
	t.g.ops.launch(k, LaunchConfig{GridX: uint32((N + 7) / 8), GridY: uint32(m), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(a), Arg(w), bias, Arg(out), i32(int32(N)), i32(int32(K)))
}

func (t *WhisperDecoder) proj(a Buffer, p *gridProj, out Buffer, m int) {
	if m >= whisperDecGEMMRows {
		t.g.linear(a, p, out, m)
		return
	}
	t.rowsLinear(a, p.w, p.b, out, m, p.out, p.in)
}

// attend is the attention kernel over m query rows and n keys; base is the first row's position for causal self-attention, -1 for no mask.
func (t *WhisperDecoder) attend(q, k, v, out Buffer, m, n, base int) {
	H := t.cfg.Heads
	hd := t.cfg.D / H
	t.g.ops.launch(t.attn, LaunchConfig{GridX: uint32(H), GridY: uint32(m), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(q), Arg(k), Arg(v), Arg(out), i32(int32(H)), i32(int32(hd)), i32(int32(n)), i32(int32(base)), f32v(float32(1/math.Sqrt(float64(hd)))))
}

// Begin is whisper.DecoderDevice: it computes the cross-attention keys and values of enc ([nSrc][D]) and starts at position 0.
func (t *WhisperDecoder) Begin(enc []float32) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	D := t.cfg.D
	n := len(enc) / D
	if len(enc) == 0 || len(enc)%D != 0 || n > t.cfg.MaxSource {
		return fmt.Errorf("cuda: %d encoder values for d_model %d and %d source positions", len(enc), D, t.cfg.MaxSource)
	}
	if err := t.g.ops.do(func() error {
		defer t.g.ops.releaseScratch()
		src := t.g.ops.af(len(enc))
		if e := gpu.Upload(src, enc); e != nil {
			return e
		}
		for i := range t.layers {
			l := &t.layers[i]
			t.proj(src, &l.ck, l.crossK, n)
			t.proj(src, &l.cv, l.crossV, n)
		}
		return t.g.ops.finish()
	}); err != nil {
		t.nSrc = 0
		return fmt.Errorf("cuda: Whisper decoder: %w", err)
	}
	t.nSrc = n
	return nil
}

// Forward is whisper.DecoderDevice: x is the embedded tokens [m][D] at positions pos.., and the result the logits of the last row, or of every row when all is set.
func (t *WhisperDecoder) Forward(x []float32, pos int, all bool) ([]float32, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	D, V := t.cfg.D, t.cfg.Vocab
	m := len(x) / D
	if m == 0 || len(x)%D != 0 || pos < 0 || pos+m > t.cfg.MaxTarget || t.nSrc == 0 {
		return nil, fmt.Errorf("cuda: Whisper decoder: %d values at position %d of %d, %d source positions", len(x), pos, t.cfg.MaxTarget, t.nSrc)
	}
	var out []float32
	if err := t.g.ops.do(func() error {
		defer t.g.ops.releaseScratch()
		o, eps := t.g.ops, t.g.eps
		if e := gpu.Upload(t.x, x); e != nil {
			return e
		}
		at := pos * D * 4
		for i := range t.layers {
			l := &t.layers[i]
			o.layerNorm(t.x, l.saLnW, l.saLnB, t.h, m, D, eps)
			t.proj(t.h, &l.q, t.qr, m)
			t.proj(t.h, &l.k, l.selfK.At(at), m)
			t.proj(t.h, &l.v, l.selfV.At(at), m)
			t.attend(t.qr, l.selfK, l.selfV, t.ctx, m, pos+m, pos)
			t.proj(t.ctx, &l.o, t.h, m)
			o.addVec(t.x, t.h, m*D)

			o.layerNorm(t.x, l.caLnW, l.caLnB, t.h, m, D, eps)
			t.proj(t.h, &l.cq, t.qr, m)
			t.attend(t.qr, l.crossK, l.crossV, t.ctx, m, t.nSrc, -1)
			t.proj(t.ctx, &l.co, t.h, m)
			o.addVec(t.x, t.h, m*D)

			o.layerNorm(t.x, l.fLnW, l.fLnB, t.h, m, D, eps)
			t.proj(t.h, &l.fc1, t.f, m)
			n := m * t.cfg.FFN
			o.launch(t.geluErf, gpu.Grid1D(n, 256), Arg(t.f), i64(int64(n)))
			t.proj(t.f, &l.fc2, t.h, m)
			o.addVec(t.x, t.h, m*D)
		}
		o.layerNorm(t.x, t.lnW, t.lnB, t.h, m, D, eps)
		rows, res, nOut := t.h.At((m-1)*D*4), t.logits, 1
		if all {
			rows, res, nOut = t.h, o.af(m*V), m
		}
		t.rowsLinear(rows, t.head, Buffer{}, res, nOut, V, D)
		if e := o.finish(); e != nil {
			return e
		}
		out = make([]float32, nOut*V)
		return gpu.Download(res, out)
	}); err != nil {
		return nil, fmt.Errorf("cuda: Whisper decoder: %w", err)
	}
	return out, nil
}

// Close releases the device.
func (t *WhisperDecoder) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.g.Close()
}
