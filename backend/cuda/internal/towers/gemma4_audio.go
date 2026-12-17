//go:build cuda

package towers

import (
	"fmt"
	"math"
	"sync"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/vision"
)

// The Gemma 4 audio tower's conformer blocks on CUDA: internal/audio's Gemma4AudioEncoder blocks in float32, from its
// exported Layers, walking the same program (audio.Gemma4AudioProgram). The GEMMs, RMSNorm, the add and the ClippableLinear
// clamps are the tower base's; gemma4_audio.cu adds SiLU, the scaled residual add, the GLU, the causal depthwise conv, the
// query/key scales and the local attention. The subsampler before the blocks and the projections after them stay on the
// host (Subsample, FinishBlocks). Registered as embeddinggemma2's "cuda" audio accelerator.

// g4aMaxWindow is gemma4_audio.cu's G4A_MAX_WINDOW: the most keys g4a_attn's shared logits hold.
const g4aMaxWindow = 256

type g4aFF struct {
	pre, post Buffer
	up, down  g4Proj
}

type g4aLayer struct {
	ff1, ff2                          g4aFF
	normPreAttn, normPostAttn, out    Buffer
	q, k, v, post, convStart, convEnd g4Proj
	relk, qs, convW                   Buffer
	convPre, convNorm                 Buffer
}

// G4ATower is the audio blocks on CUDA. One clip at a time (mu): its activations are per call.
type G4ATower struct {
	mu                                 sync.Mutex
	ops                                *towerOps
	cfg                                audio.Gemma4AudioConfig
	layers                             []g4aLayer
	silu, axpy, glu, dwconv, sqk, attn Pipeline
	weightBytes                        int64
}

// NewG4ATower uploads every block's weights (float32) and loads the tower's kernels.
func NewG4ATower(enc *audio.Gemma4AudioEncoder, ptx PTX) (*G4ATower, error) {
	c := enc.Cfg
	H, nH := c.HiddenSize, c.NumAttentionHeads
	if nH <= 0 || H%nH != 0 || c.Window() < 1 || c.Window() > g4aMaxWindow || c.ConvKernelSize < 1 {
		return nil, fmt.Errorf("cuda: Gemma 4 audio tower: %d heads over hidden %d, a window of %d, a conv kernel of %d: the kernels take "+
			"heads dividing hidden, a window of 1-%d and at least one tap", nH, H, c.Window(), c.ConvKernelSize, g4aMaxWindow)
	}
	if len(enc.Layers) == 0 {
		return nil, fmt.Errorf("cuda: Gemma 4 audio tower has no layers")
	}
	hd := H / nH
	ops, err := newTowerOps(4*H, ptx)
	if err != nil {
		return nil, err
	}
	a := &G4ATower{ops: ops, cfg: c}
	if err := ops.do(func() error {
		lib, e := ops.dev.CompileLibrary(ptx.Gemma4Audio)
		if e != nil {
			return fmt.Errorf("compile gemma4_audio: %w", e)
		}
		for _, b := range []struct {
			name string
			dst  *Pipeline
		}{{"g4a_silu", &a.silu}, {"g4a_axpy", &a.axpy}, {"g4a_glu", &a.glu}, {"g4a_dwconv", &a.dwconv},
			{"g4a_scale_qk", &a.sqk}, {"g4a_attn", &a.attn}} {
			if *b.dst, e = ops.dev.NewComputePipeline(lib, b.name); e != nil {
				return fmt.Errorf("pipeline %s: %w", b.name, e)
			}
		}
		up := func(v []float32) Buffer {
			a.weightBytes += 4 * int64(len(v))
			return ops.up(v)
		}
		proj := func(p audio.Gemma4Proj) g4Proj {
			return g4Proj{w: up(p.W), out: p.Out, in: p.In, inMin: p.InMin, inMax: p.InMax, outMin: p.OutMin, outMax: p.OutMax}
		}
		ff := func(f audio.Gemma4AudioFF) g4aFF {
			return g4aFF{pre: up(f.PreNorm), post: up(f.PostNorm), up: proj(f.Up), down: proj(f.Down)}
		}
		for _, l := range enc.Layers {
			a.layers = append(a.layers, g4aLayer{ff1: ff(l.FF1), ff2: ff(l.FF2), normPreAttn: up(l.NormPreAttn),
				normPostAttn: up(l.NormPostAttn), out: up(l.NormOut), q: proj(l.Q), k: proj(l.K), v: proj(l.V),
				post: proj(l.Post), convStart: proj(l.ConvStart), convEnd: proj(l.ConvEnd), relk: up(l.RelK),
				qs: up(g4aQueryScale(l.PerDimScale, hd)), convW: up(l.ConvW), convPre: up(l.ConvPreNorm), convNorm: up(l.ConvNorm)})
		}
		return ops.finish()
	}); err != nil {
		ops.close()
		return nil, fmt.Errorf("cuda: Gemma 4 audio tower upload: %w", err)
	}
	return a, nil
}

// g4aQueryScale is the query's per-dimension scale as the CPU's attendLocal computes it, in float32: head_dim^-1/2 / ln 2
// times softplus(per_dim_scale).
func g4aQueryScale(pds []float32, hd int) []float32 {
	base := float32(1/math.Ln2) / float32(math.Sqrt(float64(hd)))
	qs := make([]float32, hd)
	for d := range qs {
		qs[d] = base * float32(math.Log1p(math.Exp(float64(pds[d]))))
	}
	return qs
}

// g4aKeyScale is the key's constant scale, ln(1+e) / ln 2, as the CPU's.
var g4aKeyScale = float32(math.Log(1+math.E) / math.Ln2)

func (a *G4ATower) Name() string { return "cuda" }

// WeightBytes is the device memory the block weights hold; a clip's activations add 13·rows·hidden float32 values per call.
func (a *G4ATower) WeightBytes() int64 { return a.weightBytes }

// Close frees the tower's device memory; a Blocks after it is an error.
func (a *G4ATower) Close() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.ops.close()
	a.layers = nil
	return nil
}

// g4aRegs are one call's activations: x is the residual stream, mid [rows, 4·hidden], wide [rows, 2·hidden], cp the
// ClippableLinear input copy [rows, 4·hidden], the rest [rows, hidden].
type g4aRegs struct {
	x, xn, q, k, v, ctx, mid, wide, cp Buffer
}

func (r *g4aRegs) reg(n vision.TowerReg) (Buffer, error) {
	switch n {
	case vision.TowerX:
		return r.x, nil
	case vision.TowerXN:
		return r.xn, nil
	case vision.TowerQ:
		return r.q, nil
	case vision.TowerK:
		return r.k, nil
	case vision.TowerV:
		return r.v, nil
	case vision.TowerCtx:
		return r.ctx, nil
	case vision.TowerMid:
		return r.mid, nil
	case vision.TowerWide:
		return r.wide, nil
	}
	return Buffer{}, fmt.Errorf("register %d unknown", n)
}

// Blocks runs every conformer block over h [n, hidden] (embeddinggemma2.AudioAccelerator) and returns the last block's
// output; h is not modified.
func (a *G4ATower) Blocks(h []float32, n int) ([]float32, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	H := a.cfg.HiddenSize
	if n <= 0 || len(h) != n*H {
		return nil, fmt.Errorf("cuda: %d values for %d rows of %d", len(h), n, H)
	}
	if a.layers == nil {
		return nil, fmt.Errorf("cuda: the Gemma 4 audio tower is closed")
	}
	var out []float32
	err := a.ops.do(func() error {
		defer a.ops.releaseScratch()
		af := a.ops.af
		r := &g4aRegs{x: af(n * H), xn: af(n * H), q: af(n * H), k: af(n * H), v: af(n * H), ctx: af(n * H),
			mid: af(n * 4 * H), wide: af(n * 2 * H), cp: af(n * 4 * H)}
		if e := gpu.Upload(r.x, h); e != nil {
			return e
		}
		prog := audio.Gemma4AudioProgram(a.cfg)
		for li := range a.layers {
			if e := a.walkBlock(prog, &a.layers[li], r, n); e != nil {
				return fmt.Errorf("block %d: %w", li, e)
			}
		}
		if e := a.ops.finish(); e != nil {
			return e
		}
		out = make([]float32, n*H)
		return gpu.Download(r.x, out)
	})
	if err != nil {
		return nil, fmt.Errorf("cuda: Gemma 4 audio tower: %w", err)
	}
	return out, nil
}

// proj is one ClippableLinear over rows of x into out, as G4Tower.proj.
func (a *G4ATower) proj(x Buffer, p *g4Proj, out, cp Buffer, rows int) {
	in := x
	if finite32(p.inMin) || finite32(p.inMax) {
		a.ops.clampCopyTo(x, cp, rows*p.in, p.inMin, p.inMax)
		in = cp
	}
	a.ops.gemm(in, p.w, out, rows, p.out, p.in)
	if finite32(p.outMin) || finite32(p.outMax) {
		a.ops.clampInPlace(out, rows*p.out, p.outMin, p.outMax)
	}
}

// walkBlock queues one block's program over n rows: a norm through towerOps.rms at the op's epsilon, a linear through proj
// with its clamps, SiLU, the GLU and the depthwise conv through their gemma4_audio.cu kernels, local attention as g4a_scale_qk
// then g4a_attn, the scaled add through g4a_axpy and the add through addVec. An op whose registers do not fit its kind
// (vision.TowerOp.CheckRegs), whose weight the layer lacks or does not fit its registers (CheckShape), or that does not fit
// this tower (an RMSNorm only, a window of 1 to g4aMaxWindow keys within the relative keys and a positive softcap, a depthwise
// kernel of at least one tap) is an
// error before it is queued.
func (a *G4ATower) walkBlock(prog vision.TowerBlock, ly *g4aLayer, r *g4aRegs, n int) error {
	c, o := a.cfg, a.ops
	H, nH := c.HiddenSize, c.NumAttentionHeads
	hd, I := H/nH, 4*H
	nh := int64(n * H)
	for i, op := range prog {
		if err := op.CheckRegs(); err != nil {
			return fmt.Errorf("op %d: %w", i, err)
		}
		var in, out Buffer
		var err error
		if op.ReadsIn() {
			if in, err = r.reg(op.In); err != nil {
				return fmt.Errorf("op %d (%s): %w", i, op.Kind, err)
			}
		}
		if out, err = r.reg(op.Out); err != nil {
			return fmt.Errorf("op %d (%s): %w", i, op.Kind, err)
		}
		switch op.Kind {
		case vision.TowerNorm:
			w, ok := ly.towerNorm(op.W)
			if !ok || op.Form != vision.TowerRMSNorm {
				return fmt.Errorf("op %d: norm of weight %d, form %d", i, op.W, op.Form)
			}
			o.rms(in, w, out, n, H, float32(op.Eps))
		case vision.TowerLinear:
			p, ok := ly.towerProj(op.W)
			if !ok {
				return fmt.Errorf("op %d: linear of weight %d", i, op.W)
			}
			if err := op.CheckShape(p.out, p.in, H, I); err != nil {
				return fmt.Errorf("op %d: %w", i, err)
			}
			a.proj(in, p, out, r.cp, n)
		case vision.TowerSiLU:
			m := n * vision.TowerRegWidth(op.Out, H, I)
			o.cls(clsElem)
			o.launch(a.silu, gpu.Grid1D(m, 256), Arg(out), i64(int64(m)))
		case vision.TowerGLU:
			o.cls(clsElem)
			o.launch(a.glu, gpu.Grid1D(int(nh), 256), Arg(in), Arg(out), i32(int32(H)), i64(nh))
		case vision.TowerDWConv:
			if c.ConvKernelSize < 1 {
				return fmt.Errorf("op %d: a depthwise kernel of %d taps", i, c.ConvKernelSize)
			}
			o.cls(clsElem)
			o.launch(a.dwconv, gpu.Grid1D(int(nh), 256), Arg(in), Arg(ly.convW), Arg(out), i32(int32(H)), i32(int32(c.ConvKernelSize)), i64(nh))
		case vision.TowerLocalAttention:
			if op.Window < 1 || op.Window > g4aMaxWindow || op.Window > c.Window() || op.Scale <= 0 {
				return fmt.Errorf("op %d: local attention over %d keys at softcap %g; the kernel takes 1-%d keys, the relative keys "+
					"cover %d", i, op.Window, op.Scale, g4aMaxWindow, c.Window())
			}
			o.cls(clsElem)
			o.launch(a.sqk, gpu.Grid1D(int(nh), 256), Arg(r.q), Arg(r.k), Arg(ly.qs), f32v(g4aKeyScale), i32(int32(hd)), i64(nh))
			o.cls(clsAttn)
			o.launch(a.attn, LaunchConfig{GridX: uint32(n * nH), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
				Arg(r.q), Arg(r.k), Arg(r.v), Arg(ly.relk), Arg(out), i32(int32(H)), i32(int32(nH)), i32(int32(op.Window)), f32v(float32(op.Scale)))
		case vision.TowerAddScaled:
			o.cls(clsElem)
			o.launch(a.axpy, gpu.Grid1D(int(nh), 256), Arg(out), Arg(in), i64(nh), f32v(float32(op.Scale)))
		case vision.TowerAdd:
			o.addVec(out, in, n*H)
		default:
			return fmt.Errorf("op %d: kind %s not implemented on the CUDA Gemma 4 audio tower", i, op.Kind)
		}
	}
	return nil
}

func (ly *g4aLayer) towerNorm(w vision.TowerWeight) (Buffer, bool) {
	switch w {
	case vision.TowerNormFF1Pre:
		return ly.ff1.pre, true
	case vision.TowerNormFF1Post:
		return ly.ff1.post, true
	case vision.TowerNormFF2Pre:
		return ly.ff2.pre, true
	case vision.TowerNormFF2Post:
		return ly.ff2.post, true
	case vision.TowerNorm1:
		return ly.normPreAttn, true
	case vision.TowerNormPostAttn:
		return ly.normPostAttn, true
	case vision.TowerNormConvPre:
		return ly.convPre, true
	case vision.TowerNormConv:
		return ly.convNorm, true
	case vision.TowerNormOut:
		return ly.out, true
	}
	return Buffer{}, false
}

func (ly *g4aLayer) towerProj(w vision.TowerWeight) (*g4Proj, bool) {
	switch w {
	case vision.TowerWFF1Up:
		return &ly.ff1.up, true
	case vision.TowerWFF1Down:
		return &ly.ff1.down, true
	case vision.TowerWFF2Up:
		return &ly.ff2.up, true
	case vision.TowerWFF2Down:
		return &ly.ff2.down, true
	case vision.TowerWQ:
		return &ly.q, true
	case vision.TowerWK:
		return &ly.k, true
	case vision.TowerWV:
		return &ly.v, true
	case vision.TowerWO:
		return &ly.post, true
	case vision.TowerWConvStart:
		return &ly.convStart, true
	case vision.TowerWConvEnd:
		return &ly.convEnd, true
	}
	return nil, false
}
