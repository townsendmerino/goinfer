//go:build gpu

//lint:file-ignore SA1019 Release is Close's deprecated alias, called here as before; it is deprecated for new code only.

package kernels

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// Planted defect bits for Inkling2Runner.PlantDefect (0 in production; set only by parity tests).
const (
	Inkling2PlantSkipDepthMix uint32 = 1 << iota
	Inkling2PlantSkipRelBias
	Inkling2PlantSkipConv
)

// Inkling2PhysLayer holds one physical Inkling 2 layer's uploaded device weights. Looped visits share
// the same physical layer.
type Inkling2PhysLayer struct {
	SWA     bool
	AttnNQ  int
	HasCtrl bool

	QProj, KProj, VProj, OProj, GProj DecodeWeight
	SinkProj, Rel                     DecodeWeight
	KConvProj, VConvProj              DecodeWeight // non-nil only when !SWA

	PreAttnNorm, PreMLPNorm *wgpu.Buffer
	KInpNorm, VInpNorm      *wgpu.Buffer // non-nil only when !SWA
	QClip, RelClip, RelBias *wgpu.Buffer
	KConv, VConv            *wgpu.Buffer
	AttnConv, FFConv        *wgpu.Buffer
	AttnResQuery            *wgpu.Buffer // nil on layer 0
	FFNResQuery             *wgpu.Buffer
	MsgQuery                *wgpu.Buffer // non-nil when HasCtrl
	CtrlDown                [4]*wgpu.Buffer
	CtrlGain                [4]*wgpu.Buffer
	CtrlForget              [4]*wgpu.Buffer

	// RouterF32 is populated when the router matrix is stored in f32 (exact matvec); otherwise RouterQ is used.
	RouterF32     *wgpu.Buffer
	RouterQ       DecodeWeight
	RouterBias    *wgpu.Buffer // always bound; zeros when !HasRouterBias
	HasRouterBias bool

	ExpGate *ResidentStackedW8A8
	ExpUp   *ResidentStackedW8A8
	ExpDown *ResidentStackedW8A8
}

// Inkling2Visit holds one visit's schedule, physical layer index, persistent KV cache, and rolling
// short-convolution windows.
type Inkling2Visit struct {
	Phys          int
	Pass          int
	SWA           bool
	Boundary      bool
	SavePrelude   bool
	LoadPrelude   bool
	BankCopyFrom  int
	BankCopyCount int
	NBank         int
	AttnNormIdx   int
	AttnMixStates int
	FFNNormIdx    int
	FFNMixStates  int

	// Persistent per-visit device state.
	Win     *wgpu.Buffer // [(convK-1)*(2*kvDim + 2*H)] f32 (mem.LineState)
	KCache  *wgpu.Buffer // f32 / f16-packed / i8-packed (mem.LineKV)
	VCache  *wgpu.Buffer // f32 / f16-packed / i8-packed (mem.LineKV)
	KVScale *wgpu.Buffer // [2 * ctxCap * nKV] f32 when kvI8, else nil (mem.LineKV)
}

// Inkling2Model bundles model-level Inkling 2 geometry, uploaded weights, and per-visit state.
type Inkling2Model struct {
	Hidden, Vocab, LMHeadRows int
	NumHeads, NumKVHeads, HD  int
	DRel, GateRank, ConvK     int
	RelExtent, SlidingWindow  int
	NumExperts, TopK          int
	MoeInter                  int
	MaxStates, MaxBank        int
	FinalNormIdx              int
	FinalMixStates            int
	KVF16, KVI8               bool

	NormEps, AttnScale float32
	QKClip, RelClip    float32
	LogFloor, LogAlpha float32
	SituBeta, SituUp   float32
	RoutedScale        float32

	OutputResQuery *wgpu.Buffer
	FinalNorm      *wgpu.Buffer
	LMHead         DecodeWeight

	Phys   []Inkling2PhysLayer
	Visits []Inkling2Visit
}

type ink2Pipelines struct {
	unitRMS, unitRMSInPlace *wgpu.ComputePipeline
	unitRMSBGL              *wgpu.BindGroupLayout
	unitRMSInPlaceBGL       *wgpu.BindGroupLayout
	rep3                    *wgpu.ComputePipeline
	rep3Layout              *wgpu.BindGroupLayout
	add2                    *wgpu.ComputePipeline
	add2BGL                 *wgpu.BindGroupLayout
	sigmoidGate             *wgpu.ComputePipeline
	sigmoidGateBGL          *wgpu.BindGroupLayout
	depthMix                *wgpu.ComputePipeline
	depthMixBGL             *wgpu.BindGroupLayout
	control                 *wgpu.ComputePipeline
	controlBGL              *wgpu.BindGroupLayout
	rmsQuantOff             *wgpu.ComputePipeline
	rmsQuantOffBGL          *wgpu.BindGroupLayout
	clipScale               *wgpu.ComputePipeline
	clipScaleBGL            *wgpu.BindGroupLayout
	convStep                *wgpu.ComputePipeline
	convStepBGL             *wgpu.BindGroupLayout
	kvStore                 *wgpu.ComputePipeline
	kvStoreBGL              *wgpu.BindGroupLayout
	attend                  *wgpu.ComputePipeline
	attendBGL               *wgpu.BindGroupLayout
	situQuant               *wgpu.ComputePipeline
	situQuantBGL            *wgpu.BindGroupLayout
	routerF32               *wgpu.ComputePipeline
	routerF32BGL            *wgpu.BindGroupLayout
}

// Inkling2Runner executes Inkling 2 per-token decode on WebGPU.
type Inkling2Runner struct {
	c           *Context
	m           Inkling2Model
	ctxCap      int
	pipes       ink2Pipelines
	PlantDefect uint32

	// Persistent per-token scratch buffers (allocated once at build on mem.LineScratch).
	xBuf, states, prelude, bank, msgs *wgpu.Buffer
	in, q, k, v, rel, sinks, dk, dv   *wgpu.Buffer
	ctx, gate, res, ffIn, ffNorm, ff  *wgpu.Buffer
	rLogits, rIdx, rWgt               *wgpu.Buffer
	moeGate, moeUp                    *wgpu.Buffer
	qBuf, sBuf, mqBuf, mScBuf         *wgpu.Buffer
	dummyF32                          *wgpu.Buffer
	logitsBuf, logitsRB               *wgpu.Buffer

	keep []func()
}

func compileInk2Pipe(c *Context, name, src string) (*wgpu.ComputePipeline, *wgpu.BindGroupLayout, error) {
	sh, pl, err := c.compute(name, src)
	if err != nil {
		return nil, nil, err
	}
	_ = sh // tracked on c by c.compute
	return pl, c.bgl(pl), nil
}

// NewInkling2ZeroBuf allocates a zero-initialized storage buffer on the given memory ledger line
// (CopyDst|CopySrc so Reset clears it cleanly) and returns its release closure.
func (c *Context) NewInkling2ZeroBuf(line string, nBytes uint64) (*wgpu.Buffer, func(), error) {
	if nBytes < 16 {
		nBytes = 16
	}
	nBytes = (nBytes + 3) &^ 3
	b, err := c.tryCreateBuffer(line, &wgpu.BufferDescriptor{
		Size:  nBytes,
		Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst | wgpu.BufferUsageCopySrc,
	})
	if err != nil {
		return nil, nil, err
	}
	return b, releaser(b), nil
}

// NewInkling2Runner compiles the Inkling 2 WGSL pipelines and allocates persistent per-token scratch.
func NewInkling2Runner(c *Context, m Inkling2Model, ctxCap int) (*Inkling2Runner, error) {
	for _, fn := range []func() error{
		c.ensureQuantize, c.ensureGEMV, c.ensureGEMVW4, c.ensureLayer,
		c.ensureMoERoute, c.ensureMoEExpert, c.ensureMoEExpertW4,
	} {
		if err := fn(); err != nil {
			return nil, fmt.Errorf("gpu(inkling2): ensure base pipeline: %w", err)
		}
	}
	r := &Inkling2Runner{c: c, m: m, ctxCap: ctxCap}
	if err := r.compilePipelines(); err != nil {
		r.Close()
		return nil, err
	}
	if err := r.allocScratch(); err != nil {
		r.Close()
		return nil, err
	}
	return r, nil
}

func (r *Inkling2Runner) compilePipelines() error {
	c := r.c
	var err error
	if r.pipes.unitRMS, r.pipes.unitRMSBGL, err = compileInk2Pipe(c, "ink2UnitRMS", wgsl.Ink2UnitRMSWGSL); err != nil {
		return err
	}
	if r.pipes.unitRMSInPlace, r.pipes.unitRMSInPlaceBGL, err = compileInk2Pipe(c, "ink2UnitRMSInPlace", wgsl.Ink2UnitRMSInPlaceWGSL); err != nil {
		return err
	}
	if r.pipes.rep3, r.pipes.rep3Layout, err = compileInk2Pipe(c, "ink2Rep3", wgsl.Ink2Rep3WGSL); err != nil {
		return err
	}
	if r.pipes.add2, r.pipes.add2BGL, err = compileInk2Pipe(c, "ink2Add2", wgsl.Ink2Add2WGSL); err != nil {
		return err
	}
	if r.pipes.sigmoidGate, r.pipes.sigmoidGateBGL, err = compileInk2Pipe(c, "ink2SigmoidGate", wgsl.Ink2SigmoidGateWGSL); err != nil {
		return err
	}
	if r.pipes.depthMix, r.pipes.depthMixBGL, err = compileInk2Pipe(c, "ink2DepthMix", wgsl.Ink2DepthMixWGSL); err != nil {
		return err
	}
	if r.pipes.control, r.pipes.controlBGL, err = compileInk2Pipe(c, "ink2Control", wgsl.Ink2ControlWGSL); err != nil {
		return err
	}
	if r.pipes.rmsQuantOff, r.pipes.rmsQuantOffBGL, err = compileInk2Pipe(c, "ink2RmsQuantOff", wgsl.Ink2RmsQuantOffWGSL); err != nil {
		return err
	}
	if r.pipes.clipScale, r.pipes.clipScaleBGL, err = compileInk2Pipe(c, "ink2ClipScale", wgsl.Ink2ClipScaleWGSL); err != nil {
		return err
	}
	if r.pipes.convStep, r.pipes.convStepBGL, err = compileInk2Pipe(c, "ink2ConvStep", wgsl.Ink2ConvStepWGSL); err != nil {
		return err
	}
	switch {
	case r.m.KVI8:
		if r.pipes.kvStore, r.pipes.kvStoreBGL, err = compileInk2Pipe(c, "ink2KVStoreI8", wgsl.Ink2KVStoreI8WGSL); err != nil {
			return err
		}
		if r.pipes.attend, r.pipes.attendBGL, err = compileInk2Pipe(c, "ink2AttendI8", wgsl.Ink2AttendI8WGSL); err != nil {
			return err
		}
	case r.m.KVF16:
		if r.pipes.kvStore, r.pipes.kvStoreBGL, err = compileInk2Pipe(c, "ink2KVStoreF16", wgsl.Ink2KVStoreF16WGSL); err != nil {
			return err
		}
		if r.pipes.attend, r.pipes.attendBGL, err = compileInk2Pipe(c, "ink2AttendF16", wgsl.Ink2AttendF16WGSL); err != nil {
			return err
		}
	default:
		if r.pipes.kvStore, r.pipes.kvStoreBGL, err = compileInk2Pipe(c, "ink2KVStoreF32", wgsl.Ink2KVStoreF32WGSL); err != nil {
			return err
		}
		if r.pipes.attend, r.pipes.attendBGL, err = compileInk2Pipe(c, "ink2AttendF32", wgsl.Ink2AttendF32WGSL); err != nil {
			return err
		}
	}
	if r.pipes.situQuant, r.pipes.situQuantBGL, err = compileInk2Pipe(c, "ink2SituQuant", wgsl.Ink2SituQuantWGSL); err != nil {
		return err
	}
	if r.pipes.routerF32, r.pipes.routerF32BGL, err = compileInk2Pipe(c, "ink2RouterF32", wgsl.Ink2RouterF32WGSL); err != nil {
		return err
	}
	return nil
}

func (r *Inkling2Runner) allocScratch() error {
	m := &r.m
	H := m.Hidden
	qDim := m.NumHeads * m.HD
	kvDim := m.NumKVHeads * m.HD

	stor := wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst | wgpu.BufferUsageCopySrc
	var firstErr error
	mk := func(n int) *wgpu.Buffer {
		if firstErr != nil {
			return nil
		}
		if n < 4 {
			n = 4
		}
		b, err := r.c.tryCreateBuffer(mem.LineScratch, &wgpu.BufferDescriptor{Size: uint64(n * 4), Usage: stor})
		if err != nil {
			firstErr = err
			return nil
		}
		r.keep = append(r.keep, releaser(b))
		return b
	}
	mkRB := func(n int) *wgpu.Buffer {
		if firstErr != nil {
			return nil
		}
		if n < 4 {
			n = 4
		}
		b, err := r.c.tryCreateBuffer(mem.LineScratch, &wgpu.BufferDescriptor{
			Size:  uint64(n * 4),
			Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst,
		})
		if err != nil {
			firstErr = err
			return nil
		}
		r.keep = append(r.keep, releaser(b))
		return b
	}

	maxK := max(H, qDim, m.MoeInter)
	r.xBuf = mk(H)
	r.states = mk(m.MaxStates * H)
	if m.MaxBank > 0 {
		r.prelude = mk(H)
		r.bank = mk(m.MaxBank * H)
		r.msgs = mk(4 * H)
	}
	r.in = mk(3 * H)
	r.q = mk(qDim)
	r.k = mk(kvDim)
	r.v = mk(kvDim)
	r.rel = mk(m.NumHeads * m.DRel)
	r.sinks = mk(m.NumHeads)
	r.dk = mk(m.NumKVHeads * m.ConvK)
	r.dv = mk(m.NumKVHeads * m.ConvK)
	r.ctx = mk(qDim)
	r.gate = mk(qDim)
	r.res = mk(H)
	r.ffIn = mk(H)
	r.ffNorm = mk(H)
	r.ff = mk(H)
	r.rLogits = mk(m.NumExperts)
	r.rIdx = mk(m.TopK)
	r.rWgt = mk(m.TopK)
	r.moeGate = mk(m.MoeInter)
	r.moeUp = mk(m.MoeInter)
	r.qBuf = mk(PadK32(maxK) / 4)
	r.sBuf = mk(1)
	r.mqBuf = mk(PadK32(H) / 4)
	r.mScBuf = mk(1)
	r.dummyF32 = mk(4)
	r.logitsBuf = mk(max(m.Vocab, m.LMHeadRows))
	r.logitsRB = mkRB(m.Vocab)
	return firstErr
}

// Close releases all scratch buffers owned by Inkling2Runner.
func (r *Inkling2Runner) Close() {
	for _, f := range r.keep {
		f()
	}
	r.keep = nil
}

// Reset zeros every visit's persistent rolling short-convolution window buffer.
func (r *Inkling2Runner) Reset() {
	enc := r.c.device.CreateCommandEncoder(nil)
	for i := range r.m.Visits {
		if w := r.m.Visits[i].Win; w != nil {
			enc.ClearBuffer(w, 0, w.GetSize())
		}
	}
	cb := enc.Finish(nil)
	enc.Release()
	r.c.queue.Submit(cb)
	cb.Release()
}

type ink2Pass struct {
	r    *Inkling2Runner
	enc  *wgpu.CommandEncoder
	keep []func()
	err  error
}

func (r *Inkling2Runner) newPass() (*ink2Pass, error) {
	enc := r.c.device.CreateCommandEncoder(nil)
	return &ink2Pass{r: r, enc: enc}, nil
}

func (p *ink2Pass) release() {
	if p.enc != nil {
		p.enc.Release()
		p.enc = nil
	}
	for _, f := range p.keep {
		f()
	}
	p.keep = nil
}

func (p *ink2Pass) uni(v []uint32) *wgpu.Buffer {
	if p.err != nil {
		return nil
	}
	b, err := p.r.c.tryCreateBufferInit(mem.LineScratch, &wgpu.BufferInitDescriptor{
		Contents: wgpu.ToBytes(v),
		Usage:    wgpu.BufferUsageUniform,
	})
	if err != nil {
		p.err = err
		return nil
	}
	p.keep = append(p.keep, releaser(b))
	return b
}

func (p *ink2Pass) dispatch(pl *wgpu.ComputePipeline, ly *wgpu.BindGroupLayout, gx, gy uint32, bufs ...*wgpu.Buffer) {
	if p.err != nil {
		return
	}
	entries := make([]wgpu.BindGroupEntry, len(bufs))
	for i, b := range bufs {
		if b == nil {
			p.err = fmt.Errorf("gpu(inkling2): nil buffer at binding %d", i)
			return
		}
		entries[i] = wgpu.BindGroupEntry{Binding: uint32(i), Buffer: b, Size: b.GetSize()}
	}
	bg, err := p.r.c.device.TryCreateBindGroup(&wgpu.BindGroupDescriptor{Layout: ly, Entries: entries})
	if err != nil {
		p.err = err
		return
	}
	p.keep = append(p.keep, bg.Release)
	cp := p.enc.BeginComputePass(nil)
	cp.SetPipeline(pl)
	cp.SetBindGroup(0, bg, nil)
	cp.DispatchWorkgroups(gx, gy, 1)
	cp.End()
	cp.Release()
}

func (p *ink2Pass) quantizeInto(in, qDst, sDst *wgpu.Buffer, k int) {
	kp := PadK32(k)
	u := p.uni([]uint32{1, uint32(k), uint32(kp), 0})
	p.dispatch(p.r.c.quantizePipeline, p.r.c.quantizeLayout, 1, 1, in, qDst, sDst, u)
}

func (p *ink2Pass) gemvQ(w DecodeWeight, qSrc, sSrc, out *wgpu.Buffer) {
	u := p.uni([]uint32{1, uint32(w.kPad()), uint32(w.nRows()), 0})
	gx, gy := GemvGrid(w.nRows())
	pl, ly := p.r.c.gemvPipeline, p.r.c.gemvLayout
	if _, ok := w.(*ResidentW4A8); ok {
		pl, ly = p.r.c.gemvW4Pipeline, p.r.c.gemvW4Layout
	}
	p.dispatch(pl, ly, gx, gy, qSrc, w.wbuf(), sSrc, w.sbuf(), out, u)
}

func (p *ink2Pass) flush() error {
	if p.err != nil {
		return p.err
	}
	cb := p.enc.Finish(nil)
	p.enc.Release()
	p.enc = nil
	p.r.c.queue.Submit(cb)
	cb.Release()
	for _, f := range p.keep {
		f()
	}
	p.keep = nil
	return nil
}

// Run executes one Inkling 2 token step at position pos and returns un-softcapped logits [Vocab].
func (r *Inkling2Runner) Run(emb []float32, pos int) ([]float32, error) {
	m := &r.m
	H := m.Hidden
	r.c.queue.WriteBuffer(r.xBuf, 0, wgpu.ToBytes(emb[:H]))

	p, err := r.newPass()
	if err != nil {
		return nil, err
	}
	defer p.release()

	for l := range m.Visits {
		vs := &m.Visits[l]
		pl := &m.Phys[vs.Phys]
		r.encodeVisitAttn(p, vs, pl, pos)
		r.encodeVisitMoE(p, vs, pl)
	}
	return r.encodeFinalAndReadback(p)
}

func (r *Inkling2Runner) encodeVisitAttn(p *ink2Pass, vs *Inkling2Visit, pl *Inkling2PhysLayer, pos int) {
	m := &r.m
	H := m.Hidden
	qDim := m.NumHeads * m.HD
	kvDim := m.NumKVHeads * m.HD
	depthScale := float32(1.0 / math.Sqrt(float64(H)))
	invStaticDiv := float32(1.0 / math.Sqrt(float64(m.ConvK+1)))
	invDynDiv := float32(1.0 / math.Sqrt(float64(2*m.ConvK+1)))
	extSWA := m.RelExtent
	if m.SlidingWindow > 0 {
		extSWA = min(m.RelExtent, m.SlidingWindow)
	}
	kvScaleStride := uint32(r.ctxCap * m.NumKVHeads)

	// Loop prelude and previous-pass bank management.
	if vs.SavePrelude {
		p.enc.CopyBufferToBuffer(r.xBuf, 0, r.prelude, 0, uint64(H*4))
	} else if vs.LoadPrelude {
		if vs.BankCopyCount > 0 {
			p.enc.CopyBufferToBuffer(r.states, uint64(vs.BankCopyFrom*H*4), r.bank, 0, uint64(vs.BankCopyCount*H*4))
		}
		p.dispatch(r.pipes.unitRMS, r.pipes.unitRMSBGL, 1, 1, r.xBuf, r.bank,
			p.uni([]uint32{uint32(H), uint32(vs.BankCopyCount * H), F32bits(1e-6), 0}))
		p.enc.CopyBufferToBuffer(r.prelude, 0, r.xBuf, 0, uint64(H*4))
	}

	// states[vs.AttnNormIdx] = unitRMS(x)
	p.dispatch(r.pipes.unitRMS, r.pipes.unitRMSBGL, 1, 1, r.xBuf, r.states,
		p.uni([]uint32{uint32(H), uint32(vs.AttnNormIdx * H), F32bits(1e-6), 0}))

	// Attention input depth mix (or direct replication on layer 0 / planted skip).
	if pl.AttnNQ > 0 && (r.PlantDefect&Inkling2PlantSkipDepthMix) == 0 {
		rep3 := uint32(0)
		if pl.AttnNQ == 1 {
			rep3 = 1
		}
		p.dispatch(r.pipes.depthMix, r.pipes.depthMixBGL, uint32(pl.AttnNQ), 1,
			pl.AttnResQuery, r.states, r.in,
			p.uni([]uint32{uint32(H), uint32(vs.AttnMixStates), F32bits(depthScale), rep3}))
	} else {
		p.dispatch(r.pipes.rep3, r.pipes.rep3Layout, uint32(H+63)/64, 1,
			r.xBuf, r.in, p.uni([]uint32{uint32(H), 0, 0, 0}))
	}

	// Cross-pass message controllers on pass > 0.
	if vs.Pass > 0 && pl.HasCtrl {
		p.dispatch(r.pipes.depthMix, r.pipes.depthMixBGL, 4, 1,
			pl.MsgQuery, r.bank, r.msgs,
			p.uni([]uint32{uint32(H), uint32(vs.NBank), F32bits(depthScale), 0}))
		for j := range 3 {
			p.dispatch(r.pipes.control, r.pipes.controlBGL, 1, 1,
				r.in, r.msgs, pl.CtrlDown[j], pl.CtrlGain[j], pl.CtrlForget[j],
				p.uni([]uint32{uint32(H), uint32(m.GateRank), uint32(j * H), uint32(j * H)}))
		}
	}

	// Q branch: RMSNorm(in[0], PreAttnNorm) + quantize -> Q, Rel, Sink, G.
	p.dispatch(r.pipes.rmsQuantOff, r.pipes.rmsQuantOffBGL, 1, 1,
		r.in, pl.PreAttnNorm, r.qBuf, r.sBuf,
		p.uni([]uint32{uint32(H), 0, F32bits(m.NormEps), uint32(PadK32(H))}))
	p.gemvQ(pl.QProj, r.qBuf, r.sBuf, r.q)
	p.gemvQ(pl.Rel, r.qBuf, r.sBuf, r.rel)
	p.gemvQ(pl.SinkProj, r.qBuf, r.sBuf, r.sinks)
	p.gemvQ(pl.GProj, r.qBuf, r.sBuf, r.gate)

	// K and V branches: RMSNorm(in[1], kNorm) and RMSNorm(in[2], vNorm).
	kNorm, vNorm := pl.PreAttnNorm, pl.PreAttnNorm
	if !pl.SWA {
		kNorm, vNorm = pl.KInpNorm, pl.VInpNorm
	}
	p.dispatch(r.pipes.rmsQuantOff, r.pipes.rmsQuantOffBGL, 1, 1,
		r.in, kNorm, r.qBuf, r.sBuf,
		p.uni([]uint32{uint32(H), uint32(H), F32bits(m.NormEps), uint32(PadK32(H))}))
	p.gemvQ(pl.KProj, r.qBuf, r.sBuf, r.k)
	if !pl.SWA {
		p.gemvQ(pl.KConvProj, r.qBuf, r.sBuf, r.dk)
	}
	p.dispatch(r.pipes.rmsQuantOff, r.pipes.rmsQuantOffBGL, 1, 1,
		r.in, vNorm, r.qBuf, r.sBuf,
		p.uni([]uint32{uint32(H), uint32(2 * H), F32bits(m.NormEps), uint32(PadK32(H))}))
	p.gemvQ(pl.VProj, r.qBuf, r.sBuf, r.v)
	if !pl.SWA {
		p.gemvQ(pl.VConvProj, r.qBuf, r.sBuf, r.dv)
	}

	// Head clips, K/V causal short convolutions, per-head V unit-RMS, and full-layer log scale.
	applyTau, hasDyn := uint32(0), uint32(0)
	invKVDiv := invStaticDiv
	dkBuf, dvBuf := r.dummyF32, r.dummyF32
	if !pl.SWA {
		applyTau, hasDyn = 1, 1
		invKVDiv = invDynDiv
		dkBuf, dvBuf = r.dk, r.dv
	}
	kWinOff := uint32(0)
	vWinOff := uint32((m.ConvK - 1) * kvDim)
	attnWinOff := uint32((m.ConvK - 1) * (2 * kvDim))

	p.dispatch(r.pipes.clipScale, r.pipes.clipScaleBGL, uint32(m.NumHeads), 1,
		r.q, pl.QClip,
		p.uni([]uint32{uint32(m.HD), 1, applyTau, uint32(pos), F32bits(m.QKClip), F32bits(m.LogFloor), F32bits(m.LogAlpha), 0}))
	if (r.PlantDefect & Inkling2PlantSkipConv) == 0 {
		p.dispatch(r.pipes.convStep, r.pipes.convStepBGL, uint32(kvDim+63)/64, 1,
			r.k, pl.KConv, dkBuf, vs.Win,
			p.uni([]uint32{uint32(kvDim), uint32(m.ConvK), uint32(m.HD), hasDyn, kWinOff, F32bits(invKVDiv), 0, 0}))
	}
	p.dispatch(r.pipes.clipScale, r.pipes.clipScaleBGL, uint32(m.NumKVHeads), 1,
		r.k, r.dummyF32,
		p.uni([]uint32{uint32(m.HD), 0, 0, uint32(pos), F32bits(m.QKClip), F32bits(m.LogFloor), F32bits(m.LogAlpha), 0}))
	if (r.PlantDefect & Inkling2PlantSkipConv) == 0 {
		p.dispatch(r.pipes.convStep, r.pipes.convStepBGL, uint32(kvDim+63)/64, 1,
			r.v, pl.VConv, dvBuf, vs.Win,
			p.uni([]uint32{uint32(kvDim), uint32(m.ConvK), uint32(m.HD), hasDyn, vWinOff, F32bits(invKVDiv), 0, 0}))
	}
	p.dispatch(r.pipes.unitRMSInPlace, r.pipes.unitRMSInPlaceBGL, uint32(m.NumKVHeads), 1,
		r.v, p.uni([]uint32{uint32(m.HD), F32bits(m.NormEps), 0, 0}))
	p.dispatch(r.pipes.clipScale, r.pipes.clipScaleBGL, uint32(m.NumHeads), 1,
		r.rel, pl.RelClip,
		p.uni([]uint32{uint32(m.DRel), 1, applyTau, uint32(pos), F32bits(m.RelClip), F32bits(m.LogFloor), F32bits(m.LogAlpha), 0}))

	// KV store + relative-bias attention + sigmoid output gate.
	win, ext := uint32(0), uint32(m.RelExtent)
	if pl.SWA {
		win, ext = uint32(m.SlidingWindow), uint32(extSWA)
	}
	if (r.PlantDefect & Inkling2PlantSkipRelBias) != 0 {
		ext = 0
	}
	attUni := p.uni([]uint32{
		uint32(m.NumHeads), uint32(m.NumKVHeads), uint32(m.HD), uint32(m.DRel),
		ext, win, uint32(pos + 1), F32bits(m.AttnScale),
		kvScaleStride, 0, 0, 0,
	})
	switch {
	case m.KVI8:
		p.dispatch(r.pipes.kvStore, r.pipes.kvStoreBGL, uint32(m.NumKVHeads+63)/64, 1,
			r.k, r.v, vs.KCache, vs.VCache, vs.KVScale,
			p.uni([]uint32{uint32(m.NumKVHeads), uint32(m.HD), uint32(pos), kvScaleStride}))
		p.dispatch(r.pipes.attend, r.pipes.attendBGL, uint32(m.NumHeads), 1,
			r.q, vs.KCache, vs.VCache, vs.KVScale, r.rel, pl.RelBias, r.sinks, r.ctx, attUni)
	case m.KVF16:
		p.dispatch(r.pipes.kvStore, r.pipes.kvStoreBGL, uint32(kvDim/2+63)/64, 1,
			r.k, r.v, vs.KCache, vs.VCache,
			p.uni([]uint32{uint32(kvDim), uint32(pos), 0, 0}))
		p.dispatch(r.pipes.attend, r.pipes.attendBGL, uint32(m.NumHeads), 1,
			r.q, vs.KCache, vs.VCache, r.rel, pl.RelBias, r.sinks, r.ctx, attUni)
	default:
		p.dispatch(r.pipes.kvStore, r.pipes.kvStoreBGL, uint32(kvDim+63)/64, 1,
			r.k, r.v, vs.KCache, vs.VCache,
			p.uni([]uint32{uint32(kvDim), uint32(pos), 0, 0}))
		p.dispatch(r.pipes.attend, r.pipes.attendBGL, uint32(m.NumHeads), 1,
			r.q, vs.KCache, vs.VCache, r.rel, pl.RelBias, r.sinks, r.ctx, attUni)
	}
	p.dispatch(r.pipes.sigmoidGate, r.pipes.sigmoidGateBGL, uint32(qDim+63)/64, 1,
		r.ctx, r.gate, p.uni([]uint32{uint32(qDim), 0, 0, 0}))

	// OProj + AttnConv + block boundary / residual accumulation.
	p.quantizeInto(r.ctx, r.qBuf, r.sBuf, qDim)
	p.gemvQ(pl.OProj, r.qBuf, r.sBuf, r.res)
	if (r.PlantDefect & Inkling2PlantSkipConv) == 0 {
		p.dispatch(r.pipes.convStep, r.pipes.convStepBGL, uint32(H+63)/64, 1,
			r.res, pl.AttnConv, r.dummyF32, vs.Win,
			p.uni([]uint32{uint32(H), uint32(m.ConvK), uint32(m.HD), 0, attnWinOff, F32bits(invStaticDiv), 0, 0}))
	}
	if !vs.Boundary {
		p.dispatch(r.c.residualPipeline, r.c.residualLayout, uint32(H+63)/64, 1,
			r.res, r.xBuf, p.uni([]uint32{uint32(H), 0, 0, 0}))
	}
}

func (r *Inkling2Runner) encodeVisitMoE(p *ink2Pass, vs *Inkling2Visit, pl *Inkling2PhysLayer) {
	m := &r.m
	H := m.Hidden
	kvDim := m.NumKVHeads * m.HD
	depthScale := float32(1.0 / math.Sqrt(float64(H)))
	invStaticDiv := float32(1.0 / math.Sqrt(float64(m.ConvK+1)))
	ffWinOff := uint32((m.ConvK - 1) * (2*kvDim + H))

	expertPipe := func(s *ResidentStackedW8A8) (*wgpu.ComputePipeline, *wgpu.BindGroupLayout) {
		if s.w4 {
			return r.c.moeExpertW4Pipeline, r.c.moeExpertW4Layout
		}
		return r.c.moeExpertPipeline, r.c.moeExpertLayout
	}

	// FFN depth mix + optional cross-pass controller + PreMLPNorm + router + SITU MoE.
	p.dispatch(r.pipes.unitRMS, r.pipes.unitRMSBGL, 1, 1, r.res, r.states,
		p.uni([]uint32{uint32(H), uint32(vs.FFNNormIdx * H), F32bits(1e-6), 0}))
	if (r.PlantDefect & Inkling2PlantSkipDepthMix) == 0 {
		p.dispatch(r.pipes.depthMix, r.pipes.depthMixBGL, 1, 1,
			pl.FFNResQuery, r.states, r.ffIn,
			p.uni([]uint32{uint32(H), uint32(vs.FFNMixStates), F32bits(depthScale), 0}))
	} else {
		p.enc.CopyBufferToBuffer(r.res, 0, r.ffIn, 0, uint64(H*4))
	}
	if vs.Pass > 0 && pl.HasCtrl {
		p.dispatch(r.pipes.control, r.pipes.controlBGL, 1, 1,
			r.ffIn, r.msgs, pl.CtrlDown[3], pl.CtrlGain[3], pl.CtrlForget[3],
			p.uni([]uint32{uint32(H), uint32(m.GateRank), 0, uint32(3 * H)}))
	}
	p.dispatch(r.c.rmsnormPipeline, r.c.rmsnormLayout, 1, 1,
		r.ffIn, pl.PreMLPNorm, r.ffNorm, p.uni([]uint32{uint32(H), F32bits(m.NormEps), 0, 0}))
	p.quantizeInto(r.ffNorm, r.mqBuf, r.mScBuf, H)
	if pl.RouterF32 != nil {
		p.dispatch(r.pipes.routerF32, r.pipes.routerF32BGL, uint32(m.NumExperts), 1,
			pl.RouterF32, r.ffNorm, r.rLogits, p.uni([]uint32{uint32(m.NumExperts), uint32(H), 0, 0}))
	} else {
		p.gemvQ(pl.RouterQ, r.mqBuf, r.mScBuf, r.rLogits)
	}
	p.dispatch(r.c.moeRoutePipeline, r.c.moeRouteLayout, 1, 1,
		r.rLogits, pl.RouterBias, r.rIdx, r.rWgt,
		p.uni([]uint32{
			uint32(m.NumExperts), uint32(m.TopK), 1, 1,
			F32bits(m.RoutedScale), BoolU32(pl.HasRouterBias), 1, 1,
		}))

	p.enc.ClearBuffer(r.ff, 0, uint64(H*4))
	for slot := range m.TopK {
		gpl, gly := expertPipe(pl.ExpGate)
		gx, gy := GemvGrid(pl.ExpGate.rows)
		p.dispatch(gpl, gly, gx, gy, r.mqBuf, pl.ExpGate.bq, r.mScBuf, pl.ExpGate.bScales, r.moeGate, r.rIdx, r.rWgt,
			p.uni([]uint32{uint32(pl.ExpGate.kp), uint32(pl.ExpGate.rows), uint32(slot), 0}))

		upl, uly := expertPipe(pl.ExpUp)
		p.dispatch(upl, uly, gx, gy, r.mqBuf, pl.ExpUp.bq, r.mScBuf, pl.ExpUp.bScales, r.moeUp, r.rIdx, r.rWgt,
			p.uni([]uint32{uint32(pl.ExpUp.kp), uint32(pl.ExpUp.rows), uint32(slot), 0}))

		p.dispatch(r.pipes.situQuant, r.pipes.situQuantBGL, 1, 1,
			r.moeGate, r.moeUp, r.qBuf, r.sBuf,
			p.uni([]uint32{uint32(m.MoeInter), uint32(PadK32(m.MoeInter)), F32bits(m.SituBeta), F32bits(m.SituUp)}))

		dpl, dly := expertPipe(pl.ExpDown)
		dgx, dgy := GemvGrid(pl.ExpDown.rows)
		p.dispatch(dpl, dly, dgx, dgy, r.qBuf, pl.ExpDown.bq, r.sBuf, pl.ExpDown.bScales, r.ff, r.rIdx, r.rWgt,
			p.uni([]uint32{uint32(pl.ExpDown.kp), uint32(pl.ExpDown.rows), uint32(slot), 1}))
	}

	// FFConv + residual combine into xBuf.
	if (r.PlantDefect & Inkling2PlantSkipConv) == 0 {
		p.dispatch(r.pipes.convStep, r.pipes.convStepBGL, uint32(H+63)/64, 1,
			r.ff, pl.FFConv, r.dummyF32, vs.Win,
			p.uni([]uint32{uint32(H), uint32(m.ConvK), uint32(m.HD), 0, ffWinOff, F32bits(invStaticDiv), 0, 0}))
	}
	p.dispatch(r.pipes.add2, r.pipes.add2BGL, uint32(H+63)/64, 1,
		r.xBuf, r.res, r.ff, p.uni([]uint32{uint32(H), 0, 0, 0}))
}

func (r *Inkling2Runner) encodeFinalAndReadback(p *ink2Pass) ([]float32, error) {
	m := &r.m
	H := m.Hidden
	depthScale := float32(1.0 / math.Sqrt(float64(H)))

	p.dispatch(r.pipes.unitRMS, r.pipes.unitRMSBGL, 1, 1, r.xBuf, r.states,
		p.uni([]uint32{uint32(H), uint32(m.FinalNormIdx * H), F32bits(1e-6), 0}))
	if (r.PlantDefect & Inkling2PlantSkipDepthMix) == 0 {
		p.dispatch(r.pipes.depthMix, r.pipes.depthMixBGL, 1, 1,
			m.OutputResQuery, r.states, r.xBuf,
			p.uni([]uint32{uint32(H), uint32(m.FinalMixStates), F32bits(depthScale), 0}))
	}
	p.dispatch(r.pipes.rmsQuantOff, r.pipes.rmsQuantOffBGL, 1, 1,
		r.xBuf, m.FinalNorm, r.qBuf, r.sBuf,
		p.uni([]uint32{uint32(H), 0, F32bits(m.NormEps), uint32(PadK32(H))}))
	p.gemvQ(m.LMHead, r.qBuf, r.sBuf, r.logitsBuf)

	nBytes := uint64(m.Vocab * 4)
	p.enc.CopyBufferToBuffer(r.logitsBuf, 0, r.logitsRB, 0, nBytes)
	if err := p.flush(); err != nil {
		return nil, err
	}
	st := wgpu.MapAsyncStatus(0)
	if err := r.logitsRB.TryMapAsync(wgpu.MapModeRead, 0, nBytes, func(s wgpu.MapAsyncStatus) { st = s }); err != nil {
		return nil, fmt.Errorf("gpu(inkling2): readback MapAsync: %w", err)
	}
	r.c.device.Poll(true, nil)
	if st != wgpu.MapAsyncStatusSuccess {
		return nil, fmt.Errorf("gpu(inkling2): readback MapAsync status %v", st)
	}
	raw := r.logitsRB.GetMappedRange(0, uint(nBytes))
	out := make([]float32, m.Vocab)
	for i := range m.Vocab {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4 : i*4+4]))
	}
	r.logitsRB.Unmap()
	return out, nil
}
