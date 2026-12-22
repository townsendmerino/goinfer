//go:build gpu

//lint:file-ignore SA1019 Release is Close's deprecated alias, called here as before; it is deprecated for new code only.

package kernels

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// Planted defect bits for Qwen4Runner.PlantDefect (0 in production; set only by parity tests).
const (
	Qwen4PlantSkipHC uint32 = 1 << iota
	Qwen4PlantSkipQSA
	Qwen4PlantSkipPLE
)

// Qwen4GatedRes holds uploaded weights for one Qwen4 hyper-connection gated residual module.
type Qwen4GatedRes struct {
	HCNorm      *wgpu.Buffer // [hcCount * H] f32
	MixDown     DecodeWeight // [hcLowrank, hcCount * H]
	MixUp       DecodeWeight // [hcCount * H, hcLowrank]
	BlockInject DecodeWeight // [hcCount, hcCount * H] (nil for FinalMixer)
}

// Qwen4PLE holds uploaded weights and persistent conv ring buffer for one PLE layer.
type Qwen4PLE struct {
	KeyProj, ValProj             DecodeWeight
	NormKey, NormQuery, NormConv *wgpu.Buffer // [hcCount * H] f32
	ConvW                        *wgpu.Buffer // [hcCount * H * pleConvKernel] f32
	ConvBuf                      *wgpu.Buffer // [pleHistLen * hcCount * H] f32 (mem.LineState)
	ConvPos                      int
}

// Qwen4Layer holds uploaded weights and persistent state for one Qwen4-MoE decoder layer.
type Qwen4Layer struct {
	IsLinear bool
	PLESlot  int // >=0 if this layer has PLE, else -1
	AttnHC   Qwen4GatedRes
	MLPHC    Qwen4GatedRes
	PLE      *Qwen4PLE

	// GDN (linear_attention) weights + persistent state.
	DnQKV, DnZ, DnOut   DecodeWeight
	DnB, DnA            DecodeWeight
	DnConvW, DnConvB    *wgpu.Buffer
	DnDtBias, DnNegExpA *wgpu.Buffer
	DnNormW             *wgpu.Buffer
	DnWin, DnState      *wgpu.Buffer // mem.LineState

	// QSA (indexed_attention) weights + persistent state.
	QProj, KProj, VProj, OProj DecodeWeight
	QNorm, KNorm               *wgpu.Buffer // [hd] f32
	IdxQK                      DecodeWeight // [(idxNH+1)*idxHD, H]
	IdxQNorm, IdxKNorm         *wgpu.Buffer // [idxHD] f32
	KCache, VCache             *wgpu.Buffer // [ctxCap * kvDim] f32 (mem.LineKV)
	IdxTail                    *wgpu.Buffer // [idxCR * idxHD] f32 (mem.LineState)
	IdxCompKeys                *wgpu.Buffer // [maxGroups * idxHD] f32 (mem.LineKV)
	IdxTailLen                 int
	IdxCompCount               int

	// Sparse MoE + gated shared expert.
	Router    DecodeWeight
	ExpGate   *ResidentStackedW8A8
	ExpUp     *ResidentStackedW8A8
	ExpDown   *ResidentStackedW8A8
	HasShared bool
	ShGate    DecodeWeight
	ShUp      DecodeWeight
	ShDown    DecodeWeight
	ShGateW   DecodeWeight // [1, H]
}

// Qwen4Model bundles model-level Qwen4-MoE geometry and uploaded device weights.
type Qwen4Model struct {
	Hidden, Vocab, NumLayers int
	NumHeads, NumKVHeads, HD int
	HalfDim                  int
	HCCount, HCLowrank       int
	NormEps, AttnScale       float32
	InvFreq                  []float64 // [HalfDim]
	// GDN dims
	ConvKernel, NK, NV, HK, HV int
	OutputGateSigmoid          bool
	// QSA indexer dims
	IdxNH, IdxHD, IdxBudget, IdxCR int
	// PLE dims
	PLEEmbedDim, PLEConvKernel, PLEHistLen, NgramSize int
	// MoE dims
	NumExperts, TopK, MoeInter, SharedInter int
	NormTopK                                bool

	Layers     []Qwen4Layer
	FinalMixer Qwen4GatedRes
	LMHead     DecodeWeight
}

type qwen4Pipelines struct {
	repStreams         *wgpu.ComputePipeline
	repStreamsBGL      *wgpu.BindGroupLayout
	groupedNorm        *wgpu.ComputePipeline
	groupedNormBGL     *wgpu.BindGroupLayout
	hcSiluScale        *wgpu.ComputePipeline
	hcSiluScaleBGL     *wgpu.BindGroupLayout
	hcMixCombine       *wgpu.ComputePipeline
	hcMixCombineBGL    *wgpu.BindGroupLayout
	hcInjectGate       *wgpu.ComputePipeline
	hcInjectGateBGL    *wgpu.BindGroupLayout
	injectResidual     *wgpu.ComputePipeline
	injectResidualBGL  *wgpu.BindGroupLayout
	deltaGNorm         *wgpu.ComputePipeline
	deltaGNormBGL      *wgpu.BindGroupLayout
	qsaRoPEKV          *wgpu.ComputePipeline
	qsaRoPEKVBGL       *wgpu.BindGroupLayout
	qsaIQNormRoPE      *wgpu.ComputePipeline
	qsaIQNormRoPEBGL   *wgpu.BindGroupLayout
	qsaIKCompress      *wgpu.ComputePipeline
	qsaIKCompressBGL   *wgpu.BindGroupLayout
	qsaScoreGroups     *wgpu.ComputePipeline
	qsaScoreGroupsBGL  *wgpu.BindGroupLayout
	qsaAttendSparse    *wgpu.ComputePipeline
	qsaAttendSparseBGL *wgpu.BindGroupLayout
	pleGate            *wgpu.ComputePipeline
	pleGateBGL         *wgpu.BindGroupLayout
	pleConvAdd         *wgpu.ComputePipeline
	pleConvAddBGL      *wgpu.BindGroupLayout
}

// Qwen4Runner executes Qwen4-MoE per-token decode on WebGPU.
type Qwen4Runner struct {
	c           *Context
	m           Qwen4Model
	ctxCap      int
	maxGroups   int
	pipes       qwen4Pipelines
	PlantDefect uint32

	// Persistent scratch buffers (sized once at build, zero per-token device allocations).
	xBuf, hyper, hcNorm, hcDown, hcUp, hcInj, mixed, subOut *wgpu.Buffer
	qBuf, sBuf                                              *wgpu.Buffer // shared activation quantize scratch
	// GDN scratch
	gdnQKV, gdnConv, gdnQN, gdnKN, gdnB, gdnA, gdnHeadP, gdnCore, gdnZ, gdnOut *wgpu.Buffer
	// QSA scratch
	qsaQG, qsaQ, qsaGate, qsaK, qsaV, qsaIdxQK, qsaCtx *wgpu.Buffer
	cosBuf, sinBuf, cosBlkBuf, sinBlkBuf               *wgpu.Buffer
	groupScores, groupScoresRB, selPosBuf              *wgpu.Buffer
	// PLE scratch
	pleEmbBuf, pleKey, pleVal, pleQuery, pleGated, pleGNorm *wgpu.Buffer
	// MoE scratch
	moeLogits, moeZeroBias, moeIdx, moeWgt                       *wgpu.Buffer
	moeGate, moeUp, moeShGate, moeShUp, moeShOut, moeShGateLogit *wgpu.Buffer
	// Output
	logitsBuf, logitsRB *wgpu.Buffer

	keep     []func()
	cosHost  []float32
	sinHost  []float32
	cosBHost []float32
	sinBHost []float32
	selHost  []uint32
}

type q4ScoredGroup struct {
	g     int
	score float32
}

func compileQ4Pipe(c *Context, name, src string) (*wgpu.ComputePipeline, *wgpu.BindGroupLayout, error) {
	sh, pl, err := c.compute(name, src)
	if err != nil {
		return nil, nil, err
	}
	_ = sh // tracked on c by c.compute
	return pl, c.bgl(pl), nil
}

// NewQwen4ZeroBuf allocates a zero-initialized f32 storage buffer with CopyDst+CopySrc usage
// (for Qwen4 persistent KV, GDN, indexer, and PLE conv state cleared on Reset) and returns its
// ledger-tracked release closure.
func (c *Context) NewQwen4ZeroBuf(isKV bool, n int) (*wgpu.Buffer, func(), error) {
	if n < 4 {
		n = 4
	}
	line := mem.LineState
	if isKV {
		line = mem.LineKV
	}
	b, err := c.tryCreateBuffer(line, &wgpu.BufferDescriptor{
		Size:  uint64(n * 4),
		Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst | wgpu.BufferUsageCopySrc,
	})
	if err != nil {
		return nil, nil, err
	}
	return b, releaser(b), nil
}

// NewQwen4Runner compiles Qwen4 WGSL pipelines and allocates persistent per-token scratch buffers.
func NewQwen4Runner(c *Context, m Qwen4Model, ctxCap int) (*Qwen4Runner, error) {
	for _, fn := range []func() error{
		c.ensureQuantize, c.ensureGEMV, c.ensureGEMVW4, c.ensureLayer,
		c.ensureMambaConv, c.ensureDeltaNorm, c.ensureDeltaGates, c.ensureDeltaRule, c.ensureDeltaQSplit,
		c.ensureQKNorm, c.ensureMoERoute, c.ensureMoEExpert, c.ensureMoEExpertW4,
		c.ensureFuse, c.ensureSharedGate,
	} {
		if err := fn(); err != nil {
			return nil, fmt.Errorf("gpu(qwen4): ensure base pipeline: %w", err)
		}
	}
	r := &Qwen4Runner{
		c:         c,
		m:         m,
		ctxCap:    ctxCap,
		maxGroups: max(ctxCap/max(m.IdxCR, 1)+1, 1),
		cosHost:   make([]float32, max(m.HalfDim, 1)),
		sinHost:   make([]float32, max(m.HalfDim, 1)),
		cosBHost:  make([]float32, max(m.HalfDim, 1)),
		sinBHost:  make([]float32, max(m.HalfDim, 1)),
	}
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

func (r *Qwen4Runner) compilePipelines() error {
	c := r.c
	var err error
	if r.pipes.repStreams, r.pipes.repStreamsBGL, err = compileQ4Pipe(c, "q4RepStreams", wgsl.Qwen4RepStreamsWGSL); err != nil {
		return err
	}
	if r.pipes.groupedNorm, r.pipes.groupedNormBGL, err = compileQ4Pipe(c, "q4GroupedNorm", wgsl.Qwen4GroupedRMSNormWGSL); err != nil {
		return err
	}
	if r.pipes.hcSiluScale, r.pipes.hcSiluScaleBGL, err = compileQ4Pipe(c, "q4HCSiluScale", wgsl.Qwen4HCSiLUScaleWGSL); err != nil {
		return err
	}
	if r.pipes.hcMixCombine, r.pipes.hcMixCombineBGL, err = compileQ4Pipe(c, "q4HCMixCombine", wgsl.Qwen4HCMixCombineWGSL); err != nil {
		return err
	}
	if r.pipes.hcInjectGate, r.pipes.hcInjectGateBGL, err = compileQ4Pipe(c, "q4HCInjectGate", wgsl.Qwen4HCInjectGateWGSL); err != nil {
		return err
	}
	if r.pipes.injectResidual, r.pipes.injectResidualBGL, err = compileQ4Pipe(c, "q4InjectRes", wgsl.Qwen4InjectResidualWGSL); err != nil {
		return err
	}
	if r.pipes.deltaGNorm, r.pipes.deltaGNormBGL, err = compileQ4Pipe(c, "q4DeltaGNorm", wgsl.Qwen4DeltaGNormWGSL); err != nil {
		return err
	}
	if r.pipes.qsaRoPEKV, r.pipes.qsaRoPEKVBGL, err = compileQ4Pipe(c, "q4QSARoPEKV", wgsl.Qwen4QSARoPEKVStoreWGSL); err != nil {
		return err
	}
	if r.pipes.qsaIQNormRoPE, r.pipes.qsaIQNormRoPEBGL, err = compileQ4Pipe(c, "q4QSAIQNormRoPE", wgsl.Qwen4QSAIQNormRoPEWGSL); err != nil {
		return err
	}
	if r.pipes.qsaIKCompress, r.pipes.qsaIKCompressBGL, err = compileQ4Pipe(c, "q4QSAIKComp", wgsl.Qwen4QSAIKCompressWGSL); err != nil {
		return err
	}
	if r.pipes.qsaScoreGroups, r.pipes.qsaScoreGroupsBGL, err = compileQ4Pipe(c, "q4QSAScore", wgsl.Qwen4QSAScoreGroupsWGSL); err != nil {
		return err
	}
	if r.pipes.qsaAttendSparse, r.pipes.qsaAttendSparseBGL, err = compileQ4Pipe(c, "q4QSAAttend", wgsl.Qwen4QSAAttendSparseWGSL); err != nil {
		return err
	}
	if r.pipes.pleGate, r.pipes.pleGateBGL, err = compileQ4Pipe(c, "q4PLEGate", wgsl.Qwen4PLEGateWGSL); err != nil {
		return err
	}
	if r.pipes.pleConvAdd, r.pipes.pleConvAddBGL, err = compileQ4Pipe(c, "q4PLEConvAdd", wgsl.Qwen4PLEDilatedConvAddWGSL); err != nil {
		return err
	}
	return nil
}

func (r *Qwen4Runner) allocScratch() error {
	m := r.m
	hd := m.Hidden
	hcDim := m.HCCount * hd
	keyDim := m.NK * m.HK
	valDim := m.NV * m.HV
	convDim := 2*keyDim + valDim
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

	maxK := max(hcDim, valDim, qDim, m.MoeInter, m.SharedInter, m.PLEEmbedDim, m.HCLowrank)
	r.xBuf = mk(hd)
	r.hyper = mk(hcDim)
	r.hcNorm = mk(hcDim)
	r.hcDown = mk(m.HCLowrank)
	r.hcUp = mk(hcDim)
	r.hcInj = mk(m.HCCount)
	r.mixed = mk(hd)
	r.subOut = mk(hd)
	r.qBuf = mk(PadK32(maxK) / 4)
	r.sBuf = mk(1)

	r.gdnQKV = mk(convDim)
	r.gdnConv = mk(convDim)
	r.gdnQN = mk(keyDim)
	r.gdnKN = mk(keyDim)
	r.gdnB = mk(m.NV)
	r.gdnA = mk(m.NV)
	r.gdnHeadP = mk(m.NV * 2)
	r.gdnCore = mk(valDim)
	r.gdnZ = mk(valDim)
	r.gdnOut = mk(valDim)

	r.qsaQG = mk(2 * qDim)
	r.qsaQ = mk(qDim)
	r.qsaGate = mk(qDim)
	r.qsaK = mk(kvDim)
	r.qsaV = mk(kvDim)
	r.qsaIdxQK = mk((m.IdxNH + 1) * m.IdxHD)
	r.qsaCtx = mk(qDim)
	r.cosBuf = mk(max(m.HalfDim, 1))
	r.sinBuf = mk(max(m.HalfDim, 1))
	r.cosBlkBuf = mk(max(m.HalfDim, 1))
	r.sinBlkBuf = mk(max(m.HalfDim, 1))
	r.groupScores = mk(r.maxGroups)
	r.groupScoresRB = mkRB(r.maxGroups)
	r.selPosBuf = mk(max(r.ctxCap, 4))

	if m.PLEEmbedDim > 0 {
		r.pleEmbBuf = mk(m.PLEEmbedDim)
		r.pleKey = mk(hcDim)
		r.pleVal = mk(hd)
		r.pleQuery = mk(hcDim)
		r.pleGated = mk(hcDim)
		r.pleGNorm = mk(hcDim)
	}

	r.moeLogits = mk(m.NumExperts)
	r.moeZeroBias = mk(m.NumExperts)
	r.moeIdx = mk(m.TopK)
	r.moeWgt = mk(m.TopK)
	r.moeGate = mk(m.MoeInter)
	r.moeUp = mk(m.MoeInter)
	if m.SharedInter > 0 {
		r.moeShGate = mk(m.SharedInter)
		r.moeShUp = mk(m.SharedInter)
		r.moeShOut = mk(hd)
		r.moeShGateLogit = mk(1)
	}

	r.logitsBuf = mk(m.Vocab)
	r.logitsRB = mkRB(m.Vocab)
	return firstErr
}

// Close releases all scratch buffers owned by Qwen4Runner.
func (r *Qwen4Runner) Close() {
	for _, f := range r.keep {
		f()
	}
	r.keep = nil
}

// Reset zeros all persistent per-sequence GDN, QSA indexer, and PLE conv state.
func (r *Qwen4Runner) Reset() {
	enc := r.c.device.CreateCommandEncoder(nil)
	for i := range r.m.Layers {
		l := &r.m.Layers[i]
		if l.IsLinear {
			if l.DnWin != nil {
				enc.ClearBuffer(l.DnWin, 0, l.DnWin.GetSize())
			}
			if l.DnState != nil {
				enc.ClearBuffer(l.DnState, 0, l.DnState.GetSize())
			}
		} else {
			l.IdxTailLen = 0
			l.IdxCompCount = 0
			if l.IdxTail != nil {
				enc.ClearBuffer(l.IdxTail, 0, l.IdxTail.GetSize())
			}
		}
		if l.PLE != nil {
			l.PLE.ConvPos = 0
			if l.PLE.ConvBuf != nil {
				enc.ClearBuffer(l.PLE.ConvBuf, 0, l.PLE.ConvBuf.GetSize())
			}
		}
	}
	cb := enc.Finish(nil)
	enc.Release()
	r.c.queue.Submit(cb)
	cb.Release()
}

type q4Pass struct {
	r    *Qwen4Runner
	enc  *wgpu.CommandEncoder
	keep []func()
	err  error
}

func (r *Qwen4Runner) newPass() (*q4Pass, error) {
	enc := r.c.device.CreateCommandEncoder(nil)
	return &q4Pass{r: r, enc: enc}, nil
}

func (p *q4Pass) release() {
	if p.enc != nil {
		p.enc.Release()
		p.enc = nil
	}
	for _, f := range p.keep {
		f()
	}
	p.keep = nil
}

func (p *q4Pass) uni(v []uint32) *wgpu.Buffer {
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

func (p *q4Pass) dispatch(pl *wgpu.ComputePipeline, ly *wgpu.BindGroupLayout, gx, gy uint32, bufs ...*wgpu.Buffer) {
	if p.err != nil {
		return
	}
	entries := make([]wgpu.BindGroupEntry, len(bufs))
	for i, b := range bufs {
		if b == nil {
			p.err = fmt.Errorf("gpu(qwen4): nil buffer at binding %d", i)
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

func (p *q4Pass) quantize(in *wgpu.Buffer, k int) {
	kp := PadK32(k)
	u := p.uni([]uint32{1, uint32(k), uint32(kp), 0})
	p.dispatch(p.r.c.quantizePipeline, p.r.c.quantizeLayout, 1, 1, in, p.r.qBuf, p.r.sBuf, u)
}

func (p *q4Pass) gemv(in *wgpu.Buffer, k int, w DecodeWeight, out *wgpu.Buffer) {
	p.quantize(in, k)
	p.gemvQ(w, out)
}

func (p *q4Pass) gemvQ(w DecodeWeight, out *wgpu.Buffer) {
	u := p.uni([]uint32{1, uint32(w.kPad()), uint32(w.nRows()), 0})
	gx, gy := GemvGrid(w.nRows())
	pl, ly := p.r.c.gemvPipeline, p.r.c.gemvLayout
	if _, ok := w.(*ResidentW4A8); ok {
		pl, ly = p.r.c.gemvW4Pipeline, p.r.c.gemvW4Layout
	}
	p.dispatch(pl, ly, gx, gy, p.r.qBuf, w.wbuf(), p.r.sBuf, w.sbuf(), out, u)
}

func (p *q4Pass) flush() error {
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

func (r *Qwen4Runner) readbackF32(src, rb *wgpu.Buffer, n int, p *q4Pass) ([]float32, error) {
	nBytes := uint64(n * 4)
	p.enc.CopyBufferToBuffer(src, 0, rb, 0, nBytes)
	if err := p.flush(); err != nil {
		return nil, err
	}
	st := wgpu.MapAsyncStatus(0)
	if err := rb.TryMapAsync(wgpu.MapModeRead, 0, nBytes, func(s wgpu.MapAsyncStatus) { st = s }); err != nil {
		return nil, fmt.Errorf("gpu(qwen4): readback MapAsync: %w", err)
	}
	r.c.device.Poll(true, nil)
	if st != wgpu.MapAsyncStatusSuccess {
		return nil, fmt.Errorf("gpu(qwen4): readback MapAsync status %v", st)
	}
	raw := rb.GetMappedRange(0, uint(nBytes))
	out := make([]float32, n)
	for i := range n {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4 : i*4+4]))
	}
	rb.Unmap()
	return out, nil
}

func (r *Qwen4Runner) fillCosSin(pos int, dstC, dstS []float32, bufC, bufS *wgpu.Buffer) {
	for i, f := range r.m.InvFreq {
		ang := float64(pos) * f
		dstC[i] = float32(math.Cos(ang))
		dstS[i] = float32(math.Sin(ang))
	}
	r.c.queue.WriteBuffer(bufC, 0, wgpu.ToBytes(dstC[:len(r.m.InvFreq)]))
	r.c.queue.WriteBuffer(bufS, 0, wgpu.ToBytes(dstS[:len(r.m.InvFreq)]))
}

// Run executes one Qwen4-MoE token step at position pos and returns logits [Vocab].
// pleEmb holds all PLE layers' gathered embeddings concatenated ([len(PLELayers)*PLEEmbedDim]).
func (r *Qwen4Runner) Run(emb []float32, pos int, pleEmb []float32) ([]float32, error) {
	m := &r.m
	hd := m.Hidden
	hcDim := m.HCCount * hd
	r.c.queue.WriteBuffer(r.xBuf, 0, wgpu.ToBytes(emb[:hd]))
	if len(m.InvFreq) > 0 {
		r.fillCosSin(pos, r.cosHost, r.sinHost, r.cosBuf, r.sinBuf)
	}

	p, err := r.newPass()
	if err != nil {
		return nil, err
	}
	defer p.release()

	// Layer 0: replicate xBuf across hcCount streams.
	p.dispatch(r.pipes.repStreams, r.pipes.repStreamsBGL, uint32(hcDim+63)/64, 1,
		r.xBuf, r.hyper, p.uni([]uint32{uint32(m.HCCount), uint32(hd), 0, 0}))

	for l := range m.Layers {
		lw := &m.Layers[l]
		if lw.PLE != nil && (r.PlantDefect&Qwen4PlantSkipPLE) == 0 {
			off := lw.PLESlot * m.PLEEmbedDim
			r.c.queue.WriteBuffer(r.pleEmbBuf, 0, wgpu.ToBytes(pleEmb[off:off+m.PLEEmbedDim]))
			r.encodePLE(p, lw.PLE)
		}
		r.encodeGatedResidual(p, &lw.AttnHC, r.mixed, true)
		if lw.IsLinear {
			r.encodeGDN(p, lw)
		} else {
			if p, err = r.encodeQSA(p, lw, pos); err != nil {
				return nil, err
			}
		}
		if (r.PlantDefect & Qwen4PlantSkipHC) == 0 {
			p.dispatch(r.pipes.injectResidual, r.pipes.injectResidualBGL, uint32(hcDim+63)/64, 1,
				r.hyper, r.subOut, r.hcInj, p.uni([]uint32{uint32(m.HCCount), uint32(hd), 0, 0}))
		}

		r.encodeGatedResidual(p, &lw.MLPHC, r.mixed, true)
		r.encodeMoE(p, lw)
		if (r.PlantDefect & Qwen4PlantSkipHC) == 0 {
			p.dispatch(r.pipes.injectResidual, r.pipes.injectResidualBGL, uint32(hcDim+63)/64, 1,
				r.hyper, r.subOut, r.hcInj, p.uni([]uint32{uint32(m.HCCount), uint32(hd), 0, 0}))
		}
	}

	r.encodeGatedResidual(p, &m.FinalMixer, r.mixed, false)
	p.gemv(r.mixed, hd, m.LMHead, r.logitsBuf)
	return r.readbackF32(r.logitsBuf, r.logitsRB, m.Vocab, p)
}

func (r *Qwen4Runner) encodeGatedResidual(p *q4Pass, hc *Qwen4GatedRes, dst *wgpu.Buffer, withInject bool) {
	m := &r.m
	hd := m.Hidden
	hcDim := m.HCCount * hd
	invHC := float32(1.0 / float64(m.HCCount))

	p.dispatch(r.pipes.groupedNorm, r.pipes.groupedNormBGL, uint32(m.HCCount), 1,
		r.hyper, hc.HCNorm, r.hcNorm, p.uni([]uint32{uint32(m.HCCount), uint32(hd), F32bits(m.NormEps), 0}))

	p.quantize(r.hcNorm, hcDim)
	p.gemvQ(hc.MixDown, r.hcDown)
	if withInject {
		p.gemvQ(hc.BlockInject, r.hcInj)
		p.dispatch(r.pipes.hcInjectGate, r.pipes.hcInjectGateBGL, 1, 1,
			r.hcInj, p.uni([]uint32{uint32(m.HCCount), F32bits(invHC), 0, 0}))
	}
	p.dispatch(r.pipes.hcSiluScale, r.pipes.hcSiluScaleBGL, uint32(m.HCLowrank+63)/64, 1,
		r.hcDown, p.uni([]uint32{uint32(m.HCLowrank), F32bits(invHC), 0, 0}))
	p.gemv(r.hcDown, m.HCLowrank, hc.MixUp, r.hcUp)
	p.dispatch(r.pipes.hcMixCombine, r.pipes.hcMixCombineBGL, uint32(hd+63)/64, 1,
		r.hcUp, r.hcNorm, dst, p.uni([]uint32{uint32(m.HCCount), uint32(hd), F32bits(invHC), 0}))
}

func (r *Qwen4Runner) encodePLE(p *q4Pass, ple *Qwen4PLE) {
	m := &r.m
	hd := m.Hidden
	hcDim := m.HCCount * hd
	p.quantize(r.pleEmbBuf, m.PLEEmbedDim)
	p.gemvQ(ple.KeyProj, r.pleKey)
	p.gemvQ(ple.ValProj, r.pleVal)

	// Normalize pleKey (into hcNorm) and hyper (into pleQuery) with (1+w) grouped RMSNorm.
	// Using hcNorm as dst avoids aliasing pleKey as both read and read_write in one bind group.
	p.dispatch(r.pipes.groupedNorm, r.pipes.groupedNormBGL, uint32(m.HCCount), 1,
		r.pleKey, ple.NormKey, r.hcNorm, p.uni([]uint32{uint32(m.HCCount), uint32(hd), F32bits(m.NormEps), 0}))
	p.dispatch(r.pipes.groupedNorm, r.pipes.groupedNormBGL, uint32(m.HCCount), 1,
		r.hyper, ple.NormQuery, r.pleQuery, p.uni([]uint32{uint32(m.HCCount), uint32(hd), F32bits(m.NormEps), 0}))

	invSqrtH := float32(1.0 / math.Sqrt(float64(hd)))
	p.dispatch(r.pipes.pleGate, r.pipes.pleGateBGL, uint32(m.HCCount), 1,
		r.hcNorm, r.pleQuery, r.pleVal, r.pleGated, p.uni([]uint32{uint32(m.HCCount), uint32(hd), F32bits(invSqrtH), 0}))

	p.dispatch(r.pipes.groupedNorm, r.pipes.groupedNormBGL, uint32(m.HCCount), 1,
		r.pleGated, ple.NormConv, r.pleGNorm, p.uni([]uint32{uint32(m.HCCount), uint32(hd), F32bits(m.NormEps), 0}))

	p.dispatch(r.pipes.pleConvAdd, r.pipes.pleConvAddBGL, uint32(hcDim+63)/64, 1,
		r.hyper, r.pleGated, r.pleGNorm, ple.ConvW, ple.ConvBuf,
		p.uni([]uint32{uint32(hcDim), uint32(m.PLEConvKernel), uint32(m.NgramSize), uint32(m.PLEHistLen), uint32(ple.ConvPos), 0, 0, 0}))
	ple.ConvPos++
}

func (r *Qwen4Runner) encodeGDN(p *q4Pass, lw *Qwen4Layer) {
	m := &r.m
	keyDim := m.NK * m.HK
	valDim := m.NV * m.HV
	convDim := 2*keyDim + valDim

	p.quantize(r.mixed, m.Hidden)
	p.gemvQ(lw.DnQKV, r.gdnQKV)
	p.gemvQ(lw.DnZ, r.gdnZ)
	p.gemvQ(lw.DnB, r.gdnB)
	p.gemvQ(lw.DnA, r.gdnA)

	p.dispatch(r.c.mambaConvPipeline, r.c.mambaConvLayout, uint32(convDim+63)/64, 1,
		r.gdnQKV, lw.DnConvW, lw.DnConvB, lw.DnWin, r.gdnConv,
		p.uni([]uint32{uint32(convDim), uint32(m.ConvKernel), 0, 0}))

	qScale := float32(1.0 / math.Sqrt(float64(m.HK)))
	p.dispatch(r.c.deltaNormPipeline, r.c.deltaNormLayout, uint32(m.NK+31)/32, 1,
		r.gdnConv, r.gdnQN, r.gdnKN,
		p.uni([]uint32{uint32(m.NK), uint32(m.HK), uint32(keyDim), 0, F32bits(qScale), 0, 0, 0}))

	p.dispatch(r.c.deltaGatesPipeline, r.c.deltaGatesLayout, uint32(m.NV+63)/64, 1,
		r.gdnB, r.gdnA, lw.DnDtBias, lw.DnNegExpA, r.gdnHeadP,
		p.uni([]uint32{uint32(m.NV), F32bits(1.0), 0, 0}))

	p.dispatch(r.c.deltaRulePipeline, r.c.deltaRuleLayout, uint32(valDim+63)/64, 1,
		r.gdnQN, r.gdnKN, r.gdnConv, r.gdnHeadP, lw.DnState, r.gdnCore,
		p.uni([]uint32{uint32(m.NV), uint32(m.NK), uint32(m.HK), uint32(m.HV), uint32(m.NV / m.NK), uint32(2 * keyDim), 0, 0}))

	p.dispatch(r.pipes.deltaGNorm, r.pipes.deltaGNormBGL, uint32(m.NV), 1,
		r.gdnCore, r.gdnZ, lw.DnNormW, r.gdnOut,
		p.uni([]uint32{uint32(m.NV), uint32(m.HV), F32bits(m.NormEps), BoolU32(m.OutputGateSigmoid)}))

	p.gemv(r.gdnOut, valDim, lw.DnOut, r.subOut)
}

func (r *Qwen4Runner) encodeQSA(p *q4Pass, lw *Qwen4Layer, pos int) (*q4Pass, error) {
	m := &r.m
	qDim := m.NumHeads * m.HD
	p.quantize(r.mixed, m.Hidden)
	p.gemvQ(lw.QProj, r.qsaQG)
	p.gemvQ(lw.KProj, r.qsaK)
	p.gemvQ(lw.VProj, r.qsaV)
	p.gemvQ(lw.IdxQK, r.qsaIdxQK)

	p.dispatch(r.c.deltaQSplitPipeline, r.c.deltaQSplitLayout, uint32(qDim+63)/64, 1,
		r.qsaQG, r.qsaQ, r.qsaGate, p.uni([]uint32{uint32(qDim), uint32(m.HD), 0, 0}))

	p.dispatch(r.c.qkNormPipeline, r.c.qkNormLayout, uint32(m.NumHeads), 1,
		r.qsaQ, lw.QNorm, p.uni([]uint32{uint32(m.NumHeads), uint32(m.HD), F32bits(m.NormEps), 1}))
	p.dispatch(r.c.qkNormPipeline, r.c.qkNormLayout, uint32(m.NumKVHeads), 1,
		r.qsaK, lw.KNorm, p.uni([]uint32{uint32(m.NumKVHeads), uint32(m.HD), F32bits(m.NormEps), 1}))

	p.dispatch(r.pipes.qsaRoPEKV, r.pipes.qsaRoPEKVBGL, uint32(m.NumHeads+m.NumKVHeads), 1,
		r.qsaQ, r.qsaK, r.qsaV, lw.KCache, lw.VCache, r.cosBuf, r.sinBuf,
		p.uni([]uint32{uint32(m.NumHeads), uint32(m.NumKVHeads), uint32(m.HD), uint32(m.HalfDim), uint32(pos), 0, 0, 0}))

	// QSA indexer: norm+RoPE iq, update compressed key blocks.
	p.dispatch(r.pipes.qsaIQNormRoPE, r.pipes.qsaIQNormRoPEBGL, uint32(m.IdxNH), 1,
		r.qsaIdxQK, lw.IdxQNorm, r.cosBuf, r.sinBuf,
		p.uni([]uint32{uint32(m.IdxNH), uint32(m.IdxHD), uint32(m.HalfDim), F32bits(m.NormEps)}))

	tailIdx := lw.IdxTailLen
	doCompress := uint32(0)
	blockIdxOut := uint32(lw.IdxCompCount)
	if tailIdx+1 == m.IdxCR {
		doCompress = 1
		r.fillCosSin(lw.IdxCompCount*m.IdxCR, r.cosBHost, r.sinBHost, r.cosBlkBuf, r.sinBlkBuf)
	}
	p.dispatch(r.pipes.qsaIKCompress, r.pipes.qsaIKCompressBGL, 1, 1,
		r.qsaIdxQK, lw.IdxTail, lw.IdxCompKeys, lw.IdxKNorm, r.cosBlkBuf, r.sinBlkBuf,
		p.uni([]uint32{uint32(m.IdxHD), uint32(m.HalfDim), uint32(m.IdxCR), uint32(tailIdx), doCompress, blockIdxOut, uint32(m.IdxNH * m.IdxHD), F32bits(m.NormEps)}))
	if doCompress == 1 {
		lw.IdxCompCount++
		lw.IdxTailLen = 0
	} else {
		lw.IdxTailLen++
	}

	groupBudget := m.IdxBudget / m.IdxCR
	nSel := uint32(pos + 1)
	useSel := uint32(0)
	if (r.PlantDefect&Qwen4PlantSkipQSA) == 0 && lw.IdxCompCount > groupBudget {
		nG := lw.IdxCompCount
		invSqrtIdx := float32(1.0 / math.Sqrt(float64(m.IdxHD)))
		p.dispatch(r.pipes.qsaScoreGroups, r.pipes.qsaScoreGroupsBGL, uint32(nG+63)/64, 1,
			r.qsaIdxQK, lw.IdxCompKeys, r.groupScores,
			p.uni([]uint32{uint32(nG), uint32(m.IdxNH), uint32(m.IdxHD), F32bits(invSqrtIdx)}))
		scores, err := r.readbackF32(r.groupScores, r.groupScoresRB, nG, p)
		if err != nil {
			return p, err
		}
		scored := make([]q4ScoredGroup, nG)
		for g := range nG {
			scored[g] = q4ScoredGroup{g: g, score: scores[g]}
		}
		sort.Slice(scored, func(i, j int) bool {
			if scored[i].score != scored[j].score {
				return scored[i].score > scored[j].score
			}
			return scored[i].g < scored[j].g
		})
		chosen := scored[:groupBudget]
		sort.Slice(chosen, func(i, j int) bool { return chosen[i].g < chosen[j].g })
		r.selHost = r.selHost[:0]
		for _, cg := range chosen {
			base := cg.g * m.IdxCR
			for off := range m.IdxCR {
				r.selHost = append(r.selHost, uint32(base+off))
			}
		}
		for t := nG * m.IdxCR; t <= pos; t++ {
			r.selHost = append(r.selHost, uint32(t))
		}
		r.c.queue.WriteBuffer(r.selPosBuf, 0, wgpu.ToBytes(r.selHost))
		nSel = uint32(len(r.selHost))
		useSel = 1
		p, err = r.newPass()
		if err != nil {
			return nil, err
		}
	}

	p.dispatch(r.pipes.qsaAttendSparse, r.pipes.qsaAttendSparseBGL, uint32(m.NumHeads), 1,
		r.qsaQ, lw.KCache, lw.VCache, r.selPosBuf, r.qsaGate, r.qsaCtx,
		p.uni([]uint32{uint32(m.NumHeads), uint32(m.NumKVHeads), uint32(m.HD), nSel, useSel, F32bits(m.AttnScale), 0, 0}))

	p.gemv(r.qsaCtx, qDim, lw.OProj, r.subOut)
	return p, nil
}

func (r *Qwen4Runner) encodeMoE(p *q4Pass, lw *Qwen4Layer) {
	m := &r.m
	p.quantize(r.mixed, m.Hidden)
	p.gemvQ(lw.Router, r.moeLogits)
	if lw.HasShared {
		p.gemvQ(lw.ShGate, r.moeShGate)
		p.gemvQ(lw.ShUp, r.moeShUp)
		p.gemvQ(lw.ShGateW, r.moeShGateLogit)
	}

	p.dispatch(r.c.moeRoutePipeline, r.c.moeRouteLayout, 1, 1,
		r.moeLogits, r.moeZeroBias, r.moeIdx, r.moeWgt,
		p.uni([]uint32{uint32(m.NumExperts), uint32(m.TopK), 0, BoolU32(m.NormTopK), F32bits(1.0), 0, 1, 0}))

	p.enc.ClearBuffer(r.subOut, 0, uint64(m.Hidden*4))
	expertPipe := func(s *ResidentStackedW8A8) (*wgpu.ComputePipeline, *wgpu.BindGroupLayout) {
		if s.w4 {
			return r.c.moeExpertW4Pipeline, r.c.moeExpertW4Layout
		}
		return r.c.moeExpertPipeline, r.c.moeExpertLayout
	}
	for slot := range m.TopK {
		// Re-quantize r.mixed if slot > 0 (r.qBuf/r.sBuf was overwritten by swigluQuant).
		if slot > 0 {
			p.quantize(r.mixed, m.Hidden)
		}
		gpl, gly := expertPipe(lw.ExpGate)
		gx, gy := GemvGrid(lw.ExpGate.rows)
		p.dispatch(gpl, gly, gx, gy, r.qBuf, lw.ExpGate.bq, r.sBuf, lw.ExpGate.bScales, r.moeGate, r.moeIdx, r.moeWgt,
			p.uni([]uint32{uint32(lw.ExpGate.kp), uint32(lw.ExpGate.rows), uint32(slot), 0}))

		upl, uly := expertPipe(lw.ExpUp)
		p.dispatch(upl, uly, gx, gy, r.qBuf, lw.ExpUp.bq, r.sBuf, lw.ExpUp.bScales, r.moeUp, r.moeIdx, r.moeWgt,
			p.uni([]uint32{uint32(lw.ExpUp.kp), uint32(lw.ExpUp.rows), uint32(slot), 0}))

		kp := PadK32(m.MoeInter)
		p.dispatch(r.c.swigluQuantPipeline, r.c.swigluQuantLayout, 1, 1,
			r.moeGate, r.moeUp, r.qBuf, r.sBuf, p.uni([]uint32{uint32(m.MoeInter), uint32(kp), 0, 0}))

		dpl, dly := expertPipe(lw.ExpDown)
		dgx, dgy := GemvGrid(lw.ExpDown.rows)
		p.dispatch(dpl, dly, dgx, dgy, r.qBuf, lw.ExpDown.bq, r.sBuf, lw.ExpDown.bScales, r.subOut, r.moeIdx, r.moeWgt,
			p.uni([]uint32{uint32(lw.ExpDown.kp), uint32(lw.ExpDown.rows), uint32(slot), 1}))
	}

	if lw.HasShared {
		kp := PadK32(m.SharedInter)
		p.dispatch(r.c.swigluQuantPipeline, r.c.swigluQuantLayout, 1, 1,
			r.moeShGate, r.moeShUp, r.qBuf, r.sBuf, p.uni([]uint32{uint32(m.SharedInter), uint32(kp), 0, 0}))
		p.gemvQ(lw.ShDown, r.moeShOut)
		p.dispatch(r.c.sharedGatePipeline, r.c.sharedGateLayout, uint32(m.Hidden+63)/64, 1,
			r.subOut, r.moeShOut, r.moeShGateLogit, p.uni([]uint32{uint32(m.Hidden), 0, 0, 0}))
	}
}
