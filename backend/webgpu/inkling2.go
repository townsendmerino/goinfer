//go:build gpu

//lint:file-ignore SA1019 Release is Close's deprecated alias, called here as before; it is deprecated for new code only.

package webgpu

import (
	"fmt"
	"math"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

var _ resident.Forward = (*inkling2Resident)(nil)

// inkling2Resident implements resident.Forward for Inkling 2 (inkling2, inkling2_loop) on WebGPU.
type inkling2Resident struct {
	c            *Context
	runner       *kernels.Inkling2Runner
	ctxCap       int
	hidden       int
	normEps      float64
	embedNorm    []float32
	embBuf       []float32
	finalSoftcap float32
	keep         []func()
}

func (ir *inkling2Resident) ContextCap() int { return ir.ctxCap }

func (ir *inkling2Resident) ResidentCaps() resident.Caps {
	return resident.Caps{ContextCap: ir.ctxCap}
}

func (ir *inkling2Resident) PrefillPath() (bool, string) {
	return false, "sequential — Inkling 2 runs per-token decode kernels on webgpu"
}

func (ir *inkling2Resident) VerifyPath() (bool, string) {
	return false, "sequential — Inkling 2 runs per-token decode kernels on webgpu"
}

// applyEmbedNorm copies emb[:hidden] into ir.embBuf and applies Inkling 2's embedding RMSNorm when present,
// leaving caller-owned emb untouched.
func (ir *inkling2Resident) applyEmbedNorm(emb []float32) []float32 {
	if len(ir.embedNorm) == 0 {
		return emb[:ir.hidden]
	}
	copy(ir.embBuf, emb[:ir.hidden])
	var ss float64
	for _, v := range ir.embBuf {
		ss += float64(v) * float64(v)
	}
	inv := 1 / math.Sqrt(ss/float64(ir.hidden)+ir.normEps)
	for i, v := range ir.embBuf {
		ir.embBuf[i] = float32(float64(v) * inv * float64(ir.embedNorm[i]))
	}
	return ir.embBuf
}

func (ir *inkling2Resident) Forward(embedding []float32, pos int) ([]float32, error) {
	if pos < 0 || pos >= ir.ctxCap {
		return nil, fmt.Errorf("gpu(inkling2): KV position %d exceeds resident context cap %d", pos, ir.ctxCap)
	}
	if len(embedding) < ir.hidden {
		return nil, fmt.Errorf("gpu(inkling2): embedding len %d < hidden %d", len(embedding), ir.hidden)
	}
	if pos == 0 {
		ir.Reset()
	}
	logits, err := ir.runner.Run(ir.applyEmbedNorm(embedding), pos)
	if err != nil {
		return nil, err
	}
	kernels.ApplySoftcap(logits, ir.finalSoftcap)
	return logits, nil
}

func (ir *inkling2Resident) ForwardN(embeddings [][]float32, startPos int) ([][]float32, error) {
	if len(embeddings) == 0 {
		return nil, nil
	}
	out := make([][]float32, len(embeddings))
	for i, emb := range embeddings {
		l, err := ir.Forward(emb, startPos+i)
		if err != nil {
			return nil, err
		}
		out[i] = l
	}
	return out, nil
}

func (ir *inkling2Resident) UploadKV(layer, base int, keys, vals []float32) error {
	return fmt.Errorf("gpu(inkling2): UploadKV is not supported for Inkling 2 short-conv state")
}

func (ir *inkling2Resident) TruncateTo(pos int) {
	if pos == 0 {
		ir.Reset()
	}
}

func (ir *inkling2Resident) Reset() {
	ir.runner.Reset()
}

func (ir *inkling2Resident) Close() error {
	if ir.runner != nil {
		ir.runner.Close()
		ir.runner = nil
	}
	for _, f := range ir.keep {
		f()
	}
	ir.keep = nil
	return nil
}

type inkling2Builder struct {
	bs   *webgpuBuild
	keep []func()
}

func (b *inkling2Builder) cleanup() {
	for _, f := range b.keep {
		f()
	}
	b.keep = nil
}

// upMat uploads a dense projection at its native precision, accepting group == K when K < W4a8GroupSize.
func (b *inkling2Builder) upMat(wm *linalg.WeightMat) (kernels.DecodeWeight, error) {
	if wm.Kind() == "int4" {
		N, K := wm.Rows(), wm.Cols()
		q4, q4s, group, _ := decoder.Int4F32(wm)
		if group != kernels.W4a8GroupSize && !(K < kernels.W4a8GroupSize && group == K) {
			return nil, fmt.Errorf("gpu(inkling2): int4 group %d unsupported for K=%d", group, K)
		}
		var rm *ResidentW4A8
		var err error
		if K%kernels.W4a8GroupSize == 0 {
			rm, err = b.bs.c.UploadW4A8Packed(q4, q4s, N, K)
		} else {
			nib := unpackInt4Nibbles(q4, N, K)
			rm, err = b.bs.c.UploadW4A8(nib, q4s, N, K)
		}
		if err != nil {
			return nil, err
		}
		b.keep = append(b.keep, func() { _ = rm.Close() })
		return rm, nil
	}
	dw, err := uploadProj(b.bs.c, wm)
	if err != nil {
		return nil, err
	}
	if cl, ok := dw.(interface{ Close() error }); ok {
		b.keep = append(b.keep, func() { _ = cl.Close() })
	}
	return dw, nil
}

func unpackInt4Nibbles(q4 []byte, N, K int) []uint8 {
	nib := make([]uint8, N*K)
	stride := (K + 1) / 2
	for r := range N {
		row := q4[r*stride:]
		dst := nib[r*K : r*K+K]
		for k := range K {
			v := row[k>>1]
			if k&1 == 0 {
				dst[k] = v & 0x0F
			} else {
				dst[k] = v >> 4
			}
		}
	}
	return nib
}

// buildStacked uploads nE expert matrices as one ResidentStackedW8A8, supporting both K%32==0 and
// narrow K < 32 (where group == K, e.g. inkling2-loop-tiny's K=16 down-projections).
func (b *inkling2Builder) buildStacked(nE int, get func(e int) *linalg.WeightMat) (*kernels.ResidentStackedW8A8, error) {
	w0 := get(0)
	N, K := w0.Rows(), w0.Cols()
	if w0.Kind() == "int4" && K%kernels.W4a8GroupSize != 0 {
		nib := make([][]uint8, nE)
		sc := make([][]float32, nE)
		for e := range nE {
			w := get(e)
			if w.Kind() != "int4" {
				return nil, fmt.Errorf("gpu(inkling2): expert %d kind %q (mixed; want int4)", e, w.Kind())
			}
			q4, q4s, group, _ := decoder.Int4F32(w)
			if group != kernels.W4a8GroupSize && !(K < kernels.W4a8GroupSize && group == K) {
				return nil, fmt.Errorf("gpu(inkling2): expert %d int4 group %d unsupported for K=%d", e, group, K)
			}
			nib[e] = unpackInt4Nibbles(q4, N, K)
			sc[e] = q4s
		}
		s, err := b.bs.c.UploadStackedExpertsInt4(nib, sc, nE, N, K)
		if err != nil {
			return nil, err
		}
		b.keep = append(b.keep, func() { _ = s.Close() })
		return s, nil
	}
	s, err := b.bs.buildStacked(nE, get, 1)
	if err != nil {
		return nil, err
	}
	b.keep = append(b.keep, func() { _ = s.Close() })
	return s, nil
}

func (b *inkling2Builder) upF32(v []float32) (*wgpu.Buffer, error) {
	return b.bs.up32(v)
}

func (b *inkling2Builder) upZero(line string, nBytes uint64) (*wgpu.Buffer, error) {
	buf, rel, err := b.bs.c.NewInkling2ZeroBuf(line, nBytes)
	if err != nil {
		return nil, err
	}
	b.keep = append(b.keep, rel)
	return buf, nil
}

func (b *inkling2Builder) uploadPhysLayer(pl *kernels.Inkling2PhysLayer, lw *darch.LayerWeights, swa bool, hidden, numExperts int, zeroRouterBias *wgpu.Buffer) error {
	x := lw.Inkling
	if x == nil {
		return fmt.Errorf("gpu(inkling2): physical layer has nil Inkling weights")
	}
	pl.SWA = swa
	var err error
	if pl.QProj, err = b.upMat(&lw.QProj); err != nil {
		return err
	}
	if pl.KProj, err = b.upMat(&lw.KProj); err != nil {
		return err
	}
	if pl.VProj, err = b.upMat(&lw.VProj); err != nil {
		return err
	}
	if pl.OProj, err = b.upMat(&lw.OProj); err != nil {
		return err
	}
	if pl.GProj, err = b.upMat(&lw.GProj); err != nil {
		return err
	}
	if pl.SinkProj, err = b.upMat(&x.SinkProj); err != nil {
		return err
	}
	if pl.Rel, err = b.upMat(&x.Rel); err != nil {
		return err
	}
	if !pl.SWA {
		if pl.KConvProj, err = b.upMat(&x.KConvProj); err != nil {
			return err
		}
		if pl.VConvProj, err = b.upMat(&x.VConvProj); err != nil {
			return err
		}
		if pl.KInpNorm, err = b.upF32(x.KInpNorm); err != nil {
			return err
		}
		if pl.VInpNorm, err = b.upF32(x.VInpNorm); err != nil {
			return err
		}
	}
	if pl.PreAttnNorm, err = b.upF32(lw.PreAttnNorm); err != nil {
		return err
	}
	if pl.PreMLPNorm, err = b.upF32(lw.PreMLPNorm); err != nil {
		return err
	}
	if pl.QClip, err = b.upF32(x.QClip); err != nil {
		return err
	}
	if pl.RelClip, err = b.upF32(x.RelClip); err != nil {
		return err
	}
	if pl.RelBias, err = b.upF32(x.RelBias); err != nil {
		return err
	}
	if pl.KConv, err = b.upF32(x.KConv); err != nil {
		return err
	}
	if pl.VConv, err = b.upF32(x.VConv); err != nil {
		return err
	}
	if pl.AttnConv, err = b.upF32(x.AttnConv); err != nil {
		return err
	}
	if pl.FFConv, err = b.upF32(x.FFConv); err != nil {
		return err
	}
	if len(x.AttnResQuery) > 0 {
		pl.AttnNQ = len(x.AttnResQuery) / hidden
		if pl.AttnResQuery, err = b.upF32(x.AttnResQuery); err != nil {
			return err
		}
	}
	if pl.FFNResQuery, err = b.upF32(x.FFNResQuery); err != nil {
		return err
	}
	if len(x.MsgQuery) > 0 {
		pl.HasCtrl = true
		if pl.MsgQuery, err = b.upF32(x.MsgQuery); err != nil {
			return err
		}
		for c := range 4 {
			if pl.CtrlDown[c], err = b.upF32(x.Ctrl[c].Down); err != nil {
				return err
			}
			if pl.CtrlGain[c], err = b.upF32(x.Ctrl[c].Gain); err != nil {
				return err
			}
			if pl.CtrlForget[c], err = b.upF32(x.Ctrl[c].Forget); err != nil {
				return err
			}
		}
	}
	if f32, ok := lw.Router.F32(); ok {
		if pl.RouterF32, err = b.upF32(f32); err != nil {
			return err
		}
	} else {
		if pl.RouterQ, err = b.upMat(&lw.Router); err != nil {
			return err
		}
	}
	if len(lw.RouterBias) > 0 {
		pl.HasRouterBias = true
		if pl.RouterBias, err = b.upF32(lw.RouterBias); err != nil {
			return err
		}
	} else {
		pl.RouterBias = zeroRouterBias
	}
	if pl.ExpGate, err = b.buildStacked(numExperts, func(e int) *linalg.WeightMat { return &lw.Experts[e].Gate }); err != nil {
		return err
	}
	if pl.ExpUp, err = b.buildStacked(numExperts, func(e int) *linalg.WeightMat { return &lw.Experts[e].Up }); err != nil {
		return err
	}
	pl.ExpDown, err = b.buildStacked(numExperts, func(e int) *linalg.WeightMat { return &lw.Experts[e].Down })
	return err
}

func (b *inkling2Builder) allocVisitState(km *kernels.Inkling2Model, a *darch.Architecture, p *archparts.Inkling2Params, ctxCap int) error {
	kvDim := a.NumKVHeads * a.HeadDim
	winFloats := (p.ConvK - 1) * (2*kvDim + 2*a.HiddenDim)
	var kvBytes uint64
	switch {
	case b.bs.kvI8:
		kvBytes = uint64(ctxCap * kvDim)
	case b.bs.kvF16:
		kvBytes = uint64(ctxCap * kvDim * 2)
	default:
		kvBytes = uint64(ctxCap * kvDim * 4)
	}
	var err error
	for l := range km.Visits {
		vs := &km.Visits[l]
		if vs.Win, err = b.upZero(mem.LineState, uint64(winFloats*4)); err != nil {
			return err
		}
		if vs.KCache, err = b.upZero(mem.LineKV, kvBytes); err != nil {
			return err
		}
		if vs.VCache, err = b.upZero(mem.LineKV, kvBytes); err != nil {
			return err
		}
		if b.bs.kvI8 {
			if vs.KVScale, err = b.upZero(mem.LineKV, uint64(2*ctxCap*a.NumKVHeads*4)); err != nil {
				return err
			}
		}
	}
	return nil
}

func buildInkling2Visits(p *archparts.Inkling2Params, layers [][]program.Op) (visits []kernels.Inkling2Visit, finalNormIdx, finalMixStates int, err error) {
	visits = make([]kernels.Inkling2Visit, len(layers))
	nNormed, nPrelude, nBank := 0, 0, 0
	for l, ops := range layers {
		if len(ops) != 1 || ops[0].Kind != program.OpInkling2 {
			return nil, 0, 0, fmt.Errorf("gpu(inkling2): visit %d has %d operations, want 1 opInkling2", l, len(ops))
		}
		ip := ops[0].Ink
		s := kernels.Inkling2Visit{Phys: ip.Phys, Pass: ip.Pass, SWA: ip.SWA, Boundary: ip.Boundary}
		if p.LoopPasses > 1 && ip.Phys == p.LoopStart {
			if ip.Pass == 0 {
				s.SavePrelude = true
				nPrelude = nNormed
			} else {
				s.LoadPrelude = true
				s.BankCopyFrom = nPrelude + 1
				s.BankCopyCount = max(0, nNormed-s.BankCopyFrom)
				nBank = s.BankCopyCount + 1
				nNormed = nPrelude
			}
		}
		if ip.Pass > 0 {
			s.NBank = nBank
		}
		s.AttnNormIdx = nNormed
		s.AttnMixStates = nNormed + 1
		if ip.Boundary {
			nNormed++
		}
		s.FFNNormIdx = nNormed
		s.FFNMixStates = nNormed + 1
		visits[l] = s
	}
	return visits, nNormed, nNormed + 1, nil
}

func buildInkling2Resident(bs *webgpuBuild) (*inkling2Resident, error) {
	w := bs.w
	a := w.Arch
	p := a.Inkling2
	hw := a.Inkling2Head
	if p == nil || hw == nil || a.MoE == nil {
		return nil, fmt.Errorf("gpu(inkling2): incomplete Inkling 2 architecture/weights")
	}
	mo := a.MoE
	if a.HeadDim > 512 || p.GateRank > 256 {
		return nil, fmt.Errorf("gpu(inkling2): head_dim=%d or gate_rank=%d exceeds kernel cap", a.HeadDim, p.GateRank)
	}
	if bs.kvI8 && a.HeadDim%4 != 0 {
		return nil, fmt.Errorf("gpu(inkling2): int8 KV requires head_dim%%4==0, got %d", a.HeadDim)
	}
	if bs.kvF16 && a.HeadDim%2 != 0 {
		return nil, fmt.Errorf("gpu(inkling2): f16 KV requires head_dim%%2==0, got %d", a.HeadDim)
	}
	visits, finalNormIdx, finalMixStates, err := buildInkling2Visits(p, bs.m.Program().Layers)
	if err != nil {
		return nil, err
	}
	maxStates := max(p.PhysLayers+1, finalMixStates)
	maxBank := 0
	if p.LoopPasses > 1 {
		maxBank = p.LoopEnd - p.LoopStart + 1
	}
	if maxStates > 128 || maxBank > 128 {
		return nil, fmt.Errorf("gpu(inkling2): depth states=%d or bank=%d exceed kernel max 128", maxStates, maxBank)
	}

	b := &inkling2Builder{bs: bs}
	fail := func(err error) (*inkling2Resident, error) {
		b.cleanup()
		return nil, err
	}
	lmHead := &w.LMHead
	if lmHead.Rows() == 0 {
		lmHead = &w.Embed
	}
	km := kernels.Inkling2Model{
		Hidden: a.HiddenDim, Vocab: a.VocabSize, LMHeadRows: lmHead.Rows(),
		NumHeads: a.NumHeads, NumKVHeads: a.NumKVHeads, HD: a.HeadDim,
		DRel: p.DRel, GateRank: p.GateRank, ConvK: p.ConvK,
		RelExtent: p.RelExtent, SlidingWindow: max(a.SlidingWindow, 0),
		NumExperts: mo.NumExperts, TopK: mo.TopK, MoeInter: mo.IntermediateDim,
		MaxStates: maxStates, MaxBank: maxBank,
		FinalNormIdx: finalNormIdx, FinalMixStates: finalMixStates,
		KVF16: bs.kvF16, KVI8: bs.kvI8,
		NormEps: float32(a.NormEps), AttnScale: float32(a.AttnScale),
		QKClip: float32(p.QKClip), RelClip: float32(p.RelClip),
		LogFloor: float32(p.LogFloor), LogAlpha: float32(p.LogAlpha),
		SituBeta: float32(p.SituBeta), SituUp: float32(p.SituLinearBeta),
		RoutedScale: float32(mo.RoutedScale),
		Phys:        make([]kernels.Inkling2PhysLayer, p.PhysLayers),
		Visits:      visits,
	}

	if km.OutputResQuery, err = b.upF32(hw.OutputResQuery); err != nil {
		return fail(err)
	}
	if km.FinalNorm, err = b.upF32(w.FinalNorm); err != nil {
		return fail(err)
	}
	if km.LMHead, err = b.upMat(lmHead); err != nil {
		return fail(err)
	}
	zeroRouterBias, err := b.upF32(make([]float32, mo.NumExperts))
	if err != nil {
		return fail(err)
	}

	built := make([]bool, p.PhysLayers)
	for l := range w.Layers {
		if a.WeightLayerOf(l) != l {
			continue
		}
		physIdx := visits[l].Phys
		if physIdx < 0 || physIdx >= p.PhysLayers || built[physIdx] {
			continue
		}
		built[physIdx] = true
		if err := b.uploadPhysLayer(&km.Phys[physIdx], &w.Layers[l], p.SWA[physIdx], a.HiddenDim, mo.NumExperts, zeroRouterBias); err != nil {
			return fail(fmt.Errorf("gpu(inkling2): physical layer %d (visit %d): %w", physIdx, l, err))
		}
	}
	for physIdx, ok := range built {
		if !ok {
			return fail(fmt.Errorf("gpu(inkling2): physical layer %d was not populated", physIdx))
		}
	}

	ctxCap := bs.rd.ctxCap
	if err := b.allocVisitState(&km, a, p, ctxCap); err != nil {
		return fail(err)
	}
	runner, err := kernels.NewInkling2Runner(bs.c, km, ctxCap)
	if err != nil {
		return fail(err)
	}
	b.keep = append(b.keep, bs.rd.keep...)
	bs.rd.keep = nil
	return &inkling2Resident{
		c: bs.c, runner: runner, ctxCap: ctxCap, hidden: a.HiddenDim,
		normEps: a.NormEps, embedNorm: hw.EmbedNorm, embBuf: make([]float32, a.HiddenDim),
		finalSoftcap: float32(a.FinalLogitSoftcap), keep: b.keep,
	}, nil
}
