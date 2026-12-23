//go:build darwin

package metal

import (
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"sync"
	"time"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// inkling2Resident holds the model-level pipelines, geometry, uniforms, per-token scratch, physical-layer weights
// (indexed by physical layer 0..PhysLayers-1, including the expert slot pools when paged), and static depth-mix
// visit schedule for an Inkling 2 decoder (inkling2, inkling2_loop).
type inkling2Resident struct {
	scratch scratchList

	pUnitRMS, pRep3, pAdd2, pDepthMix Pipeline
	pControl, pClipScale, pConvStep   Pipeline
	pAttend, pAttendF32, pAttendI8    Pipeline
	pSituQuant, pSituF32, pDownNarrow Pipeline
	pRouterF32, pRoute, pZero         Pipeline
	pProjCoal, pProjSA                Pipeline
	pGU, pDownWacc                    Pipeline
	nat                               *metalNativeKernels
	guR, downR                        int
	narrowDown                        bool
	w8                                bool

	physLayers, dRel, gateRank, convK int
	nH, nKV, hd, qDim, kvDim          int
	nE, topK, moeInter                int
	maxStates, maxBank                int
	finalNormIdx, finalMixStates      int
	normEpsHost                       float64
	embedNormHost                     []float32
	outputResQuery                    Buffer
	phys                              []inkling2PhysLayer
	visits                            []inkVisitSched

	// Per-token scratch buffers (allocated via scratchList on mem.LineScratch).
	states, prelude, bank, msgs     Buffer
	in, q, k, v, rel, sinks, dk, dv Buffer
	ctx, gate, res, ffIn, ff        Buffer
	rLogits, rIdx, rWgt             Buffer
	qAct, qSc, dummyF32             Buffer

	// Uniforms (allocated via scratchList on mem.LineScratch).
	uDRel, uGateRank, uConvK         Buffer
	uQDim, uKVDim, uHD, uNKV         Buffer
	uRelDim, uDynDim                 Buffer
	uNE, uTopK, uMoeInter, uMoeGU    Buffer
	uExtFull, uExtSWA                Buffer
	uEps1e6, uDepthScale             Buffer
	uQKClip, uRelClip                Buffer
	uLogFloor, uLogAlpha             Buffer
	uInvStaticDiv, uInvDynDiv        Buffer
	uSituBeta, uSituUp, uRoutedScale Buffer
	uCount                           []Buffer

	paged   bool
	slots   int
	slotIdx Buffer
	giwFile *os.File
	alias   *weightAlias
}

// inkling2PhysLayer holds one physical Inkling 2 layer's device weights and expert storage (stacked buffers when
// resident, or a shared LRU expertPool when paged). Looped visits reference the same physical layer.
type inkling2PhysLayer struct {
	swa                      bool
	attnNQ                   int
	hasCtrl                  bool
	qW, qS                   Buffer
	kW, kS                   Buffer
	vW, vS                   Buffer
	oW, oS                   Buffer
	gW, gS                   Buffer
	sinkW, sinkS             Buffer
	relW, relS               Buffer
	kcW, kcS                 Buffer
	vcW, vcS                 Buffer
	preAttnNorm, preMLPNorm  Buffer
	kInpNorm, vInpNorm       Buffer
	qClip, relClip, relBias  Buffer
	kConv, vConv             Buffer
	attnConv, ffConv         Buffer
	attnResQuery             Buffer
	ffnResQuery              Buffer
	msgQuery                 Buffer
	ctrlDown                 [4]Buffer
	ctrlGain                 [4]Buffer
	ctrlForget               [4]Buffer
	routerW, routerBias      Buffer
	expGuW, expGuS           Buffer
	expDW, expDS             Buffer
	guNative, downNative     linalg.Kind
	expGuScale, expDScale    Buffer
	uGuKBlocks, uDownKBlocks Buffer
	pool                     *expertPool
}

// inkling2VisitLayer holds one visit's reference to its physical layer and its own rolling short-convolution windows.
type inkling2VisitLayer struct {
	phys    *inkling2PhysLayer
	win     Buffer // [(convK-1)*(2*kvDim + 2*H)] f32 on mem.LineState
	slotWin []Buffer
}

type inkVisitSched struct {
	phys          int
	pass          int
	swa           bool
	boundary      bool
	savePrelude   bool
	loadPrelude   bool
	bankCopyFrom  int
	bankCopyCount int
	nBank         int
	attnNormIdx   int
	attnMixStates int
	ffnNormIdx    int
	ffnMixStates  int
}

func buildInkling2Schedule(p *archparts.Inkling2Params, layers [][]program.Op) (sched []inkVisitSched, finalNormIdx, finalMixStates int, err error) {
	sched = make([]inkVisitSched, len(layers))
	nNormed, nPrelude, nBank := 0, 0, 0
	for l, ops := range layers {
		if len(ops) != 1 || ops[0].Kind != program.OpInkling2 {
			return nil, 0, 0, fmt.Errorf("metal inkling2: visit %d has %d operations, want 1 opInkling2", l, len(ops))
		}
		ip := ops[0].Ink
		s := inkVisitSched{phys: ip.Phys, pass: ip.Pass, swa: ip.SWA, boundary: ip.Boundary}
		if p.LoopPasses > 1 && ip.Phys == p.LoopStart {
			if ip.Pass == 0 {
				s.savePrelude = true
				nPrelude = nNormed
			} else {
				s.loadPrelude = true
				s.bankCopyFrom = nPrelude + 1
				s.bankCopyCount = max(0, nNormed-s.bankCopyFrom)
				nBank = s.bankCopyCount + 1
				nNormed = nPrelude
			}
		}
		if ip.Pass > 0 {
			s.nBank = nBank
		}
		s.attnNormIdx = nNormed
		s.attnMixStates = nNormed + 1
		if ip.Boundary {
			nNormed++
		}
		s.ffnNormIdx = nNormed
		s.ffnMixStates = nNormed + 1
		sched[l] = s
	}
	return sched, nNormed, nNormed + 1, nil
}

// inkling2Limits is the kernels' ceilings against this model: the router's expert count, the head width, the depth-mix states
// and the loop bank. It returns the states and bank the scratch is sized to.
func inkling2Limits(a *darch.Architecture, nE, hd int) (maxStates, maxBank int, err error) {
	p := a.Inkling2
	if capE, _, _ := decoder.ResidentBackendMoECap("metal"); nE > capE {
		return 0, 0, fmt.Errorf("metal inkling2: nE=%d exceeds moe_route cap %d", nE, capE)
	}
	if hd > 512 {
		return 0, 0, fmt.Errorf("metal inkling2: head_dim %d exceeds kernel max 512", hd)
	}
	maxStates = p.PhysLayers + 1
	if maxStates > 128 {
		return 0, 0, fmt.Errorf("metal inkling2: depth states %d exceed kernel max 128", maxStates)
	}
	if p.GateRank > 256 {
		return 0, 0, fmt.Errorf("metal inkling2: gate_rank %d exceeds kernel max 256", p.GateRank)
	}
	if p.LoopPasses > 1 {
		maxBank = p.LoopEnd - p.LoopStart + 1
		if maxBank > 128 {
			return 0, 0, fmt.Errorf("metal inkling2: loop bank states %d exceed kernel max 128", maxBank)
		}
	}
	return maxStates, maxBank, nil
}

// inkling2Paging decides whether the build pages its experts and with how many slots a layer.
func inkling2Paging(m residentModel, plan metalCtxPlan, topK, nE int) (paged bool, slots int, err error) {
	if s := metalMoESlotsRequest(m, plan); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil || n < topK {
			return false, 0, fmt.Errorf("expert-slot request %q invalid (need integer >= topK=%d)", s, topK)
		}
		if n < nE || moePagedAllSlotsForTest {
			paged, slots = true, n
			if !pagedExpertsInt4(m) {
				return false, 0, errPagedExpertsNotInt4
			}
		}
	}

	return paged, slots, nil
}

func (ik *inkling2Resident) bindExpertLane(mainPipe func(string) Pipeline, H, moeInter int) {
	w8 := ik.w8
	if w8 {
		ik.pProjCoal, ik.pProjSA = mainPipe("gemv_w8a8_body"), mainPipe("gemv_w8a8_sa")
		ik.pGU, ik.pDownWacc = mainPipe("gemv_w8a8_moe"), mainPipe("gemv_w8a8_moe_wacc")
		if moeExpertRowsOn {
			if R := gemvRowsFor(2*moeInter, 4); R > 0 {
				ik.pGU, ik.guR = mainPipe(fmt.Sprintf("gemv_w8a8_moe_rows%d", R)), R
			}
			if R := gemvRowsFor(H, 4); R > 0 {
				ik.pDownWacc, ik.downR = mainPipe(fmt.Sprintf("gemv_w8a8_moe_wacc_rows%d", R)), R
			}
		}
	} else {
		ik.pProjCoal, ik.pProjSA = mainPipe("gemv_w4a8_coal"), mainPipe("gemv_w4a8_sa")
		if moeInter%32 == 0 {
			ik.pGU, ik.pDownWacc, ik.guR, ik.downR = moeExpertRows(mainPipe, 2*moeInter, H, true)
		} else {
			ik.pGU, _, ik.guR, _ = moeExpertRows(mainPipe, 2*moeInter, H, true)
			ik.narrowDown = true
		}
	}
}

// declareScratch lists the visit's per-token buffers and uniforms on ik.scratch, and returns the list.
func (ik *inkling2Resident) declareScratch(m residentModel, p *archparts.Inkling2Params, mo *darch.MoEConfig, slidingWindow, H int) *scratchList {
	win := max(slidingWindow, 0)
	extSWA := p.RelExtent
	if win > 0 {
		extSWA = min(p.RelExtent, win)
	}
	sc := &ik.scratch
	sc.f32(&ik.states, ik.maxStates*H)
	sc.f32(&ik.in, 3*H)
	sc.f32(&ik.q, ik.qDim)
	sc.f32(&ik.k, ik.kvDim)
	sc.f32(&ik.v, ik.kvDim)
	sc.f32(&ik.rel, ik.nH*p.DRel)
	sc.f32(&ik.sinks, ik.nH)
	sc.f32(&ik.dk, ik.nKV*p.ConvK)
	sc.f32(&ik.dv, ik.nKV*p.ConvK)
	sc.f32(&ik.ctx, ik.qDim)
	sc.f32(&ik.gate, ik.qDim)
	sc.f32(&ik.res, H)
	sc.f32(&ik.ffIn, H)
	sc.f32(&ik.ff, H)
	sc.f32(&ik.rLogits, ik.nE)
	sc.u32s(&ik.rIdx, make([]uint32, ik.topK))
	sc.f32(&ik.rWgt, ik.topK)
	if ik.maxBank > 0 {
		sc.f32(&ik.prelude, H)
		sc.f32(&ik.bank, ik.maxBank*H)
		sc.f32(&ik.msgs, 4*H)
	}

	sc.bytes(&ik.qAct, max(H, ik.qDim))
	sc.f32(&ik.qSc, 1)
	sc.f32Of(&ik.dummyF32, 0)
	sc.u32(&ik.uDRel, uint32(p.DRel))
	sc.u32(&ik.uGateRank, uint32(p.GateRank))
	sc.u32(&ik.uConvK, uint32(p.ConvK))
	sc.u32(&ik.uQDim, uint32(ik.qDim))
	sc.u32(&ik.uKVDim, uint32(ik.kvDim))
	sc.u32(&ik.uHD, uint32(ik.hd))
	sc.u32(&ik.uNKV, uint32(ik.nKV))
	sc.u32(&ik.uRelDim, uint32(ik.nH*p.DRel))
	sc.u32(&ik.uDynDim, uint32(ik.nKV*p.ConvK))
	sc.u32(&ik.uNE, uint32(ik.nE))
	sc.u32(&ik.uTopK, uint32(ik.topK))
	sc.u32(&ik.uMoeInter, uint32(ik.moeInter))
	sc.u32(&ik.uMoeGU, uint32(2*ik.moeInter))
	sc.u32(&ik.uExtFull, uint32(p.RelExtent))
	sc.u32(&ik.uExtSWA, uint32(extSWA))
	sc.f32Of(&ik.uEps1e6, 1e-6)
	sc.f32Of(&ik.uDepthScale, float32(1/math.Sqrt(float64(H))))
	sc.f32Of(&ik.uQKClip, float32(p.QKClip))
	sc.f32Of(&ik.uRelClip, float32(p.RelClip))
	sc.f32Of(&ik.uLogFloor, float32(p.LogFloor))
	sc.f32Of(&ik.uLogAlpha, float32(p.LogAlpha))
	sc.f32Of(&ik.uInvStaticDiv, float32(1/math.Sqrt(float64(p.ConvK+1))))
	sc.f32Of(&ik.uInvDynDiv, float32(1/math.Sqrt(float64(2*p.ConvK+1))))
	sc.f32Of(&ik.uSituBeta, float32(p.SituBeta))
	sc.f32Of(&ik.uSituUp, float32(p.SituLinearBeta))
	sc.f32Of(&ik.uRoutedScale, float32(mo.RoutedScale))

	maxCount := max(4, ik.topK, ik.maxStates, ik.maxBank)
	ik.uCount = make([]Buffer, maxCount+1)
	for c := range ik.uCount {
		sc.u32(&ik.uCount[c], uint32(c))
	}
	return sc
}

func buildInkling2(d *Device, m residentModel, plan metalCtxPlan, mainPipe func(string) Pipeline, H, nL int, preciseMath bool) (*inkling2Resident, error) {
	bv := m.BackendView()
	if bv.Weights().Arch.Inkling2 == nil {
		return nil, nil
	}
	w := bv.Weights()
	a := w.Arch
	p := a.Inkling2
	hw := a.Inkling2Head
	if p == nil || hw == nil || a.MoE == nil {
		return nil, fmt.Errorf("metal inkling2: missing Inkling2 parameters, head weights, or MoE config")
	}
	mo := a.MoE
	nH, nKV, hd := a.NumHeads, a.NumKVHeads, a.HeadDim
	qDim, kvDim := nH*hd, nKV*hd
	nE, topK, moeInter := mo.NumExperts, mo.TopK, mo.IntermediateDim
	maxStates, maxBank, err := inkling2Limits(a, nE, hd)
	if err != nil {
		return nil, err
	}
	sched, finalNormIdx, finalMixStates, err := buildInkling2Schedule(p, m.Program().Layers)
	if err != nil {
		return nil, err
	}

	paged, slots, err := inkling2Paging(m, plan, topK, nE)
	if err != nil {
		return nil, err
	}

	w8 := !paged && nativeInt8 && len(w.Layers) > 0 && w.Layers[0].QProj.Kind() == "int8"
	if w8 {
		if H%4 != 0 || qDim%4 != 0 || moeInter%4 != 0 {
			return nil, fmt.Errorf("metal inkling2 int8 needs hidden(%d), qDim(%d), moeInter(%d) all multiples of 4", H, qDim, moeInter)
		}
	} else {
		if H%32 != 0 || qDim%32 != 0 || moeInter%8 != 0 || (moeInter >= 32 && moeInter%32 != 0) || (moeInter < 32 && moeInter != 8 && moeInter != 16 && moeInter != 24) {
			return nil, fmt.Errorf("metal inkling2 int4 needs hidden(%d) and qDim(%d) multiples of 32 and moeInter(%d) multiple of 32 (or 8/16/24)", H, qDim, moeInter)
		}
	}

	compile := d.CompileLibrary
	if preciseMath {
		compile = d.CompileLibraryPrecise
	}
	lib, err := compile(inkling2Kernels, MSL3_1)
	if err != nil {
		return nil, err
	}
	arch := d.OpenLibraryArchive(inkling2Kernels, MSL3_1, preciseMath)
	defer arch.Close()
	inkPipe := func(name string) Pipeline {
		pl, e := d.NewComputePipelineCached(lib, name, arch)
		if e != nil {
			panic(fmt.Sprintf("metal inkling2 pipeline %s: %v", name, e))
		}
		return pl
	}

	ik := &inkling2Resident{
		pUnitRMS:       inkPipe("ink2_unit_rms_rows"),
		pRep3:          inkPipe("ink2_rep3"),
		pAdd2:          inkPipe("ink2_add2"),
		pDepthMix:      inkPipe("ink2_depth_mix"),
		pControl:       inkPipe("ink2_control"),
		pClipScale:     inkPipe("ink2_clip_scale"),
		pConvStep:      inkPipe("ink2_conv_step"),
		pAttend:        inkPipe("ink2_attend"),
		pAttendF32:     inkPipe("ink2_attend_f32"),
		pAttendI8:      inkPipe("ink2_attend_i8"),
		pSituQuant:     inkPipe("ink2_situ_quant"),
		pSituF32:       inkPipe("ink2_situ_f32"),
		pDownNarrow:    inkPipe("ink2_moe_down_wacc"),
		pRouterF32:     mainPipe("gemv_f32_f32"),
		pRoute:         mainPipe("moe_route_sg"),
		pZero:          mainPipe("zero_vec"),
		w8:             w8,
		physLayers:     p.PhysLayers,
		dRel:           p.DRel,
		gateRank:       p.GateRank,
		convK:          p.ConvK,
		nH:             nH,
		nKV:            nKV,
		hd:             hd,
		qDim:           qDim,
		kvDim:          kvDim,
		nE:             nE,
		topK:           topK,
		moeInter:       moeInter,
		maxStates:      maxStates,
		maxBank:        maxBank,
		finalNormIdx:   finalNormIdx,
		finalMixStates: finalMixStates,
		normEpsHost:    a.NormEps,
		embedNormHost:  hw.EmbedNorm,
		visits:         sched,
		paged:          paged,
		slots:          slots,
	}
	_ = arch.Flush()
	arch.Close()
	ik.bindExpertLane(mainPipe, H, moeInter)

	sc := ik.declareScratch(m, p, mo, bv.SlidingWindow(), H)
	if paged {
		sc.u32s(&ik.slotIdx, make([]uint32, topK))
		if modelKnob(m, "GOINFER_MOE_PREAD") != "0" {
			if gp := m.GiwPath(); gp != "" {
				if f, ferr := os.Open(gp); ferr == nil {
					ik.giwFile = f
				} else {
					logs.Warnf("metal inkling2: open(%s) failed (%v) — using mmap byte-copy", gp, ferr)
				}
			}
		}
	}
	return ik, nil
}

func (ik *inkling2Resident) uploadPhysLayers(d *Device, m residentModel, w *darch.Weights) error {
	a := w.Arch
	p := a.Inkling2
	ik.outputResQuery = NewBufferFloatsOn(mem.LineDense, d, a.Inkling2Head.OutputResQuery)
	ik.phys = make([]inkling2PhysLayer, p.PhysLayers)

	upProj := func(wm *linalg.WeightMat) (Buffer, Buffer, error) {
		if ik.w8 {
			return int8BufAOn(mem.LineDense, d, ik.alias, wm)
		}
		return int4BufAOn(mem.LineDense, d, ik.alias, wm)
	}

	built := make([]bool, p.PhysLayers)
	for l := range w.Layers {
		if a.WeightLayerOf(l) != l {
			continue
		}
		vis := ik.visits[l]
		physIdx := vis.phys
		if physIdx < 0 || physIdx >= p.PhysLayers || built[physIdx] {
			continue
		}
		built[physIdx] = true
		lw := &w.Layers[l]
		x := lw.Inkling
		if x == nil {
			return fmt.Errorf("metal inkling2: physical layer %d (visit %d) has nil Inkling weights", physIdx, l)
		}
		pl := &ik.phys[physIdx]
		pl.swa = p.SWA[physIdx]
		var err error
		if pl.qW, pl.qS, err = upProj(&lw.QProj); err != nil {
			return err
		}
		if pl.kW, pl.kS, err = upProj(&lw.KProj); err != nil {
			return err
		}
		if pl.vW, pl.vS, err = upProj(&lw.VProj); err != nil {
			return err
		}
		if pl.oW, pl.oS, err = upProj(&lw.OProj); err != nil {
			return err
		}
		if pl.gW, pl.gS, err = upProj(&lw.GProj); err != nil {
			return err
		}
		if pl.sinkW, pl.sinkS, err = upProj(&x.SinkProj); err != nil {
			return err
		}
		if pl.relW, pl.relS, err = upProj(&x.Rel); err != nil {
			return err
		}
		if !pl.swa {
			if pl.kcW, pl.kcS, err = upProj(&x.KConvProj); err != nil {
				return err
			}
			if pl.vcW, pl.vcS, err = upProj(&x.VConvProj); err != nil {
				return err
			}
			pl.kInpNorm = NewBufferFloatsOn(mem.LineDense, d, x.KInpNorm)
			pl.vInpNorm = NewBufferFloatsOn(mem.LineDense, d, x.VInpNorm)
		}
		pl.preAttnNorm = NewBufferFloatsOn(mem.LineDense, d, lw.PreAttnNorm)
		pl.preMLPNorm = NewBufferFloatsOn(mem.LineDense, d, lw.PreMLPNorm)
		pl.qClip = NewBufferFloatsOn(mem.LineDense, d, x.QClip)
		pl.relClip = NewBufferFloatsOn(mem.LineDense, d, x.RelClip)
		pl.relBias = NewBufferFloatsOn(mem.LineDense, d, x.RelBias)
		pl.kConv = NewBufferFloatsOn(mem.LineDense, d, x.KConv)
		pl.vConv = NewBufferFloatsOn(mem.LineDense, d, x.VConv)
		pl.attnConv = NewBufferFloatsOn(mem.LineDense, d, x.AttnConv)
		pl.ffConv = NewBufferFloatsOn(mem.LineDense, d, x.FFConv)
		if len(x.AttnResQuery) > 0 {
			pl.attnNQ = len(x.AttnResQuery) / a.HiddenDim
			pl.attnResQuery = NewBufferFloatsOn(mem.LineDense, d, x.AttnResQuery)
		}
		pl.ffnResQuery = NewBufferFloatsOn(mem.LineDense, d, x.FFNResQuery)
		if len(x.MsgQuery) > 0 {
			pl.hasCtrl = true
			pl.msgQuery = NewBufferFloatsOn(mem.LineDense, d, x.MsgQuery)
			for c := range 4 {
				pl.ctrlDown[c] = NewBufferFloatsOn(mem.LineDense, d, x.Ctrl[c].Down)
				pl.ctrlGain[c] = NewBufferFloatsOn(mem.LineDense, d, x.Ctrl[c].Gain)
				pl.ctrlForget[c] = NewBufferFloatsOn(mem.LineDense, d, x.Ctrl[c].Forget)
			}
		}
		pl.routerW = f32MatOn(mem.LineDense, d, &lw.Router)
		if len(lw.RouterBias) > 0 {
			pl.routerBias = NewBufferFloatsOn(mem.LineDense, d, lw.RouterBias)
		} else {
			pl.routerBias = NewBufferFloatsOn(mem.LineDense, d, make([]float32, ik.nE))
		}
		if err := ik.uploadPhysExperts(d, m, pl, lw.Experts); err != nil {
			return err
		}
	}
	for physIdx, ok := range built {
		if !ok {
			return fmt.Errorf("metal inkling2: physical layer %d was not populated", physIdx)
		}
	}
	return nil
}

func (ik *inkling2Resident) uploadPhysExperts(d *Device, m residentModel, pl *inkling2PhysLayer, experts []archparts.ExpertWeights) error {
	if handled, err := ik.uploadPhysNativeExperts(d, pl, experts); handled {
		return err
	}
	if ik.paged {
		gw0, gs0, ok1 := int4DirectWords(&experts[0].Gate)
		uw0, us0, ok1u := int4DirectWords(&experts[0].Up)
		dw0, ds0, ok2 := int4DirectWords(&experts[0].Down)
		if !ok1 || !ok1u || !ok2 {
			return errPagedExpertsNotInt4
		}
		nGuW, nGuS := len(gw0)+len(uw0), len(gs0)+len(us0)
		stage := func(e int) ([]byte, []uint16, []byte, []uint16) {
			gw, _ := int4DirectBytesOnly(&experts[e].Gate)
			uw, _ := int4DirectBytesOnly(&experts[e].Up)
			dw, _ := int4DirectBytesOnly(&experts[e].Down)
			return slices.Concat(gw, uw), slices.Concat(experts[e].Gate.Int4ScalesF16(), experts[e].Up.Int4ScalesF16()),
				dw, experts[e].Down.Int4ScalesF16()
		}
		pl.pool = newExpertPool(d, ik.slots, nGuW, nGuS, len(dw0), len(ds0), stage)
		if ik.giwFile != nil {
			type expertSpan struct {
				gOff, uOff, dOff    int64
				gLen, uLen, dLen    int
				gsOff, usOff, dsOff int64
			}
			spans := make([]expertSpan, len(experts))
			resolved, scalesInFile := true, true
			for ei := range experts {
				gq, _, _, okg := experts[ei].Gate.Int4F16()
				uq, _, _, oku := experts[ei].Up.Int4F16()
				dq, _, _, okd := experts[ei].Down.Int4F16()
				if !okg || !oku || !okd {
					resolved = false
					break
				}
				gOff, ok1 := m.MmapByteOffset(gq)
				uOff, ok2 := m.MmapByteOffset(uq)
				dOff, ok3 := m.MmapByteOffset(dq)
				if !ok1 || !ok2 || !ok3 {
					resolved = false
					break
				}
				spans[ei] = expertSpan{gOff: gOff, uOff: uOff, dOff: dOff, gLen: len(gq), uLen: len(uq), dLen: len(dq)}
				var okgs, okus, okds bool
				spans[ei].gsOff, okgs = scaleFileOffset(m, experts[ei].Gate.Int4ScalesF16())
				spans[ei].usOff, okus = scaleFileOffset(m, experts[ei].Up.Int4ScalesF16())
				spans[ei].dsOff, okds = scaleFileOffset(m, experts[ei].Down.Int4ScalesF16())
				scalesInFile = scalesInFile && okgs && okus && okds
			}
			if resolved {
				fd := int(ik.giwFile.Fd())
				pool := pl.pool
				pool.stagePread = func(ei int, sl expertSlot) {
					sp := spans[ei]
					var wg sync.WaitGroup
					var errG, errU, errD, errGS, errUS, errDS error
					wg.Go(func() { errG = preadRangeIntoPoolSlot(fd, pool.guW, sl.slot, pool.nGuW, 0, sp.gOff, sp.gLen) })
					wg.Go(func() { errU = preadRangeIntoPoolSlot(fd, pool.guW, sl.slot, pool.nGuW, sp.gLen, sp.uOff, sp.uLen) })
					wg.Go(func() { errD = preadRangeIntoPoolSlot(fd, pool.dW, sl.slot, pool.nDW, 0, sp.dOff, sp.dLen) })
					gsLen := 2 * len(experts[ei].Gate.Int4ScalesF16())
					if scalesInFile {
						wg.Go(func() { errGS = preadScalesIntoPoolSlot(fd, pool.guS, sl.slot, pool.nGuS, 0, sp.gsOff, gsLen) })
						wg.Go(func() {
							errUS = preadScalesIntoPoolSlot(fd, pool.guS, sl.slot, pool.nGuS, gsLen, sp.usOff, 2*pool.nGuS-gsLen)
						})
						wg.Go(func() { errDS = preadScalesIntoPoolSlot(fd, pool.dS, sl.slot, pool.nDS, 0, sp.dsOff, 2*pool.nDS) })
					}
					wg.Wait()
					for _, e := range []struct {
						what string
						err  error
					}{{"gate", errG}, {"up", errU}, {"down", errD}, {"gate scales", errGS}, {"up scales", errUS}, {"down scales", errDS}} {
						if e.err != nil {
							panic(fmt.Sprintf("metal inkling2 pread %s expert %d: %v", e.what, ei, e.err))
						}
					}
					if scalesInFile {
						pool.scalePreads.Add(1)
						return
					}
					gs := experts[ei].Gate.Int4ScalesF16()
					base := sl.slot * pool.nGuS * 2
					copyU16sToBuf(pool.guS.At(base), gs)
					copyU16sToBuf(pool.guS.At(base+2*len(gs)), experts[ei].Up.Int4ScalesF16())
					copyU16sToBuf(sl.dS, experts[ei].Down.Int4ScalesF16())
				}
			}
		}
		return nil
	}

	guMats := make([]*linalg.WeightMat, 0, 2*len(experts))
	downMats := make([]*linalg.WeightMat, 0, len(experts))
	for e := range experts {
		guMats = append(guMats, &experts[e].Gate, &experts[e].Up)
		downMats = append(downMats, &experts[e].Down)
	}
	if ik.w8 {
		pl.expGuW, pl.expGuS = int8ConcatOn(mem.LineExperts, d, ik.alias, guMats...)
		pl.expDW, pl.expDS = int8ConcatOn(mem.LineExperts, d, ik.alias, downMats...)
		return nil
	}
	pl.expGuW, pl.expGuS = int4ConcatOn(mem.LineExperts, d, guMats...)
	if !ik.narrowDown {
		pl.expDW, pl.expDS = int4ConcatOn(mem.LineExperts, d, downMats...)
		return nil
	}
	var err error
	pl.expDW, pl.expDS, err = ink2NarrowInt4Concat(mem.LineExperts, d, downMats...)
	return err
}

// ink2NarrowInt4Concat stacks group-32 int4 (or int8 re-quantized to group-32 int4) matrices whose column width K is a
// multiple of 8 under 32 (such as inkling2-loop-tiny's K=16 expert down-projections), keeping the exact byte layout
// linalg.WrapInt4 stores (K/8 words and 1 f16 scale per row).
func ink2NarrowInt4Concat(line string, d *Device, wms ...*linalg.WeightMat) (Buffer, Buffer, error) {
	var totalWords, totalScales int
	for _, w := range wms {
		n, k := w.Rows(), w.Cols()
		if k <= 0 || k%8 != 0 {
			return Buffer{}, Buffer{}, fmt.Errorf("metal inkling2: narrow W4A8 needs K%%8==0, got K=%d", k)
		}
		totalWords += n * (k / 8)
		totalScales += n * ((k + 31) / 32)
	}
	wb := gpu.NewBufferLenOfOn[uint32](d, line, totalWords)
	sb := gpu.NewBufferLenOfOn[uint16](d, line, totalScales)
	words, scales := wb.U32s(), sb.U16s()
	for _, w := range wms {
		n, k := w.Rows(), w.Cols()
		nw, ns := n*(k/8), n*((k+31)/32)
		if q4, q4s16, group, ok := w.Int4F16(); ok && (group == 32 || group == k) {
			if len(q4) > 0 {
				copy(unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), len(q4)), q4)
			}
			copy(scales[:ns], q4s16)
		} else if q8, sc, _, ok := w.Int8(); ok {
			row := make([]float32, 32)
			var sd [1]float32
			var packWords [4]uint32
			wpr := k / 8
			for r := range n {
				clear(row)
				for c := range k {
					row[c] = float32(q8[r*k+c]) * sc[r]
				}
				kernels.PackW4A8RowInto(row, packWords[:], sd[:])
				copy(words[r*wpr:(r+1)*wpr], packWords[:wpr])
				scales[r] = f32ToF16(sd[0])
			}
		} else {
			return Buffer{}, Buffer{}, fmt.Errorf("metal inkling2: expert weight kind %q not int4 or int8", w.Kind())
		}
		words, scales = words[nw:], scales[ns:]
	}
	return wb, sb, nil
}

func buildInkling2VisitLayer(d *Device, m residentModel, l int, ik *inkling2Resident) (*inkling2VisitLayer, error) {
	specs := stateSpecsOf(m, l)
	if len(specs) != 1 || specs[0].Name != "window" {
		return nil, fmt.Errorf("metal inkling2: visit %d state specs %v, want single window buffer", l, specs)
	}
	win := NewBufferFloatsOn(mem.LineState, d, make([]float32, specs[0].Floats))
	return &inkling2VisitLayer{
		phys: &ik.phys[ik.visits[l].phys],
		win:  win,
	}, nil
}

func (r *resident) applyInkling2EmbedNorm(dst []float32) {
	if r.ink == nil || len(r.ink.embedNormHost) == 0 {
		return
	}
	normact.RMS(dst, r.ink.embedNormHost, 1, r.H, r.ink.normEpsHost, false)
}

func (r *resident) resetInkling2() {
	if r.ink == nil {
		return
	}
	for l := range r.layers {
		if iv := r.layers[l].ink; iv != nil {
			clear(iv.win.Floats())
		}
	}
}

func (r *resident) allocInkling2Slots(m residentModel, n int) error {
	if r.ink == nil || n < 2 {
		return nil
	}
	for i := range r.layers {
		I := r.layers[i].ink
		if I == nil {
			continue
		}
		I.slotWin = []Buffer{I.win}
		for range n - 1 {
			win, err := stateWindowOn(r.d, m, i)
			if err != nil {
				return err
			}
			I.slotWin = append(I.slotWin, win)
		}
	}
	return nil
}

func (r *resident) inkProj(e *Encoder, rows, K int, wB, sB, aq, aSc, out, uK Buffer) {
	ik := r.ink
	if rows%8 == 0 && 2*K <= r.d.MaxThreadgroupMemoryLength() {
		e.DispatchTG(ik.pProjSA, rows*32, 256, 2*K, wB, sB, aq, aSc, out, uK)
		return
	}
	e.Dispatch(ik.pProjCoal, rows*32, 32, wB, sB, aq, aSc, out, uK)
}

// encodeInkling2Phase1 encodes one Inkling 2 visit from the partial block in x through the SITU MoE router, leaving
// rIdx and rWgt populated on-device and the quantized expert input in r.mq/r.mSc.
func (r *resident) encodeInkling2Phase1(e *Encoder, l int, L *residLayer, x, uPos, uNKeys Buffer) {
	ik := r.ink
	iv := L.ink
	pl := iv.phys
	vs := &ik.visits[l]
	H := r.H

	if vs.savePrelude {
		e.Dispatch(r.pCopyVec, H, 256, x, ik.prelude, r.uH)
	} else if vs.loadPrelude {
		if vs.bankCopyCount > 0 {
			nFloats := vs.bankCopyCount * H
			for j := range vs.bankCopyCount {
				_ = nFloats
				e.Dispatch(r.pCopyVec, H, 256, ik.states.At((vs.bankCopyFrom+j)*H*4), ik.bank.At(j*H*4), r.uH)
			}
		}
		e.Dispatch(ik.pUnitRMS, 256, 256, x, ik.bank.At(vs.bankCopyCount*H*4), r.uH, ik.uEps1e6)
		e.Dispatch(r.pCopyVec, H, 256, ik.prelude, x, r.uH)
	}

	// states = append(normed, unitRMS(x))
	e.Dispatch(ik.pUnitRMS, 256, 256, x, ik.states.At(vs.attnNormIdx*H*4), r.uH, ik.uEps1e6)

	// Depth mix for attention inputs (q, k, v).
	if pl.attnNQ > 0 {
		rep3 := ik.uCount[0]
		if pl.attnNQ == 1 {
			rep3 = ik.uCount[1]
		}
		e.Dispatch(ik.pDepthMix, pl.attnNQ*256, 256, pl.attnResQuery, ik.states, ik.in, r.uH,
			ik.uCount[vs.attnMixStates], ik.uDepthScale, rep3)
	} else {
		e.Dispatch(ik.pRep3, (H+255)/256*256, 256, x, ik.in, r.uH)
	}

	// Cross-pass message controllers on pass > 0.
	if vs.pass > 0 && pl.hasCtrl {
		e.Dispatch(ik.pDepthMix, 4*256, 256, pl.msgQuery, ik.bank, ik.msgs, r.uH,
			ik.uCount[vs.nBank], ik.uDepthScale, ik.uCount[0])
		for j := range 3 {
			e.Dispatch(ik.pControl, 256, 256, ik.in.At(j*H*4), ik.msgs.At(j*H*4),
				pl.ctrlDown[j], pl.ctrlGain[j], pl.ctrlForget[j], r.uH, ik.uGateRank)
		}
	}

	// Input norms + Q/K/V/Rel/Sink/G/DynConv projections.
	// xq = RMS(in[0], PreAttnNorm) -> qAct/qSc -> QProj, Rel, SinkProj, GProj.
	e.Dispatch(r.pRms, tgReduceNorm, tgReduceNorm, ik.in, pl.preAttnNorm, ik.qAct, ik.qSc, r.uH, r.uEps, r.uZero)
	r.inkProj(e, ik.qDim, H, pl.qW, pl.qS, ik.qAct, ik.qSc, ik.q, r.uH)
	r.inkProj(e, ik.nH*ik.dRel, H, pl.relW, pl.relS, ik.qAct, ik.qSc, ik.rel, r.uH)
	r.inkProj(e, ik.nH, H, pl.sinkW, pl.sinkS, ik.qAct, ik.qSc, ik.sinks, r.uH)
	r.inkProj(e, ik.qDim, H, pl.gW, pl.gS, ik.qAct, ik.qSc, ik.gate, r.uH)

	// xk = RMS(in[1], kNorm) -> qAct/qSc -> KProj (+ KConvProj on !swa).
	kNorm, vNorm := pl.preAttnNorm, pl.preAttnNorm
	if !pl.swa {
		kNorm, vNorm = pl.kInpNorm, pl.vInpNorm
	}
	e.Dispatch(r.pRms, tgReduceNorm, tgReduceNorm, ik.in.At(H*4), kNorm, ik.qAct, ik.qSc, r.uH, r.uEps, r.uZero)
	r.inkProj(e, ik.kvDim, H, pl.kW, pl.kS, ik.qAct, ik.qSc, ik.k, r.uH)
	if !pl.swa {
		r.inkProj(e, ik.nKV*ik.convK, H, pl.kcW, pl.kcS, ik.qAct, ik.qSc, ik.dk, r.uH)
	}

	// xv = RMS(in[2], vNorm) -> qAct/qSc -> VProj (+ VConvProj on !swa).
	e.Dispatch(r.pRms, tgReduceNorm, tgReduceNorm, ik.in.At(2*H*4), vNorm, ik.qAct, ik.qSc, r.uH, r.uEps, r.uZero)
	r.inkProj(e, ik.kvDim, H, pl.vW, pl.vS, ik.qAct, ik.qSc, ik.v, r.uH)
	if !pl.swa {
		r.inkProj(e, ik.nKV*ik.convK, H, pl.vcW, pl.vcS, ik.qAct, ik.qSc, ik.dv, r.uH)
	}

	// Clips, short convolutions on K and V, per-KV-head UnitRMS on V, and log position scale on !swa.
	applyTau := ik.uCount[0]
	hasDyn := ik.uCount[0]
	invKVDiv := ik.uInvStaticDiv
	dkBuf, dvBuf := ik.dummyF32, ik.dummyF32
	if !pl.swa {
		applyTau = ik.uCount[1]
		hasDyn = ik.uCount[1]
		invKVDiv = ik.uInvDynDiv
		dkBuf, dvBuf = ik.dk, ik.dv
	}
	kWinOff := 0
	vWinOff := (ik.convK - 1) * ik.kvDim * 4
	attnWinOff := (ik.convK - 1) * (2 * ik.kvDim) * 4

	e.Dispatch(ik.pClipScale, ik.nH*32, 32, ik.q, pl.qClip, ik.uHD, ik.uCount[1], ik.uQKClip,
		applyTau, uPos, ik.uLogFloor, ik.uLogAlpha)
	e.Dispatch(ik.pConvStep, (ik.kvDim+255)/256*256, 256, ik.k, pl.kConv, dkBuf, iv.win.At(kWinOff),
		ik.uKVDim, ik.uConvK, ik.uHD, hasDyn, invKVDiv)
	e.Dispatch(ik.pClipScale, ik.nKV*32, 32, ik.k, ik.dummyF32, ik.uHD, ik.uCount[0], ik.uQKClip,
		ik.uCount[0], uPos, ik.uLogFloor, ik.uLogAlpha)
	e.Dispatch(ik.pConvStep, (ik.kvDim+255)/256*256, 256, ik.v, pl.vConv, dvBuf, iv.win.At(vWinOff),
		ik.uKVDim, ik.uConvK, ik.uHD, hasDyn, invKVDiv)
	e.Dispatch(ik.pUnitRMS, ik.nKV*256, 256, ik.v, ik.v, ik.uHD, r.uEps)
	e.Dispatch(ik.pClipScale, ik.nH*32, 32, ik.rel, pl.relClip, ik.uDRel, ik.uCount[1], ik.uRelClip,
		applyTau, uPos, ik.uLogFloor, ik.uLogAlpha)

	// KV cache store for visit l + relative-bias attention + sigmoid output gate.
	ktWrite, ktRead := r.kvKT(l), r.kvKTRead(l)
	uWin, uExt := r.uZero, ik.uExtFull
	if pl.swa {
		uWin, uExt = r.uWindow, ik.uExtSWA
	}
	if r.kvI8 {
		e.Dispatch(r.pKvI8, ik.nKV, ik.nKV, ik.k, ik.v, r.kc[l], r.vc[l], r.ks[l], r.vs[l],
			ik.uNKV, ik.uHD, uPos, ktWrite)
		e.Dispatch(ik.pAttendI8, ik.nH*tgReduceAttn, tgReduceAttn, ik.q, r.kc[l], r.vc[l], r.ks[l], r.vs[l],
			ik.rel, pl.relBias, ik.sinks, ik.gate, ik.ctx, r.uNH, ik.uNKV, ik.uHD, ik.uDRel,
			uExt, uWin, uNKeys, r.uScale, ktRead)
	} else {
		e.Dispatch(r.pKv, ik.kvDim, 64, ik.k, ik.v, r.kc[l], r.vc[l], ik.uKVDim, uPos, ktWrite)
		attPipe := ik.pAttend
		if r.kvF32 {
			attPipe = ik.pAttendF32
		}
		e.Dispatch(attPipe, ik.nH*tgReduceAttn, tgReduceAttn, ik.q, r.kc[l], r.vc[l],
			ik.rel, pl.relBias, ik.sinks, ik.gate, ik.ctx, r.uNH, ik.uNKV, ik.uHD, ik.uDRel,
			uExt, uWin, uNKeys, r.uScale, ktRead)
	}

	// OProj + AttnConv + block boundary / residual update.
	e.Dispatch(r.pQv, 256, 256, ik.ctx, ik.qAct, ik.qSc, ik.uQDim)
	r.inkProj(e, H, ik.qDim, pl.oW, pl.oS, ik.qAct, ik.qSc, ik.res, ik.uQDim)
	e.Dispatch(ik.pConvStep, (H+255)/256*256, 256, ik.res, pl.attnConv, ik.dummyF32, iv.win.At(attnWinOff),
		r.uH, ik.uConvK, ik.uHD, ik.uCount[0], ik.uInvStaticDiv)
	if !vs.boundary {
		e.Dispatch(r.pRes, H, 256, ik.res, x)
	}

	// FFN depth mix + optional cross-pass controller + PreMLPNorm + f32 router + top-k route + expert input quant.
	e.Dispatch(ik.pUnitRMS, 256, 256, ik.res, ik.states.At(vs.ffnNormIdx*H*4), r.uH, ik.uEps1e6)
	e.Dispatch(ik.pDepthMix, 256, 256, pl.ffnResQuery, ik.states, ik.ffIn, r.uH,
		ik.uCount[vs.ffnMixStates], ik.uDepthScale, ik.uCount[0])
	if vs.pass > 0 && pl.hasCtrl {
		e.Dispatch(ik.pControl, 256, 256, ik.ffIn, ik.msgs.At(3*H*4),
			pl.ctrlDown[3], pl.ctrlGain[3], pl.ctrlForget[3], r.uH, ik.uGateRank)
	}
	e.Dispatch(r.pRmsF32, tgReduceNorm, tgReduceNorm, ik.ffIn, pl.preMLPNorm, r.uH, r.uEps, r.uZero)
	e.Dispatch(ik.pRouterF32, ik.nE*32, 32, pl.routerW, ik.ffIn, ik.rLogits, r.uH)
	e.Dispatch(ik.pRoute, 32, 32, ik.rLogits, pl.routerBias, ik.rIdx, ik.rWgt,
		ik.uNE, ik.uTopK, ik.uCount[1], ik.uCount[1], ik.uRoutedScale, ik.uCount[1], ik.uCount[1])
	e.Dispatch(r.pQv, 256, 256, ik.ffIn, r.mq, r.mSc, r.uH)
}

func (r *resident) encodeInkling2Experts(e *Encoder, pl *inkling2PhysLayer, guW, guS, dW, dS, wgtIdx Buffer) {
	ik := r.ink
	e.Dispatch(ik.pZero, r.H, 256, ik.ff)
	for j := range ik.topK {
		if pl.guNative != "" {
			ik.encodeNativeExpert(e, pl.guNative, false, guW, ik.ffIn, pl.expGuScale, wgtIdx, ik.rIdx, ik.rWgt,
				ik.uCount[j], ik.uMoeGU, pl.uGuKBlocks, r.gu, 2*ik.moeInter)
		} else {
			e.DispatchTG(ik.pGU, rowsGrid(2*ik.moeInter, ik.guR), 256, r.H*2, guW, guS,
				r.mq, r.mSc, r.gu, r.uH, wgtIdx, ik.uCount[j], ik.uMoeGU)
		}
		if pl.downNative != "" {
			e.Dispatch(ik.pSituF32, (ik.moeInter+255)/256*256, 256, r.gu, r.gu.At(ik.moeInter*4), r.gu,
				ik.uMoeInter, ik.uSituBeta, ik.uSituUp)
			ik.encodeNativeExpert(e, pl.downNative, true, dW, r.gu, pl.expDScale, wgtIdx, ik.rIdx, ik.rWgt,
				ik.uCount[j], r.uH, pl.uDownKBlocks, ik.ff, r.H)
			continue
		}
		e.Dispatch(ik.pSituQuant, 256, 256, r.gu, r.gu.At(ik.moeInter*4), r.dq, r.dSc,
			ik.uMoeInter, ik.uSituBeta, ik.uSituUp)
		if ik.narrowDown {
			e.Dispatch(ik.pDownNarrow, r.H*32, 32, dW, dS, r.dq, r.dSc, ik.ff,
				ik.uMoeInter, wgtIdx, ik.rWgt, ik.uCount[j], r.uH)
		} else {
			e.DispatchTG(ik.pDownWacc, rowsGrid(r.H, ik.downR), 256, ik.moeInter*2, dW, dS,
				r.dq, r.dSc, ik.ff, ik.uMoeInter, wgtIdx, ik.rWgt, ik.uCount[j], r.uH)
		}
	}
}

func (r *resident) encodeInkling2Tail(e *Encoder, L *residLayer, x Buffer) {
	ik := r.ink
	iv := L.ink
	pl := iv.phys
	H := r.H
	ffWinOff := (ik.convK - 1) * (2*ik.kvDim + H) * 4
	e.Dispatch(ik.pConvStep, (H+255)/256*256, 256, ik.ff, pl.ffConv, ik.dummyF32, iv.win.At(ffWinOff),
		r.uH, ik.uConvK, ik.uHD, ik.uCount[0], ik.uInvStaticDiv)
	e.Dispatch(ik.pAdd2, (H+255)/256*256, 256, x, ik.res, ik.ff, r.uH)
}

func (r *resident) checkInkling2Walk(l int, L *residLayer, st layerStep, ops []program.Op) error {
	if st != stepInkling2 {
		return nil
	}
	if L.ink == nil || r.ink == nil {
		return fmt.Errorf("the %v step's layer holds no Inkling 2 weights", st)
	}
	if len(ops) != 1 || ops[0].Kind != program.OpInkling2 {
		return fmt.Errorf("the %v step has %d operations, want 1 opInkling2", st, len(ops))
	}
	ip := &ops[0].Ink
	vs := &r.ink.visits[l]
	if ip.Phys != vs.phys || ip.Pass != vs.pass || ip.Boundary != vs.boundary || ip.SWA != vs.swa {
		return fmt.Errorf("the %v step's visit schedule (%d/%d/%v/%v) differs from the build's (%d/%d/%v/%v)",
			st, ip.Phys, ip.Pass, ip.Boundary, ip.SWA, vs.phys, vs.pass, vs.boundary, vs.swa)
	}
	if float32(ip.Eps) != r.decode.normEps {
		return fmt.Errorf("the %v step's norm has epsilon %g, and the resident's norm uniform holds %g", st, ip.Eps, r.decode.normEps)
	}
	if ip.ConvK != r.ink.convK {
		return fmt.Errorf("the %v step's conv width is %d, and the resident built %d", st, ip.ConvK, r.ink.convK)
	}
	return nil
}

func (r *resident) encodeInkling2Visit(e *Encoder, l int, L *residLayer, x, uPos, uNKeys Buffer) {
	pl := L.ink.phys
	if pl.pool != nil {
		e.FinishEncoding()
		panic("metal: encodeInkling2Visit reached a paged Inkling 2 layer — route through forwardLogitsInkling2Paged instead")
	}
	r.encodeInkling2Phase1(e, l, L, x, uPos, uNKeys)
	r.encodeInkling2Experts(e, pl, pl.expGuW, pl.expGuS, pl.expDW, pl.expDS, r.ink.rIdx)
	r.encodeInkling2Tail(e, L, x)
}

func (r *resident) encodeInkling2Final(e *Encoder, x Buffer) {
	ik := r.ink
	if ik == nil {
		return
	}
	e.Dispatch(ik.pUnitRMS, 256, 256, x, ik.states.At(ik.finalNormIdx*r.H*4), r.uH, ik.uEps1e6)
	e.Dispatch(ik.pDepthMix, 256, 256, ik.outputResQuery, ik.states, x, r.uH,
		ik.uCount[ik.finalMixStates], ik.uDepthScale, ik.uCount[0])
}

func (r *resident) forwardLogitsInkling2Paged(pos int, ropePos ...int) (logits []float32) {
	defer func() {
		if p := recover(); p != nil {
			mem.RepanicBug(p)
			r.recordExecErr(fmt.Errorf("metal: paged Inkling 2 forward aborted: %v", p))
			logits = nil
		}
	}()
	rp := pos
	if len(ropePos) > 0 {
		rp = ropePos[0]
	}
	r.setPos(pos, rp)
	ik := r.ink
	p := &r.prof
	for l := range r.nL {
		L := &r.layers[l]
		pl := L.ink.phys
		w1 := time.Now()
		e1 := r.q.Begin()
		r.encodeInkling2Phase1(e1, l, L, r.x, r.uPos, r.uNKeys)
		enc1 := time.Now()
		e1.End()
		r.recordExecErr(e1.Err())
		p.p1GpuNanos += int64((e1.GPUEnd() - e1.GPUStart()) * 1e9)
		p.p1EncNanos += enc1.Sub(w1).Nanoseconds()
		p.p1SubNanos += time.Since(enc1).Nanoseconds()
		p.p1WallNanos += time.Since(w1).Nanoseconds()

		c0 := time.Now()
		idx := ik.rIdx.U32s()
		ids := make([]int, ik.topK)
		for j := range ik.topK {
			ids[j] = int(idx[j])
		}
		p.idxCoordNanos += time.Since(c0).Nanoseconds()

		pool := pl.pool
		claim := pool.claimBatch(ids)
		sIdx := ik.slotIdx.U32s()
		for j, s := range claim.Slots {
			sIdx[j] = uint32(expertPoolSlotForTest(s, len(pool.slotExpert)))
		}
		s0 := time.Now()
		pool.stageClaimed(claim)
		p.stageWallNanos += time.Since(s0).Nanoseconds()

		w2 := time.Now()
		e2 := r.q.Begin()
		if r.residency != (ResidencySet{}) {
			e2.UseResidencySet(r.residency)
		}
		r.encodeInkling2Experts(e2, pl, pool.guW, pool.guS, pool.dW, pool.dS, ik.slotIdx)
		r.encodeInkling2Tail(e2, L, r.x)
		enc2 := time.Now()
		e2.End()
		r.recordExecErr(e2.Err())
		p.p2GpuNanos += int64((e2.GPUEnd() - e2.GPUStart()) * 1e9)
		p.p2EncNanos += enc2.Sub(w2).Nanoseconds()
		p.p2SubNanos += time.Since(enc2).Nanoseconds()
		p.p2WallNanos += time.Since(w2).Nanoseconds()
	}
	if r.pagedNoHead {
		return nil
	}
	e := r.q.Begin()
	r.encodeInkling2Final(e, r.x)
	e.Dispatch(r.pRms, tgReduceNorm, tgReduceNorm, r.x, r.finalNorm, r.aq, r.aSc, r.uH, r.uEps, r.uAddOne)
	e.Dispatch(r.pGemvW8, r.V*32, 32, r.aq, r.aSc, r.lmW, r.lmS, r.logits, r.uH)
	e.End()
	r.recordExecErr(e.Err())
	r.finalizeLogits()
	return r.logitsHost
}
