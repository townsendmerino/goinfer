//go:build cuda

package cuda

import (
	"fmt"
	"math"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// inkling2Params holds the model-level Inkling 2 geometry and static visit schedule resolved during admit.
type inkling2Params struct {
	physLayers, dRel, gateRank, convK int
	nH, nKV, hd, qDim, kvDim          int
	nE, topK, moeInter                int
	maxStates, maxBank                int
	maxStatesUsed, maxBankUsed        int
	finalNormIdx, finalMixStates      int
	relExtent, extSWA, slidingWindow  int
	qkClip, relClip                   float32
	logFloor, logAlpha                float32
	invStaticDiv, invDynDiv           float32
	situBeta, situUp, depthScale      float32
	normEpsHost                       float64
	embedNormHost                     []float32
	outputResQuery                    []float32
	visits                            []inkVisitSched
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

// hostInkling2Phys holds one physical Inkling 2 layer's planned dense weights and f32 tables. Attached to hlayer.ink on
// the first visit of each physical layer only, so the weight arena counts and uploads each physical layer once.
type hostInkling2Phys struct {
	physIdx                 int
	swa                     bool
	attnNQ                  int
	hasCtrl                 bool
	q, k, v, o, g           hostW
	sink, rel, kc, vc       hostW
	qrsg, kkc, vvc          hostW
	hasQRSG, hasKKC, hasVVC bool
	preAttnNorm, preMLPNorm []float32
	kInpNorm, vInpNorm      []float32
	qClip, relClip, relBias []float32
	kConv, vConv            []float32
	attnConv, ffConv        []float32
	attnResQuery            []float32
	ffnResQuery, msgQuery   []float32
	ctrlDown                [4][]float32
	ctrlGain                [4][]float32
	ctrlForget              [4][]float32
	routerW, routerBias     []float32
}

// inkling2Resident holds the model-level Inkling 2 pipelines, scratch, physical-layer device weights, and static visit
// schedule on cudaResident.
type inkling2Resident struct {
	pUnitRMS, pRep3, pAdd2, pCopy, pZero                                      Pipeline
	pControlDown3, pControlApply3, pClipQRel, pAttnPost, pRoute, pWSumConvAdd Pipeline
	pDepthMix, pControl, pControlDown, pControlApply                          Pipeline
	pClipScale, pConvStep, pKVStore, pKVConvStore, pAttend                    Pipeline
	pSituQuant, pSituF32, pSituF32Batch, pWSum                                Pipeline
	pW8MoE, pW8MoEWacc                                                        Pipeline
	pRep3B, pDepthMixB, pControlDownB, pControlApplyB                         Pipeline
	pControlDown3B, pControlApply3B, pClipQRelB, pConvWinUpd                  Pipeline
	pKVConvStoreB, pAttendB, pAttnPostB, pRouterB, pRouteB                    Pipeline
	pSituF32Rows, pSituQuantRows, pWSumB, pWSumWgtB, pConvAddB, pW8MoERows    Pipeline

	params         *inkling2Params
	outputResQuery Buffer
	phys           []inkling2PhysLayer

	// Per-token scratch buffers (allocated on mem.LineScratch).
	states, prelude, bank, msgs                     Buffer
	in, qrsg, kkc, vvc, q, k, v, rel, sinks, dk, dv Buffer
	ctx, gate, res, ffIn, ff                        Buffer
	qAct, qSc, dummyF32                             Buffer
	ctrlG, moeGU, moeAct, moeDown                   Buffer
	embScratch                                      []float32
	prefillRuns                                     int // batched prefillInkling2 passes executed
}

func newInkling2Resident(p *inkling2Params) *inkling2Resident {
	if p == nil {
		return nil
	}
	return &inkling2Resident{params: p}
}

// inkling2PhysLayer holds one physical Inkling 2 layer's device weights and its owning visit index (whose cudaLayer
// holds expGU, expDown, and the C' expert slot cache when paging is active).
type inkling2PhysLayer struct {
	swa                     bool
	attnNQ                  int
	hasCtrl                 bool
	ownerVisit              int
	q, k, v, o, g           cudaWQ
	sink, rel, kc, vc       cudaWQ
	qrsg, kkc, vvc          cudaWQ
	hasQRSG, hasKKC, hasVVC bool
	preAttnNorm, preMLPNorm Buffer
	kInpNorm, vInpNorm      Buffer
	qClip, relClip, relBias Buffer
	kConv, vConv            Buffer
	attnConv, ffConv        Buffer
	attnResQuery            Buffer
	ffnResQuery, msgQuery   Buffer
	ctrlDown                [4]Buffer
	ctrlGain                [4]Buffer
	ctrlForget              [4]Buffer
	routerW, routerBias     Buffer
}

// inkling2VisitLayer holds one visit's reference to its physical layer and its own rolling short-convolution window.
type inkling2VisitLayer struct {
	phys      *inkling2PhysLayer
	win       Buffer
	winFloats int
}

func buildInkling2Schedule(p *archparts.Inkling2Params, layers [][]program.Op) (sched []inkVisitSched, finalNormIdx, finalMixStates int, err error) {
	sched = make([]inkVisitSched, len(layers))
	nNormed, nPrelude, nBank := 0, 0, 0
	for l, ops := range layers {
		if len(ops) != 1 || ops[0].Kind != program.OpInkling2 {
			return nil, 0, 0, fmt.Errorf("cuda inkling2: visit %d has %d operations, want 1 opInkling2", l, len(ops))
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

// buildInkling2Params validates an Inkling 2 model against CUDA's kernels and returns its resolved parameters, or nil
// for any other family.
func buildInkling2Params(m residentModel, capE int) (*inkling2Params, error) {
	bv := m.BackendView()
	w := bv.Weights()
	a := w.Arch
	if a.Inkling2 == nil {
		return nil, nil
	}
	p := a.Inkling2
	hw := a.Inkling2Head
	if hw == nil {
		return nil, fmt.Errorf("cuda inkling2: missing Inkling2Head weights")
	}
	mo, isMoE := bv.MoE()
	if !isMoE || mo.NumExperts <= 0 || mo.TopK <= 0 {
		return nil, fmt.Errorf("cuda inkling2: model has no MoE config")
	}
	dims := bv.Dims()
	H, nH, nKV, hd := dims.Hidden, dims.Heads, bv.Layer(0).KVHeads(), bv.Layer(0).HeadDim()
	if mo.NumExperts > capE {
		return nil, fmt.Errorf("cuda inkling2: nE=%d exceeds moe_route cap %d", mo.NumExperts, capE)
	}
	if hd > 512 {
		return nil, fmt.Errorf("cuda inkling2: head_dim %d exceeds kernel max 512", hd)
	}
	if H%32 != 0 || mo.IntermediateDim%8 != 0 {
		return nil, fmt.Errorf("cuda inkling2: hidden (%d) must be a multiple of 32 and moeInter (%d) a multiple of 8", H, mo.IntermediateDim)
	}
	if m.KVDeliveredFor("cuda") == mem.KVI8 {
		return nil, fmt.Errorf("cuda inkling2: int8 KV is not built")
	}
	maxStates := p.PhysLayers + 1
	if maxStates > 128 {
		return nil, fmt.Errorf("cuda inkling2: depth states %d exceed kernel max 128", maxStates)
	}
	if p.GateRank > 256 {
		return nil, fmt.Errorf("cuda inkling2: gate_rank %d exceeds kernel max 256", p.GateRank)
	}
	maxBank := 0
	if p.LoopPasses > 1 {
		maxBank = p.LoopEnd - p.LoopStart + 1
		if maxBank > 128 {
			return nil, fmt.Errorf("cuda inkling2: loop bank states %d exceed kernel max 128", maxBank)
		}
	}
	visits, finalNormIdx, finalMixStates, err := buildInkling2Schedule(p, m.Program().Layers)
	if err != nil {
		return nil, err
	}
	if len(hw.OutputResQuery) != H {
		return nil, fmt.Errorf("cuda inkling2: output_res_query len %d, want %d", len(hw.OutputResQuery), H)
	}
	extSWA := p.RelExtent
	if sw := bv.SlidingWindow(); sw > 0 {
		extSWA = min(p.RelExtent, sw)
	}
	maxStatesUsed, maxBankUsed := finalMixStates, 0
	for _, s := range visits {
		maxStatesUsed = max(maxStatesUsed, s.attnMixStates, s.ffnMixStates)
		maxBankUsed = max(maxBankUsed, s.nBank)
	}
	return &inkling2Params{
		physLayers: p.PhysLayers, dRel: p.DRel, gateRank: p.GateRank, convK: p.ConvK,
		nH: nH, nKV: nKV, hd: hd, qDim: nH * hd, kvDim: nKV * hd,
		nE: mo.NumExperts, topK: mo.TopK, moeInter: mo.IntermediateDim,
		maxStates: maxStates, maxBank: maxBank,
		maxStatesUsed: maxStatesUsed, maxBankUsed: maxBankUsed,
		finalNormIdx: finalNormIdx, finalMixStates: finalMixStates,
		relExtent: p.RelExtent, extSWA: extSWA, slidingWindow: bv.SlidingWindow(),
		qkClip: float32(p.QKClip), relClip: float32(p.RelClip),
		logFloor: float32(p.LogFloor), logAlpha: float32(p.LogAlpha),
		invStaticDiv: float32(1 / math.Sqrt(float64(p.ConvK+1))),
		invDynDiv:    float32(1 / math.Sqrt(float64(2*p.ConvK+1))),
		situBeta:     float32(p.SituBeta), situUp: float32(p.SituLinearBeta),
		depthScale:     float32(1 / math.Sqrt(float64(H))),
		normEpsHost:    float64(bv.NormEps()),
		embedNormHost:  hw.EmbedNorm,
		outputResQuery: hw.OutputResQuery,
		visits:         visits,
	}, nil
}

// planInk2NarrowWeight admits an expert down-projection whose K is a multiple of 8 under 32 (such as inkling2-loop-tiny's
// K=16) as well as every standard planWeight shape.
func planInk2NarrowWeight(w *linalg.WeightMat) (hostW, error) {
	N, K := w.Rows(), w.Cols()
	if w.Kind() == "int4" && K%8 == 0 && K%32 != 0 {
		_, s16, group, ok := w.Int4F16()
		if !ok {
			return hostW{}, fmt.Errorf("cuda inkling2: int4 tensor has no canonical bytes")
		}
		if group != 32 && group != K {
			return hostW{}, fmt.Errorf("cuda inkling2: narrow int4 group=%d, want 32 or %d", group, K)
		}
		return hostW{kind: "int4", N: N, K: K, src: w, nWpk: N * (K / 8), nWs16: len(s16)}, nil
	}
	return planWeight(w)
}

func planInk2ExpertStack(ws []*linalg.WeightMat, planOnly bool, nE int) (hostW, error) {
	if len(ws) == 0 {
		return hostW{}, fmt.Errorf("cuda inkling2: empty expert stack")
	}
	if h, native, err := planNativeStack(ws, nE); native {
		return h, err
	}
	if planOnly {
		var out hostW
		for i, w := range ws {
			h, err := planInk2NarrowWeight(w)
			if err != nil {
				return hostW{}, fmt.Errorf("cuda inkling2: expert[%d]: %w", i, err)
			}
			if i == 0 {
				out.kind, out.K = h.kind, h.K
			} else if h.kind != out.kind || h.K != out.K {
				return hostW{}, fmt.Errorf("cuda inkling2: expert[%d] kind/K (%s/%d) != (%s/%d)", i, h.kind, h.K, out.kind, out.K)
			}
			out.N += h.N
			out.nWpk += h.nWpk
			out.nWs += h.nWs
			out.nWs16 += h.nWs16
		}
		out.srcs = ws
		return out, nil
	}
	p, err := wpack.PackStack(func(w *linalg.WeightMat) error { _, e := planInk2NarrowWeight(w); return e }, ws...)
	return hostWOf(p), err
}

// planInkling2Layer plans visit l of an Inkling 2 model. The first visit of each physical layer plans the physical
// layer's projections, f32 tables and expert stacks; repeat visits carry only their window and schedule reference.
func (s *buildState) planInkling2Layer(l int, hl *hlayer, seen []bool, planExperts bool) error {
	ip := s.inkP
	vs := &ip.visits[l]
	if seen[vs.phys] {
		hl.isMoE = false
		return nil
	}
	seen[vs.phys] = true
	hl.isMoE = true
	lw := &s.w.Layers[l]
	x := lw.Inkling
	if x == nil {
		return decline(fmt.Errorf("layer %d (phys %d): nil Inkling weights", l, vs.phys))
	}
	routerW, ok := lw.Router.F32()
	if !ok {
		rows, cols := lw.Router.Rows(), lw.Router.Cols()
		routerW = make([]float32, rows*cols)
		for r := range rows {
			lw.Router.Row(r, routerW[r*cols:(r+1)*cols])
		}
	}
	hp := &hostInkling2Phys{
		physIdx: vs.phys, swa: vs.swa,
		preAttnNorm: lw.PreAttnNorm, preMLPNorm: lw.PreMLPNorm,
		kInpNorm: x.KInpNorm, vInpNorm: x.VInpNorm,
		qClip: x.QClip, relClip: x.RelClip, relBias: x.RelBias,
		kConv: x.KConv, vConv: x.VConv, attnConv: x.AttnConv, ffConv: x.FFConv,
		attnResQuery: x.AttnResQuery, ffnResQuery: x.FFNResQuery, msgQuery: x.MsgQuery,
		routerW: routerW, routerBias: lw.RouterBias,
	}
	if len(x.AttnResQuery) > 0 {
		hp.attnNQ = len(x.AttnResQuery) / s.H
	}
	if len(x.MsgQuery) > 0 && len(x.Ctrl[0].Down) > 0 {
		hp.hasCtrl = true
		for c := range 4 {
			hp.ctrlDown[c] = x.Ctrl[c].Down
			hp.ctrlGain[c] = x.Ctrl[c].Gain
			hp.ctrlForget[c] = x.Ctrl[c].Forget
		}
	}
	stackSame := func(ws ...*linalg.WeightMat) (hostW, bool, error) {
		k0 := ws[0].Kind()
		for _, w := range ws[1:] {
			if w.Kind() != k0 {
				return hostW{}, false, nil
			}
		}
		// Check every member is admitted by planProj before packing.
		for _, w := range ws {
			if _, err := s.planProj(w); err != nil {
				return hostW{}, false, err
			}
		}
		if k0 != "int4" && k0 != "int8" {
			return hostW{}, false, nil
		}
		pk, err := wpack.PackStack(func(w *linalg.WeightMat) error { _, e := s.planProj(w); return e }, ws...)
		if err != nil {
			return hostW{}, false, nil
		}
		return hostWOf(pk), true, nil
	}
	var err error
	if hp.o, err = s.planProj(&lw.OProj); err != nil {
		return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, err))
	}
	if hq, ok, e := stackSame(&lw.QProj, &x.Rel, &x.SinkProj, &lw.GProj); e != nil {
		return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, e))
	} else if ok {
		hp.qrsg, hp.hasQRSG = hq, true
	} else {
		for _, pe := range []projEnt{{&hp.q, &lw.QProj}, {&hp.rel, &x.Rel}, {&hp.sink, &x.SinkProj}, {&hp.g, &lw.GProj}} {
			if *pe.dst, err = s.planProj(pe.src); err != nil {
				return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, err))
			}
		}
	}
	if !vs.swa {
		if hk, ok, e := stackSame(&lw.KProj, &x.KConvProj); e != nil {
			return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, e))
		} else if ok {
			hp.kkc, hp.hasKKC = hk, true
		} else {
			if hp.k, err = s.planProj(&lw.KProj); err != nil {
				return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, err))
			}
			if hp.kc, err = s.planProj(&x.KConvProj); err != nil {
				return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, err))
			}
		}
		if hv, ok, e := stackSame(&lw.VProj, &x.VConvProj); e != nil {
			return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, e))
		} else if ok {
			hp.vvc, hp.hasVVC = hv, true
		} else {
			if hp.v, err = s.planProj(&lw.VProj); err != nil {
				return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, err))
			}
			if hp.vc, err = s.planProj(&x.VConvProj); err != nil {
				return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, err))
			}
		}
	} else {
		if hp.k, err = s.planProj(&lw.KProj); err != nil {
			return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, err))
		}
		if hp.v, err = s.planProj(&lw.VProj); err != nil {
			return decline(fmt.Errorf("layer %d (phys %d): %w", l, vs.phys, err))
		}
	}
	if len(lw.Experts) != ip.nE {
		return decline(fmt.Errorf("layer %d (phys %d): %d experts, want %d", l, vs.phys, len(lw.Experts), ip.nE))
	}
	guMats := make([]*linalg.WeightMat, 0, 2*ip.nE)
	downMats := make([]*linalg.WeightMat, 0, ip.nE)
	for e := range ip.nE {
		guMats = append(guMats, &lw.Experts[e].Gate, &lw.Experts[e].Up)
		downMats = append(downMats, &lw.Experts[e].Down)
	}
	if hl.expGU, err = planInk2ExpertStack(guMats, planExperts, ip.nE); err != nil {
		return decline(fmt.Errorf("layer %d (phys %d) expert gate/up: %w", l, vs.phys, err))
	}
	if hl.expDown, err = planInk2ExpertStack(downMats, planExperts, ip.nE); err != nil {
		return decline(fmt.Errorf("layer %d (phys %d) expert down: %w", l, vs.phys, err))
	}
	for _, st := range []*hostW{&hl.expGU, &hl.expDown} {
		if !st.native && st.kind != "int4" && st.kind != "int8" {
			return decline(fmt.Errorf("layer %d (phys %d): expert kind %q is not int4, int8 or a native GGUF kind", l, vs.phys, st.kind))
		}
	}
	if len(hp.routerBias) == 0 {
		hp.routerBias = make([]float32, ip.nE)
	}
	hl.ink = hp
	return nil
}

// loadInkling2Kernels compiles inkling2.ptx (or inkling2_kv16.ptx), binds router_f32's gemv_f32_f32, and allocates the
// per-token Inkling 2 scratch buffers.
func (r *cudaResident) loadInkling2Kernels(p *inkling2Params) error {
	defer r.onLine(mem.LineScratch)()
	mod, err := r.compileKV(r.kvPTX(inkling2PTX, inkling2KV16PTX))
	if err != nil {
		return fmt.Errorf("cuda: JIT inkling2.ptx: %w", err)
	}
	ik := r.ink
	if ik == nil {
		ik = &inkling2Resident{params: p}
	} else {
		ik.params = p
	}
	ik.phys = make([]inkling2PhysLayer, p.physLayers)
	for _, f := range []struct {
		dst  *Pipeline
		name string
	}{
		{&ik.pUnitRMS, "ink2_unit_rms_rows"}, {&ik.pRep3, "ink2_rep3"}, {&ik.pAdd2, "ink2_add2"},
		{&ik.pCopy, "ink2_copy"}, {&ik.pZero, "ink2_zero"}, {&ik.pDepthMix, "ink2_depth_mix"},
		{&ik.pControl, "ink2_control"}, {&ik.pControlDown, "ink2_control_down"}, {&ik.pControlApply, "ink2_control_apply"}, {&ik.pControlDown3, "ink2_control_down3"}, {&ik.pControlApply3, "ink2_control_apply3"}, {&ik.pClipQRel, "ink2_clip_q_rel"}, {&ik.pAttnPost, "ink2_attn_post"}, {&ik.pRoute, "ink2_route"}, {&ik.pWSumConvAdd, "ink2_wsum_conv_add"}, {&ik.pClipScale, "ink2_clip_scale"}, {&ik.pConvStep, "ink2_conv_step"},
		{&ik.pKVStore, "ink2_kv_store"}, {&ik.pKVConvStore, "ink2_kv_conv_norm_store"}, {&ik.pAttend, "ink2_attend"}, {&ik.pSituQuant, "ink2_situ_quant"}, {&ik.pSituF32, "ink2_situ_f32"}, {&ik.pSituF32Batch, "ink2_situ_f32_batch"}, {&ik.pWSum, "ink2_wsum"},
		{&ik.pW8MoE, "ink2_w8a8_moe"}, {&ik.pW8MoEWacc, "ink2_w8a8_moe_wacc"},
		{&ik.pRep3B, "ink2_rep3_batched"}, {&ik.pDepthMixB, "ink2_depth_mix_batched"},
		{&ik.pControlDownB, "ink2_control_down_batched"}, {&ik.pControlApplyB, "ink2_control_apply_batched"},
		{&ik.pControlDown3B, "ink2_control_down3_batched"}, {&ik.pControlApply3B, "ink2_control_apply3_batched"},
		{&ik.pClipQRelB, "ink2_clip_q_rel_batched"}, {&ik.pConvWinUpd, "ink2_conv_win_update"},
		{&ik.pKVConvStoreB, "ink2_kv_conv_norm_store_batched"}, {&ik.pAttendB, "ink2_attend_batched"},
		{&ik.pAttnPostB, "ink2_attn_post_batched"}, {&ik.pRouterB, "ink2_router_batched"},
		{&ik.pRouteB, "ink2_route_batched"}, {&ik.pSituF32Rows, "ink2_situ_f32_rows"},
		{&ik.pSituQuantRows, "ink2_situ_quant_rows"}, {&ik.pWSumB, "ink2_wsum_batched"},
		{&ik.pWSumWgtB, "ink2_wsum_wgt_batched"}, {&ik.pConvAddB, "ink2_conv_add_batched"},
		{&ik.pW8MoERows, "ink2_w8a8_moe_rows"},
	} {
		if *f.dst, err = r.dev.NewComputePipeline(mod, f.name); err != nil {
			return fmt.Errorf("cuda: inkling2 kernel %q: %w", f.name, err)
		}
	}
	if r.fRouterF32 == (Pipeline{}) {
		rmod, re := r.dev.CompileLibrary(routerF32PTX)
		if re != nil {
			return fmt.Errorf("cuda: JIT router_f32.ptx for inkling2: %w", re)
		}
		if r.fRouterF32, err = r.dev.NewComputePipeline(rmod, "gemv_f32_f32"); err != nil {
			return fmt.Errorf("cuda: inkling2 gemv_f32_f32: %w", err)
		}
	}
	H := r.hidden
	ik.states = r.af(p.maxStates * H)
	ik.in = r.af(3 * H)
	relDim := p.nH * p.dRel
	ik.qrsg = r.af(p.qDim + relDim + p.nH + p.qDim)
	ik.q = ik.qrsg
	ik.rel = ik.qrsg.At(p.qDim * 4)
	ik.sinks = ik.qrsg.At((p.qDim + relDim) * 4)
	ik.gate = ik.qrsg.At((p.qDim + relDim + p.nH) * 4)
	ik.kkc = r.af(p.kvDim + p.nKV*p.convK)
	ik.k = ik.kkc
	ik.dk = ik.kkc.At(p.kvDim * 4)
	ik.vvc = r.af(p.kvDim + p.nKV*p.convK)
	ik.v = ik.vvc
	ik.dv = ik.vvc.At(p.kvDim * 4)
	ik.ctx = r.af(p.qDim)
	ik.res = r.af(H)
	ik.ffIn = r.af(H)
	ik.ff = r.af(H)
	if p.maxBank > 0 {
		ik.prelude = r.af(H)
		ik.bank = r.af(p.maxBank * H)
		ik.msgs = r.af(4 * H)
		ik.ctrlG = r.af(3 * p.gateRank)
	}
	ik.moeGU = r.af(p.topK * 2 * p.moeInter)
	ik.moeAct = r.af(p.topK * p.moeInter)
	ik.moeDown = r.af(p.topK * H)
	ik.qAct = r.ai(max(H, p.qDim) / 4)
	ik.qSc = r.af(1)
	ik.dummyF32 = r.upOn(mem.LineScratch, []float32{0})
	if len(p.embedNormHost) > 0 {
		ik.embScratch = make([]float32, H)
	}
	r.ink = ik
	return nil
}

// uploadInkling2Layer uploads visit l's rolling conv window and (on the first visit of each physical layer) the physical
// layer's weights and expert stacks.
func (s *buildState) uploadInkling2Layer(r *cudaResident, l int, h *hlayer, L *cudaLayer) error {
	ik := r.ink
	vs := &ik.params.visits[l]
	pl := &ik.phys[vs.phys]
	if hp := h.ink; hp != nil {
		pl.swa, pl.attnNQ, pl.hasCtrl, pl.ownerVisit = hp.swa, hp.attnNQ, hp.hasCtrl, l
		pl.o = r.upW(hp.o)
		pl.hasQRSG, pl.hasKKC, pl.hasVVC = hp.hasQRSG, hp.hasKKC, hp.hasVVC
		if hp.hasQRSG {
			pl.qrsg = r.upW(hp.qrsg)
		} else {
			pl.q, pl.rel, pl.sink, pl.g = r.upW(hp.q), r.upW(hp.rel), r.upW(hp.sink), r.upW(hp.g)
		}
		if hp.hasKKC {
			pl.kkc = r.upW(hp.kkc)
		} else {
			pl.k = r.upW(hp.k)
			if !hp.swa {
				pl.kc = r.upW(hp.kc)
			}
		}
		if hp.hasVVC {
			pl.vvc = r.upW(hp.vvc)
		} else {
			pl.v = r.upW(hp.v)
			if !hp.swa {
				pl.vc = r.upW(hp.vc)
			}
		}
		if !hp.swa {
			pl.kInpNorm, pl.vInpNorm = r.up32(hp.kInpNorm), r.up32(hp.vInpNorm)
		}
		pl.preAttnNorm, pl.preMLPNorm = r.up32(hp.preAttnNorm), r.up32(hp.preMLPNorm)
		pl.qClip, pl.relClip, pl.relBias = r.up32(hp.qClip), r.up32(hp.relClip), r.up32(hp.relBias)
		pl.kConv, pl.vConv = r.up32(hp.kConv), r.up32(hp.vConv)
		pl.attnConv, pl.ffConv = r.up32(hp.attnConv), r.up32(hp.ffConv)
		if len(hp.attnResQuery) > 0 {
			pl.attnResQuery = r.up32(hp.attnResQuery)
		}
		pl.ffnResQuery = r.up32(hp.ffnResQuery)
		if hp.hasCtrl {
			pl.msgQuery = r.up32(hp.msgQuery)
			for j := range 4 {
				pl.ctrlDown[j] = r.up32(hp.ctrlDown[j])
				pl.ctrlGain[j] = r.up32(hp.ctrlGain[j])
				pl.ctrlForget[j] = r.up32(hp.ctrlForget[j])
			}
		}
		pl.routerW, pl.routerBias = r.up32(hp.routerW), r.up32(hp.routerBias)
		L.isMoE = true
		L.expGU, L.expDown = r.upExperts(h.expGU), r.upExperts(h.expDown)
	}
	specs := stateSpecsOf(s.m, l)
	if len(specs) != 1 || specs[0].Name != "window" {
		return fmt.Errorf("cuda inkling2: visit %d state specs %v, want single window buffer", l, specs)
	}
	L.ink = &inkling2VisitLayer{
		phys:      pl,
		win:       r.upOn(mem.LineState, make([]float32, specs[0].Floats)),
		winFloats: specs[0].Floats,
	}
	return nil
}

func (r *cudaResident) resetInkling2State() error {
	if r.ink == nil {
		return nil
	}
	zero := zeroFloats()
	for i := range r.layers {
		if iv := r.layers[i].ink; iv != nil {
			if e := gpu.Upload(iv.win, zero(iv.winFloats)); e != nil {
				return e
			}
		}
	}
	return nil
}

func (r *cudaResident) applyInkling2EmbedNorm(emb []float32) []float32 {
	if r.ink == nil || len(r.ink.params.embedNormHost) == 0 {
		return emb
	}
	dst := r.ink.embScratch
	copy(dst, emb)
	normact.RMS(dst, r.ink.params.embedNormHost, 1, r.hidden, r.ink.params.normEpsHost, false)
	return dst
}

// inkling2Visit executes one full Inkling 2 visit (depth mix, optional cross-pass controller, projections, clips, short
// convs, relative-bias attention, block boundary, SITU MoE, and residual add) on r.x.
func (r *cudaResident) inkling2Visit(Ly *cudaLayer, l, pos int) error {
	if e := r.inkling2Phase1(Ly, l, pos); e != nil {
		return e
	}
	owner := &r.layers[Ly.ink.phys.ownerVisit]
	if owner.expCache != nil {
		if e := r.recordRouted(); e != nil {
			return e
		}
		if e := r.loadRoutedExperts(owner); e != nil {
			return e
		}
	}
	if owner.expGU.native && owner.expDown.native {
		return r.inkling2NativeExpertsAndTail(owner, Ly)
	}
	if e := r.inkling2Experts(owner); e != nil {
		return e
	}
	return r.inkling2Tail(Ly)
}

func (r *cudaResident) launchInkling2Control(x, m, down, gain, forget Buffer) error {
	ik := r.ink
	p, H := ik.params, r.hidden
	if e := r.launch(ik.pControlDown, LaunchConfig{GridX: uint32(p.gateRank), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(x), Arg(m), Arg(down), Arg(ik.ctrlG), gpu.ArgValue(int32(H))); e != nil {
		return e
	}
	return r.launch(ik.pControlApply, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(x), Arg(m), Arg(gain), Arg(forget), Arg(ik.ctrlG), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.gateRank)))
}

func (r *cudaResident) inkling2Phase1(Ly *cudaLayer, l, pos int) error {
	ik, iv := r.ink, Ly.ink
	p, pl, vs := ik.params, iv.phys, &ik.params.visits[l]
	H := r.hidden
	nullBias := ArgNull()

	if vs.savePrelude {
		if e := r.launch(ik.pCopy, g1cfg(H, 256), Arg(r.x), Arg(ik.prelude), gpu.ArgValue(int32(H))); e != nil {
			return e
		}
	} else if vs.loadPrelude {
		if vs.bankCopyCount > 0 {
			n := vs.bankCopyCount * H
			if e := r.launch(ik.pCopy, g1cfg(n, 256), Arg(ik.states.At(vs.bankCopyFrom*H*4)), Arg(ik.bank), gpu.ArgValue(int32(n))); e != nil {
				return e
			}
		}
		if e := r.launch(ik.pUnitRMS, onecfg(256, 0), Arg(r.x), Arg(ik.bank.At(vs.bankCopyCount*H*4)), gpu.ArgValue(int32(H)), gpu.ArgValue(float32(1e-6))); e != nil {
			return e
		}
		if e := r.launch(ik.pCopy, g1cfg(H, 256), Arg(ik.prelude), Arg(r.x), gpu.ArgValue(int32(H))); e != nil {
			return e
		}
	}

	if e := r.launch(ik.pUnitRMS, onecfg(256, 0), Arg(r.x), Arg(ik.states.At(vs.attnNormIdx*H*4)), gpu.ArgValue(int32(H)), gpu.ArgValue(float32(1e-6))); e != nil {
		return e
	}
	if pl.attnNQ > 0 {
		rep3 := int32(0)
		if pl.attnNQ == 1 {
			rep3 = 1
		}
		if e := r.launch(ik.pDepthMix, LaunchConfig{GridX: uint32(pl.attnNQ), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(pl.attnResQuery), Arg(ik.states), Arg(ik.in), gpu.ArgValue(int32(H)),
			gpu.ArgValue(int32(vs.attnMixStates)), gpu.ArgValue(p.depthScale), gpu.ArgValue(rep3)); e != nil {
			return e
		}
	} else {
		if e := r.launch(ik.pRep3, g1cfg(H, 256), Arg(r.x), Arg(ik.in), gpu.ArgValue(int32(H))); e != nil {
			return e
		}
	}
	if vs.pass > 0 && pl.hasCtrl {
		if e := r.launch(ik.pDepthMix, LaunchConfig{GridX: 4, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(pl.msgQuery), Arg(ik.bank), Arg(ik.msgs), gpu.ArgValue(int32(H)),
			gpu.ArgValue(int32(vs.nBank)), gpu.ArgValue(p.depthScale), gpu.ArgValue(int32(0))); e != nil {
			return e
		}
		if e := r.launch(ik.pControlDown3, LaunchConfig{GridX: uint32(p.gateRank), GridY: 3, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(ik.in), Arg(ik.msgs), Arg(pl.ctrlDown[0]), Arg(pl.ctrlDown[1]), Arg(pl.ctrlDown[2]),
			Arg(ik.ctrlG), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.gateRank))); e != nil {
			return e
		}
		if e := r.launch(ik.pControlApply3, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 3, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(ik.in), Arg(ik.msgs), Arg(pl.ctrlGain[0]), Arg(pl.ctrlGain[1]), Arg(pl.ctrlGain[2]),
			Arg(pl.ctrlForget[0]), Arg(pl.ctrlForget[1]), Arg(pl.ctrlForget[2]),
			Arg(ik.ctrlG), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.gateRank))); e != nil {
			return e
		}
	}

	// Q, Rel, Sinks, Gate from in[0].
	if e := r.rms(ik.in, pl.preAttnNorm, ik.qAct, ik.qSc); e != nil {
		return e
	}
	if pl.hasQRSG {
		if e := r.doG(pl.qrsg, ik.qAct, ik.qSc, nullBias, ik.qrsg, 0); e != nil {
			return e
		}
	} else {
		for _, pr := range []struct {
			w   cudaWQ
			dst Buffer
		}{{pl.q, ik.q}, {pl.rel, ik.rel}, {pl.sink, ik.sinks}, {pl.g, ik.gate}} {
			if e := r.doG(pr.w, ik.qAct, ik.qSc, nullBias, pr.dst, 0); e != nil {
				return e
			}
		}
	}
	kNorm, vNorm := pl.preAttnNorm, pl.preAttnNorm
	if !pl.swa {
		kNorm, vNorm = pl.kInpNorm, pl.vInpNorm
	}
	if e := r.rms(ik.in.At(H*4), kNorm, ik.qAct, ik.qSc); e != nil {
		return e
	}
	if pl.hasKKC {
		if e := r.doG(pl.kkc, ik.qAct, ik.qSc, nullBias, ik.kkc, 0); e != nil {
			return e
		}
	} else {
		if e := r.doG(pl.k, ik.qAct, ik.qSc, nullBias, ik.k, 0); e != nil {
			return e
		}
		if !pl.swa {
			if e := r.doG(pl.kc, ik.qAct, ik.qSc, nullBias, ik.dk, 0); e != nil {
				return e
			}
		}
	}
	if e := r.rms(ik.in.At(2*H*4), vNorm, ik.qAct, ik.qSc); e != nil {
		return e
	}
	if pl.hasVVC {
		if e := r.doG(pl.vvc, ik.qAct, ik.qSc, nullBias, ik.vvc, 0); e != nil {
			return e
		}
	} else {
		if e := r.doG(pl.v, ik.qAct, ik.qSc, nullBias, ik.v, 0); e != nil {
			return e
		}
		if !pl.swa {
			if e := r.doG(pl.vc, ik.qAct, ik.qSc, nullBias, ik.dv, 0); e != nil {
				return e
			}
		}
	}

	return r.inkling2AttnAndRoute(Ly, l, pos)
}

func (r *cudaResident) inkling2AttnAndRoute(Ly *cudaLayer, l, pos int) error {
	ik, iv := r.ink, Ly.ink
	p, pl, vs := ik.params, iv.phys, &ik.params.visits[l]
	H := r.hidden
	applyTau, hasDyn, invKVDiv := int32(0), int32(0), p.invStaticDiv
	dkBuf, dvBuf := ik.dummyF32, ik.dummyF32
	if !pl.swa {
		applyTau, hasDyn, invKVDiv = 1, 1, p.invDynDiv
		dkBuf, dvBuf = ik.dk, ik.dv
	}
	kWinOff := 0
	vWinOff := (p.convK - 1) * p.kvDim * 4
	attnWinOff := (p.convK - 1) * (2 * p.kvDim) * 4

	if e := r.launch(ik.pClipQRel, LaunchConfig{GridX: uint32(2 * p.nH), GridY: 1, GridZ: 1, BlockX: 32, BlockY: 1, BlockZ: 1},
		Arg(ik.q), Arg(pl.qClip), gpu.ArgValue(int32(p.hd)), gpu.ArgValue(p.qkClip),
		Arg(ik.rel), Arg(pl.relClip), gpu.ArgValue(int32(p.dRel)), gpu.ArgValue(p.relClip),
		gpu.ArgValue(int32(p.nH)), gpu.ArgValue(applyTau), gpu.ArgValue(int32(pos)),
		gpu.ArgValue(p.logFloor), gpu.ArgValue(p.logAlpha)); e != nil {
		return e
	}
	kvt := r.kvT(l)
	if e := r.launch(ik.pKVConvStore, LaunchConfig{GridX: uint32(p.nKV), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
		Arg(ik.k), Arg(ik.v), Arg(pl.kConv), Arg(pl.vConv), Arg(dkBuf), Arg(dvBuf),
		Arg(iv.win.At(kWinOff)), Arg(iv.win.At(vWinOff)), Arg(r.kvK(l)), Arg(r.kvV(l)), Arg(kvt),
		gpu.ArgValue(int32(p.kvDim)), gpu.ArgValue(int32(p.hd)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(hasDyn),
		gpu.ArgValue(invKVDiv), gpu.ArgValue(p.qkClip), gpu.ArgValue(r.eps), gpu.ArgValue(int32(pos))); e != nil {
		return e
	}
	win, ext := int32(0), int32(p.relExtent)
	if pl.swa {
		win, ext = int32(p.slidingWindow), int32(p.extSWA)
	}
	if e := r.launch(ik.pAttend, LaunchConfig{GridX: uint32(p.nH), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
		Arg(ik.q), Arg(r.kvK(l)), Arg(r.kvV(l)), Arg(ik.rel), Arg(pl.relBias), Arg(ik.sinks), Arg(ik.gate), Arg(ik.ctx),
		gpu.ArgValue(int32(p.nH)), gpu.ArgValue(int32(p.nKV)), gpu.ArgValue(int32(p.hd)), gpu.ArgValue(int32(p.dRel)),
		gpu.ArgValue(ext), gpu.ArgValue(win), gpu.ArgValue(int32(pos+1)), gpu.ArgValue(r.attnScale), Arg(kvt)); e != nil {
		return e
	}

	// OProj + AttnConv + block boundary / residual add.
	if e := r.launch(r.fQ, r.actCfg(256, 256*4, p.qDim), Arg(ik.ctx), gpu.ArgValue(int32(p.qDim)), Arg(ik.qAct), Arg(ik.qSc)); e != nil {
		return e
	}
	if e := r.doG(pl.o, ik.qAct, ik.qSc, ArgNull(), ik.res, 0); e != nil {
		return e
	}
	addX := int32(1)
	if vs.boundary {
		addX = 0
	}
	if e := r.launch(ik.pAttnPost, onecfg(256, 0), Arg(ik.res), Arg(r.x), Arg(pl.attnConv), Arg(iv.win.At(attnWinOff)),
		Arg(ik.states.At(vs.ffnNormIdx*H*4)), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(p.invStaticDiv), gpu.ArgValue(addX)); e != nil {
		return e
	}
	if e := r.launch(ik.pDepthMix, onecfg(256, 0), Arg(pl.ffnResQuery), Arg(ik.states), Arg(ik.ffIn),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(vs.ffnMixStates)), gpu.ArgValue(p.depthScale), gpu.ArgValue(int32(0))); e != nil {
		return e
	}
	if vs.pass > 0 && pl.hasCtrl {
		if e := r.launchInkling2Control(ik.ffIn, ik.msgs.At(3*H*4), pl.ctrlDown[3], pl.ctrlGain[3], pl.ctrlForget[3]); e != nil {
			return e
		}
	}
	if e := r.normF32(ik.ffIn, pl.preMLPNorm); e != nil {
		return e
	}
	if e := r.launch(r.fRouterF32, LaunchConfig{GridX: uint32(p.nE), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(pl.routerW), Arg(ik.ffIn), gpu.ArgValue(int32(p.nE)), gpu.ArgValue(int32(H)), Arg(r.rLogits)); e != nil {
		return e
	}
	// Parallel sigmoid scores, bias for selection only, normalized top-k weights scaled by moeScale.
	if p.nE <= 256 {
		if e := r.launch(ik.pRoute, onecfg(128, 0), Arg(r.rLogits), Arg(pl.routerBias), Arg(r.rIdx), Arg(r.rWgt),
			gpu.ArgValue(int32(p.nE)), gpu.ArgValue(int32(p.topK)), gpu.ArgValue(r.moeScale)); e != nil {
			return e
		}
	} else if e := r.launch(r.fRoute, onecfg(1, 0), Arg(r.rLogits), Arg(pl.routerBias), Arg(r.rIdx), Arg(r.rWgt),
		gpu.ArgValue(int32(p.nE)), gpu.ArgValue(int32(p.topK)), gpu.ArgValue(int32(1)), gpu.ArgValue(int32(1)),
		gpu.ArgValue(r.moeScale), gpu.ArgValue(int32(1)), gpu.ArgValue(int32(1))); e != nil {
		return e
	}
	if r.layers[pl.ownerVisit].expGU.native {
		return nil
	}
	return r.launch(r.fQ, r.actCfg(256, 256*4, H), Arg(ik.ffIn), gpu.ArgValue(int32(H)), Arg(r.mq), Arg(r.mSc))
}

func (r *cudaResident) runNativeBatch(wGU, wDn *cudaWQ, idx Buffer, count int, rankPack uint32) error {
	ik := r.ink
	p := ik.params
	H, gu := r.hidden, 2*p.moeInter
	if e := r.launchNativeExpertsBatch(wGU, ik.ffIn, ik.moeGU, idx, 0, gu, false, count, rankPack); e != nil {
		return e
	}
	if e := r.launch(ik.pSituF32Batch, LaunchConfig{GridX: uint32((p.moeInter + 255) / 256), GridY: uint32(count), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(ik.moeGU), Arg(ik.moeAct), gpu.ArgValue(int32(p.moeInter)), gpu.ArgValue(p.situBeta), gpu.ArgValue(p.situUp), gpu.ArgValue(rankPack)); e != nil {
		return e
	}
	return r.launchNativeExpertsBatch(wDn, ik.moeAct, ik.moeDown, idx, p.moeInter, H, true, count, rankPack)
}

func (r *cudaResident) inkling2NativeExpertsAndTail(owner, Ly *cudaLayer) error {
	ik, iv := r.ink, Ly.ink
	p, pl := ik.params, iv.phys
	H := r.hidden
	wGU, wDn := &owner.expGU, &owner.expDown
	idx := r.rIdx
	if owner.expCache != nil {
		idx = r.slotIdx
	}
	if owner.expCache != nil && r.overlap && p.topK <= 8 {
		var hitPack, missPack uint32
		nHits, nMiss := 0, 0
		for j := range p.topK {
			if r.missEv[j] < 0 {
				hitPack |= uint32(j) << (4 * nHits)
				nHits++
			} else {
				missPack |= uint32(j) << (4 * nMiss)
				nMiss++
			}
		}
		if nHits > 0 {
			if e := r.runNativeBatch(wGU, wDn, idx, nHits, hitPack); e != nil {
				return e
			}
		}
		if nMiss > 0 {
			for j := range p.topK {
				if e := r.waitMiss(j); e != nil {
					return e
				}
			}
			if e := r.runNativeBatch(wGU, wDn, idx, nMiss, missPack); e != nil {
				return e
			}
		}
	} else {
		if owner.expCache != nil {
			for j := range p.topK {
				if e := r.waitMiss(j); e != nil {
					return e
				}
			}
		}
		var allPack uint32
		for j := range p.topK {
			allPack |= uint32(j) << (4 * j)
		}
		if e := r.runNativeBatch(wGU, wDn, idx, p.topK, allPack); e != nil {
			return e
		}
	}
	ffWinOff := (p.convK - 1) * (2*p.kvDim + H) * 4
	return r.launch(ik.pWSumConvAdd, g1cfg(H, 256), Arg(ik.moeDown), Arg(ik.res), Arg(pl.ffConv), Arg(iv.win.At(ffWinOff)),
		Arg(r.x), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.topK)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(p.invStaticDiv))
}

func (r *cudaResident) inkling2Experts(owner *cudaLayer) error {
	ik := r.ink
	p := ik.params
	H, gu := r.hidden, 2*p.moeInter
	idx := r.rIdx
	if owner.expCache != nil {
		idx = r.slotIdx
	}
	wGU, wDn := &owner.expGU, &owner.expDown
	if wGU.native && wDn.native {
		if owner.expCache != nil {
			for j := range p.topK {
				if e := r.waitMiss(j); e != nil {
					return e
				}
			}
		}
		var allPack uint32
		for j := range p.topK {
			allPack |= uint32(j) << (4 * j)
		}
		if e := r.runNativeBatch(wGU, wDn, idx, p.topK, allPack); e != nil {
			return e
		}
		return r.launch(ik.pWSum, g1cfg(H, 256), Arg(ik.moeDown), Arg(ik.ff), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.topK)))
	}
	if e := r.launch(ik.pZero, g1cfg(H, 256), Arg(ik.ff), gpu.ArgValue(int32(H))); e != nil {
		return e
	}
	for j := range p.topK {
		if owner.expCache != nil {
			if e := r.waitMiss(j); e != nil {
				return e
			}
		}
		// gate‖up into moeGU, f32.
		var e error
		switch {
		case wGU.native:
			e = r.launchNativeExperts(wGU, ik.ffIn, r.moeGU, idx, j, false)
		case wGU.kind == "int8":
			e = r.launch(ik.pW8MoE, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(wGU.W), Arg(r.mq), Arg(wGU.ws), Arg(r.mSc),
				Arg(idx), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(gu)),
				gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(H/4)), Arg(r.moeGU))
		default:
			e = r.launch(r.fMoEGemv, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(wGU.W), Arg(r.mq), Arg(wGU.ws16), Arg(r.mSc),
				Arg(idx), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(gu)),
				gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(H/8)), gpu.ArgValue(int32(H/32)), Arg(r.moeGU))
		}
		if e != nil {
			return e
		}
		// SITU, then the down projection accumulated into ff with the routing weight: f32 in place for native down experts,
		// int8 for the int4/int8 GEMVs.
		if wDn.native {
			if e := r.launch(ik.pSituF32, g1cfg(p.moeInter, 256), Arg(r.moeGU), Arg(r.moeGU.At(p.moeInter*4)), Arg(r.moeGU),
				gpu.ArgValue(int32(p.moeInter)), gpu.ArgValue(p.situBeta), gpu.ArgValue(p.situUp)); e != nil {
				return e
			}
			if e := r.launchNativeExperts(wDn, r.moeGU, ik.ff, idx, j, true); e != nil {
				return e
			}
			continue
		}
		if e := r.launch(ik.pSituQuant, onecfg(256, 0), Arg(r.moeGU), Arg(r.moeGU.At(p.moeInter*4)),
			Arg(r.moeQ), Arg(r.moeSc), gpu.ArgValue(int32(p.moeInter)),
			gpu.ArgValue(p.situBeta), gpu.ArgValue(p.situUp)); e != nil {
			return e
		}
		if wDn.kind == "int8" {
			e = r.launch(ik.pW8MoEWacc, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(wDn.W), Arg(r.moeQ), Arg(wDn.ws), Arg(r.moeSc),
				Arg(idx), Arg(r.rWgt), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(H)),
				gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.moeInter/4)), Arg(ik.ff))
		} else {
			e = r.launch(r.fMoEWacc, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(wDn.W), Arg(r.moeQ), Arg(wDn.ws16), Arg(r.moeSc),
				Arg(idx), Arg(r.rWgt), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(H)),
				gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.moeInter/8)), gpu.ArgValue(int32((p.moeInter+31)/32)), Arg(ik.ff))
		}
		if e != nil {
			return e
		}
	}
	return nil
}

func (r *cudaResident) inkling2Tail(Ly *cudaLayer) error {
	ik, iv := r.ink, Ly.ink
	p, pl := ik.params, iv.phys
	H := r.hidden
	ffWinOff := (p.convK - 1) * (2*p.kvDim + H) * 4
	if e := r.launch(ik.pConvStep, g1cfg(H, 256), Arg(ik.ff), Arg(pl.ffConv), Arg(ik.dummyF32), Arg(iv.win.At(ffWinOff)),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(int32(p.hd)), gpu.ArgValue(int32(0)), gpu.ArgValue(p.invStaticDiv)); e != nil {
		return e
	}
	return r.launch(ik.pAdd2, g1cfg(H, 256), Arg(r.x), Arg(ik.res), Arg(ik.ff), gpu.ArgValue(int32(H)))
}

func (r *cudaResident) inkling2Final() error {
	ik := r.ink
	if ik == nil {
		return nil
	}
	p, H := ik.params, r.hidden
	if e := r.launch(ik.pUnitRMS, onecfg(256, 0), Arg(r.x), Arg(ik.states.At(p.finalNormIdx*H*4)), gpu.ArgValue(int32(H)), gpu.ArgValue(float32(1e-6))); e != nil {
		return e
	}
	return r.launch(ik.pDepthMix, onecfg(256, 0), Arg(ik.outputResQuery), Arg(ik.states), Arg(r.x),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.finalMixStates)), gpu.ArgValue(p.depthScale), gpu.ArgValue(int32(0)))
}

func (r *cudaResident) checkInkling2Walk(Ly *cudaLayer, ops []program.Op) error {
	if Ly.ink == nil || r.ink == nil {
		return fmt.Errorf("layer holds no Inkling 2 weights")
	}
	if len(ops) != 1 || ops[0].Kind != program.OpInkling2 {
		return fmt.Errorf("layer has %d operations, want 1 opInkling2", len(ops))
	}
	ip := &ops[0].Ink
	vs := &r.ink.params.visits[Ly.idx]
	if ip.Phys != vs.phys || ip.Pass != vs.pass || ip.Boundary != vs.boundary || ip.SWA != vs.swa {
		return fmt.Errorf("visit schedule (%d/%d/%v/%v) differs from build (%d/%d/%v/%v)",
			ip.Phys, ip.Pass, ip.Boundary, ip.SWA, vs.phys, vs.pass, vs.boundary, vs.swa)
	}
	if float32(ip.Eps) != r.eps {
		return fmt.Errorf("inkling2 norm epsilon %g differs from resident %g", ip.Eps, r.eps)
	}
	if ip.ConvK != r.ink.params.convK {
		return fmt.Errorf("inkling2 conv width %d differs from resident %d", ip.ConvK, r.ink.params.convK)
	}
	return nil
}
