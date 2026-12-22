//go:build darwin

package metal

import (
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"strconv"
	"sync"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
)

// Planted defect bits for qwen4Resident.plantDefect (0 in production; set only by parity tests).
const (
	qwen4PlantSkipHC uint32 = 1 << iota
	qwen4PlantSkipQSA
	qwen4PlantSkipPLE
	qwen4PlantSwapBoundary // swaps the last selected QSA group with the first one left out
)

// qwen4Mat holds one uploaded Qwen4 dense projection matrix: either group-32 int4 (w8 == false)
// or per-row int8 (w8 == true, used on native int8 loads or narrow int4 matrices with K%32 != 0).
type qwen4Mat struct {
	w, s Buffer
	w8   bool
}

type qwen4GatedRes struct {
	hcNorm      Buffer
	mixDown     qwen4Mat
	mixUp       qwen4Mat
	blockInject qwen4Mat
	hasInject   bool
}

type qwen4PLE struct {
	keyProj, valProj             qwen4Mat
	normKey, normQuery, normConv Buffer
	convW                        Buffer
	convBuf                      Buffer // [pleHistLen * hcDim] f32 on mem.LineState
}

type qwen4Layer struct {
	isLinear bool
	pleSlot  int
	qsaSlot  int // 0..nQSA-1 for QSA layers, -1 for linear layers
	attnHC   qwen4GatedRes
	mlpHC    qwen4GatedRes
	ple      *qwen4PLE

	// GDN (linear_attention) weights + persistent state (mem.LineState).
	dnQKV, dnZ, dnOut                   qwen4Mat
	dnInB, dnInA                        Buffer // f32 [nv, H]
	dnConvW, dnDtBias, dnNegExpA, dnNrm Buffer
	dnWin, dnState                      Buffer

	// QSA (indexed_attention) weights + persistent state.
	qProj, kProj, vProj, oProj qwen4Mat
	qNorm, kNorm               Buffer
	idxQK                      qwen4Mat
	idxQNorm, idxK             Buffer
	idxTail                    Buffer // [idxCR * idxHD] f32 on mem.LineState
	idxCompKeys                Buffer // [maxGroups * idxHD] f32 on mem.LineKV
	idxPerPos                  int    // ceil(idxHD / idxCR): declared PerPosition width for kvCheckRows
	idxTailLen                 int
	idxCompCount               int

	// Sparse MoE weights + optional shared expert + optional paged expert pool.
	routerW, routerBias Buffer
	expGuW, expGuS      Buffer
	expDW, expDS        Buffer
	pool                *expertPool
	hasShared           bool
	shGU, shDown        qwen4Mat
	shGateW             Buffer // f32 [1, H]

	pleConvPos int
}

type qwen4ScoredGroup struct {
	g     int
	score float32
}

// qwen4Resident holds model-level Qwen4-MoE pipelines, geometry, FinalMixer, per-token scratch,
// uniforms, host PLE n-gram token history, and optional expert paging state.
type qwen4Resident struct {
	scratch scratchList

	// Qwen4-specific pipelines compiled from qwen4Kernels.
	pRepStreams         Pipeline
	pGroupedRMSNorm     Pipeline
	pHCSiLUScale        Pipeline
	pHCMixCombine       Pipeline
	pHCInjectGate       Pipeline
	pInjectResidual     Pipeline
	pDeltaGNorm         Pipeline
	pQSARope            Pipeline
	pQSAIQNormRope      Pipeline
	pQSAIKCompress      Pipeline
	pQSAScoreGroups     Pipeline
	pQSAAttendSparse    Pipeline
	pQSAAttendSparseF32 Pipeline
	pQSAAttendSparseI8  Pipeline
	pPLEGate            Pipeline
	pPLEDilConvAdd      Pipeline

	// Reused pipelines from Metal's main decode library.
	pProjW4Coal, pProjW4SA Pipeline
	pProjW8Coal, pProjW8SA Pipeline
	pRouterF32             Pipeline
	pRoute                 Pipeline
	pZero                  Pipeline
	pSharedGate            Pipeline
	pDnConv                Pipeline
	pDnGates               Pipeline
	pDnNorm                Pipeline
	pDnRule                Pipeline
	pDnQSplit              Pipeline
	pGU, pDownWacc         Pipeline
	guR, downR             int

	head *archparts.Qwen4HeadWeights
	p    *archparts.Qwen4Params
	g    *archparts.Qwen35Params

	w8        bool
	paged     bool
	slots     int
	giwFile   *os.File
	alias     *weightAlias
	maxGroups int
	scoresCap int
	maxSel    int

	hcCount, hcLowrank, hcDim        int
	pleDim, pleConvK, ngramSize      int
	pleHistLen, pleEmbTotal          int
	pleSlotOfLayer                   []int
	qsaSlotOfLayer                   []int
	nQSA, nPLE                       int
	idxNH, idxKVH, idxHD             int
	idxBudget, idxCR, idxGroupBudget int
	outputGateSigmoid                bool
	isLinear                         []bool
	nH, nKV, hd, qDim, kvDim         int
	dnConvK, dnHK, dnHV, dnNK, dnNV  int
	dnRep, dnKeyDim, dnValDim        int
	dnConvDim, dnStateElems          int
	nE, topK, moeInter, sharedInter  int
	normTopK                         bool
	invFreq64                        []float64
	ropeHalf                         int
	invHC, invSqrtH, invSqrtIdx      float32
	dnQScale                         float32

	finalMixer qwen4GatedRes

	// Per-token scratch buffers (allocated via scratchList on mem.LineScratch).
	hyper, hcNorm, hcNormSc      Buffer
	hcNormQ, hcDown, hcDownQ     Buffer
	hcDownSc, hcUp, hcInj        Buffer
	mixed, subOut, ropeCosSin    Buffer
	dnMixed, dnConvOut           Buffer
	dnBt, dnAt, dnHeadP          Buffer
	dnQn, dnKn, dnCore, dnZOut   Buffer
	dnGated, dnGq, dnGSc         Buffer
	qsaQG, qsaQKV, qsaGate       Buffer
	qsaCtx, qsaCtxQ, qsaCtxSc    Buffer
	idxQK, scores, selPos        Buffer
	rLogits, rIdx, rWgt, slotIdx Buffer
	moeGU, moeQ, moeSc           Buffer
	shGl, shDown                 Buffer
	pleIn, pleEmbQ, pleEmbSc     Buffer
	pleKey, pleVal, pleQuery     Buffer
	pleGated, pleGNorm           Buffer
	dummyF32                     Buffer

	// Uniforms (allocated via scratchList on mem.LineScratch).
	uHCCount, uHCLowrank, uHCDim   Buffer
	uInvHC, uInvSqrtH, uInvSqrtIdx Buffer
	uOne, uZero, uUseSigmoid       Buffer
	uRopeHalf                      Buffer
	uQDim, uKVDim, uNKV, uHD       Buffer
	uIdxNH, uIdxHD, uIdxCR         Buffer
	uDnConvDim, uDnK, uDnNv, uDnNk Buffer
	uDnHk, uDnHv, uDnKeyDim        Buffer
	uDnQScale, uDnRep, uDnVBase    Buffer
	uDnValueDim, uDnBetaScale      Buffer
	uNE, uTopK, uNormTopK          Buffer
	uMoeScale, uMoeInter, uMoeGU   Buffer
	uSharedInter, uActSiLU         Buffer
	uSlot                          []Buffer
	uPLEDim, uPLEConvK             Buffer
	uNgramSize, uPLEHistLen        Buffer
	uPleConvPos                    []Buffer // [nPLE]
	uQSATailIdx                    []Buffer // [nQSA]
	uQSADoCompress                 []Buffer // [nQSA]
	uQSABlockIdxOut                []Buffer // [nQSA]
	uQSANGroups                    []Buffer // [nQSA]
	uQSANSel                       []Buffer // [nQSA]
	uQSAUseSel                     []Buffer // [nQSA]

	// Host-side per-sequence state and scratch.
	pleTokens     []int
	scoredScratch []qwen4ScoredGroup
	selPosHost    []uint32

	// Test-only planted defect bitmask (0 in production).
	plantDefect uint32
}

func qwen4Paging(m residentModel, plan metalCtxPlan, topK, nE int) (paged bool, slots int, err error) {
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

// buildQwen4 validates a Qwen4-MoE model against Metal's kernels, compiles qwen4Kernels,
// and declares its scratch buffers and uniforms. Returns (nil, nil) for non-Qwen4 models.
func buildQwen4(d *Device, m residentModel, plan metalCtxPlan, mainPipe func(string) Pipeline, H, nL int, preciseMath bool) (*qwen4Resident, error) {
	bv := m.BackendView()
	w := bv.Weights()
	a := w.Arch
	if a.Qwen4 == nil {
		return nil, nil
	}
	p := a.Qwen4
	head := a.Qwen4Head
	if head == nil || len(head.Layers) != nL {
		return nil, fmt.Errorf("metal qwen4: missing Qwen4Head weights")
	}
	g := a.Qwen35
	if g == nil {
		return nil, fmt.Errorf("metal qwen4: missing Gated-DeltaNet parameters")
	}
	mo, isMoE := bv.MoE()
	if !isMoE || mo.NumExperts <= 0 || mo.TopK <= 0 {
		return nil, fmt.Errorf("metal qwen4: model has no MoE config")
	}
	if capE, _, _ := decoder.ResidentBackendMoECap("metal"); mo.NumExperts > capE {
		return nil, fmt.Errorf("metal qwen4: nE=%d exceeds moe_route cap %d", mo.NumExperts, capE)
	}
	dims := bv.Dims()
	nH, nKV, hd := dims.Heads, dims.KVHeads, dims.HeadDim
	if H%32 != 0 || mo.IntermediateDim%32 != 0 {
		return nil, fmt.Errorf("metal qwen4: hidden (%d) and moeInter (%d) must be multiples of 32", H, mo.IntermediateDim)
	}
	if mo.SharedIntermediateDim > 0 && mo.SharedIntermediateDim%32 != 0 {
		return nil, fmt.Errorf("metal qwen4: sharedInter (%d) must be a multiple of 32", mo.SharedIntermediateDim)
	}
	if p.HCCount <= 0 || p.HCCount > 32 || p.HCLowrank <= 0 || p.HCLowrank%4 != 0 {
		return nil, fmt.Errorf("metal qwen4: invalid HC geometry count=%d (must be 1..32) lowrank=%d", p.HCCount, p.HCLowrank)
	}
	if hd <= 0 || hd > 512 || nKV <= 0 || nH%nKV != 0 {
		return nil, fmt.Errorf("metal qwen4: invalid attention geometry nH=%d nKV=%d hd=%d", nH, nKV, hd)
	}
	if p.IndexerKVHeads != 1 || p.IndexerNHeads <= 0 || p.IndexerHeadDim <= 0 || p.IndexerHeadDim > 256 {
		return nil, fmt.Errorf("metal qwen4: invalid QSA indexer geometry nH=%d nKV=%d hd=%d", p.IndexerNHeads, p.IndexerKVHeads, p.IndexerHeadDim)
	}
	if p.IndexerCompressRatio <= 0 || p.IndexerBudget <= 0 || p.IndexerBudget%p.IndexerCompressRatio != 0 {
		return nil, fmt.Errorf("metal qwen4: invalid QSA budget=%d compress_ratio=%d", p.IndexerBudget, p.IndexerCompressRatio)
	}

	// Refuse f32 body projections cleanly (matching f32Projection for dense models).
	if k := head.FinalMixer.InputMixDown.Kind(); k != "int4" && k != "int8" {
		return nil, fmt.Errorf("weights loaded at %s (final_mixer); metal runs int4 or int8 weights: load with -quant int4 or int8int8 to use the GPU", k)
	}

	paged, slots, err := qwen4Paging(m, plan, mo.TopK, mo.NumExperts)
	if err != nil {
		return nil, err
	}
	w8 := !paged && nativeInt8 && head.FinalMixer.InputMixDown.Kind() == "int8"

	pleEmbTotal := len(p.PLELayerIDs) * p.PLEEmbedDim
	wantEmb := H
	if pleEmbTotal > 0 {
		wantEmb = H + 1
	}
	if bv.EmbedLen() != wantEmb {
		return nil, fmt.Errorf("metal qwen4: resident embedding row is %d floats, want %d", bv.EmbedLen(), wantEmb)
	}
	if pleEmbTotal > 0 && p.PLEEmbedDim%4 != 0 {
		return nil, fmt.Errorf("metal qwen4: PLE embed dim %d must be a multiple of 4", p.PLEEmbedDim)
	}

	isLinear := make([]bool, nL)
	pleSlot := make([]int, nL)
	qsaSlot := make([]int, nL)
	firstQSA := -1
	nQSA := 0
	for l := range nL {
		isLinear[l] = a.IsLinearLayer(l)
		if !isLinear[l] {
			if firstQSA < 0 {
				firstQSA = l
			}
			qsaSlot[l] = nQSA
			nQSA++
		} else {
			qsaSlot[l] = -1
		}
		pleSlot[l] = p.PLEIndexOf(l)
	}
	if firstQSA < 0 {
		return nil, fmt.Errorf("metal qwen4: model has no indexed_attention (QSA) layer")
	}
	invFreq64 := a.RoPEInvFreq(firstQSA)
	half := len(invFreq64)
	if 2*half > hd || 2*half > p.IndexerHeadDim {
		return nil, fmt.Errorf("metal qwen4: rotary dim %d exceeds head_dim %d or indexer_head_dim %d", 2*half, hd, p.IndexerHeadDim)
	}
	pleHistLen := 0
	if p.PLEConvKernelSize > 1 {
		pleHistLen = (p.PLEConvKernelSize - 1) * p.NgramSize
	}

	maxCtx := memprice.MetalCtxCeiling
	if a.MaxPositions > 0 {
		maxCtx = min(maxCtx, a.MaxPositions)
	}
	scoresCap := max(1, (maxCtx+p.IndexerCompressRatio-1)/p.IndexerCompressRatio)
	idxGroupBudget := p.IndexerBudget / p.IndexerCompressRatio
	maxSel := max(1, idxGroupBudget*p.IndexerCompressRatio+p.IndexerCompressRatio)
	keyDim := g.NumKeyHeads * g.KeyHeadDim
	valDim := g.NumValueHeads * g.ValueHeadDim
	convDim := 2*keyDim + valDim

	q4 := &qwen4Resident{
		head: head, p: p, g: g,
		w8: w8, paged: paged, slots: slots,
		scoresCap: scoresCap, maxSel: maxSel,
		hcCount: p.HCCount, hcLowrank: p.HCLowrank, hcDim: p.HCCount * H,
		pleDim: p.PLEEmbedDim, pleConvK: p.PLEConvKernelSize, ngramSize: p.NgramSize,
		pleHistLen: pleHistLen, pleEmbTotal: pleEmbTotal,
		pleSlotOfLayer: pleSlot, qsaSlotOfLayer: qsaSlot,
		nQSA: nQSA, nPLE: len(p.PLELayerIDs),
		idxNH: p.IndexerNHeads, idxKVH: p.IndexerKVHeads, idxHD: p.IndexerHeadDim,
		idxBudget: p.IndexerBudget, idxCR: p.IndexerCompressRatio, idxGroupBudget: idxGroupBudget,
		outputGateSigmoid: p.OutputGateSigmoid,
		isLinear:          isLinear,
		nH:                nH, nKV: nKV, hd: hd, qDim: nH * hd, kvDim: nKV * hd,
		dnConvK: g.ConvKernel, dnHK: g.KeyHeadDim, dnHV: g.ValueHeadDim,
		dnNK: g.NumKeyHeads, dnNV: g.NumValueHeads, dnRep: g.NumValueHeads / g.NumKeyHeads,
		dnKeyDim: keyDim, dnValDim: valDim, dnConvDim: convDim,
		dnStateElems: g.NumValueHeads * g.ValueHeadDim * g.KeyHeadDim,
		nE:           mo.NumExperts, topK: mo.TopK, moeInter: mo.IntermediateDim, sharedInter: mo.SharedIntermediateDim,
		normTopK:      mo.NormTopKProb,
		invFreq64:     invFreq64,
		ropeHalf:      half,
		invHC:         float32(1.0 / float64(p.HCCount)),
		invSqrtH:      float32(1.0 / math.Sqrt(float64(H))),
		invSqrtIdx:    float32(1.0 / math.Sqrt(float64(p.IndexerHeadDim))),
		dnQScale:      float32(1.0 / math.Sqrt(float64(g.KeyHeadDim))),
		scoredScratch: make([]qwen4ScoredGroup, scoresCap),
		selPosHost:    make([]uint32, maxSel),
	}

	if err := q4.bindPipelines(d, mainPipe, H, preciseMath); err != nil {
		return nil, err
	}

	q4.declareScratch(H)
	if paged {
		q4.scratch.u32s(&q4.slotIdx, make([]uint32, q4.topK))
		if modelKnob(m, "GOINFER_MOE_PREAD") != "0" {
			if gp := m.GiwPath(); gp != "" {
				if f, ferr := os.Open(gp); ferr == nil {
					q4.giwFile = f
				} else {
					logs.Warnf("metal qwen4: open(%s) failed (%v) — using mmap byte-copy", gp, ferr)
				}
			}
		}
	}
	return q4, nil
}

func (q4 *qwen4Resident) bindPipelines(d *Device, mainPipe func(string) Pipeline, H int, preciseMath bool) error {
	compile := d.CompileLibrary
	if preciseMath {
		compile = d.CompileLibraryPrecise
	}
	lib, err := compile(qwen4Kernels, MSL3_1)
	if err != nil {
		return err
	}
	arch := d.OpenLibraryArchive(qwen4Kernels, MSL3_1, preciseMath)
	defer arch.Close()
	q4Pipe := func(name string) Pipeline {
		pl, e := d.NewComputePipelineCached(lib, name, arch)
		if e != nil {
			panic(fmt.Sprintf("metal qwen4 pipeline %s: %v", name, e))
		}
		return pl
	}
	q4.pRepStreams = q4Pipe("qwen4_rep_streams")
	q4.pGroupedRMSNorm = q4Pipe("qwen4_grouped_rmsnorm_addone")
	q4.pHCSiLUScale = q4Pipe("qwen4_hc_silu_scale")
	q4.pHCMixCombine = q4Pipe("qwen4_hc_mix_combine")
	q4.pHCInjectGate = q4Pipe("qwen4_hc_inject_gate")
	q4.pInjectResidual = q4Pipe("qwen4_inject_residual")
	q4.pDeltaGNorm = q4Pipe("qwen4_delta_gnorm")
	q4.pQSARope = q4Pipe("qwen4_qsa_rope")
	q4.pQSAIQNormRope = q4Pipe("qwen4_qsa_iq_norm_rope")
	q4.pQSAIKCompress = q4Pipe("qwen4_qsa_ik_compress")
	q4.pQSAScoreGroups = q4Pipe("qwen4_qsa_score_groups")
	q4.pQSAAttendSparse = q4Pipe("qwen4_qsa_attend_sparse")
	q4.pQSAAttendSparseF32 = q4Pipe("qwen4_qsa_attend_sparse_f32")
	q4.pQSAAttendSparseI8 = q4Pipe("qwen4_qsa_attend_sparse_i8")
	q4.pPLEGate = q4Pipe("qwen4_ple_gate")
	q4.pPLEDilConvAdd = q4Pipe("qwen4_ple_dilated_conv_add")
	_ = arch.Flush()
	arch.Close()

	q4.pProjW4Coal = mainPipe("gemv_w4a8_coal")
	q4.pProjW4SA = mainPipe("gemv_w4a8_sa")
	q4.pProjW8Coal = mainPipe("gemv_w8a8_body")
	q4.pProjW8SA = mainPipe("gemv_w8a8_sa")
	q4.pRouterF32 = mainPipe("gemv_f32_f32")
	q4.pRoute = mainPipe("moe_route_sg")
	q4.pZero = mainPipe("zero_vec")
	q4.pSharedGate = mainPipe("shared_gate_combine")
	q4.pDnConv = mainPipe("delta_conv")
	q4.pDnGates = mainPipe("delta_gates")
	q4.pDnNorm = mainPipe("delta_norm")
	q4.pDnRule = mainPipe("delta_rule")
	q4.pDnQSplit = mainPipe("delta_qsplit")

	if q4.w8 {
		q4.pGU, q4.pDownWacc = mainPipe("gemv_w8a8_moe"), mainPipe("gemv_w8a8_moe_wacc")
		if moeExpertRowsOn {
			if R := gemvRowsFor(2*q4.moeInter, 4); R > 0 {
				q4.pGU, q4.guR = mainPipe(fmt.Sprintf("gemv_w8a8_moe_rows%d", R)), R
			}
			if R := gemvRowsFor(H, 4); R > 0 {
				q4.pDownWacc, q4.downR = mainPipe(fmt.Sprintf("gemv_w8a8_moe_wacc_rows%d", R)), R
			}
		}
	} else {
		q4.pGU, q4.pDownWacc, q4.guR, q4.downR = moeExpertRows(mainPipe, 2*q4.moeInter, H, true)
	}
	return nil
}

// buildQwen4Mixer builds one Qwen4 layer and allocates its QSA KV pool when it is not linear.
func (b *residentBuild) buildQwen4Mixer(lb *layerBuild) error {
	m, d, r, kvSlots := b.m, b.d, b.r, b.kvSlots
	l, L := lb.l, &lb.L
	if r.q4 == nil {
		return fmt.Errorf("metal: layer %d is a Qwen4 layer but the model gives no Qwen4 state", l)
	}
	QL, e := buildQwen4Layer(d, m, l, r.q4, r.ctxCap)
	if e != nil {
		return e
	}
	L.q4 = QL
	if QL.isLinear {
		return nil
	}
	kw, e := kvCheckRows(l, m.LayerBuffers(l), kvLayerWant{kvDim: r.q4.kvDim, nKV: r.q4.nKV, idxPerPos: QL.idxPerPos})
	if e != nil {
		return e
	}
	blocks := kvBlocksFor(r.ctxCap)
	r.kvNullBytes[l] = kvmgr.BlockRows * kw * r.kvElemBytes()
	kvBytes := blocks * r.kvNullBytes[l]
	r.kvContig = true
	r.kvSlotBytes[l] = kvBytes
	r.kc[l] = byteBufOn(mem.LineKV, d, r.kvNullBytes[l]+kvBytes*kvSlots)
	r.vc[l] = byteBufOn(mem.LineKV, d, r.kvNullBytes[l]+kvBytes*kvSlots)
	if r.kvI8 {
		scaleFloats := (1 + blocks*kvSlots) * kvmgr.BlockRows * r.q4.nKV
		r.ks[l] = d.NewBufferLenOn(mem.LineKV, scaleFloats)
		r.vs[l] = d.NewBufferLenOn(mem.LineKV, scaleFloats)
	}
	return nil
}

// declareScratch registers every Qwen4 per-token scratch buffer and uniform on q4.scratch.
// The totals must match memprice.metalQwen4ScratchTerms element for element.
func (q4 *qwen4Resident) declareScratch(H int) {
	sc := &q4.scratch
	moeMaxInter := max(q4.moeInter, q4.sharedInter)

	// Float32 scratch.
	sc.f32(&q4.hyper, q4.hcDim)
	sc.f32(&q4.hcNorm, q4.hcDim)
	sc.f32(&q4.hcNormSc, 1)
	sc.f32(&q4.hcDown, q4.hcLowrank)
	sc.f32(&q4.hcDownSc, 1)
	sc.f32(&q4.hcUp, q4.hcDim)
	sc.f32(&q4.hcInj, q4.hcCount)
	sc.f32(&q4.mixed, H)
	sc.f32(&q4.subOut, H)
	sc.f32(&q4.ropeCosSin, max(1, 4*q4.ropeHalf))
	sc.f32(&q4.dnMixed, q4.dnConvDim)
	sc.f32(&q4.dnConvOut, q4.dnConvDim)
	sc.f32(&q4.dnBt, q4.dnNV)
	sc.f32(&q4.dnAt, q4.dnNV)
	sc.f32(&q4.dnHeadP, 2*q4.dnNV)
	sc.f32(&q4.dnQn, q4.dnKeyDim)
	sc.f32(&q4.dnKn, q4.dnKeyDim)
	sc.f32(&q4.dnCore, q4.dnValDim)
	sc.f32(&q4.dnZOut, q4.dnValDim)
	sc.f32(&q4.dnGated, q4.dnValDim)
	sc.f32(&q4.dnGSc, 1)
	sc.f32(&q4.qsaQG, 2*q4.qDim)
	sc.f32(&q4.qsaQKV, q4.qDim+2*q4.kvDim)
	sc.f32(&q4.qsaGate, q4.qDim)
	sc.f32(&q4.qsaCtx, q4.qDim)
	sc.f32(&q4.qsaCtxSc, 1)
	sc.f32(&q4.idxQK, (q4.idxNH+q4.idxKVH)*q4.idxHD)
	sc.f32(&q4.scores, q4.scoresCap)
	sc.f32(&q4.rLogits, q4.nE)
	sc.f32(&q4.rWgt, q4.topK)
	sc.f32(&q4.moeGU, 2*moeMaxInter)
	sc.f32(&q4.moeSc, 1)
	if q4.sharedInter > 0 {
		sc.f32(&q4.shGl, 1)
		sc.f32(&q4.shDown, H)
	}
	if q4.pleEmbTotal > 0 {
		sc.f32(&q4.pleIn, q4.pleEmbTotal)
		sc.f32(&q4.pleEmbSc, 1)
		sc.f32(&q4.pleKey, q4.hcDim)
		sc.f32(&q4.pleVal, H)
		sc.f32(&q4.pleQuery, q4.hcDim)
		sc.f32(&q4.pleGated, q4.hcDim)
		sc.f32(&q4.pleGNorm, q4.hcDim)
	}
	sc.f32Of(&q4.dummyF32, 0)

	// Int8 activation scratch.
	sc.bytes(&q4.hcNormQ, q4.hcDim)
	sc.bytes(&q4.hcDownQ, q4.hcLowrank)
	sc.bytes(&q4.dnGq, q4.dnValDim)
	sc.bytes(&q4.qsaCtxQ, q4.qDim)
	sc.bytes(&q4.moeQ, moeMaxInter)
	if q4.pleEmbTotal > 0 {
		sc.bytes(&q4.pleEmbQ, q4.pleDim)
	}

	// Uint32 index arrays and scalar uniforms.
	sc.u32s(&q4.selPos, make([]uint32, q4.maxSel))
	sc.u32s(&q4.rIdx, make([]uint32, q4.topK))

	b1 := func(b bool) uint32 {
		if b {
			return 1
		}
		return 0
	}
	sc.u32(&q4.uHCCount, uint32(q4.hcCount))
	sc.u32(&q4.uHCLowrank, uint32(q4.hcLowrank))
	sc.u32(&q4.uHCDim, uint32(q4.hcDim))
	sc.f32Of(&q4.uInvHC, q4.invHC)
	sc.f32Of(&q4.uInvSqrtH, q4.invSqrtH)
	sc.f32Of(&q4.uInvSqrtIdx, q4.invSqrtIdx)
	sc.u32(&q4.uOne, 1)
	sc.u32(&q4.uZero, 0)
	sc.u32(&q4.uUseSigmoid, b1(q4.outputGateSigmoid))
	sc.u32(&q4.uRopeHalf, uint32(q4.ropeHalf))
	sc.u32(&q4.uQDim, uint32(q4.qDim))
	sc.u32(&q4.uKVDim, uint32(q4.kvDim))
	sc.u32(&q4.uNKV, uint32(q4.nKV))
	sc.u32(&q4.uHD, uint32(q4.hd))
	sc.u32(&q4.uIdxNH, uint32(q4.idxNH))
	sc.u32(&q4.uIdxHD, uint32(q4.idxHD))
	sc.u32(&q4.uIdxCR, uint32(q4.idxCR))
	sc.u32(&q4.uDnConvDim, uint32(q4.dnConvDim))
	sc.u32(&q4.uDnK, uint32(q4.dnConvK))
	sc.u32(&q4.uDnNv, uint32(q4.dnNV))
	sc.u32(&q4.uDnNk, uint32(q4.dnNK))
	sc.u32(&q4.uDnHk, uint32(q4.dnHK))
	sc.u32(&q4.uDnHv, uint32(q4.dnHV))
	sc.u32(&q4.uDnKeyDim, uint32(q4.dnKeyDim))
	sc.f32Of(&q4.uDnQScale, q4.dnQScale)
	sc.u32(&q4.uDnRep, uint32(q4.dnRep))
	sc.u32(&q4.uDnVBase, uint32(2*q4.dnKeyDim))
	sc.u32(&q4.uDnValueDim, uint32(q4.dnValDim))
	sc.f32Of(&q4.uDnBetaScale, 1.0)
	sc.u32(&q4.uNE, uint32(q4.nE))
	sc.u32(&q4.uTopK, uint32(q4.topK))
	sc.u32(&q4.uNormTopK, b1(q4.normTopK))
	sc.f32Of(&q4.uMoeScale, 1.0)
	sc.u32(&q4.uMoeInter, uint32(q4.moeInter))
	sc.u32(&q4.uMoeGU, uint32(2*q4.moeInter))
	sc.u32(&q4.uSharedInter, uint32(q4.sharedInter))
	sc.u32(&q4.uActSiLU, 1)

	q4.uSlot = make([]Buffer, q4.topK)
	for j := range q4.uSlot {
		sc.u32(&q4.uSlot[j], uint32(j))
	}
	if q4.pleEmbTotal > 0 {
		sc.u32(&q4.uPLEDim, uint32(q4.pleDim))
		sc.u32(&q4.uPLEConvK, uint32(q4.pleConvK))
		sc.u32(&q4.uNgramSize, uint32(q4.ngramSize))
		sc.u32(&q4.uPLEHistLen, uint32(q4.pleHistLen))
		q4.uPleConvPos = make([]Buffer, q4.nPLE)
		for i := range q4.uPleConvPos {
			sc.u32(&q4.uPleConvPos[i], 0)
		}
	}
	q4.uQSATailIdx = make([]Buffer, q4.nQSA)
	q4.uQSADoCompress = make([]Buffer, q4.nQSA)
	q4.uQSABlockIdxOut = make([]Buffer, q4.nQSA)
	q4.uQSANGroups = make([]Buffer, q4.nQSA)
	q4.uQSANSel = make([]Buffer, q4.nQSA)
	q4.uQSAUseSel = make([]Buffer, q4.nQSA)
	for i := range q4.nQSA {
		sc.u32(&q4.uQSATailIdx[i], 0)
		sc.u32(&q4.uQSADoCompress[i], 0)
		sc.u32(&q4.uQSABlockIdxOut[i], 0)
		sc.u32(&q4.uQSANGroups[i], 0)
		sc.u32(&q4.uQSANSel[i], 1)
		sc.u32(&q4.uQSAUseSel[i], 0)
	}
}

// uploadQwen4Mat uploads a Qwen4 dense projection matrix. On native int8 loads it uploads int8 directly;
// on int4 loads, a narrow int4 matrix with K%32 != 0 (such as qwen4-moe-tiny's InputMixUp with HCLowrank=16)
// is widened to per-row int8 so Metal's W8A8 GEMV serves it without a narrow-K int4 kernel.
func (q4 *qwen4Resident) uploadMat(d *Device, wm *linalg.WeightMat) (qwen4Mat, error) {
	if wm.Kind() == "int4" && wm.Cols()%32 != 0 {
		N, K := wm.Rows(), wm.Cols()
		if K%4 != 0 {
			return qwen4Mat{}, fmt.Errorf("metal qwen4: narrow int4 K=%d not a multiple of 4", K)
		}
		f32 := make([]float32, N*K)
		for r := range N {
			wm.Row(r, f32[r*K:(r+1)*K])
		}
		qm := linalg.QuantizeInt8(f32, N, K, false)
		w, s, err := int8BufOn(mem.LineDense, d, &qm)
		if err != nil {
			return qwen4Mat{}, err
		}
		return qwen4Mat{w: w, s: s, w8: true}, nil
	}
	if _, _, _, isI8 := wm.Int8(); isI8 && (q4.w8 || wm.Cols()%32 != 0) {
		w, s, err := int8BufAOn(mem.LineDense, d, q4.alias, wm)
		if err != nil {
			return qwen4Mat{}, err
		}
		return qwen4Mat{w: w, s: s, w8: true}, nil
	}
	w, s, err := int4BufAOn(mem.LineDense, d, q4.alias, wm)
	if err != nil {
		return qwen4Mat{}, err
	}
	return qwen4Mat{w: w, s: s, w8: false}, nil
}

func (q4 *qwen4Resident) uploadGatedRes(d *Device, gr *archparts.Qwen4GatedResidualWeights, needInject bool) (qwen4GatedRes, error) {
	if len(gr.HCNorm) != q4.hcDim {
		return qwen4GatedRes{}, fmt.Errorf("hc_norm len %d, want %d", len(gr.HCNorm), q4.hcDim)
	}
	var out qwen4GatedRes
	var err error
	out.hcNorm = NewBufferFloatsOn(mem.LineDense, d, gr.HCNorm)
	if out.mixDown, err = q4.uploadMat(d, &gr.InputMixDown); err != nil {
		return qwen4GatedRes{}, fmt.Errorf("input_mix_down: %w", err)
	}
	if out.mixUp, err = q4.uploadMat(d, &gr.InputMixUp); err != nil {
		return qwen4GatedRes{}, fmt.Errorf("input_mix_up: %w", err)
	}
	if needInject {
		if gr.BlockInject.Rows() != q4.hcCount {
			return qwen4GatedRes{}, fmt.Errorf("block_inject rows %d, want %d", gr.BlockInject.Rows(), q4.hcCount)
		}
		if out.blockInject, err = q4.uploadMat(d, &gr.BlockInject); err != nil {
			return qwen4GatedRes{}, fmt.Errorf("block_inject: %w", err)
		}
		out.hasInject = true
	}
	return out, nil
}

func (q4 *qwen4Resident) uploadFinalMixer(d *Device) error {
	fm, err := q4.uploadGatedRes(d, &q4.head.FinalMixer, false)
	if err != nil {
		return fmt.Errorf("metal qwen4: final HC mixer: %w", err)
	}
	q4.finalMixer = fm
	return nil
}

func (q4 *qwen4Resident) uploadLayerExperts(d *Device, m residentModel, ql *qwen4Layer, experts []archparts.ExpertWeights) error {
	if q4.paged {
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
		ql.pool = newExpertPool(d, q4.slots, nGuW, nGuS, len(dw0), len(ds0), stage)
		if q4.giwFile != nil {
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
				fd := int(q4.giwFile.Fd())
				pool := ql.pool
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
							panic(fmt.Sprintf("metal qwen4 pread %s expert %d: %v", e.what, ei, e.err))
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
	if q4.w8 {
		ql.expGuW, ql.expGuS = int8ConcatOn(mem.LineExperts, d, q4.alias, guMats...)
		ql.expDW, ql.expDS = int8ConcatOn(mem.LineExperts, d, q4.alias, downMats...)
		return nil
	}
	ql.expGuW, ql.expGuS = int4ConcatOn(mem.LineExperts, d, guMats...)
	ql.expDW, ql.expDS = int4ConcatOn(mem.LineExperts, d, downMats...)
	return nil
}

// buildQwen4Layer uploads layer l's Qwen4-MoE weights and allocates its persistent state buffers.
func buildQwen4Layer(d *Device, m residentModel, l int, q4 *qwen4Resident, ctxCap int) (*qwen4Layer, error) {
	w := m.Weights()
	lw := &w.Layers[l]
	hw := q4.head.Layers[l]
	if hw == nil {
		return nil, fmt.Errorf("metal qwen4: layer %d: nil Qwen4LayerWeights", l)
	}
	ql := &qwen4Layer{
		isLinear: q4.isLinear[l],
		pleSlot:  q4.pleSlotOfLayer[l],
		qsaSlot:  q4.qsaSlotOfLayer[l],
	}
	var err error
	if ql.attnHC, err = q4.uploadGatedRes(d, &hw.AttnHC, true); err != nil {
		return nil, fmt.Errorf("metal qwen4: layer %d attn HC: %w", l, err)
	}
	if ql.mlpHC, err = q4.uploadGatedRes(d, &hw.MLPHC, true); err != nil {
		return nil, fmt.Errorf("metal qwen4: layer %d mlp HC: %w", l, err)
	}
	if hw.PLE != nil {
		if ql.pleSlot < 0 {
			return nil, fmt.Errorf("metal qwen4: layer %d: PLE weights present but not in PLELayerIDs", l)
		}
		pl := hw.PLE
		if len(pl.NormKey) != q4.hcDim || len(pl.NormQuery) != q4.hcDim || len(pl.NormConv) != q4.hcDim || len(pl.Conv1D) != q4.hcDim*q4.pleConvK {
			return nil, fmt.Errorf("metal qwen4: layer %d: PLE norm/conv sizes mismatch hcDim=%d k=%d", l, q4.hcDim, q4.pleConvK)
		}
		qp := &qwen4PLE{
			normKey:   NewBufferFloatsOn(mem.LineDense, d, pl.NormKey),
			normQuery: NewBufferFloatsOn(mem.LineDense, d, pl.NormQuery),
			normConv:  NewBufferFloatsOn(mem.LineDense, d, pl.NormConv),
			convW:     NewBufferFloatsOn(mem.LineDense, d, pl.Conv1D),
		}
		if qp.keyProj, err = q4.uploadMat(d, &pl.KeyProj); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d PLE key_proj: %w", l, err)
		}
		if qp.valProj, err = q4.uploadMat(d, &pl.ValueProj); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d PLE val_proj: %w", l, err)
		}
		if q4.pleHistLen > 0 {
			qp.convBuf = NewBufferFloatsOn(mem.LineState, d, make([]float32, q4.pleHistLen*q4.hcDim))
		}
		ql.ple = qp
	}

	if ql.isLinear {
		dl := lw.Delta
		if dl == nil {
			return nil, fmt.Errorf("metal qwen4: layer %d: linear layer missing Delta weights", l)
		}
		if len(dl.InProjB) == 0 || len(dl.InProjA) == 0 || len(dl.ConvW) == 0 || len(dl.DtBias) == 0 || len(dl.NegExpA) == 0 || len(dl.NormW) == 0 {
			return nil, fmt.Errorf("metal qwen4: layer %d: GDN side tables incomplete", l)
		}
		if ql.dnQKV, err = q4.uploadMat(d, &dl.InProjQKV); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d GDN qkv: %w", l, err)
		}
		if ql.dnZ, err = q4.uploadMat(d, &dl.InProjZ); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d GDN z: %w", l, err)
		}
		if ql.dnOut, err = q4.uploadMat(d, &dl.OutProj); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d GDN out: %w", l, err)
		}
		ql.dnInB = NewBufferFloatsOn(mem.LineDense, d, dl.InProjB)
		ql.dnInA = NewBufferFloatsOn(mem.LineDense, d, dl.InProjA)
		ql.dnConvW = NewBufferFloatsOn(mem.LineDense, d, dl.ConvW)
		ql.dnDtBias = NewBufferFloatsOn(mem.LineDense, d, dl.DtBias)
		ql.dnNegExpA = NewBufferFloatsOn(mem.LineDense, d, dl.NegExpA)
		ql.dnNrm = NewBufferFloatsOn(mem.LineDense, d, dl.NormW)
		if q4.dnConvK > 1 {
			ql.dnWin = NewBufferFloatsOn(mem.LineState, d, make([]float32, (q4.dnConvK-1)*q4.dnConvDim))
		}
		ql.dnState = NewBufferFloatsOn(mem.LineState, d, make([]float32, q4.dnStateElems))
	} else {
		qa := lw.QAttn
		idx := hw.Indexer
		if qa == nil || idx == nil {
			return nil, fmt.Errorf("metal qwen4: layer %d: QSA layer missing QAttn or Indexer weights", l)
		}
		if len(qa.QNorm) != q4.hd || len(qa.KNorm) != q4.hd || len(idx.QLayerNorm) != q4.idxHD || len(idx.KLayerNorm) != q4.idxHD {
			return nil, fmt.Errorf("metal qwen4: layer %d: QSA norm lengths mismatch", l)
		}
		if ql.qProj, err = q4.uploadMat(d, &qa.QProj); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d QSA q_proj: %w", l, err)
		}
		if ql.kProj, err = q4.uploadMat(d, &qa.KProj); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d QSA k_proj: %w", l, err)
		}
		if ql.vProj, err = q4.uploadMat(d, &qa.VProj); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d QSA v_proj: %w", l, err)
		}
		if ql.oProj, err = q4.uploadMat(d, &qa.OProj); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d QSA o_proj: %w", l, err)
		}
		if ql.idxQK, err = q4.uploadMat(d, &idx.IndexQKProj); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d QSA index_qk_proj: %w", l, err)
		}
		ql.qNorm = NewBufferFloatsOn(mem.LineDense, d, qa.QNorm)
		ql.kNorm = NewBufferFloatsOn(mem.LineDense, d, qa.KNorm)
		ql.idxQNorm = NewBufferFloatsOn(mem.LineDense, d, idx.QLayerNorm)
		ql.idxK = NewBufferFloatsOn(mem.LineDense, d, idx.KLayerNorm)
		ql.idxTail = NewBufferFloatsOn(mem.LineState, d, make([]float32, q4.idxCR*q4.idxHD))
		maxGroups := max(1, (ctxCap+q4.idxCR-1)/q4.idxCR)
		q4.maxGroups = max(q4.maxGroups, maxGroups)
		ql.idxCompKeys = NewBufferFloatsOn(mem.LineKV, d, make([]float32, maxGroups*q4.idxHD))
		ql.idxPerPos = (q4.idxHD + q4.idxCR - 1) / q4.idxCR
	}

	// Sparse MoE (routed experts + sigmoid-gated shared expert).
	if len(lw.Experts) != q4.nE {
		return nil, fmt.Errorf("metal qwen4: layer %d: %d experts, want %d", l, len(lw.Experts), q4.nE)
	}
	ql.routerW = f32MatOn(mem.LineDense, d, &lw.Router)
	if len(lw.RouterBias) > 0 {
		ql.routerBias = NewBufferFloatsOn(mem.LineDense, d, lw.RouterBias)
	} else {
		ql.routerBias = NewBufferFloatsOn(mem.LineDense, d, make([]float32, q4.nE))
	}
	if err := q4.uploadLayerExperts(d, m, ql, lw.Experts); err != nil {
		return nil, fmt.Errorf("metal qwen4: layer %d experts: %w", l, err)
	}
	if q4.sharedInter > 0 {
		se := &lw.SharedExpert
		if se.Gate.Rows() != q4.sharedInter || se.Down.Cols() != q4.sharedInter {
			return nil, fmt.Errorf("metal qwen4: layer %d: shared expert shape mismatch (sharedInter=%d)", l, q4.sharedInter)
		}
		if q4.w8 {
			ql.shGU = qwen4Mat{w8: true}
			ql.shGU.w, ql.shGU.s = int8ConcatOn(mem.LineDense, d, q4.alias, &se.Gate, &se.Up)
		} else {
			ql.shGU.w, ql.shGU.s = int4ConcatAOn(mem.LineDense, d, q4.alias, &se.Gate, &se.Up)
		}
		if ql.shDown, err = q4.uploadMat(d, &se.Down); err != nil {
			return nil, fmt.Errorf("metal qwen4: layer %d shared down: %w", l, err)
		}
		if lw.SharedGate.Rows() == 0 {
			return nil, fmt.Errorf("metal qwen4: layer %d: Qwen4 gated shared expert missing SharedGate", l)
		}
		ql.shGateW = f32MatOn(mem.LineDense, d, &lw.SharedGate)
		ql.hasShared = true
	}

	return ql, nil
}

func (r *resident) checkQwen4Walk(l int, L *residLayer, st layerStep, ops []program.Op) error {
	if st != stepQwen4 {
		return nil
	}
	if L.q4 == nil || r.q4 == nil {
		return fmt.Errorf("the %v step's layer holds no Qwen4 weights", st)
	}
	if len(ops) != 1 || ops[0].Kind != program.OpQwen4 {
		return fmt.Errorf("the %v step has %d operations, want 1 opQwen4", st, len(ops))
	}
	wantLinear := ops[0].Attn.Window < 0
	if L.q4.isLinear != wantLinear {
		return fmt.Errorf("layer %d isLinear=%v, program says %v", l, L.q4.isLinear, wantLinear)
	}
	return nil
}

// resetQwen4 zeroes every Qwen4 layer's GDN, QSA indexer, and PLE conv state and clears pleTokens.
func (r *resident) resetQwen4() {
	if r.q4 == nil {
		return
	}
	r.q4.pleTokens = r.q4.pleTokens[:0]
	for i := range r.layers {
		ql := r.layers[i].q4
		if ql == nil {
			continue
		}
		if ql.isLinear {
			if ql.dnWin != (Buffer{}) {
				clear(ql.dnWin.Floats())
			}
			clear(ql.dnState.Floats())
		} else {
			clear(ql.idxTail.Floats())
			clear(ql.idxCompKeys.Floats())
			ql.idxTailLen = 0
			ql.idxCompCount = 0
		}
		if ql.ple != nil && ql.ple.convBuf != (Buffer{}) {
			clear(ql.ple.convBuf.Floats())
			ql.pleConvPos = 0
		}
	}
}

// truncateQwen4 trims per-sequence PLE token history to pos, resetting all Qwen4 state when pos <= 0.
func (r *resident) truncateQwen4(pos int) {
	if r.q4 == nil {
		return
	}
	if pos <= 0 {
		r.resetQwen4()
		return
	}
	if pos < len(r.q4.pleTokens) {
		r.q4.pleTokens = r.q4.pleTokens[:pos]
	}
}

// qwen4PrepareEmb copies emb[:H] into r.x and, when PLE layers are present, gathers the per-sequence
// PLE n-gram embeddings from the token-ID trailer in emb[H] directly into q4.pleIn.
func (r *resident) qwen4PrepareEmb(emb []float32, pos int) error {
	q4 := r.q4
	copy(r.x.Floats()[:r.H], emb[:r.H])
	if q4.pleEmbTotal == 0 {
		return nil
	}
	if pos == 0 && len(q4.pleTokens) > 0 {
		r.resetQwen4()
	}
	if pos != len(q4.pleTokens) {
		return fmt.Errorf("metal qwen4: PLE token history len %d != pos %d", len(q4.pleTokens), pos)
	}
	tokID := int(math.Float32bits(emb[r.H]))
	q4.pleTokens = append(q4.pleTokens, tokID)
	if err := qwen4.GatherPLEForTokens(q4.pleTokens, q4.head, q4.p, q4.pleIn.Floats()[:q4.pleEmbTotal]); err != nil {
		q4.pleTokens = q4.pleTokens[:pos]
		return fmt.Errorf("metal qwen4: PLE gather at pos %d (token %d): %w", pos, tokID, err)
	}
	return nil
}

// qwen4FillRoPE computes float64 cos/sin tables for ropePos and blockStart into q4.ropeCosSin.
func (r *resident) qwen4FillRoPE(pos, ropePos int) {
	q4 := r.q4
	half := q4.ropeHalf
	if half == 0 {
		return
	}
	buf := q4.ropeCosSin.Floats()[:4*half]
	blockStart := (pos / q4.idxCR) * q4.idxCR
	for i, f := range q4.invFreq64 {
		ang := float64(ropePos) * f
		buf[i] = float32(math.Cos(ang))
		buf[half+i] = float32(math.Sin(ang))
		angB := float64(blockStart) * f
		buf[2*half+i] = float32(math.Cos(angB))
		buf[3*half+i] = float32(math.Sin(angB))
	}
}

func (r *resident) q4Proj(e *Encoder, rows, K int, mat qwen4Mat, aq, aSc, out, uK Buffer) {
	q4 := r.q4
	if mat.w8 {
		if rows%8 == 0 && 2*K <= r.d.MaxThreadgroupMemoryLength() {
			e.DispatchTG(q4.pProjW8SA, rows*32, 256, 2*K, mat.w, mat.s, aq, aSc, out, uK)
			return
		}
		e.Dispatch(q4.pProjW8Coal, rows*32, 32, mat.w, mat.s, aq, aSc, out, uK)
		return
	}
	if rows%8 == 0 && 2*K <= r.d.MaxThreadgroupMemoryLength() {
		e.DispatchTG(q4.pProjW4SA, rows*32, 256, 2*K, mat.w, mat.s, aq, aSc, out, uK)
		return
	}
	e.Dispatch(q4.pProjW4Coal, rows*32, 32, mat.w, mat.s, aq, aSc, out, uK)
}

func (r *resident) encodeQwen4GatedRes(e *Encoder, gr *qwen4GatedRes, dstMixed Buffer, withInject bool) {
	q4 := r.q4
	e.Dispatch(q4.pGroupedRMSNorm, q4.hcCount*256, 256, q4.hyper, gr.hcNorm, q4.hcNorm, q4.uHCCount, r.uH, r.uEps)
	e.Dispatch(r.pQv, 256, 256, q4.hcNorm, q4.hcNormQ, q4.hcNormSc, q4.uHCDim)
	r.q4Proj(e, q4.hcLowrank, q4.hcDim, gr.mixDown, q4.hcNormQ, q4.hcNormSc, q4.hcDown, q4.uHCDim)
	e.Dispatch(q4.pHCSiLUScale, q4.hcLowrank, 256, q4.hcDown, q4.uHCLowrank, q4.uInvHC)
	e.Dispatch(r.pQv, 256, 256, q4.hcDown, q4.hcDownQ, q4.hcDownSc, q4.uHCLowrank)
	r.q4Proj(e, q4.hcDim, q4.hcLowrank, gr.mixUp, q4.hcDownQ, q4.hcDownSc, q4.hcUp, q4.uHCLowrank)
	e.Dispatch(q4.pHCMixCombine, r.H, 256, q4.hcUp, q4.hcNorm, dstMixed, q4.uHCCount, r.uH, q4.uInvHC)
	if withInject {
		r.q4Proj(e, q4.hcCount, q4.hcDim, gr.blockInject, q4.hcNormQ, q4.hcNormSc, q4.hcInj, q4.uHCDim)
		e.Dispatch(q4.pHCInjectGate, q4.hcCount, 32, q4.hcInj, q4.uHCCount, q4.uInvHC)
	}
}

func (r *resident) encodeQwen4PLE(e *Encoder, ql *qwen4Layer) {
	q4 := r.q4
	if q4.plantDefect&qwen4PlantSkipPLE != 0 {
		return
	}
	pl := ql.ple
	pleSrc := q4.pleIn.At(ql.pleSlot * q4.pleDim * 4)
	e.Dispatch(r.pQv, 256, 256, pleSrc, q4.pleEmbQ, q4.pleEmbSc, q4.uPLEDim)
	r.q4Proj(e, q4.hcDim, q4.pleDim, pl.keyProj, q4.pleEmbQ, q4.pleEmbSc, q4.pleKey, q4.uPLEDim)
	e.Dispatch(q4.pGroupedRMSNorm, q4.hcCount*256, 256, q4.pleKey, pl.normKey, q4.pleKey, q4.uHCCount, r.uH, r.uEps)
	r.q4Proj(e, r.H, q4.pleDim, pl.valProj, q4.pleEmbQ, q4.pleEmbSc, q4.pleVal, q4.uPLEDim)
	e.Dispatch(q4.pGroupedRMSNorm, q4.hcCount*256, 256, q4.hyper, pl.normQuery, q4.pleQuery, q4.uHCCount, r.uH, r.uEps)
	e.Dispatch(q4.pPLEGate, q4.hcCount*256, 256, q4.pleKey, q4.pleQuery, q4.pleVal, q4.pleGated, q4.uHCCount, r.uH, q4.uInvSqrtH)
	e.Dispatch(q4.pGroupedRMSNorm, q4.hcCount*256, 256, q4.pleGated, pl.normConv, q4.pleGNorm, q4.uHCCount, r.uH, r.uEps)

	convBuf := q4.dummyF32
	if pl.convBuf != (Buffer{}) {
		convBuf = pl.convBuf
	}
	uPos := q4.uPleConvPos[ql.pleSlot]
	uPos.SetU32(uint32(ql.pleConvPos))
	e.Dispatch(q4.pPLEDilConvAdd, q4.hcDim, 256, q4.hyper, q4.pleGated, q4.pleGNorm, pl.convW, convBuf,
		q4.uHCDim, q4.uPLEConvK, q4.uNgramSize, q4.uPLEHistLen, uPos)
	if q4.pleHistLen > 0 {
		ql.pleConvPos++
	}
}

func (r *resident) encodeQwen4GDN(e *Encoder, ql *qwen4Layer) {
	q4 := r.q4
	e.Dispatch(r.pQv, 256, 256, q4.mixed, r.aq, r.aSc, r.uH)
	r.q4Proj(e, q4.dnConvDim, r.H, ql.dnQKV, r.aq, r.aSc, q4.dnMixed, r.uH)
	r.q4Proj(e, q4.dnValDim, r.H, ql.dnZ, r.aq, r.aSc, q4.dnZOut, r.uH)
	e.Dispatch(q4.pRouterF32, q4.dnNV*32, 32, ql.dnInB, q4.mixed, q4.dnBt, r.uH)
	e.Dispatch(q4.pRouterF32, q4.dnNV*32, 32, ql.dnInA, q4.mixed, q4.dnAt, r.uH)
	winBuf := q4.dummyF32
	if ql.dnWin != (Buffer{}) {
		winBuf = ql.dnWin
	}
	e.Dispatch(q4.pDnConv, q4.dnConvDim, 256, q4.dnMixed, ql.dnConvW, winBuf, q4.dnConvOut, q4.uDnConvDim, q4.uDnK)
	e.Dispatch(q4.pDnGates, q4.dnNV, 64, q4.dnBt, q4.dnAt, ql.dnDtBias, ql.dnNegExpA, q4.dnHeadP, q4.uDnNv, q4.uDnBetaScale)
	e.Dispatch(q4.pDnNorm, q4.dnNK*tgReduceAttn, tgReduceAttn, q4.dnConvOut, q4.dnQn, q4.dnKn,
		q4.uDnNk, q4.uDnHk, q4.uDnKeyDim, q4.uDnQScale)
	e.Dispatch(q4.pDnRule, q4.dnValDim, 128, q4.dnQn, q4.dnKn, q4.dnConvOut, q4.dnHeadP, ql.dnState, q4.dnCore,
		q4.uDnNv, q4.uDnHk, q4.uDnHv, q4.uDnRep, q4.uDnVBase)
	e.Dispatch(q4.pDeltaGNorm, q4.dnNV*tgReduceAttn, tgReduceAttn, q4.dnCore, q4.dnZOut, ql.dnNrm, q4.dnGated,
		q4.uDnNv, q4.uDnHv, r.uEps, q4.uUseSigmoid)
	e.Dispatch(r.pQv, 256, 256, q4.dnGated, q4.dnGq, q4.dnGSc, q4.uDnValueDim)
	r.q4Proj(e, r.H, q4.dnValDim, ql.dnOut, q4.dnGq, q4.dnGSc, q4.subOut, q4.uDnValueDim)
}

func (r *resident) encodeQwen4QSA(e **Encoder, l, pos int, ql *qwen4Layer) error {
	q4 := r.q4
	qs := ql.qsaSlot
	qBuf := q4.qsaQKV
	kBuf := q4.qsaQKV.At(q4.qDim * 4)
	vBuf := q4.qsaQKV.At((q4.qDim + q4.kvDim) * 4)

	(*e).Dispatch(r.pQv, 256, 256, q4.mixed, r.aq, r.aSc, r.uH)
	r.q4Proj(*e, 2*q4.qDim, r.H, ql.qProj, r.aq, r.aSc, q4.qsaQG, r.uH)
	(*e).Dispatch(q4.pDnQSplit, q4.qDim, 256, q4.qsaQG, qBuf, q4.qsaGate, q4.uQDim, q4.uHD)
	r.q4Proj(*e, q4.kvDim, r.H, ql.kProj, r.aq, r.aSc, kBuf, r.uH)
	r.q4Proj(*e, q4.kvDim, r.H, ql.vProj, r.aq, r.aSc, vBuf, r.uH)

	// Per-head (1+w) QK-norm before partial RoPE.
	(*e).Dispatch(r.pQKNorm, (q4.nH+q4.nKV)*tgReduceAttn, tgReduceAttn,
		q4.qsaQKV, ql.qNorm, ql.kNorm, r.uNH, q4.uNKV, q4.uHD, q4.uQDim, r.uEps, q4.uOne)

	// Partial NeoX RoPE using host-precomputed float64 cos/sin, then paged KV store.
	cosPos := q4.ropeCosSin
	sinPos := q4.ropeCosSin.At(q4.ropeHalf * 4)
	cosBlk := q4.ropeCosSin.At(2 * q4.ropeHalf * 4)
	sinBlk := q4.ropeCosSin.At(3 * q4.ropeHalf * 4)
	(*e).Dispatch(q4.pQSARope, (q4.nH+q4.nKV)*128, 128,
		qBuf, kBuf, cosPos, sinPos, r.uNH, q4.uNKV, q4.uHD, q4.uRopeHalf)
	kt := r.kvKT(l)
	if r.kvI8 {
		(*e).Dispatch(r.pKvI8, q4.nKV, q4.nKV, kBuf, vBuf, r.kc[l], r.vc[l], r.ks[l], r.vs[l], q4.uNKV, q4.uHD, r.uPos, kt)
	} else {
		(*e).Dispatch(r.pKv, q4.kvDim, 256, kBuf, vBuf, r.kc[l], r.vc[l], q4.uKVDim, r.uPos, kt)
	}

	// QSA indexer projection, norm, RoPE, and block compression.
	r.q4Proj(*e, (q4.idxNH+q4.idxKVH)*q4.idxHD, r.H, ql.idxQK, r.aq, r.aSc, q4.idxQK, r.uH)
	iq := q4.idxQK
	ikRaw := q4.idxQK.At(q4.idxNH * q4.idxHD * 4)
	(*e).Dispatch(q4.pQSAIQNormRope, q4.idxNH*128, 128,
		iq, ql.idxQNorm, cosPos, sinPos, q4.uIdxNH, q4.uIdxHD, q4.uRopeHalf, r.uEps)

	tailIdx := ql.idxTailLen
	doCompress := uint32(0)
	if tailIdx+1 == q4.idxCR {
		doCompress = 1
	}
	q4.uQSATailIdx[qs].SetU32(uint32(tailIdx))
	q4.uQSADoCompress[qs].SetU32(doCompress)
	q4.uQSABlockIdxOut[qs].SetU32(uint32(ql.idxCompCount))
	(*e).Dispatch(q4.pQSAIKCompress, 128, 128,
		ikRaw, ql.idxTail, ql.idxCompKeys, ql.idxK, cosBlk, sinBlk,
		q4.uIdxHD, q4.uRopeHalf, q4.uIdxCR, q4.uQSATailIdx[qs], q4.uQSADoCompress[qs], q4.uQSABlockIdxOut[qs], r.uEps)

	ql.idxTailLen++
	if ql.idxTailLen == q4.idxCR {
		ql.idxCompCount++
		ql.idxTailLen = 0
	}

	// Block selection: attend 0..pos when nGroups <= idxGroupBudget; otherwise score groups on GPU,
	// commit/wait to read scores from unified memory, run host-side stable sort matching CPU/CUDA,
	// and write selPos for sparse attention in a fresh command buffer.
	nGroups := ql.idxCompCount
	nSel := pos + 1
	useSel := uint32(0)
	if nGroups > q4.idxGroupBudget {
		q4.uQSANGroups[qs].SetU32(uint32(nGroups))
		(*e).Dispatch(q4.pQSAScoreGroups, nGroups, 256,
			iq, ql.idxCompKeys, q4.scores, q4.uQSANGroups[qs], q4.uIdxNH, q4.uIdxHD, q4.uInvSqrtIdx)
		(*e).End()
		if err := (*e).Err(); err != nil {
			return err
		}
		scores := q4.scores.Floats()[:nGroups]
		sg := q4.scoredScratch[:nGroups]
		for g := range nGroups {
			sg[g] = qwen4ScoredGroup{g: g, score: scores[g]}
		}
		if q4.plantDefect&qwen4PlantSkipQSA != 0 {
			// Planted defect: reverse score order so lowest-scoring blocks are chosen instead of highest.
			sort.SliceStable(sg, func(i, j int) bool {
				return sg[i].score < sg[j].score
			})
		} else {
			sort.SliceStable(sg, func(i, j int) bool {
				return sg[i].score > sg[j].score
			})
		}
		if q4.plantDefect&qwen4PlantSwapBoundary != 0 {
			b := q4.idxGroupBudget
			sg[b-1], sg[b] = sg[b], sg[b-1]
		}
		nSel = 0
		for i := range q4.idxGroupBudget {
			base := sg[i].g * q4.idxCR
			for t := range q4.idxCR {
				q4.selPosHost[nSel] = uint32(base + t)
				nSel++
			}
		}
		for tp := nGroups * q4.idxCR; tp <= pos; tp++ {
			q4.selPosHost[nSel] = uint32(tp)
			nSel++
		}
		slices.Sort(q4.selPosHost[:nSel])
		copy(q4.selPos.U32s()[:nSel], q4.selPosHost[:nSel])
		useSel = 1
		*e = r.q.Begin()
	}

	q4.uQSANSel[qs].SetU32(uint32(nSel))
	q4.uQSAUseSel[qs].SetU32(useSel)
	ktRead := r.kvKTRead(l)
	switch {
	case r.kvI8:
		(*e).Dispatch(q4.pQSAAttendSparseI8, q4.nH*128, 128,
			qBuf, r.kc[l], r.vc[l], r.ks[l], r.vs[l], ktRead, q4.selPos, q4.qsaGate, q4.qsaCtx,
			r.uNH, q4.uNKV, q4.uHD, q4.uQSANSel[qs], q4.uQSAUseSel[qs], r.uScale)
	case r.kvF32:
		(*e).Dispatch(q4.pQSAAttendSparseF32, q4.nH*128, 128,
			qBuf, r.kc[l], r.vc[l], ktRead, q4.selPos, q4.qsaGate, q4.qsaCtx,
			r.uNH, q4.uNKV, q4.uHD, q4.uQSANSel[qs], q4.uQSAUseSel[qs], r.uScale)
	default:
		(*e).Dispatch(q4.pQSAAttendSparse, q4.nH*128, 128,
			qBuf, r.kc[l], r.vc[l], ktRead, q4.selPos, q4.qsaGate, q4.qsaCtx,
			r.uNH, q4.uNKV, q4.uHD, q4.uQSANSel[qs], q4.uQSAUseSel[qs], r.uScale)
	}
	(*e).Dispatch(r.pQv, 256, 256, q4.qsaCtx, q4.qsaCtxQ, q4.qsaCtxSc, q4.uQDim)
	r.q4Proj(*e, r.H, q4.qDim, ql.oProj, q4.qsaCtxQ, q4.qsaCtxSc, q4.subOut, q4.uQDim)
	return nil
}

func (r *resident) encodeQwen4MoEExperts(e *Encoder, ql *qwen4Layer, guW, guS, dW, dS, wgtIdx Buffer) {
	q4 := r.q4
	e.Dispatch(q4.pZero, r.H, 256, q4.subOut)
	for j := range q4.topK {
		e.DispatchTG(q4.pGU, rowsGrid(2*q4.moeInter, q4.guR), 256, r.H*2, guW, guS,
			r.mq, r.mSc, q4.moeGU, r.uH, wgtIdx, q4.uSlot[j], q4.uMoeGU)
		e.Dispatch(r.pSw, 256, 256, q4.moeGU, q4.moeGU.At(q4.moeInter*4), q4.moeQ, q4.moeSc, q4.uMoeInter, q4.uActSiLU)
		e.DispatchTG(q4.pDownWacc, rowsGrid(r.H, q4.downR), 256, q4.moeInter*2, dW, dS,
			q4.moeQ, q4.moeSc, q4.subOut, q4.uMoeInter, wgtIdx, q4.rWgt, q4.uSlot[j], r.uH)
	}
	if ql.hasShared {
		r.q4Proj(e, 2*q4.sharedInter, r.H, ql.shGU, r.mq, r.mSc, q4.moeGU, r.uH)
		e.Dispatch(r.pSw, 256, 256, q4.moeGU, q4.moeGU.At(q4.sharedInter*4), q4.moeQ, q4.moeSc, q4.uSharedInter, q4.uActSiLU)
		r.q4Proj(e, r.H, q4.sharedInter, ql.shDown, q4.moeQ, q4.moeSc, q4.shDown, q4.uSharedInter)
		e.Dispatch(q4.pRouterF32, 32, 32, ql.shGateW, q4.mixed, q4.shGl, r.uH)
		e.Dispatch(q4.pSharedGate, r.H, 256, q4.subOut, q4.shDown, q4.shGl)
	}
}

func (r *resident) encodeQwen4MoE(e **Encoder, ql *qwen4Layer) error {
	q4 := r.q4
	(*e).Dispatch(r.pQv, 256, 256, q4.mixed, r.mq, r.mSc, r.uH)
	(*e).Dispatch(q4.pRouterF32, q4.nE*32, 32, ql.routerW, q4.mixed, q4.rLogits, r.uH)
	(*e).Dispatch(q4.pRoute, 32, 32, q4.rLogits, ql.routerBias, q4.rIdx, q4.rWgt,
		q4.uNE, q4.uTopK, q4.uZero, q4.uNormTopK, q4.uMoeScale, q4.uOne, q4.uOne)

	if ql.pool == nil {
		r.encodeQwen4MoEExperts(*e, ql, ql.expGuW, ql.expGuS, ql.expDW, ql.expDS, q4.rIdx)
		return nil
	}

	// Paged MoE: finish phase 1, read routed expert IDs, stage misses into the LRU slot pool,
	// and resume phase 2 in a fresh command buffer with the pinned residency set attached.
	(*e).End()
	if err := (*e).Err(); err != nil {
		return err
	}
	ids := q4.rIdx.U32s()[:q4.topK]
	experts := make([]int, q4.topK)
	for j := range q4.topK {
		experts[j] = int(ids[j])
	}
	pool := ql.pool
	claim := pool.claimBatch(experts)
	su := q4.slotIdx.U32s()
	for j, s := range claim.Slots {
		su[j] = uint32(expertPoolSlotForTest(s, len(pool.slotExpert)))
	}
	t0 := time.Now()
	pool.stageClaimed(claim)
	r.prof.stageWallNanos += time.Since(t0).Nanoseconds()

	*e = r.q.Begin()
	if r.residency != (ResidencySet{}) {
		(*e).UseResidencySet(r.residency)
	}
	r.encodeQwen4MoEExperts(*e, ql, pool.guW, pool.guS, pool.dW, pool.dS, q4.slotIdx)
	return nil
}

// forwardQwen4 executes one complete Qwen4-MoE forward pass on Metal for embedding row emb at
// position (pos, ropePos). When noHead is true and runFinal is false (ForwardNoLogits), the
// FinalMixer and LM head are skipped; when noHead is true and runFinal is true (HiddenLast /
// ResidualAll), FinalMixer runs into r.x and quantizes into r.aq/r.aSc without the LM head.
func (r *resident) forwardQwen4(emb []float32, pos, ropePos int, noHead, runFinal bool) ([]float32, error) {
	if err := r.qwen4PrepareEmb(emb, pos); err != nil {
		return nil, err
	}
	r.qwen4FillRoPE(pos, ropePos)
	r.setPos(pos, ropePos)

	q4 := r.q4
	e := r.q.Begin()
	e.Dispatch(q4.pRepStreams, q4.hcDim, 256, r.x, q4.hyper, q4.uHCCount, r.uH)

	for l := range r.nL {
		ql := r.layers[l].q4
		if ql.ple != nil {
			r.encodeQwen4PLE(e, ql)
		}
		// 1. Attention / GDN sub-block with gated residual.
		r.encodeQwen4GatedRes(e, &ql.attnHC, q4.mixed, true)
		if ql.isLinear {
			r.encodeQwen4GDN(e, ql)
		} else {
			if err := r.encodeQwen4QSA(&e, l, pos, ql); err != nil {
				return nil, err
			}
		}
		if q4.plantDefect&qwen4PlantSkipHC == 0 {
			e.Dispatch(q4.pInjectResidual, q4.hcDim, 256, q4.hyper, q4.subOut, q4.hcInj, q4.uHCCount, r.uH)
		}
		// 2. SparseMoE sub-block with gated residual.
		r.encodeQwen4GatedRes(e, &ql.mlpHC, q4.mixed, true)
		if err := r.encodeQwen4MoE(&e, ql); err != nil {
			return nil, err
		}
		if q4.plantDefect&qwen4PlantSkipHC == 0 {
			e.Dispatch(q4.pInjectResidual, q4.hcDim, 256, q4.hyper, q4.subOut, q4.hcInj, q4.uHCCount, r.uH)
		}
	}

	if !noHead || runFinal {
		r.encodeQwen4GatedRes(e, &q4.finalMixer, r.x, false)
		e.Dispatch(r.pQv, 256, 256, r.x, r.aq, r.aSc, r.uH)
	}
	if !noHead {
		e.Dispatch(r.pGemvW8, r.V*32, 32, r.aq, r.aSc, r.lmW, r.lmS, r.logits, r.uH)
	}
	e.End()
	if err := e.Err(); err != nil {
		return nil, err
	}
	r.gpuStart, r.gpuEnd, r.kernStart, r.kernEnd = e.GPUStart(), e.GPUEnd(), e.KernStart(), e.KernEnd()
	if noHead {
		return nil, nil
	}
	r.finalizeLogits()
	return r.logitsHost, nil
}
