//go:build cuda

package cuda

import (
	"fmt"
	"math"
	"slices"
	"sort"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
	"github.com/townsendmerino/goinfer/internal/runtime/qwen4"
)

// qwen4Params holds the model-level Qwen4-MoE geometry resolved during admit.
type qwen4Params struct {
	head                             *archparts.Qwen4HeadWeights
	archQ4                           *archparts.Qwen4Params
	hcCount, hcLowrank, hcDim        int
	pleDim, pleConvK, ngramSize      int
	pleHistLen, pleEmbTotal          int
	pleSlotOfLayer                   []int // -1 if layer has no PLE, else 0..len(PLELayerIDs)-1
	idxNH, idxKVH, idxHD             int
	idxBudget, idxCR, idxGroupBudget int
	outputGateSigmoid                bool
	isLinear                         []bool
	nH, nKV, hd, qDim, kvDim         int
	nE, topK, moeInter, sharedInter  int
	invFreq64                        []float64
	ropeHalf                         int
	invHC, invSqrtH, invSqrtIdx      float32
}

type hostQwen4GatedRes struct {
	hcNorm      []float32
	mixDown     hostW
	mixUp       hostW
	blockInject hostW
	hasInject   bool
}

type hostQwen4PLE struct {
	keyProj, valProj             hostW
	normKey, normQuery, normConv []float32
	convW                        []float32
}

// hostQwen4Layer holds one Qwen4-MoE layer's planned dense weights and f32 tables.
// Every hostW and []float32 stored here is walked by walkWeightBuffers and uploaded inside
// the weight arena by uploadQwen4Layer, so packedAllocSlack and weightArena match byte-for-byte.
type hostQwen4Layer struct {
	isLinear bool
	pleSlot  int
	attnHC   hostQwen4GatedRes
	mlpHC    hostQwen4GatedRes
	ple      *hostQwen4PLE

	// GDN (linear_attention) weights.
	dnQKV, dnZ, dnOut                   hostW
	dnInB, dnInA                        []float32
	dnConvW, dnDtBias, dnNegExpA, dnNrm []float32

	// QSA (indexed_attention) weights.
	q, k, v, o     hostW
	qNorm, kNorm   []float32
	idxQK          hostW
	idxQNorm, idxK []float32

	// FinalMixer is attached to the last layer's hostQwen4Layer so walkWeightBuffers counts it in the arena.
	finalMixer *hostQwen4GatedRes
}

type qwen4GatedRes struct {
	hcNorm      Buffer
	mixDown     cudaWQ
	mixUp       cudaWQ
	blockInject cudaWQ
	hasInject   bool
}

type qwen4PLE struct {
	keyProj, valProj             cudaWQ
	normKey, normQuery, normConv Buffer
	convW                        Buffer
	convBuf                      Buffer // [pleHistLen * hcDim] on mem.LineState
}

type qwen4Layer struct {
	isLinear bool
	pleSlot  int
	attnHC   qwen4GatedRes
	mlpHC    qwen4GatedRes
	ple      *qwen4PLE

	// GDN weights + persistent state (mem.LineState).
	dnQKV, dnZ, dnOut                   cudaWQ
	dnInB, dnInA                        Buffer
	dnConvW, dnDtBias, dnNegExpA, dnNrm Buffer
	dnWin, dnState                      Buffer

	// QSA indexer weights + persistent state (mem.LineState). Q/K/V/O/qNorm/kNorm live on cudaLayer.
	idxQK          cudaWQ
	idxQNorm, idxK Buffer
	idxTail        Buffer // [idxCR * idxHD]
	idxCompKeys    Buffer // [maxGroups * idxHD] on mem.LineKV
	idxPerPos      int    // ceil(idxHD / idxCR): declared PerPosition width for kvCheckDeclared
	idxTailLen     int
	idxCompCount   int

	pleConvPos int
}

type qwen4ScoredGroup struct {
	g     int
	score float32
}

// qwen4Resident holds model-level Qwen4-MoE pipelines, FinalMixer, and per-token scratch on cudaResident.
type qwen4Resident struct {
	pRepStreams      Pipeline
	pGroupedRMSNorm  Pipeline
	pHCSiLUScale     Pipeline
	pHCMixCombine    Pipeline
	pHCInjectGate    Pipeline
	pInjectResidual  Pipeline
	pDeltaGNorm      Pipeline
	pQSARopeKVStore  Pipeline
	pQSAIQNormRope   Pipeline
	pQSAIKCompress   Pipeline
	pQSAScoreGroups  Pipeline
	pQSAAttendSparse Pipeline
	pPLEGate         Pipeline
	pPLEDilConvAdd   Pipeline
	pW8MoE           Pipeline
	pW8MoEWacc       Pipeline

	params     *qwen4Params
	finalMixer qwen4GatedRes
	maxGroups  int

	// Per-token scratch (mem.LineScratch).
	hyper, hcNorm, hcDown, hcUp, hcInj Buffer
	hcNormQ, hcNormSc                  Buffer
	hcDownQ, hcDownSc                  Buffer
	mixed, subOut                      Buffer
	ropeCosSin                         Buffer // [4 * ropeHalf]: cos(ropePos), sin(ropePos), cos(blockStart), sin(blockStart)
	idxQK                              Buffer // [(idxNH + idxKVH) * idxHD]
	scores                             Buffer // [maxGroups]
	selPos                             Buffer // [maxSel] int32
	pleEmbQ, pleEmbSc                  Buffer
	pleKey, pleVal, pleQuery           Buffer
	pleGated, pleGNorm                 Buffer

	ropeHost      []float32
	scoresHost    []float32
	selPosHost    []int32
	scoredScratch []qwen4ScoredGroup
	pleTokens     []int     // per-sequence token history for host-side PLE n-gram hashing
	embHost       []float32 // [hidden + pleEmbTotal] assembled per token before uploading into r.x
}

// buildQwen4Params validates a Qwen4-MoE model against CUDA's kernels and returns its resolved parameters,
// or nil for any other family.
func buildQwen4Params(m residentModel, capE int) (*qwen4Params, error) {
	bv := m.BackendView()
	w := bv.Weights()
	a := w.Arch
	if a.Qwen4 == nil {
		return nil, nil
	}
	p := a.Qwen4
	head := a.Qwen4Head
	if head == nil || len(head.Layers) != a.NumLayers {
		return nil, fmt.Errorf("cuda qwen4: missing Qwen4Head weights")
	}
	if a.Qwen35 == nil {
		return nil, fmt.Errorf("cuda qwen4: missing Gated-DeltaNet parameters")
	}
	mo, isMoE := bv.MoE()
	if !isMoE || mo.NumExperts <= 0 || mo.TopK <= 0 {
		return nil, fmt.Errorf("cuda qwen4: model has no MoE config")
	}
	dims := bv.Dims()
	H, nH, nKV, hd := dims.Hidden, dims.Heads, dims.KVHeads, dims.HeadDim
	if mo.NumExperts > capE {
		return nil, fmt.Errorf("cuda qwen4: nE=%d exceeds moe_route cap %d", mo.NumExperts, capE)
	}
	if H%32 != 0 || mo.IntermediateDim%32 != 0 {
		return nil, fmt.Errorf("cuda qwen4: hidden (%d) and moeInter (%d) must be multiples of 32", H, mo.IntermediateDim)
	}
	if mo.SharedIntermediateDim > 0 && mo.SharedIntermediateDim%32 != 0 {
		return nil, fmt.Errorf("cuda qwen4: sharedInter (%d) must be a multiple of 32", mo.SharedIntermediateDim)
	}
	if p.HCCount <= 0 || p.HCCount > 32 || p.HCLowrank <= 0 || p.HCLowrank%4 != 0 {
		return nil, fmt.Errorf("cuda qwen4: invalid HC geometry count=%d (must be 1..32) lowrank=%d", p.HCCount, p.HCLowrank)
	}
	if hd <= 0 || hd > 512 || nKV <= 0 || nH%nKV != 0 {
		return nil, fmt.Errorf("cuda qwen4: invalid attention geometry nH=%d nKV=%d hd=%d", nH, nKV, hd)
	}
	if p.IndexerKVHeads != 1 || p.IndexerNHeads <= 0 || p.IndexerHeadDim <= 0 || p.IndexerHeadDim > 256 {
		return nil, fmt.Errorf("cuda qwen4: invalid QSA indexer geometry nH=%d nKV=%d hd=%d", p.IndexerNHeads, p.IndexerKVHeads, p.IndexerHeadDim)
	}
	if p.IndexerCompressRatio <= 0 || p.IndexerBudget <= 0 || p.IndexerBudget%p.IndexerCompressRatio != 0 {
		return nil, fmt.Errorf("cuda qwen4: invalid QSA budget=%d compress_ratio=%d", p.IndexerBudget, p.IndexerCompressRatio)
	}
	if m.KVDeliveredFor("cuda") == mem.KVI8 {
		return nil, fmt.Errorf("cuda qwen4: int8 KV is not built for Qwen4-MoE")
	}

	pleEmbTotal := len(p.PLELayerIDs) * p.PLEEmbedDim
	wantEmb := H
	if pleEmbTotal > 0 {
		wantEmb = H + 1
	}
	if bv.EmbedLen() != wantEmb {
		return nil, fmt.Errorf("cuda qwen4: resident embedding row is %d floats, want %d", bv.EmbedLen(), wantEmb)
	}
	if pleEmbTotal > 0 && p.PLEEmbedDim%4 != 0 {
		return nil, fmt.Errorf("cuda qwen4: PLE embed dim %d must be a multiple of 4", p.PLEEmbedDim)
	}

	isLinear := make([]bool, a.NumLayers)
	pleSlot := make([]int, a.NumLayers)
	firstQSA := -1
	for l := range a.NumLayers {
		isLinear[l] = a.IsLinearLayer(l)
		if !isLinear[l] && firstQSA < 0 {
			firstQSA = l
		}
		pleSlot[l] = p.PLEIndexOf(l)
	}
	if firstQSA < 0 {
		return nil, fmt.Errorf("cuda qwen4: model has no indexed_attention (QSA) layer")
	}
	invFreq64 := a.RoPEInvFreq(firstQSA)
	half := len(invFreq64)
	if 2*half > hd || 2*half > p.IndexerHeadDim {
		return nil, fmt.Errorf("cuda qwen4: rotary dim %d exceeds head_dim %d or indexer_head_dim %d", 2*half, hd, p.IndexerHeadDim)
	}
	pleHistLen := 0
	if p.PLEConvKernelSize > 1 {
		pleHistLen = (p.PLEConvKernelSize - 1) * p.NgramSize
	}

	return &qwen4Params{
		head: head, archQ4: p,
		hcCount: p.HCCount, hcLowrank: p.HCLowrank, hcDim: p.HCCount * H,
		pleDim: p.PLEEmbedDim, pleConvK: p.PLEConvKernelSize, ngramSize: p.NgramSize,
		pleHistLen: pleHistLen, pleEmbTotal: pleEmbTotal, pleSlotOfLayer: pleSlot,
		idxNH: p.IndexerNHeads, idxKVH: p.IndexerKVHeads, idxHD: p.IndexerHeadDim,
		idxBudget: p.IndexerBudget, idxCR: p.IndexerCompressRatio,
		idxGroupBudget:    p.IndexerBudget / p.IndexerCompressRatio,
		outputGateSigmoid: p.OutputGateSigmoid,
		isLinear:          isLinear,
		nH:                nH, nKV: nKV, hd: hd, qDim: nH * hd, kvDim: nKV * hd,
		nE: mo.NumExperts, topK: mo.TopK, moeInter: mo.IntermediateDim, sharedInter: mo.SharedIntermediateDim,
		invFreq64:  invFreq64,
		ropeHalf:   half,
		invHC:      float32(1.0 / float64(p.HCCount)),
		invSqrtH:   float32(1.0 / math.Sqrt(float64(H))),
		invSqrtIdx: float32(1.0 / math.Sqrt(float64(p.IndexerHeadDim))),
	}, nil
}

// planQwen4Weight plans one Qwen4 dense projection. A narrow int4 weight whose K is not a multiple of 32
// (such as qwen4-moe-tiny's InputMixUp with HCLowrank=16) is widened to per-row int8 so standard gemvW8
// serves it without a dedicated narrow int4 kernel; real Qwen4-35B-A3B has HCLowrank=256 and stays native int4.
func (s *buildState) planQwen4Weight(w *linalg.WeightMat) (hostW, error) {
	if w.Kind() == "int4" && w.Cols()%32 != 0 {
		N, K := w.Rows(), w.Cols()
		if K%4 != 0 {
			return hostW{}, fmt.Errorf("cuda qwen4: narrow int4 K=%d not a multiple of 4", K)
		}
		f32 := make([]float32, N*K)
		for r := range N {
			w.Row(r, f32[r*K:(r+1)*K])
		}
		qm := linalg.QuantizeInt8(f32, N, K, false)
		return planWeight(&qm)
	}
	return s.planProj(w)
}

func (s *buildState) planQwen4GatedRes(gr *archparts.Qwen4GatedResidualWeights, needInject bool) (hostQwen4GatedRes, error) {
	if len(gr.HCNorm) != s.q4P.hcDim {
		return hostQwen4GatedRes{}, fmt.Errorf("hc_norm len %d, want %d", len(gr.HCNorm), s.q4P.hcDim)
	}
	var out hostQwen4GatedRes
	var err error
	out.hcNorm = gr.HCNorm
	if out.mixDown, err = s.planQwen4Weight(&gr.InputMixDown); err != nil {
		return hostQwen4GatedRes{}, fmt.Errorf("input_mix_down: %w", err)
	}
	if out.mixUp, err = s.planQwen4Weight(&gr.InputMixUp); err != nil {
		return hostQwen4GatedRes{}, fmt.Errorf("input_mix_up: %w", err)
	}
	if needInject {
		if gr.BlockInject.Rows() != s.q4P.hcCount {
			return hostQwen4GatedRes{}, fmt.Errorf("block_inject rows %d, want %d", gr.BlockInject.Rows(), s.q4P.hcCount)
		}
		if out.blockInject, err = s.planQwen4Weight(&gr.BlockInject); err != nil {
			return hostQwen4GatedRes{}, fmt.Errorf("block_inject: %w", err)
		}
		out.hasInject = true
	}
	return out, nil
}

func planQwen4ExpertStack(ws []*linalg.WeightMat, planOnly bool) (hostW, error) {
	if planOnly {
		return planWeightStack(ws...)
	}
	return packWeightStack(ws...)
}

// planQwen4Layer plans layer l of a Qwen4-MoE model into hl.
func (s *buildState) planQwen4Layer(l int, hl *hlayer, sharedStack func(ws ...*linalg.WeightMat) (hostW, error), sharedOne func(w *linalg.WeightMat) (hostW, error), planExperts bool) error {
	qp := s.q4P
	lw := &s.w.Layers[l]
	ql := s.w.Arch.Qwen4Head.Layers[l]
	if ql == nil {
		return decline(fmt.Errorf("layer %d: nil Qwen4LayerWeights", l))
	}
	hq := &hostQwen4Layer{
		isLinear: qp.isLinear[l],
		pleSlot:  qp.pleSlotOfLayer[l],
	}
	var err error
	if hq.attnHC, err = s.planQwen4GatedRes(&ql.AttnHC, true); err != nil {
		return decline(fmt.Errorf("layer %d attn HC: %w", l, err))
	}
	if hq.mlpHC, err = s.planQwen4GatedRes(&ql.MLPHC, true); err != nil {
		return decline(fmt.Errorf("layer %d mlp HC: %w", l, err))
	}
	if l == s.nLayers-1 {
		fm, err := s.planQwen4GatedRes(&s.w.Arch.Qwen4Head.FinalMixer, false)
		if err != nil {
			return decline(fmt.Errorf("final HC mixer: %w", err))
		}
		hq.finalMixer = &fm
	}

	if ql.PLE != nil {
		if hq.pleSlot < 0 {
			return decline(fmt.Errorf("layer %d: PLE weights present but not in PLELayerIDs", l))
		}
		pl := ql.PLE
		hp := &hostQwen4PLE{
			normKey: pl.NormKey, normQuery: pl.NormQuery, normConv: pl.NormConv, convW: pl.Conv1D,
		}
		if len(hp.normKey) != qp.hcDim || len(hp.normQuery) != qp.hcDim || len(hp.normConv) != qp.hcDim || len(hp.convW) != qp.hcDim*qp.pleConvK {
			return decline(fmt.Errorf("layer %d: PLE norm/conv sizes mismatch hcDim=%d k=%d", l, qp.hcDim, qp.pleConvK))
		}
		if hp.keyProj, err = s.planQwen4Weight(&pl.KeyProj); err != nil {
			return decline(fmt.Errorf("layer %d PLE key_proj: %w", l, err))
		}
		if hp.valProj, err = s.planQwen4Weight(&pl.ValueProj); err != nil {
			return decline(fmt.Errorf("layer %d PLE val_proj: %w", l, err))
		}
		hq.ple = hp
	}

	if hq.isLinear {
		d := lw.Delta
		if d == nil {
			return decline(fmt.Errorf("layer %d: linear layer missing Delta weights", l))
		}
		if len(d.InProjB) == 0 || len(d.InProjA) == 0 || len(d.ConvW) == 0 || len(d.DtBias) == 0 || len(d.NegExpA) == 0 || len(d.NormW) == 0 {
			return decline(fmt.Errorf("layer %d: GDN side tables incomplete", l))
		}
		if hq.dnQKV, err = s.planQwen4Weight(&d.InProjQKV); err != nil {
			return decline(fmt.Errorf("layer %d GDN qkv: %w", l, err))
		}
		if hq.dnZ, err = s.planQwen4Weight(&d.InProjZ); err != nil {
			return decline(fmt.Errorf("layer %d GDN z: %w", l, err))
		}
		if hq.dnOut, err = s.planQwen4Weight(&d.OutProj); err != nil {
			return decline(fmt.Errorf("layer %d GDN out: %w", l, err))
		}
		hq.dnInB, hq.dnInA = d.InProjB, d.InProjA
		hq.dnConvW, hq.dnDtBias, hq.dnNegExpA, hq.dnNrm = d.ConvW, d.DtBias, d.NegExpA, d.NormW
	} else {
		qa := lw.QAttn
		idx := ql.Indexer
		if qa == nil || idx == nil {
			return decline(fmt.Errorf("layer %d: QSA layer missing QAttn or Indexer weights", l))
		}
		if len(qa.QNorm) != qp.hd || len(qa.KNorm) != qp.hd || len(idx.QLayerNorm) != qp.idxHD || len(idx.KLayerNorm) != qp.idxHD {
			return decline(fmt.Errorf("layer %d: QSA norm lengths mismatch", l))
		}
		if hq.q, err = s.planQwen4Weight(&qa.QProj); err != nil {
			return decline(fmt.Errorf("layer %d QSA q_proj: %w", l, err))
		}
		if hq.k, err = s.planQwen4Weight(&qa.KProj); err != nil {
			return decline(fmt.Errorf("layer %d QSA k_proj: %w", l, err))
		}
		if hq.v, err = s.planQwen4Weight(&qa.VProj); err != nil {
			return decline(fmt.Errorf("layer %d QSA v_proj: %w", l, err))
		}
		if hq.o, err = s.planQwen4Weight(&qa.OProj); err != nil {
			return decline(fmt.Errorf("layer %d QSA o_proj: %w", l, err))
		}
		if hq.idxQK, err = s.planQwen4Weight(&idx.IndexQKProj); err != nil {
			return decline(fmt.Errorf("layer %d QSA index_qk_proj: %w", l, err))
		}
		hq.qNorm, hq.kNorm = qa.QNorm, qa.KNorm
		hq.idxQNorm, hq.idxK = idx.QLayerNorm, idx.KLayerNorm
	}

	// Sparse MoE (routed experts + sigmoid-gated shared expert).
	hl.isMoE = true
	if len(lw.Experts) != qp.nE {
		return decline(fmt.Errorf("layer %d: %d experts, want %d", l, len(lw.Experts), qp.nE))
	}
	rf, ok := lw.Router.F32()
	if !ok {
		rows, cols := lw.Router.Rows(), lw.Router.Cols()
		rf = make([]float32, rows*cols)
		for r := range rows {
			lw.Router.Row(r, rf[r*cols:(r+1)*cols])
		}
	}
	if lw.Router.Rows() != qp.nE || lw.Router.Cols() != s.H {
		return decline(fmt.Errorf("layer %d: router is %dx%d, want %dx%d", l, lw.Router.Rows(), lw.Router.Cols(), qp.nE, s.H))
	}
	hl.router = rf
	hl.routerBs = lw.RouterBias
	if hl.routerBs == nil {
		hl.routerBs = make([]float32, qp.nE)
	}
	gu := make([]*linalg.WeightMat, 0, 2*qp.nE)
	dn := make([]*linalg.WeightMat, 0, qp.nE)
	for e := range lw.Experts {
		gu = append(gu, &lw.Experts[e].Gate, &lw.Experts[e].Up)
		dn = append(dn, &lw.Experts[e].Down)
	}
	if hl.expGU, err = planQwen4ExpertStack(gu, planExperts); err != nil {
		return decline(fmt.Errorf("layer %d expert gate/up stack: %w", l, err))
	}
	if hl.expDown, err = planQwen4ExpertStack(dn, planExperts); err != nil {
		return decline(fmt.Errorf("layer %d expert down stack: %w", l, err))
	}
	if (hl.expGU.kind != "int4" && hl.expGU.kind != "int8") || hl.expGU.kind != hl.expDown.kind {
		return decline(fmt.Errorf("layer %d: Qwen4 experts are %q/%q, want matching int4 or int8", l, hl.expGU.kind, hl.expDown.kind))
	}
	if s.m.MoECacheExperts() && hl.expGU.kind != "int4" {
		return decline(fmt.Errorf("layer %d: --moe-cache-experts requires int4 experts, got %q", l, hl.expGU.kind))
	}
	if hl.expGU.N != qp.nE*2*qp.moeInter || hl.expDown.N != qp.nE*s.H {
		return decline(fmt.Errorf("layer %d: stacked expert rows %d/%d, want %d/%d", l, hl.expGU.N, hl.expDown.N, qp.nE*2*qp.moeInter, qp.nE*s.H))
	}
	if qp.sharedInter > 0 {
		se := &lw.SharedExpert
		if se.Gate.Rows() != qp.sharedInter || se.Down.Cols() != qp.sharedInter {
			return decline(fmt.Errorf("layer %d: shared expert shape mismatch (sharedInter=%d)", l, qp.sharedInter))
		}
		if hl.shGU, err = sharedStack(&se.Gate, &se.Up); err != nil {
			return decline(fmt.Errorf("layer %d shared gate/up: %w", l, err))
		}
		if hl.shDown, err = sharedOne(&se.Down); err != nil {
			return decline(fmt.Errorf("layer %d shared down: %w", l, err))
		}
		if lw.SharedGate.Rows() == 0 {
			return decline(fmt.Errorf("layer %d: Qwen4 gated shared expert missing SharedGate", l))
		}
		if hl.shGate, err = sharedOne(&lw.SharedGate); err != nil {
			return decline(fmt.Errorf("layer %d shared gate: %w", l, err))
		}
		hl.hasShared = true
	}

	hl.q4 = hq
	return nil
}

// loadQwen4Kernels compiles qwen4.ptx (or qwen4_kv16.ptx), binds gemv_f32_f32 from router_f32.ptx,
// and allocates Qwen4's per-token device scratch on mem.LineScratch.
func (r *cudaResident) loadQwen4Kernels(p *qwen4Params) error {
	defer r.onLine(mem.LineScratch)()
	mod, err := r.compileKV(r.kvPTX(qwen4PTX, qwen4KV16PTX))
	if err != nil {
		return fmt.Errorf("cuda: JIT qwen4.ptx: %w", err)
	}
	maxGroups := max(1, (r.ctxCap+p.idxCR-1)/p.idxCR)
	maxSel := max(1, p.idxGroupBudget*p.idxCR+p.idxCR)
	q4 := &qwen4Resident{
		params:        p,
		maxGroups:     maxGroups,
		ropeHost:      make([]float32, max(1, 4*p.ropeHalf)),
		scoresHost:    make([]float32, maxGroups),
		selPosHost:    make([]int32, maxSel),
		scoredScratch: make([]qwen4ScoredGroup, maxGroups),
	}
	for _, f := range []struct {
		dst  *Pipeline
		name string
	}{
		{&q4.pRepStreams, "qwen4_rep_streams"},
		{&q4.pGroupedRMSNorm, "qwen4_grouped_rmsnorm_addone"},
		{&q4.pHCSiLUScale, "qwen4_hc_silu_scale"},
		{&q4.pHCMixCombine, "qwen4_hc_mix_combine"},
		{&q4.pHCInjectGate, "qwen4_hc_inject_gate"},
		{&q4.pInjectResidual, "qwen4_inject_residual"},
		{&q4.pDeltaGNorm, "qwen4_delta_gnorm"},
		{&q4.pQSARopeKVStore, "qwen4_qsa_rope_kv_store"},
		{&q4.pQSAIQNormRope, "qwen4_qsa_iq_norm_rope"},
		{&q4.pQSAIKCompress, "qwen4_qsa_ik_compress"},
		{&q4.pQSAScoreGroups, "qwen4_qsa_score_groups"},
		{&q4.pQSAAttendSparse, "qwen4_qsa_attend_sparse"},
		{&q4.pPLEGate, "qwen4_ple_gate"},
		{&q4.pPLEDilConvAdd, "qwen4_ple_dilated_conv_add"},
		{&q4.pW8MoE, "qwen4_w8a8_moe"},
		{&q4.pW8MoEWacc, "qwen4_w8a8_moe_wacc"},
	} {
		if *f.dst, err = r.dev.NewComputePipeline(mod, f.name); err != nil {
			return fmt.Errorf("cuda: qwen4 kernel %q: %w", f.name, err)
		}
	}
	if r.fRouterF32 == (Pipeline{}) {
		rmod, re := r.dev.CompileLibrary(routerF32PTX)
		if re != nil {
			return fmt.Errorf("cuda: JIT router_f32.ptx for qwen4: %w", re)
		}
		if r.fRouterF32, err = r.dev.NewComputePipeline(rmod, "gemv_f32_f32"); err != nil {
			return fmt.Errorf("cuda: qwen4 gemv_f32_f32: %w", err)
		}
	}

	H := r.hidden
	q4.hyper = r.af(p.hcDim)
	q4.hcNorm = r.af(p.hcDim)
	q4.hcNormQ = r.ai(p.hcDim / 4)
	q4.hcNormSc = r.af(1)
	q4.hcDown = r.af(p.hcLowrank)
	q4.hcDownQ = r.ai(p.hcLowrank / 4)
	q4.hcDownSc = r.af(1)
	q4.hcUp = r.af(p.hcDim)
	q4.hcInj = r.af(p.hcCount)
	q4.mixed = r.af(H)
	q4.subOut = r.af(H)
	q4.ropeCosSin = r.af(max(1, 4*p.ropeHalf))
	q4.idxQK = r.af((p.idxNH + p.idxKVH) * p.idxHD)
	q4.scores = r.af(maxGroups)
	q4.selPos = r.ai(maxSel)
	if p.pleEmbTotal > 0 {
		q4.embHost = make([]float32, H+p.pleEmbTotal)
		q4.pleEmbQ = r.ai(p.pleDim / 4)
		q4.pleEmbSc = r.af(1)
		q4.pleKey = r.af(p.hcDim)
		q4.pleVal = r.af(H)
		q4.pleQuery = r.af(p.hcDim)
		q4.pleGated = r.af(p.hcDim)
		q4.pleGNorm = r.af(p.hcDim)
	}
	r.q4 = q4
	return nil
}

func (r *cudaResident) upQwen4GatedRes(h hostQwen4GatedRes) qwen4GatedRes {
	out := qwen4GatedRes{
		hcNorm:    r.up32(h.hcNorm),
		mixDown:   r.upW(h.mixDown),
		mixUp:     r.upW(h.mixUp),
		hasInject: h.hasInject,
	}
	if h.hasInject {
		out.blockInject = r.upW(h.blockInject)
	}
	return out
}

// uploadQwen4Layer uploads layer l's weights into L and allocates persistent per-layer state on mem.LineState.
func (s *buildState) uploadQwen4Layer(r *cudaResident, l int, h *hlayer, L *cudaLayer) error {
	hq := h.q4
	p := r.q4.params
	ql := &qwen4Layer{
		isLinear: hq.isLinear,
		pleSlot:  hq.pleSlot,
		attnHC:   r.upQwen4GatedRes(hq.attnHC),
		mlpHC:    r.upQwen4GatedRes(hq.mlpHC),
	}
	if hq.finalMixer != nil {
		r.q4.finalMixer = r.upQwen4GatedRes(*hq.finalMixer)
	}
	if hq.ple != nil {
		pl := &qwen4PLE{
			keyProj:   r.upW(hq.ple.keyProj),
			valProj:   r.upW(hq.ple.valProj),
			normKey:   r.up32(hq.ple.normKey),
			normQuery: r.up32(hq.ple.normQuery),
			normConv:  r.up32(hq.ple.normConv),
			convW:     r.up32(hq.ple.convW),
		}
		if p.pleHistLen > 0 {
			pl.convBuf = r.upOn(mem.LineState, make([]float32, p.pleHistLen*p.hcDim))
		}
		ql.ple = pl
	}
	if hq.isLinear {
		dp := r.dnet
		ql.dnQKV = r.upW(hq.dnQKV)
		ql.dnZ = r.upW(hq.dnZ)
		ql.dnOut = r.upW(hq.dnOut)
		ql.dnInB = r.up32(hq.dnInB)
		ql.dnInA = r.up32(hq.dnInA)
		ql.dnConvW = r.up32(hq.dnConvW)
		ql.dnDtBias = r.up32(hq.dnDtBias)
		ql.dnNegExpA = r.up32(hq.dnNegExpA)
		ql.dnNrm = r.up32(hq.dnNrm)
		ql.dnWin = r.upOn(mem.LineState, make([]float32, dp.winFloats()))
		ql.dnState = r.upOn(mem.LineState, make([]float32, dp.stateElems))
	} else {
		L.q = r.upW(hq.q)
		L.k = r.upW(hq.k)
		L.v = r.upW(hq.v)
		L.o = r.upW(hq.o)
		L.qNorm = r.up32(hq.qNorm)
		L.kNorm = r.up32(hq.kNorm)
		ql.idxQK = r.upW(hq.idxQK)
		ql.idxQNorm = r.up32(hq.idxQNorm)
		ql.idxK = r.up32(hq.idxK)
		ql.idxTail = r.upOn(mem.LineState, make([]float32, p.idxCR*p.idxHD))
		// Context-scaled compressed key index (declared as PerPosition "qsa-comp-keys" in program.Buffers).
		ql.idxCompKeys = r.upOn(mem.LineKV, make([]float32, r.q4.maxGroups*p.idxHD))
		ql.idxPerPos = (p.idxHD + p.idxCR - 1) / p.idxCR
	}

	L.isMoE = true
	L.routerW, L.routerB = r.up32(h.router), r.up32(h.routerBs)
	L.expGU, L.expDown = r.upExperts(h.expGU), r.upExperts(h.expDown)
	if h.hasShared {
		L.hasShared = true
		L.shGU, L.shDown = r.upW(h.shGU), r.upW(h.shDown)
		if h.shGate.N > 0 {
			L.shGateW = r.upW(h.shGate)
		}
		L.walk.FFN.FFN.MoE.SharedIntermediateDim = r.q4.params.sharedInter
		L.walk.FFN.FFN.MoE.SharedUngated = false
	}
	L.q4 = ql
	return nil
}

// resetQwen4State zeroes every Qwen4 layer's recurrent GDN, QSA indexer, and PLE conv state for a fresh sequence.
func (r *cudaResident) resetQwen4State() error {
	if r.q4 == nil {
		return nil
	}
	r.q4.pleTokens = r.q4.pleTokens[:0]
	zero := zeroFloats()
	for i := range r.layers {
		ql := r.layers[i].q4
		if ql == nil {
			continue
		}
		if ql.isLinear {
			if e := gpu.Upload(ql.dnWin, zero(ql.dnWin.Len())); e != nil {
				return e
			}
			if e := gpu.Upload(ql.dnState, zero(ql.dnState.Len())); e != nil {
				return e
			}
		} else {
			if e := gpu.Upload(ql.idxTail, zero(ql.idxTail.Len())); e != nil {
				return e
			}
			if e := gpu.Upload(ql.idxCompKeys, zero(ql.idxCompKeys.Len())); e != nil {
				return e
			}
			ql.idxTailLen = 0
			ql.idxCompCount = 0
		}
		if ql.ple != nil && ql.ple.convBuf.Len() > 0 {
			if e := gpu.Upload(ql.ple.convBuf, zero(ql.ple.convBuf.Len())); e != nil {
				return e
			}
			ql.pleConvPos = 0
		}
	}
	return nil
}

// checkQwen4Walk verifies layer Ly's Qwen4 program operation and populates Ly.walk.FFN.FFN.MoE so sharedExpert
// sees SharedIntermediateDim and SharedUngated consistently with the generic MoE path.
func (r *cudaResident) checkQwen4Walk(Ly *cudaLayer, ops []program.Op) error {
	if Ly.q4 == nil || r.q4 == nil {
		return fmt.Errorf("layer holds no Qwen4 weights")
	}
	if len(ops) != 1 || ops[0].Kind != program.OpQwen4 {
		return fmt.Errorf("layer has %d operations, want 1 opQwen4", len(ops))
	}
	wantLinear := ops[0].Attn.Window < 0
	if Ly.q4.isLinear != wantLinear {
		return fmt.Errorf("layer isLinear=%v, program says %v", Ly.q4.isLinear, wantLinear)
	}
	Ly.walk.FFN.FFN.MoE.SharedIntermediateDim = r.q4.params.sharedInter
	Ly.walk.FFN.FFN.MoE.SharedUngated = false
	return nil
}

// qwen4PrepareEmb gathers Qwen4's per-sequence PLE n-gram embeddings on the host from the token ID
// trailer in emb[r.hidden] (maintaining pleTokens alongside Qwen4's GPU recurrent state) and uploads
// [emb[:H] || pleEmb] into r.x. Any PLE shard read error returns immediately before GPU work runs.
func (r *cudaResident) qwen4PrepareEmb(emb []float32, pos int) error {
	q4 := r.q4
	p := q4.params
	if p.pleEmbTotal == 0 {
		return gpu.UploadPageableAsync(r.stream, r.x, emb[:r.hidden])
	}
	if pos == 0 && len(q4.pleTokens) > 0 {
		if e := r.resetQwen4State(); e != nil {
			return e
		}
	}
	if pos != len(q4.pleTokens) {
		return fmt.Errorf("cuda qwen4: PLE token history len %d != pos %d", len(q4.pleTokens), pos)
	}
	tokID := int(math.Float32bits(emb[r.hidden]))
	q4.pleTokens = append(q4.pleTokens, tokID)
	if err := qwen4.GatherPLEForTokens(q4.pleTokens, p.head, p.archQ4, q4.embHost[r.hidden:]); err != nil {
		q4.pleTokens = q4.pleTokens[:pos]
		return fmt.Errorf("cuda qwen4: PLE gather at pos %d (token %d): %w", pos, tokID, err)
	}
	copy(q4.embHost[:r.hidden], emb[:r.hidden])
	return gpu.UploadPageableAsync(r.stream, r.x, q4.embHost)
}

// qwen4UploadRoPE precomputes cos/sin in float64 on the host (matching CPU fillRoPECosSin) for both ropePos
// and blockStart, uploading the tiny 4*half table once per token on r.stream.
func (r *cudaResident) qwen4UploadRoPE(pos, ropePos int) error {
	q4 := r.q4
	p := q4.params
	half := p.ropeHalf
	if half == 0 {
		return nil
	}
	blockStart := (pos / p.idxCR) * p.idxCR
	for i, f := range p.invFreq64 {
		ang := float64(ropePos) * f
		q4.ropeHost[i] = float32(math.Cos(ang))
		q4.ropeHost[half+i] = float32(math.Sin(ang))
		angB := float64(blockStart) * f
		q4.ropeHost[2*half+i] = float32(math.Cos(angB))
		q4.ropeHost[3*half+i] = float32(math.Sin(angB))
	}
	return gpu.UploadPageableAsync(r.stream, q4.ropeCosSin, q4.ropeHost[:4*half])
}

func (r *cudaResident) qwen4GatedRes(gr *qwen4GatedRes, dstMixed Buffer, withInject bool) error {
	q4 := r.q4
	p := q4.params
	nullBias := ArgNull()
	if e := r.launch(q4.pGroupedRMSNorm, LaunchConfig{GridX: uint32(p.hcCount), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(q4.hyper), Arg(gr.hcNorm), Arg(q4.hcNorm),
		gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(r.eps)); e != nil {
		return e
	}
	if e := r.launch(r.fQ, r.actCfg(256, 256*4, p.hcDim),
		Arg(q4.hcNorm), gpu.ArgValue(int32(p.hcDim)), Arg(q4.hcNormQ), Arg(q4.hcNormSc)); e != nil {
		return e
	}
	if e := r.doG(gr.mixDown, q4.hcNormQ, q4.hcNormSc, nullBias, q4.hcDown, 0); e != nil {
		return e
	}
	if e := r.launch(q4.pHCSiLUScale, g1cfg(p.hcLowrank, 256),
		Arg(q4.hcDown), gpu.ArgValue(int32(p.hcLowrank)), gpu.ArgValue(p.invHC)); e != nil {
		return e
	}
	if e := r.launch(r.fQ, r.actCfg(256, 256*4, p.hcLowrank),
		Arg(q4.hcDown), gpu.ArgValue(int32(p.hcLowrank)), Arg(q4.hcDownQ), Arg(q4.hcDownSc)); e != nil {
		return e
	}
	if e := r.doG(gr.mixUp, q4.hcDownQ, q4.hcDownSc, nullBias, q4.hcUp, 0); e != nil {
		return e
	}
	if e := r.launch(q4.pHCMixCombine, g1cfg(r.hidden, 256),
		Arg(q4.hcUp), Arg(q4.hcNorm), Arg(dstMixed),
		gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(p.invHC)); e != nil {
		return e
	}
	if withInject {
		if e := r.doG(gr.blockInject, q4.hcNormQ, q4.hcNormSc, nullBias, q4.hcInj, 0); e != nil {
			return e
		}
		if e := r.launch(q4.pHCInjectGate, onecfg(32, 0),
			Arg(q4.hcInj), gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(p.invHC)); e != nil {
			return e
		}
	}
	return nil
}

func (r *cudaResident) qwen4PLE(ql *qwen4Layer) error {
	q4 := r.q4
	p := q4.params
	pl := ql.ple
	nullBias := ArgNull()
	pleSrc := r.x.At((r.hidden + ql.pleSlot*p.pleDim) * 4)
	if e := r.launch(r.fQ, r.actCfg(256, 256*4, p.pleDim),
		Arg(pleSrc), gpu.ArgValue(int32(p.pleDim)), Arg(q4.pleEmbQ), Arg(q4.pleEmbSc)); e != nil {
		return e
	}
	if e := r.doG(pl.keyProj, q4.pleEmbQ, q4.pleEmbSc, nullBias, q4.pleKey, 0); e != nil {
		return e
	}
	if e := r.launch(q4.pGroupedRMSNorm, LaunchConfig{GridX: uint32(p.hcCount), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(q4.pleKey), Arg(pl.normKey), Arg(q4.pleKey),
		gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(r.eps)); e != nil {
		return e
	}
	if e := r.doG(pl.valProj, q4.pleEmbQ, q4.pleEmbSc, nullBias, q4.pleVal, 0); e != nil {
		return e
	}
	if e := r.launch(q4.pGroupedRMSNorm, LaunchConfig{GridX: uint32(p.hcCount), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(q4.hyper), Arg(pl.normQuery), Arg(q4.pleQuery),
		gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(r.eps)); e != nil {
		return e
	}
	if e := r.launch(q4.pPLEGate, LaunchConfig{GridX: uint32(p.hcCount), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(q4.pleKey), Arg(q4.pleQuery), Arg(q4.pleVal), Arg(q4.pleGated),
		gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(p.invSqrtH)); e != nil {
		return e
	}
	if e := r.launch(q4.pGroupedRMSNorm, LaunchConfig{GridX: uint32(p.hcCount), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(q4.pleGated), Arg(pl.normConv), Arg(q4.pleGNorm),
		gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(r.eps)); e != nil {
		return e
	}
	convBufArg := ArgNull()
	if pl.convBuf.Len() > 0 {
		convBufArg = Arg(pl.convBuf)
	}
	if e := r.launch(q4.pPLEDilConvAdd, g1cfg(p.hcDim, 256),
		Arg(q4.hyper), Arg(q4.pleGated), Arg(q4.pleGNorm), Arg(pl.convW), convBufArg,
		gpu.ArgValue(int32(p.hcDim)), gpu.ArgValue(int32(p.pleConvK)), gpu.ArgValue(int32(p.ngramSize)),
		gpu.ArgValue(int32(p.pleHistLen)), gpu.ArgValue(int32(ql.pleConvPos))); e != nil {
		return e
	}
	if p.pleHistLen > 0 {
		ql.pleConvPos++
	}
	return nil
}

func (r *cudaResident) qwen4GDN(ql *qwen4Layer) error {
	q4 := r.q4
	dp := r.dnet
	nullBias := ArgNull()
	if e := r.launch(r.fQ, r.actCfg(256, 256*4, r.hidden),
		Arg(q4.mixed), gpu.ArgValue(int32(r.hidden)), Arg(r.aq), Arg(r.aSc)); e != nil {
		return e
	}
	if e := r.doG(ql.dnQKV, r.aq, r.aSc, nullBias, r.dnMixed, 0); e != nil {
		return e
	}
	if e := r.doG(ql.dnZ, r.aq, r.aSc, nullBias, r.dnZOut, 0); e != nil {
		return e
	}
	gateCfg := LaunchConfig{GridX: uint32(dp.nv), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4}
	if e := r.launch(r.fRouterF32, gateCfg, Arg(ql.dnInB), Arg(q4.mixed), gpu.ArgValue(int32(dp.nv)), gpu.ArgValue(int32(r.hidden)), Arg(r.dnBt)); e != nil {
		return e
	}
	if e := r.launch(r.fRouterF32, gateCfg, Arg(ql.dnInA), Arg(q4.mixed), gpu.ArgValue(int32(dp.nv)), gpu.ArgValue(int32(r.hidden)), Arg(r.dnAt)); e != nil {
		return e
	}
	if e := r.launch(r.dnConv, g1cfg(dp.convDim, 256),
		Arg(r.dnMixed), Arg(ql.dnConvW), Arg(ql.dnWin), Arg(r.dnConvOut),
		gpu.ArgValue(int32(dp.convDim)), gpu.ArgValue(int32(dp.convK))); e != nil {
		return e
	}
	if e := r.launch(r.dnGates, g1cfg(dp.nv, 64),
		Arg(r.dnBt), Arg(r.dnAt), Arg(ql.dnDtBias), Arg(ql.dnNegExpA), Arg(r.dnHeadP),
		gpu.ArgValue(int32(dp.nv)), gpu.ArgValue(float32(1.0))); e != nil {
		return e
	}
	if e := r.launch(r.dnNorm, LaunchConfig{GridX: uint32(dp.nk), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 2 * 128 * 4},
		Arg(r.dnConvOut), Arg(r.dnQn), Arg(r.dnKn),
		gpu.ArgValue(int32(dp.nk)), gpu.ArgValue(int32(dp.hk)), gpu.ArgValue(int32(dp.keyDim)), gpu.ArgValue(dp.qScale)); e != nil {
		return e
	}
	if e := r.launch(r.dnRule, dp.ruleCfg(),
		Arg(r.dnQn), Arg(r.dnKn), Arg(r.dnConvOut), Arg(r.dnHeadP), Arg(ql.dnState), Arg(r.dnCore),
		gpu.ArgValue(int32(dp.nv)), gpu.ArgValue(int32(dp.hk)), gpu.ArgValue(int32(dp.hv)),
		gpu.ArgValue(int32(dp.rep)), gpu.ArgValue(int32(2*dp.keyDim))); e != nil {
		return e
	}
	useSig := int32(0)
	if q4.params.outputGateSigmoid {
		useSig = 1
	}
	if e := r.launch(q4.pDeltaGNorm, LaunchConfig{GridX: uint32(dp.nv), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
		Arg(r.dnCore), Arg(r.dnZOut), Arg(ql.dnNrm), Arg(r.dnGated),
		gpu.ArgValue(int32(dp.nv)), gpu.ArgValue(int32(dp.hv)), gpu.ArgValue(r.eps), gpu.ArgValue(useSig)); e != nil {
		return e
	}
	if e := r.launch(r.fQ, r.actCfg(256, 256*4, dp.valueDim),
		Arg(r.dnGated), gpu.ArgValue(int32(dp.valueDim)), Arg(r.dnGq), Arg(r.dnGSc)); e != nil {
		return e
	}
	return r.doG(ql.dnOut, r.dnGq, r.dnGSc, nullBias, q4.subOut, 0)
}

func (r *cudaResident) qwen4QSA(Ly *cudaLayer, l, pos int) error {
	q4 := r.q4
	p := q4.params
	ql := Ly.q4
	nullBias := ArgNull()

	if e := r.launch(r.fQ, r.actCfg(256, 256*4, r.hidden),
		Arg(q4.mixed), gpu.ArgValue(int32(r.hidden)), Arg(r.aq), Arg(r.aSc)); e != nil {
		return e
	}
	if e := r.doG(Ly.q, r.aq, r.aSc, nullBias, r.dnQg, 0); e != nil {
		return e
	}
	if e := r.launch(r.dnQSplit, g1cfg(Ly.qDim, 256),
		Arg(r.dnQg), Arg(r.qB), Arg(r.dnAGate),
		gpu.ArgValue(int32(Ly.qDim)), gpu.ArgValue(int32(Ly.hd))); e != nil {
		return e
	}
	if e := r.doG(Ly.k, r.aq, r.aSc, nullBias, r.kB, 0); e != nil {
		return e
	}
	if e := r.doG(Ly.v, r.aq, r.aSc, nullBias, r.vB, 0); e != nil {
		return e
	}
	// Per-head (1+w) QK-norm before partial RoPE.
	if e := r.launch(r.fQKN, LaunchConfig{GridX: uint32(r.nH + Ly.nKV), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 8},
		Arg(r.qB), Arg(r.kB), Arg(Ly.qNorm), Arg(Ly.kNorm),
		gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
		gpu.ArgValue(r.eps), gpu.ArgValue(int32(1))); e != nil {
		return e
	}
	// Partial RoPE + paged KV store.
	cosPos := q4.ropeCosSin
	sinPos := q4.ropeCosSin.At(p.ropeHalf * 4)
	cosBlk := q4.ropeCosSin.At(2 * p.ropeHalf * 4)
	sinBlk := q4.ropeCosSin.At(3 * p.ropeHalf * 4)
	if e := r.launch(q4.pQSARopeKVStore, LaunchConfig{GridX: uint32(r.nH + Ly.nKV), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(r.qB), Arg(r.kB), Arg(r.vB), Arg(r.kvK(l)), Arg(r.kvV(l)), Arg(r.kvT(l)),
		Arg(cosPos), Arg(sinPos),
		gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
		gpu.ArgValue(int32(p.ropeHalf)), gpu.ArgValue(int32(pos))); e != nil {
		return e
	}

	// QSA indexer projection, norm, RoPE, and block compression.
	if e := r.doG(ql.idxQK, r.aq, r.aSc, nullBias, q4.idxQK, 0); e != nil {
		return e
	}
	iq := q4.idxQK
	ikRaw := q4.idxQK.At(p.idxNH * p.idxHD * 4)
	if e := r.launch(q4.pQSAIQNormRope, LaunchConfig{GridX: uint32(p.idxNH), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
		Arg(iq), Arg(ql.idxQNorm), Arg(cosPos), Arg(sinPos),
		gpu.ArgValue(int32(p.idxNH)), gpu.ArgValue(int32(p.idxHD)), gpu.ArgValue(int32(p.ropeHalf)), gpu.ArgValue(r.eps)); e != nil {
		return e
	}
	tailIdx := ql.idxTailLen
	doCompress := int32(0)
	if tailIdx+1 == p.idxCR {
		doCompress = 1
	}
	if e := r.launch(q4.pQSAIKCompress, onecfg(128, 0),
		Arg(ikRaw), Arg(ql.idxTail), Arg(ql.idxCompKeys), Arg(ql.idxK), Arg(cosBlk), Arg(sinBlk),
		gpu.ArgValue(int32(p.idxHD)), gpu.ArgValue(int32(p.ropeHalf)), gpu.ArgValue(int32(p.idxCR)),
		gpu.ArgValue(int32(tailIdx)), gpu.ArgValue(doCompress), gpu.ArgValue(int32(ql.idxCompCount)), gpu.ArgValue(r.eps)); e != nil {
		return e
	}
	ql.idxTailLen++
	if ql.idxTailLen == p.idxCR {
		ql.idxCompCount++
		ql.idxTailLen = 0
	}

	// Block selection: attend all 0..pos when nGroups <= groupBudget, else score on GPU and run
	// a host-side stable sort (sort.SliceStable) on the GPU's group scores.
	nGroups := ql.idxCompCount
	selArg := ArgNull()
	nSel := pos + 1
	if nGroups > p.idxGroupBudget {
		if e := r.launch(q4.pQSAScoreGroups, g1cfg(nGroups, 256),
			Arg(iq), Arg(ql.idxCompKeys), Arg(q4.scores),
			gpu.ArgValue(int32(nGroups)), gpu.ArgValue(int32(p.idxNH)), gpu.ArgValue(int32(p.idxHD)),
			gpu.ArgValue(p.invSqrtIdx)); e != nil {
			return e
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		if e := gpu.Download(q4.scores, q4.scoresHost[:nGroups]); e != nil {
			return e
		}
		sg := q4.scoredScratch[:nGroups]
		for g := range nGroups {
			sg[g] = qwen4ScoredGroup{g: g, score: q4.scoresHost[g]}
		}
		sort.SliceStable(sg, func(i, j int) bool {
			return sg[i].score > sg[j].score
		})
		nSel = 0
		for i := range p.idxGroupBudget {
			base := sg[i].g * p.idxCR
			for t := range p.idxCR {
				q4.selPosHost[nSel] = int32(base + t)
				nSel++
			}
		}
		for tp := nGroups * p.idxCR; tp <= pos; tp++ {
			q4.selPosHost[nSel] = int32(tp)
			nSel++
		}
		slices.Sort(q4.selPosHost[:nSel])
		if e := gpu.UploadPageableAsync(r.stream, q4.selPos, q4.selPosHost[:nSel]); e != nil {
			return e
		}
		selArg = Arg(q4.selPos)
	}

	// Sparse GQA softmax attention + fused sigmoid output gate.
	if e := r.launch(q4.pQSAAttendSparse, LaunchConfig{GridX: uint32(r.nH), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
		Arg(r.qB), Arg(r.kvK(l)), Arg(r.kvV(l)), Arg(r.kvT(l)), selArg, Arg(r.dnAGate), Arg(r.cctx),
		gpu.ArgValue(int32(r.nH)), gpu.ArgValue(int32(Ly.nKV)), gpu.ArgValue(int32(Ly.hd)),
		gpu.ArgValue(int32(nSel)), gpu.ArgValue(r.attnScale)); e != nil {
		return e
	}
	if e := r.launch(r.fQ, r.actCfg(256, 256*4, Ly.qDim),
		Arg(r.cctx), gpu.ArgValue(int32(Ly.qDim)), Arg(r.cq), Arg(r.cSc)); e != nil {
		return e
	}
	return r.doG(Ly.o, r.cq, r.cSc, nullBias, q4.subOut, 0)
}

func (r *cudaResident) qwen4MoE(Ly *cudaLayer) error {
	q4 := r.q4
	// Quantize mixed activation for routed + shared experts.
	if e := r.launch(r.fQ, r.actCfg(256, 256*4, r.hidden),
		Arg(q4.mixed), gpu.ArgValue(int32(r.hidden)), Arg(r.mq), Arg(r.mSc)); e != nil {
		return e
	}
	// Pure f32 router matching CPU gdn_moe.go (no activation quantization near top-k ties).
	if e := r.launch(r.fRouterF32, LaunchConfig{GridX: uint32(r.nE), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(Ly.routerW), Arg(q4.mixed), gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(r.hidden)), Arg(r.rLogits)); e != nil {
		return e
	}
	if e := r.launch(r.fRoute, onecfg(1, 0),
		Arg(r.rLogits), Arg(Ly.routerB), Arg(r.rIdx), Arg(r.rWgt),
		gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(r.topK)), gpu.ArgValue(r.moeSigmoid),
		gpu.ArgValue(r.moeNormTopK), gpu.ArgValue(r.moeScale),
		gpu.ArgValue(int32(r.nGroup)), gpu.ArgValue(int32(r.topkGroup))); e != nil {
		return e
	}
	if e := r.recordRouted(); e != nil {
		return e
	}
	if e := r.stream.ZeroAsync(q4.subOut, r.hidden*4); e != nil {
		return e
	}
	if r.cacheExperts {
		if e := r.loadRoutedExperts(Ly); e != nil {
			return e
		}
	}
	if Ly.expGU.kind == "int4" && Ly.expDown.kind == "int4" {
		return r.moeMLPPost(Ly, q4.subOut)
	}
	// Native int8 experts (e.g. int8int8 tiny parity).
	gu := 2 * r.moeInter
	idx := r.expIdx()
	for j := 0; j < r.topK; j++ {
		if e := r.launch(q4.pW8MoE, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(Ly.expGU.W), Arg(r.mq), Arg(Ly.expGU.ws), Arg(r.mSc),
			Arg(idx), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(gu)),
			gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(r.hidden/4)), Arg(r.moeGU)); e != nil {
			return e
		}
		if e := r.launchGluSplit(r.moeGU, r.moeInter, r.moeQ, r.moeSc, r.moeScr); e != nil {
			return e
		}
		if e := r.launch(q4.pW8MoEWacc, LaunchConfig{GridX: uint32((r.hidden + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(Ly.expDown.W), Arg(r.moeQ), Arg(Ly.expDown.ws), Arg(r.moeSc),
			Arg(idx), Arg(r.rWgt), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(r.hidden)),
			gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(int32(r.moeInter/4)), Arg(q4.subOut)); e != nil {
			return e
		}
	}
	if Ly.hasShared {
		return r.sharedExpert(Ly, r.mq, r.mSc, q4.subOut)
	}
	return nil
}

// qwen4Step executes one complete Qwen4-MoE layer on the resident GPU stream.
func (r *cudaResident) qwen4Step(Ly *cudaLayer, l, pos, ropePos int) error {
	q4 := r.q4
	p := q4.params
	ql := Ly.q4
	if l == 0 {
		if e := r.launch(q4.pRepStreams, g1cfg(p.hcDim, 256),
			Arg(r.x), Arg(q4.hyper), gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden))); e != nil {
			return e
		}
		if e := r.qwen4UploadRoPE(pos, ropePos); e != nil {
			return e
		}
	}
	if ql.ple != nil {
		if e := r.qwen4PLE(ql); e != nil {
			return e
		}
	}
	// 1. Attention / GDN sub-block with gated residual.
	if e := r.qwen4GatedRes(&ql.attnHC, q4.mixed, true); e != nil {
		return e
	}
	if ql.isLinear {
		if e := r.qwen4GDN(ql); e != nil {
			return e
		}
	} else {
		if e := r.qwen4QSA(Ly, l, pos); e != nil {
			return e
		}
	}
	if e := r.launch(q4.pInjectResidual, g1cfg(p.hcDim, 256),
		Arg(q4.hyper), Arg(q4.subOut), Arg(q4.hcInj),
		gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden))); e != nil {
		return e
	}
	// 2. SparseMoE sub-block with gated residual.
	if e := r.qwen4GatedRes(&ql.mlpHC, q4.mixed, true); e != nil {
		return e
	}
	if e := r.qwen4MoE(Ly); e != nil {
		return e
	}
	return r.launch(q4.pInjectResidual, g1cfg(p.hcDim, 256),
		Arg(q4.hyper), Arg(q4.subOut), Arg(q4.hcInj),
		gpu.ArgValue(int32(p.hcCount)), gpu.ArgValue(int32(r.hidden)))
}

// qwen4Final runs FinalMixer (collapsing the hcCount streams into r.x[0..H-1]) and quantizes it into
// (r.aq, r.aSc) for lmW, replacing finalNorm on Qwen4-MoE.
func (r *cudaResident) qwen4Final() error {
	if e := r.qwen4GatedRes(&r.q4.finalMixer, r.x, false); e != nil {
		return e
	}
	return r.launch(r.fQ, r.actCfg(256, 256*4, r.hidden),
		Arg(r.x), gpu.ArgValue(int32(r.hidden)), Arg(r.aq), Arg(r.aSc))
}
