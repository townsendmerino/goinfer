//go:build cuda

package cuda

import (
	"fmt"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
)

// CUDA expert-major MoE prefill (docs/measurements/p20-expert-locality-2026-09-21.md).
// Generic MoE path only (Ly.isMoE, moeMLPPre/moeMLPPost's shape); gemma4's parallel dense||MoE FFN is
// moe_expert_major_gemma4.go.
//
// Mechanism: prefill.go's per-row MoE FFN loop admits/DMAs a routed expert once per (row, routing rank), re-fetching the
// same expert many times per chunk because only cacheSlots experts fit and rows are visited in positional order. This
// reorders processing (not admission capacity) to group by expert: route every row in the chunk first, bucket (row,
// rank) pairs by expert, then for each distinct expert admit/DMA it once and run every row assigned to it. No new
// GEMV/SwiGLU/down-proj kernel: gemv_w4a8_moe(_wacc) and glu_quant are the per-row path's own kernels (moe.ptx, the
// audited artifact, is untouched), called with a sub-view into a pre-uploaded slot-index identity table instead of the
// live r.slotIdx.
//
// Bit-identity with the per-row path is required, and it is a statement about one operation. The per-row path adds each
// routed expert into the residual inside gemv_w4a8_moe_wacc, whose epilogue in the shipped moe.ptx is a single fused
// multiply-add: x = fma(val, wgt, x), val = facc*aScale. So each (row, rank) expert output is stored UNWEIGHTED in a
// rank-indexed scratch by gemv_w4a8_moe (the same reduction with a plain store), and each row is then folded in rank
// order by topK launches of moe_fold_wacc (moe_fold.cu), which does that same fused operation: launch order on one
// stream is per-row term order. Writing wgt*val to the scratch and adding it later would round the product separately;
// that differs from the per-row path in the last bit of the residual, and TestMoEExpertMajorCUDA_residualIdentical is the
// gate that sees it (the logits do not: an int8 requantization sits between).
//
// A shared expert (Ly.hasShared) runs after the fold on the M rows' quantized activations via exact batched GEMVs and
// glu_quant_rows (or per row if ineligible): per row that is moeMLPPost's order, routed sum then shared expert, with
// bit-identical arithmetic.
//
// It refuses (falls through to the per-row path, as moeMLPBatch does) on any per-expert bias table (gpt-oss: its bias
// lookup is keyed by the live per-token slot index, which this scheme does not use the same way and was never verified
// against), and on gpt-oss's own route kernel.

// prefillExpertMajorEnabled reports whether the expert-major MoE prefill restructuring is on: default on, and
// GOINFER_CUDA_MOE_EXPERT_MAJOR=0 restores the per-row path (an escape hatch and A/B handle, as GOINFER_MOE_EXPERT_MAJOR
// is for the CPU's moeExpertMajor in decoder/mlp.go). The default rests on bit-identity and no measured regression
// (docs/measurements/p20-expert-major-m26-2026-09-21.md).
func (r *cudaResident) prefillExpertMajorEnabled() bool {
	return r.knobValue("GOINFER_CUDA_MOE_EXPERT_MAJOR") != "0"
}

// cudaMoeExpertMajorRuns counts the layers/chunks that actually took this path: a non-vacuity counter, so a silent
// refusal cannot pass as a green (TestMoEExpertMajor_bitIdentical).
var cudaMoeExpertMajorRuns int64

// moeRowsTile must equal MR_ROWS in moe_rows.cu: the pairs one warp carries per weight row, so grid.y is ceil(pairs / moeRowsTile).
const moeRowsTile = 8

// moeTileRows must equal MT_WR in moe_rows.cu: the weight rows one warp of gemv_w4a8_moe_tile carries.
const moeTileRows = 4

// launchMoeGroup launches the grouped expert GEMV for n pairs of one expert over N weight rows: gemv_w4a8_moe_tile where
// it loaded, else gemv_w4a8_moe_rows. Both write the same bits (TestMoERows_tileEqualsRows); args are either kernel's.
func (r *cudaResident) launchMoeGroup(N, n int, args ...KernelArg) error {
	tiles := uint32((n + moeRowsTile - 1) / moeRowsTile)
	if r.bMoeTile != (Pipeline{}) && !r.moeTileOff {
		return r.launch(r.bMoeTile, LaunchConfig{GridX: uint32((N + 8*moeTileRows - 1) / (8 * moeTileRows)), GridY: tiles, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}, args...)
	}
	return r.launch(r.bMoeRows, LaunchConfig{GridX: uint32((N + 7) / 8), GridY: tiles, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}, args...)
}

// moeRowsPlantRankSwapForTest (tests only) files each pair's output under the wrong rank, so TestMoERows_plantedRankSwapIsCaught can show its identity gate
// goes red when the grouped path's indexing is wrong.
var moeRowsPlantRankSwapForTest bool

// cudaMoeRowsRuns counts the layers/chunks that took the grouped-kernel path: the non-vacuity counter of its identity gates.
var cudaMoeRowsRuns int64

// prefillMoERowsEligible reports whether an expert-major layer runs its experts through the grouped kernels (moe_rows.cu) rather than one launch set
// per (row, rank) pair. The result is bit-identical either way; gpt-oss's activation is a different kernel and keeps the per-pair path.
func (r *cudaResident) prefillMoERowsEligible() bool {
	return !r.moeRowsOff && r.bMoeRows != (Pipeline{}) && r.bGluRows != (Pipeline{}) && r.gptOssSw == (Pipeline{}) && r.hidden%32 == 0 && r.moeInter%32 == 0
}

// prefillSharedExpertRowsEligible reports whether layer Ly's shared expert can batch across M rows using exact batched
// GEMVs and glu_quant_rows while remaining bit-identical to sharedExpert per row.
func (r *cudaResident) prefillSharedExpertRowsEligible(Ly *cudaLayer) bool {
	if r.actG32 || r.bGluRows == (Pipeline{}) || r.gptOssSw != (Pipeline{}) || r.sharedInter <= 0 || r.sharedInter%4 != 0 {
		return false
	}
	if !batchableKind(Ly.shGU.kind, false) || !batchableKind(Ly.shDown.kind, false) {
		return false
	}
	if !Ly.walk.FFN.FFN.MoE.SharedUngated && !batchableKind(Ly.shGateW.kind, false) {
		return false
	}
	return true
}

// moeRouteRowsBlock is moe_route_rows's block width: one thread a row.
const moeRouteRowsBlock = 32

// moeExpertMajorState is the working set of one prefillMoEExpertMajorRun: the per-row quantized activations and routing
// weights, and the rank-indexed accumulators that are folded in rank order.
type moeExpertMajorState struct {
	M, hidden, moeInter, topK int
	mqAll, mScAll, wgtAll     Buffer   // per-row scratch: mqAll[row]=quantized activation, mScAll[row]=its scale, wgtAll[row*topK+j]=routing weight
	scratch                   []Buffer // rank-indexed [M,hidden] unweighted expert outputs, len topK
	hostIdx                   []uint32 // [M*topK], this chunk's routed expert ids
	emSlots                   Buffer   // [cacheSlots]: identity slot table [0, 1, ..., cacheSlots-1], indexed via Buffer.At(slot*4)
}

// uploadSlotTable allocates and uploads an identity slot table [0, 1, ..., n-1] once so per-expert launches bind
// emSlots.At(slotNo*4) without a synchronous pageable host upload per expert.
func (r *cudaResident) uploadSlotTable(au func(int) Buffer) (Buffer, error) {
	n := max(r.cacheSlots, 1)
	ids := make([]uint32, n)
	for i := range ids {
		ids[i] = uint32(i)
	}
	buf := au(n)
	if err := gpu.Upload(buf, ids); err != nil {
		return Buffer{}, err
	}
	return buf, nil
}

// prefillMoEExpertMajorEligible reports whether layer Ly can take the expert-major path at all, checked once per layer
// before the row loop so a decline builds no state.
func (r *cudaResident) prefillMoEExpertMajorEligible(Ly *cudaLayer) bool {
	if !r.prefillExpertMajorEnabled() || !Ly.isMoE || Ly.g4moe || r.gptOssRoute != (Pipeline{}) {
		return false
	}
	if r.expBiasArg(Ly) != (Buffer{}) || r.expDownBiasArg(Ly) != (Buffer{}) {
		return false // gpt-oss per-expert bias table — not verified against the one-entry slot scheme below
	}
	if !r.cacheExperts || Ly.expCache == nil {
		return false // the mechanism this exists for (bounded slots forcing repeat DMA) requires C′ to be on
	}
	return r.bMoeFold != (Pipeline{}) // the fold kernel did not load: the per-row loop is the exact path
}

// prefillMoEExpertMajorRun replaces the per-row `for m := range M { segBFFN; layerTail }` loop for one MoE layer of one
// prefill chunk: route every row, bucket by expert, run the expert-grouped compute into rank-indexed scratch, and fold
// each row in rank order into xB. Callers must have confirmed prefillMoEExpertMajorEligible(Ly). Once called it returns
// an error rather than declining (loadRoutedExperts's propagate-don't-swallow convention): a mid-chunk failure has
// nowhere safe to fall back to without redoing routing.
func (r *cudaResident) prefillMoEExpertMajorRun(ctx interface{ Err() error }, Ly *cudaLayer, xB Buffer, M, hidden int) error {
	defer r.onLine(mem.LineScratch)()
	st := &moeExpertMajorState{M: M, hidden: hidden, moeInter: r.moeInter, topK: r.topK}
	var actScratch, routeScratch []Buffer
	releaseList := func(list *[]Buffer) {
		for _, b := range *list {
			r.dev.ReleaseBuf(b)
		}
		clear(*list)
		*list = (*list)[:0]
	}
	defer func() {
		releaseList(&routeScratch)
		releaseList(&actScratch)
	}()
	afAct := func(n int) Buffer { b := r.af(n); actScratch = append(actScratch, b); return b }
	aiAct := func(n int) Buffer { b := r.ai(n); actScratch = append(actScratch, b); return b }
	afRoute := func(n int) Buffer { b := r.af(n); routeScratch = append(routeScratch, b); return b }
	auRoute := func(n int) Buffer { b := r.au32(n); routeScratch = append(routeScratch, b); return b }

	st.mqAll = aiAct(M * hidden / 4)
	st.mScAll = afAct(M)
	st.wgtAll = afRoute(M * r.topK)
	idxAll := auRoute(M * r.topK) // the route kernel writes each row's expert ids here; read back ONCE after the loop
	var slotErr error
	if st.emSlots, slotErr = r.uploadSlotTable(auRoute); slotErr != nil {
		return slotErr
	}
	st.scratch = make([]Buffer, r.topK)
	grouped := r.prefillMoERowsEligible()
	if grouped {
		// One allocation, rank j at offset j*M*hidden: the grouped down GEMV addresses a (row, rank) output by one row index.
		all := afRoute(r.topK * M * hidden)
		for j := range st.scratch {
			st.scratch[j] = all.At(j * M * hidden * 4)
		}
	} else {
		for j := range st.scratch {
			// Not zeroed: every (row, rank) is routed to exactly one expert, whose plain-store GEMV below writes all of that row's
			// hidden elements before the fold reads them.
			st.scratch[j] = afRoute(M * hidden)
		}
	}
	st.hostIdx = make([]uint32, M*r.topK)

	tp := r.profTic() // the moePart timer: each lap charges the time since the previous one
	if e := r.moeRouteRows(ctx, Ly, xB, st, idxAll, M, hidden); e != nil {
		return e
	}

	experts, byExpert := moecache.GroupByExpert(st.hostIdx, M, r.topK)
	c := Ly.expCache
	// Any order of experts gives the same residual: each (row, rank) output has its own scratch row and the fold runs in rank order.
	moecache.AdmissionOrder(experts, byExpert, c)
	tp = r.profMoeLap(moeRoutePart, tp)

	gu := 2 * r.moeInter
	// admitExpert makes expert e resident in a cache slot (one DMA if it missed) and returns its slot-index device view.
	// With the overlap resources it queues the miss on the DMA stream and the expert's launches wait for it on the
	// device (prefillDMAExpert), so the copy runs under the launches already queued; without them it uploads and waits.
	dma := r.prefillDMABegin()
	prevSlot := -1
	r.pfAdmits = r.pfAdmits[:0]
	admitExpert := func(e uint32) (Buffer, error) {
		if dma && prevSlot >= 0 {
			// the launches queued since the last admit are the last readers of prevSlot so far
			if ee := r.stream.Record(r.pfUse[prevSlot]); ee != nil {
				return Buffer{}, ee
			}
			r.pfUsed[prevSlot] = true
		}
		slotNo, hit := c.Admit(e)
		prevSlot = slotNo
		if r.pfRunHook != nil {
			r.pfAdmits = append(r.pfAdmits, pfAdmit{e, slotNo, hit, dma && !hit && r.pfUsed[slotNo], len(byExpert[e])})
		}
		if !hit {
			tp = r.profMoeLap(moeExpertPart, tp)
			var ue error
			if dma {
				ue = r.prefillDMAExpert(Ly, int(e), slotNo)
			} else {
				r.expBatch = r.expBatch[:0]
				r.appendExpertSlot(&Ly.expGU, int(e), slotNo)
				r.appendExpertSlot(&Ly.expDown, int(e), slotNo)
				ue = gpu.UploadBatch(r.expBatch)
				if pe := r.permuteQueued(ue != nil); ue == nil {
					ue = pe
				}
			}
			if ue != nil {
				c.Unadmit(slotNo, e)
				return Buffer{}, ue
			}
			tp = r.profMoeLap(moeAdmitPart, tp)
		}
		return st.emSlots.At(slotNo * 4), nil
	}
	var ce error
	if grouped {
		ce = r.moeExpertsGrouped(ctx, Ly, st, experts, byExpert, admitExpert, M, gu)
	} else {
		ce = r.moeExpertsPerPair(ctx, Ly, st, experts, byExpert, admitExpert, hidden, gu)
	}
	if ce != nil {
		return ce
	}
	if dma {
		r.pfDMACheck(Ly)
	}
	tp = r.profMoeLap(moeExpertPart, tp)

	// --- Phase 3: fold each row in RANK order with the per-row kernel's own fused multiply-add: topK launches, each over all
	// M rows on one stream, so launch order is per-row term order (the per-row path's j = 0..topK-1). ---
	for j := 0; j < r.topK; j++ {
		if e := r.launch(r.bMoeFold, LaunchConfig{GridX: uint32((M*hidden + 255) / 256), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(xB), Arg(st.scratch[j]), Arg(st.wgtAll), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(r.topK)),
			gpu.ArgValue(int32(hidden)), gpu.ArgValue(int32(M*hidden))); e != nil {
			return e
		}
	}
	tp = r.profMoeLap(moeFoldPart, tp)
	// Release the routed rank accumulators and routing tables before running the shared expert so shared-expert scratch
	// sits underneath the routed phase's peak VRAM footprint.
	releaseList(&routeScratch)

	if Ly.walk.FFN.FFN.MoE.SharedIntermediateDim > 0 {
		if r.prefillSharedExpertRowsEligible(Ly) {
			if e := r.moeSharedExpertRows(ctx, Ly, st.mqAll, st.mScAll, xB, M, hidden); e != nil {
				return e
			}
		} else {
			for m := range M {
				if e := ctx.Err(); e != nil {
					return e
				}
				if e := r.sharedExpert(Ly, st.mqAll.At(m*hidden/4*4), st.mScAll.At(m*4), xB.At(m*hidden*4)); e != nil {
					return e
				}
			}
		}
	}
	r.profMoeLap(moeSharedPart, tp)
	if r.pfRunHook != nil {
		_ = r.stream.Sync()
		r.pfRunHook(Ly.idx, M, xB, st.hostIdx, r.pfAdmits)
	}
	cudaMoeExpertMajorRuns++
	return nil
}

// pfAdmit is one admit of an expert-major run, for the race hunt's log.
type pfAdmit struct {
	e      uint32
	slot   int
	hit    bool
	waited bool // a miss whose copy waits on the device for the slot's previous reader in this run
	pairs  int
}

// moeRouteRows is phase 1 of prefillMoEExpertMajorRun: it routes every row of the chunk, its quantized activation stored into
// st.mqAll/st.mScAll and its expert ids and weights into idxAll/st.wgtAll, then reads the ids back to st.hostIdx once.
func (r *cudaResident) moeRouteRows(ctx interface{ Err() error }, Ly *cudaLayer, xB Buffer, st *moeExpertMajorState, idxAll Buffer, M, hidden int) error {
	batchedNorm := !r.actG32 && !r.layerNorm && r.bRms != (Pipeline{})
	if batchedNorm {
		if e := r.bRmsB(xB, Ly.postNorm, hidden, st.mqAll, st.mScAll, M); e != nil {
			return e
		}
	}
	// The batched router takes every row's logits in one GEMV launch and routes them in one more; each row's values are the
	// per-row kernels', bit for bit (TestMoERows_routerEqualsPerRow).
	routeRows := !r.routeRowsOff && r.bRouterRows != (Pipeline{}) && r.bRouteRows != (Pipeline{})
	var logits Buffer
	if routeRows {
		logits = r.af(M * r.nE)
		defer r.dev.ReleaseBuf(logits)
	}
	for m := range M {
		if batchedNorm && routeRows {
			break // nothing is left to do row by row
		}
		if e := ctx.Err(); e != nil {
			return e
		}
		qOff, sOff := st.mqAll.At(m*hidden/4*4), st.mScAll.At(m*4)
		if !batchedNorm {
			if e := r.rms(xB.At(m*hidden*4), Ly.postNorm, qOff, sOff); e != nil {
				return e
			}
		}
		if routeRows {
			continue
		}
		if e := r.launch(r.fRouterGemv, LaunchConfig{GridX: uint32(r.nE), GridY: 1, GridZ: 1,
			BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			Arg(Ly.routerW), Arg(qOff), Arg(sOff), gpu.ArgValue(int32(r.nE)),
			gpu.ArgValue(int32(r.hidden)), Arg(r.rLogits)); e != nil {
			return e
		}
		if e := r.launch(r.fRoute, onecfg(1, 0),
			Arg(r.rLogits), Arg(Ly.routerB), Arg(idxAll.At(m*r.topK*4)), Arg(st.wgtAll.At(m*r.topK*4)),
			gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(r.topK)), gpu.ArgValue(r.moeSigmoid),
			gpu.ArgValue(r.moeNormTopK), gpu.ArgValue(r.moeScale),
			gpu.ArgValue(int32(r.nGroup)), gpu.ArgValue(int32(r.topkGroup))); e != nil {
			return e
		}
	}
	if routeRows {
		if e := r.launch(r.bRouterRows, LaunchConfig{GridX: uint32(r.nE), GridY: uint32(M), GridZ: 1,
			BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			Arg(Ly.routerW), Arg(st.mqAll), Arg(st.mScAll), gpu.ArgValue(int32(r.nE)),
			gpu.ArgValue(int32(r.hidden)), Arg(logits)); e != nil {
			return e
		}
		if e := r.launch(r.bRouteRows, LaunchConfig{GridX: uint32((M + moeRouteRowsBlock - 1) / moeRouteRowsBlock), GridY: 1, GridZ: 1,
			BlockX: moeRouteRowsBlock, BlockY: 1, BlockZ: 1},
			Arg(logits), Arg(Ly.routerB), Arg(idxAll), Arg(st.wgtAll),
			gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(r.topK)), gpu.ArgValue(r.moeSigmoid),
			gpu.ArgValue(r.moeNormTopK), gpu.ArgValue(r.moeScale),
			gpu.ArgValue(int32(r.nGroup)), gpu.ArgValue(int32(r.topkGroup)), gpu.ArgValue(int32(M))); e != nil {
			return e
		}
	}
	if e := r.stream.Sync(); e != nil {
		return e
	}
	if e := gpu.Download(idxAll, st.hostIdx); e != nil {
		return e
	}
	return nil
}

// launchGluSplitRows dispatches glu_quant_rows over rows of a contiguous [rows, 2*inter] gate||up buffer (gate at 0,
// up at inter), matching launchGluSplit bit for bit on each row.
func (r *cudaResident) launchGluSplitRows(gu Buffer, inter, rows int, outQ, outSc, outScr Buffer) error {
	return r.launch(r.bGluRows, LaunchConfig{GridX: uint32(rows), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 32 * 4},
		Arg(gu), gpu.ArgValue(int32(2*inter)), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(inter)), gpu.ArgValue(int32(inter)),
		gpu.ArgValue(r.act), Arg(outQ), Arg(outSc), Arg(outScr))
}

// moeSharedExpertRows batches layer Ly's always-on shared expert across all M rows using exact batched GEMVs and
// glu_quant_rows so shGU, shDown, and shGateW are read once per chunk instead of M times while preserving per-row
// bit-identity with sharedExpert.
func (r *cudaResident) moeSharedExpertRows(ctx interface{ Err() error }, Ly *cudaLayer, mqAll, mScAll, xB Buffer, M, hidden int) error {
	var shScratch []Buffer
	defer func() {
		for _, b := range shScratch {
			r.dev.ReleaseBuf(b)
		}
	}()
	af := func(n int) Buffer { b := r.af(n); shScratch = append(shScratch, b); return b }
	ai := func(n int) Buffer { b := r.ai(n); shScratch = append(shScratch, b); return b }

	bGemvExact := func(wt cudaWQ, a, as, dst Buffer, accum int32) error {
		prev := r.forceExactKernels
		r.forceExactKernels = true
		err := r.bGemvRows(wt, a, as, ArgNull(), dst, M, accum)
		r.forceExactKernels = prev
		return err
	}

	shGUAll := af(M * 2 * r.sharedInter)
	shQAll := ai(M * r.sharedInter / 4)
	shScAll := af(M)
	shScrAll := af(M * r.sharedInter)

	if e := bGemvExact(Ly.shGU, mqAll, mScAll, shGUAll, 0); e != nil {
		return e
	}
	if e := r.launchGluSplitRows(shGUAll, r.sharedInter, M, shQAll, shScAll, shScrAll); e != nil {
		return e
	}
	if Ly.walk.FFN.FFN.MoE.SharedUngated {
		return bGemvExact(Ly.shDown, shQAll, shScAll, xB, 1)
	}
	shDownAll := af(M * hidden)
	shGlAll := af(M)
	if e := bGemvExact(Ly.shDown, shQAll, shScAll, shDownAll, 0); e != nil {
		return e
	}
	if e := bGemvExact(Ly.shGateW, mqAll, mScAll, shGlAll, 0); e != nil {
		return e
	}
	for m := range M {
		if e := ctx.Err(); e != nil {
			return e
		}
		if e := r.launch(r.fSharedCombine, g1cfg(hidden, 256),
			Arg(xB.At(m*hidden*4)), Arg(shDownAll.At(m*hidden*4)), Arg(shGlAll.At(m*4)),
			gpu.ArgValue(int32(hidden)), gpu.ArgValue(int32(0))); e != nil {
			return e
		}
	}
	return nil
}

// moeExpertsGrouped runs prefillMoEExpertMajorRun's experts on the grouped kernels (moe_rows.cu): the chunk's (row, rank) pairs
// sorted by expert, three launches per expert into the rank-major scratch. Temporary buffers are sized to maxPairs (rather than M)
// and released before the function returns.
func (r *cudaResident) moeExpertsGrouped(ctx interface{ Err() error }, Ly *cudaLayer, st *moeExpertMajorState, experts []uint32, byExpert map[uint32][]moecache.Pair, admitExpert func(uint32) (Buffer, error), M, gu int) error {
	var grpScratch []Buffer
	defer func() {
		for _, b := range grpScratch {
			r.dev.ReleaseBuf(b)
		}
	}()
	af := func(n int) Buffer { b := r.af(n); grpScratch = append(grpScratch, b); return b }
	ai := func(n int) Buffer { b := r.ai(n); grpScratch = append(grpScratch, b); return b }
	au := func(n int) Buffer { b := r.au32(n); grpScratch = append(grpScratch, b); return b }

	nPairs := M * r.topK
	pairRow := make([]uint32, 0, nPairs)  // activation row of pair p
	pairDst := make([]uint32, 0, nPairs)  // output row of pair p in the rank-major scratch: rank*M + row
	start := make([]int, 0, len(experts)) // first pair of each expert
	maxPairs := 1
	for _, e := range experts {
		start = append(start, len(pairRow))
		pairs := byExpert[e]
		if len(pairs) > maxPairs {
			maxPairs = len(pairs)
		}
		for _, s := range pairs {
			pairRow = append(pairRow, uint32(s.Row))
			rank := s.Rank
			if moeRowsPlantRankSwapForTest {
				rank = (rank + 1) % r.topK
			}
			pairDst = append(pairDst, uint32(rank*M+s.Row))
		}
	}
	dRow, dDst := au(nPairs), au(nPairs)
	if ue := gpu.Upload(dRow, pairRow); ue != nil {
		return ue
	}
	if ue := gpu.Upload(dDst, pairDst); ue != nil {
		return ue
	}
	tmpGU := af(maxPairs * gu) // gate||up of the pairs of the expert being run, compact
	tq := ai(maxPairs * r.moeInter / 4)
	tsc := af(maxPairs)
	tscr := af(maxPairs * r.moeInter)
	for i, e := range experts {
		if ce := ctx.Err(); ce != nil {
			return ce
		}
		emSlot, ae := admitExpert(e)
		if ae != nil {
			return ae
		}
		p0, n := start[i], len(byExpert[e])
		for range r.pfSlow { // the same plain store as the launch below, so the result is unchanged
			if le := r.launchMoeGroup(gu, n,
				Arg(Ly.expGU.W), Arg(st.mqAll), Arg(Ly.expGU.ws16), Arg(st.mScAll), Arg(emSlot),
				gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(r.hidden/8)), gpu.ArgValue(int32(r.hidden/32)),
				Arg(dRow.At(p0*4)), ArgNull(), gpu.ArgValue(int32(n)), Arg(tmpGU)); le != nil {
				return le
			}
		}
		if le := r.launchMoeGroup(gu, n,
			Arg(Ly.expGU.W), Arg(st.mqAll), Arg(Ly.expGU.ws16), Arg(st.mScAll), Arg(emSlot),
			gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(r.hidden/8)), gpu.ArgValue(int32(r.hidden/32)),
			Arg(dRow.At(p0*4)), ArgNull(), gpu.ArgValue(int32(n)), Arg(tmpGU)); le != nil {
			return le
		}
		if le := r.launchGluSplitRows(tmpGU, r.moeInter, n, tq, tsc, tscr); le != nil {
			return le
		}
		if le := r.launchMoeGroup(r.hidden, n,
			Arg(Ly.expDown.W), Arg(tq), Arg(Ly.expDown.ws16), Arg(tsc), Arg(emSlot),
			gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(int32(r.moeInter/8)), gpu.ArgValue(int32(r.moeInter/32)),
			ArgNull(), Arg(dDst.At(p0*4)), gpu.ArgValue(int32(n)), Arg(st.scratch[0])); le != nil {
			return le
		}
	}
	if r.pfDMAMode == 3 {
		if se := r.stream.Sync(); se != nil {
			return se
		}
	}
	cudaMoeRowsRuns++
	return nil
}

// moeExpertsPerPair runs prefillMoEExpertMajorRun's experts one (row, rank) pair at a time on the per-row kernels, each down
// projection stored unweighted into its rank's scratch row.
func (r *cudaResident) moeExpertsPerPair(ctx interface{ Err() error }, Ly *cudaLayer, st *moeExpertMajorState, experts []uint32, byExpert map[uint32][]moecache.Pair, admitExpert func(uint32) (Buffer, error), hidden, gu int) error {
	for _, e := range experts {
		if e := ctx.Err(); e != nil {
			return e
		}
		emSlot, ae := admitExpert(e)
		if ae != nil {
			return ae
		}
		for _, s := range byExpert[e] {
			qOff, sOff := st.mqAll.At(s.Row*hidden/4*4), st.mScAll.At(s.Row*4)
			if e := r.launch(r.fMoEGemv, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(Ly.expGU.W), Arg(qOff), Arg(Ly.expGU.ws16), Arg(sOff), Arg(emSlot), gpu.ArgValue(int32(0)),
				gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(r.hidden/8)), gpu.ArgValue(int32(r.hidden/32)),
				Arg(r.moeGU)); e != nil {
				return e
			}
			if e := r.launchGluSplitExpert(r.moeGU, r.moeInter, r.moeQ, r.moeSc, r.moeScr, Buffer{}, 0); e != nil {
				return e
			}
			// The down projection, stored unweighted: gemv_w4a8_moe is gemv_w4a8_moe_wacc's reduction with dst = facc*aScale.
			dstOff := st.scratch[s.Rank].At(s.Row * hidden * 4)
			if e := r.launch(r.fMoEGemv, LaunchConfig{GridX: uint32((r.hidden + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(Ly.expDown.W), Arg(r.moeQ), Arg(Ly.expDown.ws16), Arg(r.moeSc), Arg(emSlot), gpu.ArgValue(int32(0)),
				gpu.ArgValue(int32(r.hidden)), gpu.ArgValue(int32(r.hidden)),
				gpu.ArgValue(int32(r.moeInter/8)), gpu.ArgValue(int32(r.moeInter/32)), Arg(dstOff)); e != nil {
				return e
			}
		}
	}

	return nil
}

// prefillDMABegin reports whether this expert-major call queues its cache misses on the DMA stream (prefillDMAExpert),
// and prepares the per-slot events and the staging buffer for it. It needs the overlap resources decode's C′ path
// builds, and, for a bundle whose expert bytes are pageable, a staging buffer that holds one expert. The caller's
// route phase has read the routing back, so both streams are idle here.
func (r *cudaResident) prefillDMABegin() bool {
	if !r.overlap || r.prefillDMAOff || r.evMiss == nil {
		return false
	}
	if n := r.prefillDMAStageNeed(); n > 0 && (r.dmaStage == nil || n > len(r.dmaStage.Slice())) {
		return false
	}
	for len(r.pfUse) < r.cacheSlots {
		u, e1 := r.dev.NewEvent()
		l, e2 := r.dev.NewEvent()
		if e1 != nil || e2 != nil {
			return false
		}
		r.pfUse, r.pfLoad = append(r.pfUse, u), append(r.pfLoad, l)
	}
	if r.dmaQ.Sync() != nil {
		return false
	}
	r.dmaStageOff = 0
	r.pfUsed = append(r.pfUsed[:0], make([]bool, r.cacheSlots)...)
	return true
}

// prefillDMAStageNeed is the staging bytes one expert of the widest routed layer takes: the weight words of a bundle
// whose expert bytes are pageable, which dmaExpertSlot copies through the pinned staging buffer.
func (r *cudaResident) prefillDMAStageNeed() int {
	need := 0
	for i := range r.layers {
		L := &r.layers[i]
		if !L.isMoE {
			continue
		}
		n := 0
		for _, w := range []*cudaWQ{&L.expGU, &L.expDown} {
			if w.giw != nil && len(w.giw.w) > 0 && w.giw.w[0].Buffer() == (Buffer{}) {
				n += w.perExpertW * 4
				if r.pfDMAMode == 5 || r.pfDMAMode == 7 {
					n += w.perExpertS * 2
				}
			}
		}
		need = max(need, n)
	}
	return need
}

// prefillDMAExpert queues expert e's copy into slot on the DMA stream and makes r.stream wait for it on the device, with
// no host wait: the copy runs while the launches queued before it execute. The copy itself waits for the last launch
// queued so far that reads the slot's previous occupant (pfUse), so it cannot overwrite weights a queued launch has yet
// to read. A staging buffer that cannot take the expert is drained first, which bounds how far the copies run ahead.
func (r *cudaResident) prefillDMAExpert(Ly *cudaLayer, e, slot int) error {
	if r.pfUsed[slot] {
		if r.pfDMAMode == 1 {
			if err := r.pfUse[slot].Sync(); err != nil {
				return err
			}
		} else if err := r.dmaQ.Wait(r.pfUse[slot]); err != nil {
			return err
		}
	}
	if r.pfDMAMode == 2 {
		r.dmaStageOff = len(r.dmaStage.Slice()) // no piece fits: every copy is the direct one
	} else if n := r.prefillDMAStageNeed(); n > 0 && r.dmaStageOff+n > len(r.dmaStage.Slice()) {
		if err := r.dmaQ.Sync(); err != nil {
			return err
		}
		r.dmaStageOff = 0
	}
	if r.pfDMAVerify != nil {
		r.pfDMAMissed = append(r.pfDMAMissed, pfDMAMiss{slot, uint32(e)})
	}
	if err := r.dmaExpertSlot(&Ly.expGU, e, slot); err != nil {
		return err
	}
	if err := r.dmaExpertSlot(&Ly.expDown, e, slot); err != nil {
		return err
	}
	if err := r.dmaQ.Record(r.pfLoad[slot]); err != nil {
		return err
	}
	if r.pfDMAMode == 4 {
		if err := r.pfLoad[slot].Sync(); err != nil {
			return err
		}
	}
	return r.stream.Wait(r.pfLoad[slot])
}

type pfDMAMiss struct {
	slot int
	e    uint32
}

// pfDMACheck (race hunt) drains both streams and compares every slot this run filled, and still holds, with its source:
// the mapping's words permuted as w4_nibble_permute permutes them, and its scales.
func (r *cudaResident) pfDMACheck(Ly *cudaLayer) {
	if r.pfDMAVerify == nil || len(r.pfDMAMissed) == 0 {
		return
	}
	_ = r.stream.Sync()
	_ = r.dmaQ.Sync()
	c := Ly.expCache
	for _, m := range r.pfDMAMissed {
		if !c.Resident(m.e) { // evicted later in the run; an expert is admitted once a run, so a resident one is still in its slot
			continue
		}
		for wi, w := range []*cudaWQ{&Ly.expGU, &Ly.expDown} {
			g := w.giw
			if g == nil {
				continue
			}
			var srcW, srcS []byte
			for i := int(m.e) * g.per; i < (int(m.e)+1)*g.per; i++ {
				srcW = append(srcW, g.w[i].Bytes()...)
				if g.s != nil {
					srcS = append(srcS, g.s[i].Bytes()...)
				}
			}
			gotW := make([]uint32, len(srcW)/4)
			if e := gpu.Download(w.W.At(m.slot*w.perExpertW*4), gotW); e != nil {
				r.pfDMAVerify(Ly.idx, m.slot, m.e, "download W: "+e.Error(), wi)
				continue
			}
			for i := range gotW {
				x := uint32(srcW[4*i]) | uint32(srcW[4*i+1])<<8 | uint32(srcW[4*i+2])<<16 | uint32(srcW[4*i+3])<<24
				var o uint32
				for k := 0; k < 8; k++ {
					p := 2 * k
					if k >= 4 {
						p = 2*(k-4) + 1
					}
					o |= ((x >> (4 * k)) & 0xF) << (4 * p)
				}
				if !w.native && gotW[i] != o || w.native && gotW[i] != x {
					what := "W differs"
					if gotW[i] == x {
						what = "W not permuted"
					}
					r.pfDMAVerify(Ly.idx, m.slot, m.e, fmt.Sprintf("stack %d: %s", wi, what), i)
					break
				}
			}
			if len(srcS) > 0 {
				gotS := make([]uint16, len(srcS)/2)
				if e := gpu.Download(w.ws16.At(m.slot*w.perExpertS*2), gotS); e != nil {
					r.pfDMAVerify(Ly.idx, m.slot, m.e, "download S: "+e.Error(), wi)
					continue
				}
				for i := range gotS {
					if gotS[i] != uint16(srcS[2*i])|uint16(srcS[2*i+1])<<8 {
						r.pfDMAVerify(Ly.idx, m.slot, m.e, fmt.Sprintf("stack %d: scales differ", wi), i)
						break
					}
				}
			}
		}
	}
	r.pfDMAMissed = r.pfDMAMissed[:0]
}
