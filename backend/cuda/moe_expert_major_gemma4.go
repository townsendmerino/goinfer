//go:build cuda

package cuda

import (
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
)

// Gemma-4 extension of moe_expert_major.go's expert-major restructuring (docs/measurements/p20-expert-major-2026-09-21.md).
//
// gemma4MoeMLPPre/Post (resident.go) is a parallel dense||MoE FFN, structurally different from the generic
// moeMLPPre/Post:
//
//	x1 = postFFNNorm1( mlpDown( geluTanh(mlpGate·xd)·(mlpUp·xd) ) )      xd = preFFNNorm(h)   [dense]
//	rn = rmsnorm_nw(h); logits = RouterProjScaled·rn; idx,wgt = route    wgt *= perExpertScale[idx]
//	x2 = postFFNNorm2( Σ_j wgt[j]·expertDown_j(geluTanh(gu_j)·up_j) )    xe = preFFNNorm2(h)  [MoE]
//	h  = (h + postFFNNorm(x1 + x2)) · layerScalar                                             [join]
//
// Same mechanism as the generic file (route every row first, bucket by expert, order admission for cache locality,
// admit/DMA each distinct expert once with async DMA overlap, run grouped expert GEMVs into rank-indexed scratch, and
// fold each row's topK terms in rank order with moe_fold_wacc), but the fold accumulates into a per-row g4x2 buffer,
// not the residual xB, because gemma4's join (normF32(g4x2), x1+=x2, normF32, h+=comb, *layerScalar) runs afterward.
// The dense branch (x1), router (idxAll/wgtAll), MoE input norm (xe), and join all run batched with exact kernels,
// preserving bit-identity with the per-row path.

// prefillGemma4ExpertMajorEligible mirrors prefillMoEExpertMajorEligible's shape for g4moe layers.
// No shared-expert / gpt-oss-bias exclusion needed here — gemma4's join has neither.
func (r *cudaResident) prefillGemma4ExpertMajorEligible(Ly *cudaLayer) bool {
	return r.prefillExpertMajorEnabled() && Ly.g4moe && r.cacheExperts && Ly.expCache != nil && r.bMoeFold != (Pipeline{})
}

// prefillGemma4DenseRowsEligible reports whether layer Ly's parallel dense FFN branch can run across all M rows using
// exact batched GEMVs, rmsnorm_quant_batched, glu_quant_batched, and rmsnorm_f32_batched while staying bit-identical to
// the per-row dense branch.
func (r *cudaResident) prefillGemma4DenseRowsEligible(p *prefillPass, Ly *cudaLayer) bool {
	M, hidden := p.M, p.hidden
	return !r.g4BatchOff && !r.actG32 && !r.layerNorm && r.bRms != (Pipeline{}) && r.bSw != (Pipeline{}) && r.bNormF32 != (Pipeline{}) &&
		r.inter > 0 && r.inter%4 == 0 &&
		p.mqB.Len() >= M*hidden/4*4 && p.mScB.Len() >= M*4 &&
		p.gOb.Len() >= M*r.inter*4 && p.uOb.Len() >= M*r.inter*4 &&
		p.dqB.Len() >= M*r.inter/4*4 && p.dScB.Len() >= M*4 &&
		batchableKind(Ly.g.kind, false) && batchableKind(Ly.u.kind, false) && batchableKind(Ly.d.kind, false)
}

// prefillGemma4ExpertMajorRun replaces the per-row `for m := range M { segBFFN; layerTail }` loop
// for one gemma4 MoE layer of one prefill chunk. See cuda/moe_expert_major.go's header for the
// bit-identity argument this reuses unchanged (fold in rank order, one sequential launch per rank,
// same CUDA stream).
func (r *cudaResident) prefillGemma4ExpertMajorRun(p *prefillPass, Ly *cudaLayer) error {
	defer r.onLine(mem.LineScratch)()
	if err := r.drainCPUCopies(); err != nil { // this path writes the expert slots
		return err
	}
	ctx, xB, M, hidden := p.ctx, p.xB, p.M, p.hidden
	st := &moeExpertMajorState{M: M, hidden: hidden, moeInter: r.moeInter, topK: r.topK}
	var joinScratch, routeScratch []Buffer
	releaseList := func(list *[]Buffer) {
		for _, b := range *list {
			r.dev.ReleaseBuf(b)
		}
		clear(*list)
		*list = (*list)[:0]
	}
	defer func() {
		releaseList(&routeScratch)
		releaseList(&joinScratch)
	}()
	afJoin := func(n int) Buffer { b := r.af(n); joinScratch = append(joinScratch, b); return b }
	aiJoin := func(n int) Buffer { b := r.ai(n); joinScratch = append(joinScratch, b); return b }
	afRoute := func(n int) Buffer { b := r.af(n); routeScratch = append(routeScratch, b); return b }
	auRoute := func(n int) Buffer { b := r.au32(n); routeScratch = append(routeScratch, b); return b }

	// Reuse the pass's sandwich temp and FFN norm buffers (idle during stepMoE) to limit peak device scratch alongside
	// st.scratch and moeExpertsGrouped's compact pair buffers.
	var g4x1All Buffer
	if p.sbB.Len() >= M*hidden*4 {
		g4x1All = p.sbB
	} else {
		g4x1All = afJoin(M * hidden)
	}
	if !r.actG32 && p.mqB.Len() >= M*hidden/4*4 && p.mScB.Len() >= M*4 {
		st.mqAll, st.mScAll = p.mqB, p.mScB
	} else {
		st.mqAll, st.mScAll = aiJoin(M*hidden/4), afJoin(M)
	}
	st.wgtAll = afRoute(M * r.topK)
	idxAll := auRoute(M * r.topK)
	st.hostIdx = make([]uint32, M*r.topK)

	tp := r.profTic()
	// --- Phase 1a: dense branch (-> g4x1All). Runs before g4preFFN2 so it can reuse p.mqB/p.mScB. ---
	if e := r.gemma4DenseRows(p, Ly, g4x1All); e != nil {
		return e
	}
	// --- Phase 1b: router (-> idxAll, st.wgtAll) and MoE input norm (-> st.mqAll, st.mScAll).
	// Temporary router scratch (g4rnAll, logits) is released after sync, before st.scratch is allocated. ---
	if e := r.gemma4MoeRouteRows(ctx, Ly, xB, st, idxAll, M, hidden); e != nil {
		return e
	}

	experts, byExpert := moecache.GroupByExpert(st.hostIdx, M, r.topK)
	c := Ly.expCache
	if !r.g4BatchOff {
		moecache.AdmissionOrder(experts, byExpert, c)
	}
	tp = r.profMoeLap(moeRoutePart, tp)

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
			// Not zeroed: every (row, rank) is routed to exactly one expert, whose plain-store GEMV writes the whole row.
			st.scratch[j] = afRoute(M * hidden)
		}
	}

	gu := 2 * r.moeInter
	dma := r.prefillDMABegin()
	prevSlot := -1
	admitExpert := func(e uint32) (Buffer, error) {
		if dma && prevSlot >= 0 {
			if ee := r.stream.Record(r.pfUse[prevSlot]); ee != nil {
				return Buffer{}, ee
			}
			r.pfUsed[prevSlot] = true
		}
		slotNo, hit := c.Admit(e)
		prevSlot = slotNo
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
	tp = r.profMoeLap(moeExpertPart, tp)

	// --- Phase 3: fold every row's topK terms into g4x2All in rank order, with the per-row kernel's fused multiply-add. The
	// accumulator starts at +0, as gemma4MoeMLPPost's g4x2 does. ---
	g4x2All := afJoin(M * hidden)
	if e := r.stream.ZeroAsync(g4x2All, M*hidden*4); e != nil { // on r.stream, so it is ordered before the fold
		return e
	}
	for j := range r.topK {
		if e := r.launch(r.bMoeFold, LaunchConfig{GridX: uint32((M*hidden + 255) / 256), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(g4x2All), Arg(st.scratch[j]), Arg(st.wgtAll), gpu.ArgValue(int32(j)), gpu.ArgValue(int32(r.topK)),
			gpu.ArgValue(int32(hidden)), gpu.ArgValue(int32(M*hidden))); e != nil {
			return e
		}
	}
	releaseList(&routeScratch)

	// --- Phase 4: gemma4MoeMLPPost's join across all M rows. ---
	if !r.g4BatchOff && r.bNormF32 != (Pipeline{}) && r.bRes != (Pipeline{}) {
		if e := r.bNormF32B(g4x2All, Ly.g4postFFN2, hidden, M); e != nil {
			return e
		}
		if e := r.launch(r.bRes, LaunchConfig{GridX: p.residMN, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(g4x1All), Arg(g4x2All), gpu.ArgValue(int32(M*hidden))); e != nil { // x1 += x2
			return e
		}
		if e := r.bNormF32B(g4x1All, Ly.g4postFFN, hidden, M); e != nil { // x1 = postFFNNorm(x1 + x2)
			return e
		}
		if e := r.launch(r.bRes, LaunchConfig{GridX: p.residMN, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(xB), Arg(g4x1All), gpu.ArgValue(int32(M*hidden))); e != nil { // x = h + comb
			return e
		}
		if e := r.launch(r.fScaleVec, LaunchConfig{GridX: p.residMN, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(xB), gpu.ArgValue(Ly.layerScalar), gpu.ArgValue(int32(M*hidden))); e != nil {
			return e
		}
	} else {
		for m := range M {
			if e := ctx.Err(); e != nil {
				return e
			}
			xm := xB.At(m * hidden * 4)
			x1m := g4x1All.At(m * hidden * 4)
			x2m := g4x2All.At(m * hidden * 4)
			if e := r.normF32(x2m, Ly.g4postFFN2); e != nil {
				return e
			}
			if e := r.launch(r.fRes, g1cfg(r.hidden, 256), Arg(x1m), Arg(x2m), gpu.ArgValue(int32(r.hidden))); e != nil { // x1 += x2
				return e
			}
			if e := r.normF32(x1m, Ly.g4postFFN); e != nil { // x1 = postFFNNorm(x1 + x2)
				return e
			}
			if e := r.launch(r.fRes, g1cfg(r.hidden, 256), Arg(xm), Arg(x1m), gpu.ArgValue(int32(r.hidden))); e != nil { // x = h + comb
				return e
			}
			if e := r.launch(r.fScaleVec, g1cfg(r.hidden, 256), Arg(xm), gpu.ArgValue(Ly.layerScalar), gpu.ArgValue(int32(r.hidden))); e != nil {
				return e
			}
		}
	}
	r.profMoeLap(moeFoldPart, tp)
	cudaMoeExpertMajorRuns++
	return nil
}

// gemma4DenseRows computes Gemma 4's parallel dense FFN branch across all M rows into g4x1All. When eligible it uses
// exact batched GEMVs (gemv_w4a8_rn / gemv_w8a8_batched) and batched norms/activation, bit-identical to the per-row loop.
func (r *cudaResident) gemma4DenseRows(p *prefillPass, Ly *cudaLayer, g4x1All Buffer) error {
	ctx, xB, M, hidden := p.ctx, p.xB, p.M, p.hidden
	if r.prefillGemma4DenseRowsEligible(p, Ly) {
		bGemvExact := func(wt cudaWQ, a, as, dst Buffer, accum int32) error {
			prev := r.forceExactKernels
			r.forceExactKernels = true
			err := r.bGemvRows(wt, a, as, ArgNull(), dst, M, accum)
			r.forceExactKernels = prev
			return err
		}
		if e := r.bRmsB(xB, Ly.g4preFFN, hidden, p.mqB, p.mScB, M); e != nil {
			return e
		}
		if e := bGemvExact(Ly.g, p.mqB, p.mScB, p.gOb, 0); e != nil {
			return e
		}
		if e := bGemvExact(Ly.u, p.mqB, p.mScB, p.uOb, 0); e != nil {
			return e
		}
		if e := r.launch(r.bSw, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			Arg(p.gOb), Arg(p.uOb), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(r.inter)),
			gpu.ArgValue(r.act), Arg(p.dqB), Arg(p.dScB), gpu.ArgValue(int32(M))); e != nil {
			return e
		}
		if e := bGemvExact(Ly.d, p.dqB, p.dScB, g4x1All, 0); e != nil {
			return e
		}
		return r.bNormF32B(g4x1All, Ly.g4postFFN1, hidden, M)
	}
	nullBias := ArgNull()
	for m := range M {
		if e := ctx.Err(); e != nil {
			return e
		}
		xm := xB.At(m * hidden * 4)
		if e := r.rms(xm, Ly.g4preFFN, r.mq, r.mSc); e != nil {
			return e
		}
		if e := r.doG(Ly.g, r.mq, r.mSc, nullBias, r.gO, 0); e != nil {
			return e
		}
		if e := r.doG(Ly.u, r.mq, r.mSc, nullBias, r.uO, 0); e != nil {
			return e
		}
		if e := r.launch(r.fSw, r.actCfg(glueQuantThreads, glueQuantThreads*4, r.inter), Arg(r.gO), Arg(r.uO), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(0)),
			gpu.ArgValue(int32(r.inter)), gpu.ArgValue(r.act), Arg(r.dq), Arg(r.dSc), Arg(r.dScr)); e != nil {
			return e
		}
		x1m := g4x1All.At(m * hidden * 4)
		if e := r.doG(Ly.d, r.dq, r.dSc, nullBias, x1m, 0); e != nil {
			return e
		}
		if e := r.normF32(x1m, Ly.g4postFFN1); e != nil {
			return e
		}
	}
	return nil
}

// gemma4MoeRouteRows routes every row of a Gemma 4 MoE chunk (storing expert ids and per-expert-scaled weights into
// idxAll/st.wgtAll), computes the MoE branch's quantized input activation (st.mqAll/st.mScAll), and downloads idxAll once.
func (r *cudaResident) gemma4MoeRouteRows(ctx interface{ Err() error }, Ly *cudaLayer, xB Buffer, st *moeExpertMajorState, idxAll Buffer, M, hidden int) error {
	batchedNorm := !r.g4BatchOff && !r.actG32 && !r.layerNorm && r.bRms != (Pipeline{})
	if batchedNorm {
		if e := r.bRmsB(xB, Ly.g4preFFN2, hidden, st.mqAll, st.mScAll, M); e != nil {
			return e
		}
	}
	routeRows := !r.routeRowsOff && r.bRmsNWRows != (Pipeline{}) && r.bRouterF32Rows != (Pipeline{}) && r.bRouteRows != (Pipeline{})
	if routeRows {
		g4rnAll := r.af(M * hidden)
		defer r.dev.ReleaseBuf(g4rnAll)
		logits := r.af(M * r.nE)
		defer r.dev.ReleaseBuf(logits)
		if e := r.launch(r.bRmsNWRows, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			Arg(xB), Arg(g4rnAll), gpu.ArgValue(int32(hidden)), gpu.ArgValue(r.eps)); e != nil {
			return e
		}
		if e := r.launch(r.bRouterF32Rows, LaunchConfig{GridX: uint32(r.nE), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			Arg(Ly.routerW), Arg(g4rnAll), gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(hidden)), Arg(logits)); e != nil {
			return e
		}
		if e := r.launch(r.bRouteRows, LaunchConfig{GridX: uint32((M + moeRouteRowsBlock - 1) / moeRouteRowsBlock), GridY: 1, GridZ: 1, BlockX: moeRouteRowsBlock, BlockY: 1, BlockZ: 1},
			Arg(logits), Arg(Ly.routerB), Arg(idxAll), Arg(st.wgtAll),
			gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(r.topK)), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(1)),
			gpu.ArgValue(float32(1)), gpu.ArgValue(int32(1)), gpu.ArgValue(int32(1)), gpu.ArgValue(int32(M))); e != nil {
			return e
		}
		if e := r.launch(r.fScaleWgt, g1cfg(M*r.topK, 256),
			Arg(st.wgtAll), Arg(idxAll), Arg(Ly.perExpertScaleB), gpu.ArgValue(int32(M*r.topK))); e != nil {
			return e
		}
	}
	if !batchedNorm || !routeRows {
		for m := range M {
			if e := ctx.Err(); e != nil {
				return e
			}
			xm := xB.At(m * hidden * 4)
			if !routeRows {
				if e := r.launch(r.fRmsNW, onecfg(256, 256*4), Arg(xm), Arg(r.g4rn), gpu.ArgValue(int32(hidden)), gpu.ArgValue(r.eps)); e != nil {
					return e
				}
				if e := r.launch(r.fRouterF32, LaunchConfig{GridX: uint32(r.nE), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
					Arg(Ly.routerW), Arg(r.g4rn), gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(hidden)), Arg(r.rLogits)); e != nil {
					return e
				}
				if e := r.launch(r.fRoute, onecfg(1, 0), Arg(r.rLogits), Arg(Ly.routerB), Arg(idxAll.At(m*r.topK*4)), Arg(st.wgtAll.At(m*r.topK*4)),
					gpu.ArgValue(int32(r.nE)), gpu.ArgValue(int32(r.topK)), gpu.ArgValue(int32(0)), gpu.ArgValue(int32(1)),
					gpu.ArgValue(float32(1)), gpu.ArgValue(int32(1)), gpu.ArgValue(int32(1))); e != nil {
					return e
				}
				if e := r.launch(r.fScaleWgt, LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: uint32(r.topK), BlockY: 1, BlockZ: 1},
					Arg(st.wgtAll.At(m*r.topK*4)), Arg(idxAll.At(m*r.topK*4)), Arg(Ly.perExpertScaleB), gpu.ArgValue(int32(r.topK))); e != nil {
					return e
				}
			}
			if !batchedNorm {
				if e := r.rms(xm, Ly.g4preFFN2, st.mqAll.At(m*hidden/4*4), st.mScAll.At(m*4)); e != nil {
					return e
				}
			}
		}
	}
	if e := r.stream.Sync(); e != nil {
		return e
	}
	return gpu.Download(idxAll, st.hostIdx)
}
