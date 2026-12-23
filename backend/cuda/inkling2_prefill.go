//go:build cuda

package cuda

import (
	"context"
	"slices"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
)

// prefillInkling2ScratchBytes prices the M-row device scratch buffers prefillInkling2 allocates for a chunk of M rows,
// matching prefillInkling2's allocations buffer-for-buffer so PrefillScratchBytes and the fit/slot margin stay exact.
func (r *cudaResident) prefillInkling2ScratchBytes(M int) int64 {
	if M <= 0 || r.ink == nil || r.ink.params == nil {
		return 0
	}
	p := r.ink.params
	H := r.hidden
	relDim := p.nH * p.dRel
	qrsgDim := p.qDim + relDim + p.nH + p.qDim
	kkcDim := p.kvDim + p.nKV*p.convK
	nPairs := M * p.topK
	var sum int64
	for _, n := range []int{
		M * H,                   // xB
		p.maxStatesUsed * M * H, // statesB
		3 * M * H,               // inB
		M * qrsgDim,             // qrsgB
		M * kkcDim,              // kkcB
		M * kkcDim,              // vvcB
		M * p.qDim,              // ctxB
		M * H,                   // resPreB
		M * H,                   // resB
		M * H,                   // ffInB
		M * H,                   // ffB
		M * max(H, p.qDim) / 4,  // aqB
		M,                       // aScB
		M * p.nE,                // rLogitsB
		nPairs,                  // rIdxB
		nPairs,                  // rWgtB
		max(r.cacheSlots, p.nE), // emSlots
		nPairs,                  // dRow
		nPairs,                  // dDst
		nPairs,                  // dWgt
		p.topK * M * H,          // moeDownB
		M * 2 * p.moeInter,      // tmpGU
		M * p.moeInter,          // tmpAct
		M * p.moeInter / 4,      // tmpQ
		M,                       // tmpSc
	} {
		sum += scratchBufBytes(n)
	}
	if p.maxBankUsed > 0 {
		for _, n := range []int{
			M * H,                 // preludeB
			p.maxBankUsed * M * H, // bankB
			4 * M * H,             // msgsB
			3 * M * p.gateRank,    // ctrlGB
		} {
			sum += scratchBufBytes(n)
		}
	}
	return sum
}

type ink2PrefillBufs struct {
	xB, statesB, inB                     Buffer
	qrsgB, kkcB, vvcB, ctxB              Buffer
	resPreB, resB, ffInB, ffB            Buffer
	aqB, aScB                            Buffer
	preludeB, bankB, msgsB, ctrlGB       Buffer
	rLogitsB, rIdxB, rWgtB, emSlots      Buffer
	dRow, dDst, dWgt                     Buffer
	moeDownB, tmpGU, tmpAct, tmpQ, tmpSc Buffer
}

// prefillInkling2 executes one M-row batched prefill chunk of an Inkling 2 model (48 visits on Inkling-2-Mini) and
// returns raw (pre-softcap) logits for the last row when tail == tailLastLogits. Dense projections use exact batched
// GEMVs/GEMMs (bGemvB), causal short convolutions run in parallel across M rows with one window update per conv, and
// MoE runs expert-major with multi-row native low-bit kernels (native_gemv_rows) or int4/int8 grouped kernels.
func (r *cudaResident) prefillInkling2(ctx context.Context, embeddings [][]float32, startPos, tail int) ([][]float32, error) {
	M := len(embeddings)
	ik := r.ink
	p := ik.params
	H := r.hidden
	relDim := p.nH * p.dRel
	qrsgDim := p.qDim + relDim + p.nH + p.qDim
	kkcDim := p.kvDim + p.nKV*p.convK
	nPairs := M * p.topK

	var outs [][]float32
	err := r.doOn(mem.LineScratch, func() error {
		r.forceExactKernels = true
		defer func() { r.forceExactKernels = false }()
		r.launchErr = nil

		if e := r.kvEnsure(startPos, M); e != nil {
			return e
		}
		if startPos == 0 {
			if e := r.resetInkling2State(); e != nil {
				return e
			}
		}

		var scratch []Buffer
		defer func() {
			for _, b := range scratch {
				r.dev.ReleaseBuf(b)
			}
		}()
		af := func(n int) Buffer {
			if prefillScratchSeenForTest != nil {
				prefillScratchSeenForTest(int64(max(n, 1)) * 4)
			}
			b := r.af(max(n, 1))
			scratch = append(scratch, b)
			return b
		}
		ai := func(n int) Buffer {
			if prefillScratchSeenForTest != nil {
				prefillScratchSeenForTest(int64(max(n, 1)) * 4)
			}
			b := r.ai(max(n, 1))
			scratch = append(scratch, b)
			return b
		}
		au := func(n int) Buffer {
			if prefillScratchSeenForTest != nil {
				prefillScratchSeenForTest(int64(max(n, 1)) * 4)
			}
			b := r.au32(max(n, 1))
			scratch = append(scratch, b)
			return b
		}

		var b ink2PrefillBufs
		b.xB = af(M * H)
		b.statesB = af(p.maxStatesUsed * M * H)
		b.inB = af(3 * M * H)
		b.qrsgB = af(M * qrsgDim)
		b.kkcB = af(M * kkcDim)
		b.vvcB = af(M * kkcDim)
		b.ctxB = af(M * p.qDim)
		b.resPreB = af(M * H)
		b.resB = af(M * H)
		b.ffInB = af(M * H)
		b.ffB = af(M * H)
		b.aqB = ai(M * max(H, p.qDim) / 4)
		b.aScB = af(M)
		b.rLogitsB = af(M * p.nE)
		b.rIdxB = au(nPairs)
		b.rWgtB = af(nPairs)
		nSlots := max(r.cacheSlots, p.nE)
		b.emSlots = au(nSlots)
		b.dRow = au(nPairs)
		b.dDst = au(nPairs)
		b.dWgt = au(nPairs)
		b.moeDownB = af(p.topK * M * H)
		b.tmpGU = af(M * 2 * p.moeInter)
		b.tmpAct = af(M * p.moeInter)
		b.tmpQ = ai(M * p.moeInter / 4)
		b.tmpSc = af(M)
		if p.maxBankUsed > 0 {
			b.preludeB = af(M * H)
			b.bankB = af(p.maxBankUsed * M * H)
			b.msgsB = af(4 * M * H)
			b.ctrlGB = af(3 * M * p.gateRank)
		}

		// Upload identity slot/expert table [0..nSlots-1] once for the whole chunk.
		slotIDs := make([]uint32, nSlots)
		for i := range slotIDs {
			slotIDs[i] = uint32(i)
		}
		if e := gpu.Upload(b.emSlots, slotIDs); e != nil {
			return e
		}

		// Stage and upload M embeddings (applying embedNorm per row when present).
		if cap(r.xhostBuf) < M*H {
			r.xhostBuf = make([]float32, M*H)
		}
		xhost := r.xhostBuf[:M*H]
		for m, emb := range embeddings {
			copy(xhost[m*H:(m+1)*H], r.applyInkling2EmbedNorm(emb))
		}
		if e := gpu.Upload(b.xB, xhost); e != nil {
			return e
		}

		hostIdx := make([]uint32, nPairs)
		pairRow := make([]uint32, 0, nPairs)
		pairDst := make([]uint32, 0, nPairs)
		pairWgt := make([]uint32, 0, nPairs)

		for l := range r.layers {
			if ce := ctx.Err(); ce != nil {
				return ce
			}
			for _, pst := range r.prefillLayerSteps(&r.layers[l]) {
				if pst == pstepInkling2 {
					if e := r.prefillInkling2Visit(ctx, &r.layers[l], l, startPos, M, &b, hostIdx, &pairRow, &pairDst, &pairWgt); e != nil {
						return e
					}
				}
			}
		}
		ik.prefillRuns++

		if tail == tailKVOnly {
			if e := r.stream.Sync(); e != nil {
				return e
			}
			return r.launchErr
		}

		// tailLastLogits: final depth-mix and LM head on the last row only.
		outs = make([][]float32, M)
		lastOff := (M - 1) * H * 4
		if e := r.launch(ik.pCopy, g1cfg(H, 256), Arg(b.xB.At(lastOff)), Arg(r.x), gpu.ArgValue(int32(H))); e != nil {
			return e
		}
		if e := r.launch(ik.pUnitRMS, onecfg(256, 0), Arg(r.x),
			Arg(b.statesB.At((p.finalNormIdx*M+(M-1))*H*4)), gpu.ArgValue(int32(H)), gpu.ArgValue(float32(1e-6))); e != nil {
			return e
		}
		if e := r.launch(ik.pDepthMixB, LaunchConfig{GridX: 1, GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(ik.outputResQuery), Arg(b.statesB.At(lastOff)), Arg(r.x),
			gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)), gpu.ArgValue(int32(p.finalMixStates)),
			gpu.ArgValue(p.depthScale), gpu.ArgValue(int32(0))); e != nil {
			return e
		}
		if e := r.norm(r.x, r.finalNorm, r.aq, r.aSc); e != nil {
			return e
		}
		if e := r.doG(r.lmW, r.aq, r.aSc, ArgNull(), r.logits, 0); e != nil {
			return e
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		if e := gpu.ReadToHost(r.logits, r.logitsPinned); e != nil {
			return e
		}
		outs[M-1] = slices.Clone(r.logitsHost)
		return r.launchErr
	})
	return outs, err
}

func (r *cudaResident) prefillInkling2Visit(ctx context.Context, Ly *cudaLayer, l, startPos, M int,
	b *ink2PrefillBufs, hostIdx []uint32, pairRow, pairDst, pairWgt *[]uint32) error {
	if e := r.prefillInkling2Attention(Ly, l, startPos, M, b); e != nil {
		return e
	}
	ik, iv := r.ink, Ly.ink
	p, pl, vs := ik.params, iv.phys, &ik.params.visits[l]
	H := r.hidden
	planeBytes := M * H * 4
	attnWinOff := (p.convK - 1) * (2 * p.kvDim) * 4

	// OProj + AttnConv + block boundary / residual add.
	if e := r.launch(r.bQuant, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
		Arg(b.ctxB), gpu.ArgValue(int32(p.qDim)), Arg(b.aqB), Arg(b.aScB), gpu.ArgValue(int32(M))); e != nil {
		return e
	}
	if e := r.bGemvB(pl.o, b.aqB, b.aScB, ArgNull(), b.resPreB, M, 0); e != nil {
		return e
	}
	addX := int32(1)
	if vs.boundary {
		addX = 0
	}
	if e := r.launch(ik.pAttnPostB, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(b.resPreB), Arg(b.xB), Arg(pl.attnConv), Arg(iv.win.At(attnWinOff)),
		Arg(b.resB), Arg(b.statesB.At(vs.ffnNormIdx*planeBytes)),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(p.invStaticDiv), gpu.ArgValue(addX)); e != nil {
		return e
	}
	if e := r.launch(ik.pConvWinUpd, g1cfg(H, 256), Arg(b.resPreB), Arg(iv.win.At(attnWinOff)),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(int32(M))); e != nil {
		return e
	}

	// FFN depth mix, optional pass>0 controller, pre-MLP norm, router + top-k.
	if e := r.launch(ik.pDepthMixB, LaunchConfig{GridX: 1, GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(pl.ffnResQuery), Arg(b.statesB), Arg(b.ffInB),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)), gpu.ArgValue(int32(vs.ffnMixStates)),
		gpu.ArgValue(p.depthScale), gpu.ArgValue(int32(0))); e != nil {
		return e
	}
	if vs.pass > 0 && pl.hasCtrl {
		if e := r.launch(ik.pControlDownB, LaunchConfig{GridX: uint32(p.gateRank), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(b.ffInB), Arg(b.msgsB.At(3*planeBytes)), Arg(pl.ctrlDown[3]), Arg(b.ctrlGB),
			gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.gateRank))); e != nil {
			return e
		}
		if e := r.launch(ik.pControlApplyB, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(b.ffInB), Arg(b.msgsB.At(3*planeBytes)), Arg(pl.ctrlGain[3]), Arg(pl.ctrlForget[3]), Arg(b.ctrlGB),
			gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.gateRank))); e != nil {
			return e
		}
	}
	if e := r.bNormF32B(b.ffInB, pl.preMLPNorm, H, M); e != nil {
		return e
	}
	if e := r.launch(ik.pRouterB, LaunchConfig{GridX: uint32(p.nE), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(pl.routerW), Arg(b.ffInB), gpu.ArgValue(int32(p.nE)), gpu.ArgValue(int32(H)), Arg(b.rLogitsB)); e != nil {
		return e
	}
	if e := r.launch(ik.pRouteB, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
		Arg(b.rLogitsB), Arg(pl.routerBias), Arg(b.rIdxB), Arg(b.rWgtB),
		gpu.ArgValue(int32(p.nE)), gpu.ArgValue(int32(p.topK)), gpu.ArgValue(r.moeScale)); e != nil {
		return e
	}

	// Expert-major MoE (native low-bit or int4/int8), then rank-order fold + causal ffConv + residual add.
	owner := &r.layers[pl.ownerVisit]
	if e := r.prefillInkling2MoE(ctx, owner, M, b, hostIdx, pairRow, pairDst, pairWgt); e != nil {
		return e
	}
	ffWinOff := (p.convK - 1) * (2*p.kvDim + H) * 4
	if e := r.launch(ik.pConvAddB, LaunchConfig{GridX: uint32((H + 255) / 256), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(b.ffB), Arg(b.resB), Arg(pl.ffConv), Arg(iv.win.At(ffWinOff)), Arg(b.xB),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(p.invStaticDiv)); e != nil {
		return e
	}
	return r.launch(ik.pConvWinUpd, g1cfg(H, 256), Arg(b.ffB), Arg(iv.win.At(ffWinOff)),
		gpu.ArgValue(int32(H)), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(int32(M)))
}

func (r *cudaResident) prefillInkling2DepthMix(Ly *cudaLayer, l, M int, b *ink2PrefillBufs) error {
	ik, iv := r.ink, Ly.ink
	p, pl, vs := ik.params, iv.phys, &ik.params.visits[l]
	H := r.hidden
	planeBytes := M * H * 4

	if vs.savePrelude {
		if e := r.launch(ik.pCopy, g1cfg(M*H, 256), Arg(b.xB), Arg(b.preludeB), gpu.ArgValue(int32(M*H))); e != nil {
			return e
		}
	} else if vs.loadPrelude {
		if vs.bankCopyCount > 0 {
			n := vs.bankCopyCount * M * H
			if e := r.launch(ik.pCopy, g1cfg(n, 256), Arg(b.statesB.At(vs.bankCopyFrom*planeBytes)), Arg(b.bankB), gpu.ArgValue(int32(n))); e != nil {
				return e
			}
		}
		if e := r.launch(ik.pUnitRMS, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(b.xB), Arg(b.bankB.At(vs.bankCopyCount*planeBytes)), gpu.ArgValue(int32(H)), gpu.ArgValue(float32(1e-6))); e != nil {
			return e
		}
		if e := r.launch(ik.pCopy, g1cfg(M*H, 256), Arg(b.preludeB), Arg(b.xB), gpu.ArgValue(int32(M*H))); e != nil {
			return e
		}
	}

	if e := r.launch(ik.pUnitRMS, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(b.xB), Arg(b.statesB.At(vs.attnNormIdx*planeBytes)), gpu.ArgValue(int32(H)), gpu.ArgValue(float32(1e-6))); e != nil {
		return e
	}
	if pl.attnNQ > 0 {
		rep3 := int32(0)
		if pl.attnNQ == 1 {
			rep3 = 1
		}
		if e := r.launch(ik.pDepthMixB, LaunchConfig{GridX: uint32(pl.attnNQ), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(pl.attnResQuery), Arg(b.statesB), Arg(b.inB), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)),
			gpu.ArgValue(int32(vs.attnMixStates)), gpu.ArgValue(p.depthScale), gpu.ArgValue(rep3)); e != nil {
			return e
		}
	} else {
		if e := r.launch(ik.pRep3B, LaunchConfig{GridX: uint32((H + 255) / 256), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(b.xB), Arg(b.inB), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M))); e != nil {
			return e
		}
	}
	if vs.pass > 0 && pl.hasCtrl {
		if e := r.launch(ik.pDepthMixB, LaunchConfig{GridX: 4, GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(pl.msgQuery), Arg(b.bankB), Arg(b.msgsB), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)),
			gpu.ArgValue(int32(vs.nBank)), gpu.ArgValue(p.depthScale), gpu.ArgValue(int32(0))); e != nil {
			return e
		}
		if e := r.launch(ik.pControlDown3B, LaunchConfig{GridX: uint32(p.gateRank), GridY: 3, GridZ: uint32(M), BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(b.inB), Arg(b.msgsB), Arg(pl.ctrlDown[0]), Arg(pl.ctrlDown[1]), Arg(pl.ctrlDown[2]),
			Arg(b.ctrlGB), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)), gpu.ArgValue(int32(p.gateRank))); e != nil {
			return e
		}
		if e := r.launch(ik.pControlApply3B, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 3, GridZ: uint32(M), BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(b.inB), Arg(b.msgsB), Arg(pl.ctrlGain[0]), Arg(pl.ctrlGain[1]), Arg(pl.ctrlGain[2]),
			Arg(pl.ctrlForget[0]), Arg(pl.ctrlForget[1]), Arg(pl.ctrlForget[2]),
			Arg(b.ctrlGB), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)), gpu.ArgValue(int32(p.gateRank))); e != nil {
			return e
		}
	}
	return nil
}

func (r *cudaResident) prefillInkling2Attention(Ly *cudaLayer, l, startPos, M int, b *ink2PrefillBufs) error {
	if e := r.prefillInkling2DepthMix(Ly, l, M, b); e != nil {
		return e
	}
	ik, iv := r.ink, Ly.ink
	p, pl := ik.params, iv.phys
	H := r.hidden
	planeBytes := M * H * 4
	nullBias := ArgNull()

	// Q, Rel, Sinks, Gate from inB[0].
	relDim := p.nH * p.dRel
	qrsgDim := p.qDim + relDim + p.nH + p.qDim
	if e := r.bNormB(b.inB, pl.preAttnNorm, H, b.aqB, b.aScB, M); e != nil {
		return e
	}
	var qBuf, relBuf, sinksBuf, gateBuf Buffer
	var qStride, relStride, sinkStride, gateStride int32
	if pl.hasQRSG {
		if e := r.bGemvB(pl.qrsg, b.aqB, b.aScB, nullBias, b.qrsgB, M, 0); e != nil {
			return e
		}
		qBuf = b.qrsgB
		relBuf = b.qrsgB.At(p.qDim * 4)
		sinksBuf = b.qrsgB.At((p.qDim + relDim) * 4)
		gateBuf = b.qrsgB.At((p.qDim + relDim + p.nH) * 4)
		qStride, relStride, sinkStride, gateStride = int32(qrsgDim), int32(qrsgDim), int32(qrsgDim), int32(qrsgDim)
	} else {
		qBuf = b.qrsgB
		relBuf = b.qrsgB.At(M * p.qDim * 4)
		sinksBuf = b.qrsgB.At(M * (p.qDim + relDim) * 4)
		gateBuf = b.qrsgB.At(M * (p.qDim + relDim + p.nH) * 4)
		qStride, relStride, sinkStride, gateStride = int32(p.qDim), int32(relDim), int32(p.nH), int32(p.qDim)
		for _, pr := range []struct {
			w   cudaWQ
			dst Buffer
		}{{pl.q, qBuf}, {pl.rel, relBuf}, {pl.sink, sinksBuf}, {pl.g, gateBuf}} {
			if e := r.bGemvB(pr.w, b.aqB, b.aScB, nullBias, pr.dst, M, 0); e != nil {
				return e
			}
		}
	}

	kNorm, vNorm := pl.preAttnNorm, pl.preAttnNorm
	if !pl.swa {
		kNorm, vNorm = pl.kInpNorm, pl.vInpNorm
	}
	kkcDim := p.kvDim + p.nKV*p.convK
	if e := r.bNormB(b.inB.At(planeBytes), kNorm, H, b.aqB, b.aScB, M); e != nil {
		return e
	}
	var kBuf, dkBuf Buffer
	var kStride, dkStride int32
	if pl.hasKKC {
		if e := r.bGemvB(pl.kkc, b.aqB, b.aScB, nullBias, b.kkcB, M, 0); e != nil {
			return e
		}
		kBuf, dkBuf = b.kkcB, b.kkcB.At(p.kvDim*4)
		kStride, dkStride = int32(kkcDim), int32(kkcDim)
	} else {
		kBuf = b.kkcB
		kStride = int32(p.kvDim)
		if e := r.bGemvB(pl.k, b.aqB, b.aScB, nullBias, kBuf, M, 0); e != nil {
			return e
		}
		if !pl.swa {
			dkBuf = b.kkcB.At(M * p.kvDim * 4)
			dkStride = int32(p.nKV * p.convK)
			if e := r.bGemvB(pl.kc, b.aqB, b.aScB, nullBias, dkBuf, M, 0); e != nil {
				return e
			}
		}
	}
	if e := r.bNormB(b.inB.At(2*planeBytes), vNorm, H, b.aqB, b.aScB, M); e != nil {
		return e
	}
	var vBuf, dvBuf Buffer
	var vStride, dvStride int32
	if pl.hasVVC {
		if e := r.bGemvB(pl.vvc, b.aqB, b.aScB, nullBias, b.vvcB, M, 0); e != nil {
			return e
		}
		vBuf, dvBuf = b.vvcB, b.vvcB.At(p.kvDim*4)
		vStride, dvStride = int32(kkcDim), int32(kkcDim)
	} else {
		vBuf = b.vvcB
		vStride = int32(p.kvDim)
		if e := r.bGemvB(pl.v, b.aqB, b.aScB, nullBias, vBuf, M, 0); e != nil {
			return e
		}
		if !pl.swa {
			dvBuf = b.vvcB.At(M * p.kvDim * 4)
			dvStride = int32(p.nKV * p.convK)
			if e := r.bGemvB(pl.vc, b.aqB, b.aScB, nullBias, dvBuf, M, 0); e != nil {
				return e
			}
		}
	}

	applyTau, hasDyn, invKVDiv := int32(0), int32(0), p.invStaticDiv
	if !pl.swa {
		applyTau, hasDyn, invKVDiv = 1, 1, p.invDynDiv
	} else {
		dkBuf, dvBuf = ik.dummyF32, ik.dummyF32
		dkStride, dvStride = 0, 0
	}
	kWinOff := 0
	vWinOff := (p.convK - 1) * p.kvDim * 4

	if e := r.launch(ik.pClipQRelB, LaunchConfig{GridX: uint32(2 * p.nH), GridY: uint32(M), GridZ: 1, BlockX: 32, BlockY: 1, BlockZ: 1},
		Arg(qBuf), gpu.ArgValue(qStride), Arg(pl.qClip), gpu.ArgValue(int32(p.hd)), gpu.ArgValue(p.qkClip),
		Arg(relBuf), gpu.ArgValue(relStride), Arg(pl.relClip), gpu.ArgValue(int32(p.dRel)), gpu.ArgValue(p.relClip),
		gpu.ArgValue(int32(p.nH)), gpu.ArgValue(applyTau), gpu.ArgValue(int32(startPos)),
		gpu.ArgValue(p.logFloor), gpu.ArgValue(p.logAlpha)); e != nil {
		return e
	}
	kvt := r.kvT(l)
	if e := r.launch(ik.pKVConvStoreB, LaunchConfig{GridX: uint32(p.nKV), GridY: uint32(M), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
		Arg(kBuf), gpu.ArgValue(kStride), Arg(vBuf), gpu.ArgValue(vStride),
		Arg(pl.kConv), Arg(pl.vConv), Arg(dkBuf), gpu.ArgValue(dkStride), Arg(dvBuf), gpu.ArgValue(dvStride),
		Arg(iv.win.At(kWinOff)), Arg(iv.win.At(vWinOff)), Arg(r.kvK(l)), Arg(r.kvV(l)), Arg(kvt),
		gpu.ArgValue(int32(p.kvDim)), gpu.ArgValue(int32(p.hd)), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(hasDyn),
		gpu.ArgValue(invKVDiv), gpu.ArgValue(p.qkClip), gpu.ArgValue(r.eps), gpu.ArgValue(int32(startPos))); e != nil {
		return e
	}
	if e := r.launch(ik.pConvWinUpd, g1cfg(p.kvDim, 256), Arg(kBuf), Arg(iv.win.At(kWinOff)),
		gpu.ArgValue(int32(p.kvDim)), gpu.ArgValue(kStride), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(int32(M))); e != nil {
		return e
	}
	if e := r.launch(ik.pConvWinUpd, g1cfg(p.kvDim, 256), Arg(vBuf), Arg(iv.win.At(vWinOff)),
		gpu.ArgValue(int32(p.kvDim)), gpu.ArgValue(vStride), gpu.ArgValue(int32(p.convK)), gpu.ArgValue(int32(M))); e != nil {
		return e
	}

	win, ext := int32(0), int32(p.relExtent)
	if pl.swa {
		win, ext = int32(p.slidingWindow), int32(p.extSWA)
	}
	return r.launch(ik.pAttendB, LaunchConfig{GridX: uint32(p.nH), GridY: uint32(M), GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1},
		Arg(qBuf), gpu.ArgValue(qStride), Arg(r.kvK(l)), Arg(r.kvV(l)),
		Arg(relBuf), gpu.ArgValue(relStride), Arg(pl.relBias),
		Arg(sinksBuf), gpu.ArgValue(sinkStride), Arg(gateBuf), gpu.ArgValue(gateStride), Arg(b.ctxB),
		gpu.ArgValue(int32(p.nH)), gpu.ArgValue(int32(p.nKV)), gpu.ArgValue(int32(p.hd)), gpu.ArgValue(int32(p.dRel)),
		gpu.ArgValue(ext), gpu.ArgValue(win), gpu.ArgValue(int32(startPos)), gpu.ArgValue(r.attnScale), Arg(kvt))
}

func (r *cudaResident) prefillInkling2MoE(ctx context.Context, owner *cudaLayer, M int, b *ink2PrefillBufs,
	hostIdx []uint32, pairRow, pairDst, pairWgt *[]uint32) error {
	ik := r.ink
	p := ik.params
	H, gu := r.hidden, 2*p.moeInter
	wGU, wDn := &owner.expGU, &owner.expDown
	nativeBoth := wGU.native && wDn.native

	if !nativeBoth {
		if e := r.launch(r.bQuant, LaunchConfig{GridX: uint32(M), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1, SharedMemBytes: 256 * 4},
			Arg(b.ffInB), gpu.ArgValue(int32(H)), Arg(b.aqB), Arg(b.aScB), gpu.ArgValue(int32(M))); e != nil {
			return e
		}
	}
	if e := r.stream.Sync(); e != nil {
		return e
	}
	if e := gpu.Download(b.rIdxB, hostIdx); e != nil {
		return e
	}

	experts, byExpert := moecache.GroupByExpert(hostIdx, M, p.topK)
	if owner.expCache != nil {
		if e := r.drainCPUCopies(); e != nil {
			return e
		}
		moecache.AdmissionOrder(experts, byExpert, owner.expCache)
	}

	pr := (*pairRow)[:0]
	pd := (*pairDst)[:0]
	pw := (*pairWgt)[:0]
	starts := make([]int, len(experts))
	for i, e := range experts {
		starts[i] = len(pr)
		for _, s := range byExpert[e] {
			pr = append(pr, uint32(s.Row))
			pd = append(pd, uint32(s.Rank*M+s.Row))
			pw = append(pw, uint32(s.Row*p.topK+s.Rank))
		}
	}
	*pairRow, *pairDst, *pairWgt = pr, pd, pw
	if e := gpu.Upload(b.dRow, pr); e != nil {
		return e
	}
	if e := gpu.Upload(b.dDst, pd); e != nil {
		return e
	}
	if e := gpu.Upload(b.dWgt, pw); e != nil {
		return e
	}

	dma := owner.expCache != nil && r.prefillDMABegin()
	prevSlot := -1
	admitExpert := func(e uint32) (Buffer, error) {
		if owner.expCache == nil {
			return b.emSlots.At(int(e) * 4), nil
		}
		if dma && prevSlot >= 0 {
			if ee := r.stream.Record(r.pfUse[prevSlot]); ee != nil {
				return Buffer{}, ee
			}
			r.pfUsed[prevSlot] = true
		}
		slotNo, hit := owner.expCache.Admit(e)
		prevSlot = slotNo
		if !hit {
			var ue error
			if dma {
				ue = r.prefillDMAExpert(owner, int(e), slotNo)
			} else {
				r.expBatch = r.expBatch[:0]
				r.appendExpertSlot(wGU, int(e), slotNo)
				r.appendExpertSlot(wDn, int(e), slotNo)
				ue = gpu.UploadBatch(r.expBatch)
				if pe := r.permuteQueued(ue != nil); ue == nil {
					ue = pe
				}
			}
			if ue != nil {
				owner.expCache.Unadmit(slotNo, e)
				return Buffer{}, ue
			}
		}
		return b.emSlots.At(slotNo * 4), nil
	}

	for i, e := range experts {
		if ce := ctx.Err(); ce != nil {
			return ce
		}
		emSlot, ae := admitExpert(e)
		if ae != nil {
			return ae
		}
		p0, n := starts[i], len(byExpert[e])
		if nativeBoth {
			if le := r.launchNativeExpertsRows(wGU, b.ffInB, b.tmpGU, emSlot, int(e), b.rWgtB,
				H, gu, false, Arg(b.dRow.At(p0*4)), ArgNull(), ArgNull(), n); le != nil {
				return le
			}
			if le := r.launch(ik.pSituF32Rows, LaunchConfig{GridX: uint32((p.moeInter + 255) / 256), GridY: uint32(n), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(b.tmpGU), Arg(b.tmpAct), gpu.ArgValue(int32(p.moeInter)), gpu.ArgValue(p.situBeta), gpu.ArgValue(p.situUp), gpu.ArgValue(int32(n))); le != nil {
				return le
			}
			if le := r.launchNativeExpertsRows(wDn, b.tmpAct, b.moeDownB, emSlot, int(e), b.rWgtB,
				p.moeInter, H, true, ArgNull(), Arg(b.dDst.At(p0*4)), Arg(b.dWgt.At(p0*4)), n); le != nil {
				return le
			}
			continue
		}

		// Gate||Up for non-native (or mixed) stacks.
		var le error
		switch {
		case wGU.native:
			le = r.launchNativeExpertsRows(wGU, b.ffInB, b.tmpGU, emSlot, int(e), b.rWgtB,
				H, gu, false, Arg(b.dRow.At(p0*4)), ArgNull(), ArgNull(), n)
		case wGU.kind == "int8":
			le = r.launch(ik.pW8MoERows, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: uint32(n), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(wGU.W), Arg(b.aqB), Arg(wGU.ws), Arg(b.aScB), Arg(emSlot),
				gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(H/4)),
				Arg(b.dRow.At(p0*4)), ArgNull(), gpu.ArgValue(int32(n)), Arg(b.tmpGU))
		case H%32 == 0 && r.bMoeRows != (Pipeline{}):
			le = r.launch(r.bMoeRows, moeRowsGrid(gu, n),
				Arg(wGU.W), Arg(b.aqB), Arg(wGU.ws16), Arg(b.aScB), Arg(emSlot),
				gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(H/8)), gpu.ArgValue(int32(H/32)),
				Arg(b.dRow.At(p0*4)), ArgNull(), gpu.ArgValue(int32(n)), Arg(b.tmpGU))
		default:
			for k := range n {
				ar := int(pr[p0+k])
				if le = r.launch(r.fMoEGemv, LaunchConfig{GridX: uint32((gu + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
					Arg(wGU.W), Arg(b.aqB.At(ar*H)), Arg(wGU.ws16), Arg(b.aScB.At(ar*4)), Arg(emSlot), gpu.ArgValue(int32(0)),
					gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(gu)), gpu.ArgValue(int32(H/8)), gpu.ArgValue(int32((H+31)/32)),
					Arg(b.tmpGU.At(k*gu*4))); le != nil {
					break
				}
			}
		}
		if le != nil {
			return le
		}

		if wDn.native {
			if le = r.launch(ik.pSituF32Rows, LaunchConfig{GridX: uint32((p.moeInter + 255) / 256), GridY: uint32(n), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(b.tmpGU), Arg(b.tmpAct), gpu.ArgValue(int32(p.moeInter)), gpu.ArgValue(p.situBeta), gpu.ArgValue(p.situUp), gpu.ArgValue(int32(n))); le != nil {
				return le
			}
			if le = r.launchNativeExpertsRows(wDn, b.tmpAct, b.moeDownB, emSlot, int(e), b.rWgtB,
				p.moeInter, H, false, ArgNull(), Arg(b.dDst.At(p0*4)), ArgNull(), n); le != nil {
				return le
			}
			continue
		}

		if le = r.launch(ik.pSituQuantRows, LaunchConfig{GridX: uint32(n), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(b.tmpGU), Arg(b.tmpQ), Arg(b.tmpSc), gpu.ArgValue(int32(p.moeInter)),
			gpu.ArgValue(p.situBeta), gpu.ArgValue(p.situUp)); le != nil {
			return le
		}
		switch {
		case wDn.kind == "int8":
			le = r.launch(ik.pW8MoERows, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: uint32(n), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
				Arg(wDn.W), Arg(b.tmpQ), Arg(wDn.ws), Arg(b.tmpSc), Arg(emSlot),
				gpu.ArgValue(int32(H)), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.moeInter/4)),
				ArgNull(), Arg(b.dDst.At(p0*4)), gpu.ArgValue(int32(n)), Arg(b.moeDownB))
		case p.moeInter%32 == 0 && r.bMoeRows != (Pipeline{}):
			le = r.launch(r.bMoeRows, moeRowsGrid(H, n),
				Arg(wDn.W), Arg(b.tmpQ), Arg(wDn.ws16), Arg(b.tmpSc), Arg(emSlot),
				gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.moeInter/8)), gpu.ArgValue(int32(p.moeInter/32)),
				ArgNull(), Arg(b.dDst.At(p0*4)), gpu.ArgValue(int32(n)), Arg(b.moeDownB))
		default:
			for k := range n {
				dr := int(pd[p0+k])
				if le = r.launch(r.fMoEGemv, LaunchConfig{GridX: uint32((H + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
					Arg(wDn.W), Arg(b.tmpQ.At(k*p.moeInter)), Arg(wDn.ws16), Arg(b.tmpSc.At(k*4)), Arg(emSlot), gpu.ArgValue(int32(0)),
					gpu.ArgValue(int32(H)), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(p.moeInter/8)), gpu.ArgValue(int32((p.moeInter+31)/32)),
					Arg(b.moeDownB.At(dr*H*4))); le != nil {
					break
				}
			}
		}
		if le != nil {
			return le
		}
	}
	if dma && prevSlot >= 0 {
		if ee := r.stream.Record(r.pfUse[prevSlot]); ee != nil {
			return ee
		}
		r.pfUsed[prevSlot] = true
	}

	if nativeBoth {
		return r.launch(ik.pWSumB, LaunchConfig{GridX: uint32((H + 255) / 256), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
			Arg(b.moeDownB), Arg(b.ffB), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)), gpu.ArgValue(int32(p.topK)))
	}
	return r.launch(ik.pWSumWgtB, LaunchConfig{GridX: uint32((H + 255) / 256), GridY: uint32(M), GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1},
		Arg(b.moeDownB), Arg(b.rWgtB), Arg(b.ffB), gpu.ArgValue(int32(H)), gpu.ArgValue(int32(M)), gpu.ArgValue(int32(p.topK)))
}
