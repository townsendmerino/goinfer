package qwen4

import (
	"math"
	"runtime"
	"sort"
	"sync"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

func perHeadRMSNormAddOne(dst, w []float32, nHeads, hd int, eps float64) {
	for h := range nHeads {
		off := h * hd
		var ss float64
		for i := range hd {
			v := float64(dst[off+i])
			ss += v * v
		}
		inv := float32(1.0 / math.Sqrt(ss/float64(hd)+eps))
		for i := range hd {
			dst[off+i] = dst[off+i] * inv * (1.0 + w[i])
		}
	}
}

func fillRoPECosSin(cosBuf, sinBuf []float32, pos int, invFreq []float64) {
	for i, f := range invFreq {
		ang := float64(pos) * f
		cosBuf[i] = float32(math.Cos(ang))
		sinBuf[i] = float32(math.Sin(ang))
	}
}

// fillRoPECosSinAt fills cosBuf/sinBuf for seqPos: scalar RoPE when mropePos is nil, 3D m-RoPE
// when seqPos < len(mropePos), and scalar seqPos+mropeDelta for decode positions past the prompt.
func fillRoPECosSinAt(cosBuf, sinBuf []float32, seqPos int, invFreq []float64, section []int, mropePos [][3]int, mropeDelta int, interleaved bool) {
	if mropePos == nil {
		fillRoPECosSin(cosBuf, sinBuf, seqPos, invFreq)
		return
	}
	if seqPos >= len(mropePos) {
		fillRoPECosSin(cosBuf, sinBuf, seqPos+mropeDelta, invFreq)
		return
	}
	p := mropePos[seqPos]
	comp := rope.MRoPEComponent
	if interleaved {
		comp = rope.MRoPEComponentInterleaved
	}
	for i, f := range invFreq {
		ang := float64(p[comp(i, section)]) * f
		cosBuf[i] = float32(math.Cos(ang))
		sinBuf[i] = float32(math.Sin(ang))
	}
}

func applyPartialRoPEPrecomp(vec, cosBuf, sinBuf []float32, half int) {
	for i := range half {
		c, sn := cosBuf[i], sinBuf[i]
		x0, x1 := vec[i], vec[i+half]
		vec[i] = x0*c - x1*sn
		vec[i+half] = x1*c + x0*sn
	}
}

// qsaAttnForward runs Qwen4MoeTextAttention with Qwen4MoeTextQSAIndexer for one token at s.Pos.
func qsaAttnForward(s *State, dst, x []float32, l int, a *darch.Architecture, lw *darch.LayerWeights,
	idxW *archparts.Qwen4QSAIndexerWeights, ls *layerState, pos int, mropePos [][3]int, mropeDelta int) {
	ws := &s.ws
	q4 := a.Qwen4
	qa := lw.QAttn
	nHeads, nKV, hd := a.NumHeads, a.NumKVHeads, a.HeadDim
	kvDim := nKV * hd
	invFreq := a.RoPEInvFreq(l)
	half := len(invFreq)

	// 1. Q+gate, K, V projections (q_proj outputs [nHeads, 2*hd]: interleaved [q_h, gate_h] per head).
	qg := s.qsaQG
	qa.QProj.MatmulBTInto(ws, x, qg, 1)
	q := s.qsaQ
	gate := s.qsaGate
	for h := range nHeads {
		copy(q[h*hd:(h+1)*hd], qg[h*2*hd:h*2*hd+hd])
		copy(gate[h*hd:(h+1)*hd], qg[h*2*hd+hd:(h+1)*2*hd])
	}
	k := s.qsaK
	v := s.qsaV
	qa.KProj.MatmulBTInto(ws, x, k, 1)
	qa.VProj.MatmulBTInto(ws, x, v, 1)

	// Zero-centered per-head QK-norm + partial RoPE (cos/sin computed once for pos).
	perHeadRMSNormAddOne(q, qa.QNorm, nHeads, hd, a.NormEps)
	perHeadRMSNormAddOne(k, qa.KNorm, nKV, hd, a.NormEps)
	cosBuf, sinBuf := s.qsaCos[:half], s.qsaSin[:half]
	fillRoPECosSinAt(cosBuf, sinBuf, pos, invFreq, a.MRopeSection, mropePos, mropeDelta, a.MRopeInterleaved)
	for h := range nHeads {
		applyPartialRoPEPrecomp(q[h*hd:(h+1)*hd], cosBuf, sinBuf, half)
	}
	for h := range nKV {
		applyPartialRoPEPrecomp(k[h*hd:(h+1)*hd], cosBuf, sinBuf, half)
	}

	// Append to KV cache.
	ls.kCache = append(ls.kCache, k...)
	ls.vCache = append(ls.vCache, v...)

	// 2. QSA Indexer: project, norm, RoPE, update compressed key blocks, score, select top-k blocks + tail.
	idxNH, idxHD := q4.IndexerNHeads, q4.IndexerHeadDim
	idxQK := s.qsaIdxQK
	idxW.IndexQKProj.MatmulBTInto(ws, x, idxQK, 1)
	iq := idxQK[:idxNH*idxHD]
	ikRaw := idxQK[idxNH*idxHD:]

	perHeadRMSNormAddOne(iq, idxW.QLayerNorm, idxNH, idxHD, a.NormEps)
	for h := range idxNH {
		applyPartialRoPEPrecomp(iq[h*idxHD:(h+1)*idxHD], cosBuf, sinBuf, half)
	}

	// Append raw ik to tail; when a complete group of compress_ratio forms, compress -> norm -> RoPE(blockStart).
	cr := q4.IndexerCompressRatio
	copy(ls.idxTail[ls.idxTailLen*idxHD:(ls.idxTailLen+1)*idxHD], ikRaw)
	ls.idxTailLen++
	if ls.idxTailLen == cr {
		var compStack [256]float32
		var comp []float32
		if idxHD <= len(compStack) {
			comp = compStack[:idxHD]
		} else {
			comp = make([]float32, idxHD)
		}
		invCR := float32(1.0 / float64(cr))
		for t := range cr {
			off := t * idxHD
			for j := range idxHD {
				comp[j] += ls.idxTail[off+j]
			}
		}
		for j := range idxHD {
			comp[j] *= invCR
		}
		groupedRMSNormAddOne(comp, comp, idxW.KLayerNorm, 1, idxHD, a.NormEps)
		blockStart := ls.idxCompCount * cr
		fillRoPECosSinAt(cosBuf, sinBuf, blockStart, invFreq, a.MRopeSection, mropePos, mropeDelta, a.MRopeInterleaved)
		applyPartialRoPEPrecomp(comp, cosBuf, sinBuf, half)
		ls.idxCompKeys = append(ls.idxCompKeys, comp...)
		ls.idxCompCount++
		ls.idxTailLen = 0
	}

	// Select complete groups (top groupBudget by ReLU head-sum score) + unfinished tail tokens.
	type scoredGroup struct {
		g     int
		score float32
	}
	nGroups := ls.idxCompCount
	groupBudget := q4.IndexerBudget / cr
	var selectedPos []int
	if nGroups <= groupBudget {
		selectedPos = make([]int, pos+1)
		for p := 0; p <= pos; p++ {
			selectedPos[p] = p
		}
	} else {
		invSqrtIdx := float32(1.0 / math.Sqrt(float64(idxHD)))
		sg := make([]scoredGroup, nGroups)
		for g := range nGroups {
			ck := ls.idxCompKeys[g*idxHD : (g+1)*idxHD]
			var sum float32
			for h := range idxNH {
				qh := iq[h*idxHD : (h+1)*idxHD]
				var dot float32
				for j := range idxHD {
					dot += qh[j] * ck[j]
				}
				if dot > 0 {
					sum += dot
				}
			}
			sg[g] = scoredGroup{g: g, score: sum * invSqrtIdx}
		}
		sort.SliceStable(sg, func(i, j int) bool {
			return sg[i].score > sg[j].score
		})
		selectedPos = make([]int, 0, groupBudget*cr+ls.idxTailLen)
		for i := range groupBudget {
			base := sg[i].g * cr
			for t := range cr {
				selectedPos = append(selectedPos, base+t)
			}
		}
		tailStart := nGroups * cr
		for p := tailStart; p <= pos; p++ {
			selectedPos = append(selectedPos, p)
		}
		sort.Ints(selectedPos)
	}

	// 3. GQA softmax attention over selectedPos + sigmoid(gate) + o_proj.
	ctx := s.qsaCtx
	clear(ctx)
	kvGroup := nHeads / nKV
	scale := a.AttnScale
	nSel := len(selectedPos)
	nWorkers := min(runtime.GOMAXPROCS(0), nHeads)
	if nWorkers > 1 && nHeads >= 4 && nSel >= 16 {
		var wg sync.WaitGroup
		wg.Add(nWorkers - 1)
		for w := 1; w < nWorkers; w++ {
			lo, hi := w*nHeads/nWorkers, (w+1)*nHeads/nWorkers
			go func(lo, hi int) {
				defer wg.Done()
				qsaAttnHeadRange(lo, hi, kvGroup, hd, kvDim, scale, selectedPos, q, ls.kCache, ls.vCache, ctx)
			}(lo, hi)
		}
		qsaAttnHeadRange(0, nHeads/nWorkers, kvGroup, hd, kvDim, scale, selectedPos, q, ls.kCache, ls.vCache, ctx)
		wg.Wait()
	} else {
		qsaAttnHeadRange(0, nHeads, kvGroup, hd, kvDim, scale, selectedPos, q, ls.kCache, ls.vCache, ctx)
	}

	for i := range ctx {
		ctx[i] *= sigmoid32(gate[i])
	}
	qa.OProj.MatmulBTInto(ws, ctx, dst, 1)
}

func qsaAttnHeadRange(lo, hi, kvGroup, hd, kvDim int, scale float64, selectedPos []int, q, kCache, vCache, ctx []float32) {
	nSel := len(selectedPos)
	var scStack [512]float64
	var scores []float64
	if nSel <= len(scStack) {
		scores = scStack[:nSel]
	} else {
		scores = make([]float64, nSel)
	}
	for h := lo; h < hi; h++ {
		kvh := h / kvGroup
		qh := q[h*hd : (h+1)*hd]
		maxS := math.Inf(-1)
		for si, p := range selectedPos {
			kp := kCache[p*kvDim+kvh*hd : p*kvDim+(kvh+1)*hd]
			var dot float64
			for j := range hd {
				dot += float64(qh[j]) * float64(kp[j])
			}
			sc := dot * scale
			scores[si] = sc
			if sc > maxS {
				maxS = sc
			}
		}
		var sumExp float64
		for si := range scores {
			e := math.Exp(scores[si] - maxS)
			scores[si] = e
			sumExp += e
		}
		invSum := 1.0 / sumExp
		ch := ctx[h*hd : (h+1)*hd]
		for si, p := range selectedPos {
			w := float32(scores[si] * invSum)
			vp := vCache[p*kvDim+kvh*hd : p*kvDim+(kvh+1)*hd]
			for j := range hd {
				ch[j] += w * vp[j]
			}
		}
	}
}
