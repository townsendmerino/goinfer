package qwen4

import (
	"math"
	"sort"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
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

func applyPartialRoPEHalfSplit(vec []float32, pos int, invFreq []float64) {
	half := len(invFreq)
	for i := range half {
		ang := float64(pos) * invFreq[i]
		c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
		x0, x1 := vec[i], vec[i+half]
		vec[i] = x0*c - x1*s
		vec[i+half] = x1*c + x0*s
	}
}

// qsaAttnForward runs Qwen4MoeTextAttention with Qwen4MoeTextQSAIndexer for one token at s.Pos.
func qsaAttnForward(ws *linalg.Workspace, dst, x []float32, l int, a *darch.Architecture, lw *darch.LayerWeights,
	idxW *archparts.Qwen4QSAIndexerWeights, ls *layerState, pos int) {
	q4 := a.Qwen4
	qa := lw.QAttn
	nHeads, nKV, hd := a.NumHeads, a.NumKVHeads, a.HeadDim
	qDim := nHeads * hd
	kvDim := nKV * hd
	invFreq := a.RoPEInvFreq(l)

	// 1. Q+gate, K, V projections (q_proj outputs [nHeads, 2*hd]: interleaved [q_h, gate_h] per head).
	qg := make([]float32, 2*qDim)
	qa.QProj.MatmulBTInto(ws, x, qg, 1)
	q := make([]float32, qDim)
	gate := make([]float32, qDim)
	for h := range nHeads {
		copy(q[h*hd:(h+1)*hd], qg[h*2*hd:h*2*hd+hd])
		copy(gate[h*hd:(h+1)*hd], qg[h*2*hd+hd:(h+1)*2*hd])
	}
	k := make([]float32, kvDim)
	v := make([]float32, kvDim)
	qa.KProj.MatmulBTInto(ws, x, k, 1)
	qa.VProj.MatmulBTInto(ws, x, v, 1)

	// Zero-centered per-head QK-norm + partial RoPE.
	perHeadRMSNormAddOne(q, qa.QNorm, nHeads, hd, a.NormEps)
	perHeadRMSNormAddOne(k, qa.KNorm, nKV, hd, a.NormEps)
	for h := range nHeads {
		applyPartialRoPEHalfSplit(q[h*hd:(h+1)*hd], pos, invFreq)
	}
	for h := range nKV {
		applyPartialRoPEHalfSplit(k[h*hd:(h+1)*hd], pos, invFreq)
	}

	// Append to KV cache.
	ls.kCache = append(ls.kCache, k...)
	ls.vCache = append(ls.vCache, v...)

	// 2. QSA Indexer: project, norm, RoPE, update compressed key blocks, score, select top-k blocks + tail.
	idxNH, idxHD := q4.IndexerNHeads, q4.IndexerHeadDim
	idxQK := make([]float32, (idxNH+1)*idxHD)
	idxW.IndexQKProj.MatmulBTInto(ws, x, idxQK, 1)
	iq := idxQK[:idxNH*idxHD]
	ikRaw := idxQK[idxNH*idxHD:]

	perHeadRMSNormAddOne(iq, idxW.QLayerNorm, idxNH, idxHD, a.NormEps)
	for h := range idxNH {
		applyPartialRoPEHalfSplit(iq[h*idxHD:(h+1)*idxHD], pos, invFreq)
	}

	// Append raw ik to tail; when a complete group of compress_ratio forms, compress -> norm -> RoPE(blockStart).
	cr := q4.IndexerCompressRatio
	copy(ls.idxTail[ls.idxTailLen*idxHD:(ls.idxTailLen+1)*idxHD], ikRaw)
	ls.idxTailLen++
	if ls.idxTailLen == cr {
		comp := make([]float32, idxHD)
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
		applyPartialRoPEHalfSplit(comp, blockStart, invFreq)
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
		selectedPos = make([]int, 0, pos+1)
		for p := 0; p <= pos; p++ {
			selectedPos = append(selectedPos, p)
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
	ctx := make([]float32, qDim)
	scores := make([]float64, len(selectedPos))
	kvGroup := nHeads / nKV
	scale := a.AttnScale
	for h := range nHeads {
		kvh := h / kvGroup
		qh := q[h*hd : (h+1)*hd]
		maxS := math.Inf(-1)
		for si, p := range selectedPos {
			kp := ls.kCache[p*kvDim+kvh*hd : p*kvDim+(kvh+1)*hd]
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
			vp := ls.vCache[p*kvDim+kvh*hd : p*kvDim+(kvh+1)*hd]
			for j := range hd {
				ch[j] += w * vp[j]
			}
		}
	}
	for i := range ctx {
		ctx[i] *= sigmoid32(gate[i])
	}
	qa.OProj.MatmulBTInto(ws, ctx, dst, 1)
}
