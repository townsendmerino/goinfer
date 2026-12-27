package cpuengine

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// NSABlockScout records the top-K sparse block indices selected at each layer during NSA attention
// and exposes them as lookahead hints for residency.BlockScout / Host.PrefetchLookahead.
type NSABlockScout struct {
	selected [][]int32 // per layer: deduplicated block indices selected at the most recent position
}

// NewNSABlockScout returns a scout sized for numLayers.
func NewNSABlockScout(numLayers int) *NSABlockScout {
	return &NSABlockScout{selected: make([][]int32, numLayers)}
}

// Record stores the selected sparse block indices for layer.
func (s *NSABlockScout) Record(layer int, blocks []int32) {
	if s == nil || layer < 0 || layer >= len(s.selected) {
		return
	}
	s.selected[layer] = append(s.selected[layer][:0], blocks...)
}

// ScoutBlocks implements residency.BlockScout: returns the most recently selected block indices
// from layer as lookahead prefetch candidates for layer+lookahead.
func (s *NSABlockScout) ScoutBlocks(layer, _ int) []int32 {
	if s == nil || layer < 0 || layer >= len(s.selected) || len(s.selected[layer]) == 0 {
		return nil
	}
	return slices.Clone(s.selected[layer])
}

func (m *Engine) walkTokenAttention(ap attentionParams, nsa nsaOpParams, arch *darch.Architecture, lw *darch.LayerWeights, l, pos int, normX, q, k, v, ctx []float32, cache *Cache, scr *DecodeScratch) error {
	if nsa.BlockSize > 0 {
		m.walkTokenNSA(nsa, ap.Scale, arch, lw, l, pos, normX, q, k, v, ctx, cache, scr)
		return nil
	}
	switch ap.Order {
	case attnSinksF64:
		AttendSinksToken(ap, q, k, v, ctx, cache, arch, lw, l, pos)
		return nil
	case attnQuery:
		cache.Append(l, k, v)
		AttendQueryP(ap, q, ctx, scr.ScoresBuf(cache.StoredRows(l, arch.NumKVHeads*arch.HeadDim)), cache, l, pos, arch)
		return nil
	default:
		ap.Sinks = lw.AttnSinks
		return attendToken(ap, q, k, v, ctx, cache, scr, arch, l, pos)
	}
}

func walkBatchAttention(be Backend, ws *linalg.Workspace, ap attentionParams, nsa nsaOpParams, arch *darch.Architecture, lw *darch.LayerWeights, l, startPos, K, kvDim, qDim int, normX, q, k, v, ctx, alk, alv []float32, cache *Cache, gbuf []float32, useAcc64 bool, attnPool []HeadWorkerScratch) ([]float32, error) {
	if nsa.BlockSize > 0 {
		return walkBatchNSA(be, ws, nsa, ap.Scale, arch, lw, l, startPos, K, kvDim, qDim, normX, q, k, v, ctx, cache, gbuf), nil
	}
	if ap.Order != attnBatchedAcc64 {
		return gbuf, fmt.Errorf("decoder: layer %d: attention order %d is not implemented on the CPU's batched walker", l, ap.Order)
	}
	isLocal := cache.isLocal(l)
	if cache.Seams.KVRoundF16 {
		for i := range K {
			roundF16InPlace(k[i*kvDim : (i+1)*kvDim])
			roundF16InPlace(v[i*kvDim : (i+1)*kvDim])
		}
	}
	if !isLocal {
		cache.AppendRows(l, K, k[:K*kvDim], v[:K*kvDim])
	}
	ap.Sinks = lw.AttnSinks
	switch {
	case isLocal:
		base, nRows := cache.BatchReadLocal(l, startPos, K, k, v, alk, alv)
		AttendBatchedHeadsP(q, ctx, alk[:nRows*kvDim], alv[:nRows*kvDim], base, cache, l, startPos, K, ap, arch, useAcc64, attnPool)
		cache.CommitBatch(l, startPos, K, k, v)
	case cache.Quant.widened():
		nKeys := cache.DequantGlobalLayer(l, kvDim, alk, alv)
		AttendBatchedHeadsP(q, ctx, alk[:nKeys*kvDim], alv[:nKeys*kvDim], 0, cache, l, startPos, K, ap, arch, useAcc64, attnPool)
	default:
		keys, vals, rs := cache.LayerRows(l, kvDim)
		AttendBatchedHeadsKV(q, ctx, keys, vals, nil, nil, rs, 0, cache, l, startPos, K, ap, arch, useAcc64, attnPool)
	}
	return gbuf, nil
}

func (m *Engine) walkTokenNSA(nsa nsaOpParams, scale float64, arch *darch.Architecture, lw *darch.LayerWeights, l, pos int, normX, q, k, v, ctx []float32, cache *Cache, scr *DecodeScratch) {
	cache.Append(l, k, v)
	gates := scr.gateBuf(lw.GProj.Rows())
	MatmulInto(scr.WS, m.Be, &lw.GProj, normX, gates, 1)
	AttendNSAToken(nsa, scale, arch, l, pos, q, gates, ctx, cache, nil)
}

func walkBatchNSA(be Backend, ws *linalg.Workspace, nsa nsaOpParams, scale float64, arch *darch.Architecture, lw *darch.LayerWeights, l, startPos, K, kvDim, qDim int, normX, q, k, v, ctx []float32, cache *Cache, gbuf []float32) []float32 {
	for i := range K {
		ki, vi := k[i*kvDim:(i+1)*kvDim], v[i*kvDim:(i+1)*kvDim]
		if cache.Seams.KVRoundF16 {
			roundF16InPlace(ki)
			roundF16InPlace(vi)
		}
		cache.Append(l, ki, vi)
	}
	gRows := lw.GProj.Rows()
	if cap(gbuf) < K*gRows {
		gbuf = make([]float32, K*gRows)
	}
	gb := gbuf[:K*gRows]
	MatmulWS(be, ws, &lw.GProj, normX, gb, K)
	for i := range K {
		AttendNSAToken(nsa, scale, arch, l, startPos+i, q[i*qDim:(i+1)*qDim], gb[i*gRows:(i+1)*gRows], ctx[i*qDim:(i+1)*qDim], cache, nil)
	}
	return gbuf
}

// AttendNSAToken computes Native Sparse Attention / MoBA for one query position pos against cache's
// stored rows [0..pos] in layer l, writing [nH*hd] into ctx.
func AttendNSAToken(p nsaOpParams, scale float64, arch *darch.Architecture, l, pos int, q, gates, ctx []float32, cache *Cache, scout *NSABlockScout) {
	nH := arch.HeadsAt(l)
	nKV := arch.NumKVHeads
	hd := arch.HeadDim
	kvDim := nKV * hd
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(hd))
	}

	var keys, vals []float32
	var stride int
	if cache.Quant.widened() {
		nRows := pos + 1
		keys = make([]float32, nRows*kvDim)
		vals = make([]float32, nRows*kvDim)
		cache.DequantGlobalLayer(l, kvDim, keys, vals)
		stride = kvDim
	} else {
		keys, vals, stride = cache.LayerRows(l, kvDim)
	}

	AttendNSARows(nH, nKV, hd, p.BlockSize, p.BlockCounts, p.WindowSize, scale, pos, q, gates, keys, vals, stride, ctx, l, scout)
}

// AttendNSARows is the pure math core of AttendNSAToken operating on flat K/V row buffers of stride
// floats per position (rows [0..pos]). Exported for unit and parity tests.
func AttendNSARows(nH, nKV, hd, bs, blockCounts, windowSize int, scale float64, pos int, q, gates, keys, vals []float32, stride int, ctx []float32, layer int, scout *NSABlockScout) {
	groupSize := nH / nKV
	numFullBlocks := (pos + 1) / bs
	totalBlocks := pos/bs + 1
	localBlock := pos / bs
	selK := min(blockCounts, totalBlocks)
	includeCmp := windowSize > 0

	gCmp, gSlc, gSwa := decodeNSAGates(gates, nH)
	kCmp, vCmp := nsaCompressBlocks(keys, vals, stride, numFullBlocks, bs, nKV, hd)
	clear(ctx[:nH*hd])

	var scoutBlocks []int32
	seenScout := make(map[int32]struct{}, selK*nKV)

	for kv := range nKV {
		selected := nsaCompressAndSelect(kv, groupSize, hd, numFullBlocks, totalBlocks, localBlock, selK, nKV, scale, includeCmp, q, kCmp, vCmp, gCmp, ctx)
		if scout != nil {
			for _, b := range selected {
				id := int32(b)
				if _, ok := seenScout[id]; !ok {
					seenScout[id] = struct{}{}
					scoutBlocks = append(scoutBlocks, id)
				}
			}
		}
		selToks := nsaCollectBlockTokens(selected, bs, pos)
		for g := range groupSize {
			h := kv*groupSize + g
			qh := q[h*hd : (h+1)*hd]
			outH := ctx[h*hd : (h+1)*hd]
			nsaAttendTokens(qh, keys, vals, stride, kv, hd, scale, gSlc[h], selToks, outH)
			if windowSize > 0 {
				nsaAttendWindow(qh, keys, vals, stride, kv, hd, scale, gSwa[h], max(0, pos-windowSize+1), pos, outH)
			}
		}
	}

	if scout != nil {
		slices.Sort(scoutBlocks)
		scout.Record(layer, scoutBlocks)
	}
}

func decodeNSAGates(gates []float32, nH int) (gCmp, gSlc, gSwa []float64) {
	gCmp = make([]float64, nH)
	gSlc = make([]float64, nH)
	gSwa = make([]float64, nH)
	for h := range nH {
		gCmp[h] = sigmoidF64(float64(gates[h*3]))
		gSlc[h] = sigmoidF64(float64(gates[h*3+1]))
		gSwa[h] = sigmoidF64(float64(gates[h*3+2]))
	}
	return gCmp, gSlc, gSwa
}

func nsaCompressBlocks(keys, vals []float32, stride, numFullBlocks, bs, nKV, hd int) (kCmp, vCmp []float64) {
	if numFullBlocks <= 0 {
		return nil, nil
	}
	kCmp = make([]float64, numFullBlocks*nKV*hd)
	vCmp = make([]float64, numFullBlocks*nKV*hd)
	invBS := 1.0 / float64(bs)
	for b := range numFullBlocks {
		baseTok := b * bs
		for t := range bs {
			rowOff := (baseTok + t) * stride
			for kv := range nKV {
				srcOff := rowOff + kv*hd
				dstOff := (b*nKV + kv) * hd
				for d := range hd {
					kCmp[dstOff+d] += float64(keys[srcOff+d])
					vCmp[dstOff+d] += float64(vals[srcOff+d])
				}
			}
		}
		for kv := range nKV {
			dstOff := (b*nKV + kv) * hd
			for d := range hd {
				kCmp[dstOff+d] *= invBS
				vCmp[dstOff+d] *= invBS
			}
		}
	}
	return kCmp, vCmp
}

func nsaCompressAndSelect(kv, groupSize, hd, numFullBlocks, totalBlocks, localBlock, selK, nKV int, scale float64, includeCmp bool, q []float32, kCmp, vCmp, gCmp []float64, ctx []float32) []int {
	type scoredBlock struct {
		idx   int
		score float64
	}
	blockScores := make([]scoredBlock, totalBlocks)
	for b := range totalBlocks {
		blockScores[b] = scoredBlock{idx: b}
	}
	blockScores[localBlock].score = float64(groupSize)
	cmpScores := make([]float64, max(numFullBlocks, 1))

	for g := range groupSize {
		h := kv*groupSize + g
		if numFullBlocks == 0 {
			continue
		}
		qh := q[h*hd : (h+1)*hd]
		maxLogit := math.Inf(-1)
		for b := range numFullBlocks {
			kb := kCmp[(b*nKV+kv)*hd : (b*nKV+kv+1)*hd]
			dot := 0.0
			for d := range hd {
				dot += float64(qh[d]) * kb[d]
			}
			s := dot * scale
			cmpScores[b] = s
			if s > maxLogit {
				maxLogit = s
			}
		}
		sumExp := 0.0
		for b := range numFullBlocks {
			w := math.Exp(cmpScores[b] - maxLogit)
			cmpScores[b] = w
			sumExp += w
		}
		invSum := 1.0 / sumExp
		for b := range numFullBlocks {
			w := cmpScores[b] * invSum
			cmpScores[b] = w
			if b != localBlock {
				blockScores[b].score += w
			}
		}
		if includeCmp {
			outH := ctx[h*hd : (h+1)*hd]
			gc := gCmp[h]
			for b := range numFullBlocks {
				w := cmpScores[b] * gc
				vb := vCmp[(b*nKV+kv)*hd : (b*nKV+kv+1)*hd]
				for d := range hd {
					outH[d] += float32(w * vb[d])
				}
			}
		}
	}

	slices.SortFunc(blockScores, func(a, b scoredBlock) int {
		if c := cmp.Compare(b.score, a.score); c != 0 {
			return c
		}
		return cmp.Compare(a.idx, b.idx)
	})
	out := make([]int, selK)
	for i := range selK {
		out[i] = blockScores[i].idx
	}
	return out
}

func nsaCollectBlockTokens(blocks []int, bs, pos int) []int {
	toks := make([]int, 0, len(blocks)*bs)
	for _, b := range blocks {
		start := b * bs
		end := min(start+bs, pos+1)
		for t := start; t < end; t++ {
			toks = append(toks, t)
		}
	}
	return toks
}

func nsaAttendTokens(qh, keys, vals []float32, stride, kv, hd int, scale, gate float64, toks []int, outH []float32) {
	if len(toks) == 0 {
		return
	}
	logits := make([]float64, len(toks))
	maxLogit := math.Inf(-1)
	for i, t := range toks {
		kt := keys[t*stride+kv*hd : t*stride+(kv+1)*hd]
		dot := 0.0
		for d := range hd {
			dot += float64(qh[d]) * float64(kt[d])
		}
		s := dot * scale
		logits[i] = s
		if s > maxLogit {
			maxLogit = s
		}
	}
	sumExp := 0.0
	for i := range logits {
		w := math.Exp(logits[i] - maxLogit)
		logits[i] = w
		sumExp += w
	}
	invSum := gate / sumExp
	acc := make([]float64, hd)
	for i, t := range toks {
		w := logits[i] * invSum
		vt := vals[t*stride+kv*hd : t*stride+(kv+1)*hd]
		for d := range hd {
			acc[d] += w * float64(vt[d])
		}
	}
	for d := range hd {
		outH[d] += float32(acc[d])
	}
}

func nsaAttendWindow(qh, keys, vals []float32, stride, kv, hd int, scale, gate float64, winStart, pos int, outH []float32) {
	winLen := pos - winStart + 1
	toks := make([]int, winLen)
	for i := range winLen {
		toks[i] = winStart + i
	}
	nsaAttendTokens(qh, keys, vals, stride, kv, hd, scale, gate, toks, outH)
}

func sigmoidF64(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}
