package cpuengine

import (
	"cmp"
	"math"
	"slices"
)

// SeerGateConfig holds the parameters for a SeerAttention AttnGate (Qavg_Kmaxminavg pooling)
// as used by SeerAttention-Qwen2.5-7B-AttnGates and SeerAttention-Llama-3.1-8B-AttnGates.
type SeerGateConfig struct {
	BlockSize      int     // tokens per sparse block (e.g. 64)
	HeadDim        int     // attention head_dim (e.g. 128)
	GateHiddenDim  int     // seerattn_gate_hidden_size (e.g. 128)
	NumQHeads      int     // query head count
	NumKHeads      int     // KV head count
	Threshold      float64 // keep blocks with softmax gate prob >= Threshold
	TopK           int     // if > 0, keep at most TopK blocks per query block (overrides Threshold when both set)
	LastBlockDense bool    // always attend to the current (diagonal) block
}

// SeerGateWeights holds one layer's AttnGate projection weights.
// MaskLinearQ is optional (nil when GateHiddenDim == HeadDim and single-linear mode is used);
// when non-nil it has shape [NumQHeads, HeadDim, GateHiddenDim] flattened row-major.
// MaskLinearK has shape [KLinearHeads, 3*HeadDim, GateHiddenDim] flattened row-major, where
// KLinearHeads is either NumQHeads (single-linear mode) or NumKHeads (double-linear mode).
type SeerGateWeights struct {
	MaskLinearQ  []float32
	MaskLinearK  []float32
	KLinearHeads int
}

// SeerBlockScout records the sparse block IDs selected by a SeerAttention AttnGate at each layer
// and implements residency.BlockScout for lookahead KV block prefetching.
type SeerBlockScout struct {
	selected [][]int32
}

// NewSeerBlockScout returns a scout sized for numLayers.
func NewSeerBlockScout(numLayers int) *SeerBlockScout {
	return &SeerBlockScout{selected: make([][]int32, numLayers)}
}

// Record stores the selected sparse block IDs for layer.
func (s *SeerBlockScout) Record(layer int, blocks []int32) {
	if s == nil || layer < 0 || layer >= len(s.selected) {
		return
	}
	s.selected[layer] = append(s.selected[layer][:0], blocks...)
}

// ScoutBlocks implements residency.BlockScout.
func (s *SeerBlockScout) ScoutBlocks(layer, _ int) []int32 {
	if s == nil || layer < 0 || layer >= len(s.selected) || len(s.selected[layer]) == 0 {
		return nil
	}
	return slices.Clone(s.selected[layer])
}

// PredictSeerGateProbs computes the causal block-level attention probabilities [NumQHeads, C, C]
// for Q ([seqLen, NumQHeads, HeadDim]) and K ([seqLen, NumKHeads, HeadDim]) using SeerAttention's
// Qavg_Kmaxminavg pooling and MultiHeadLinear projections.
func PredictSeerGateProbs(cfg SeerGateConfig, w SeerGateWeights, q, k []float32, seqLen int) (probs []float64, numBlocks int) {
	bs := cfg.BlockSize
	hd := cfg.HeadDim
	gh := cfg.GateHiddenDim
	nQ := cfg.NumQHeads
	nK := cfg.NumKHeads
	groupSize := nQ / nK
	numBlocks = (seqLen + bs - 1) / bs
	if numBlocks == 0 {
		return nil, 0
	}

	// 1. Qavg pooling: [numBlocks, nQ, hd] -> project to [numBlocks, nQ, gh].
	qPool := seerPoolQAvg(q, seqLen, nQ, hd, bs, numBlocks)
	var qProj []float64
	if len(w.MaskLinearQ) > 0 {
		qProj = seerMultiHeadLinear(qPool, w.MaskLinearQ, numBlocks, nQ, nQ, hd, gh)
	} else {
		qProj = qPool
	}

	// 2. Kmaxminavg pooling: [numBlocks, nK, 3*hd] -> project to [numBlocks, kOutHeads, gh].
	kPool := seerPoolKMaxMinAvg(k, seqLen, nK, hd, bs, numBlocks)
	kOutHeads := w.KLinearHeads
	if kOutHeads <= 0 {
		kOutHeads = nQ
	}
	kProj := seerMultiHeadLinear(kPool, w.MaskLinearK, numBlocks, nK, kOutHeads, 3*hd, gh)

	// 3. Scaled dot-product + causal softmax over [nQ, numBlocks, numBlocks].
	scale := 1.0 / math.Sqrt(float64(gh))
	probs = make([]float64, nQ*numBlocks*numBlocks)
	logits := make([]float64, numBlocks)

	for h := range nQ {
		kh := h
		if kOutHeads == nK {
			kh = h / groupSize
		}
		for qb := range numBlocks {
			qOff := (qb*nQ + h) * gh
			maxL := math.Inf(-1)
			for kb := 0; kb <= qb; kb++ {
				kOff := (kb*kOutHeads + kh) * gh
				dot := 0.0
				for d := range gh {
					dot += qProj[qOff+d] * kProj[kOff+d]
				}
				s := dot * scale
				logits[kb] = s
				if s > maxL {
					maxL = s
				}
			}
			sumExp := 0.0
			for kb := 0; kb <= qb; kb++ {
				e := math.Exp(logits[kb] - maxL)
				logits[kb] = e
				sumExp += e
			}
			inv := 1.0 / sumExp
			pOff := (h*numBlocks + qb) * numBlocks
			for kb := 0; kb <= qb; kb++ {
				probs[pOff+kb] = logits[kb] * inv
			}
		}
	}
	return probs, numBlocks
}

// SelectSeerBlocks converts gate probabilities [nQ, C, C] into per-(head, queryBlock) sorted lists
// of selected key block indices according to cfg.TopK, cfg.Threshold, and cfg.LastBlockDense.
func SelectSeerBlocks(cfg SeerGateConfig, probs []float64, numBlocks int) [][][]int32 {
	nQ := cfg.NumQHeads
	out := make([][][]int32, nQ)
	type scored struct {
		idx int32
		p   float64
	}
	buf := make([]scored, numBlocks)

	for h := range nQ {
		out[h] = make([][]int32, numBlocks)
		for qb := range numBlocks {
			pOff := (h*numBlocks + qb) * numBlocks
			var sel []int32
			if cfg.TopK > 0 {
				n := qb + 1
				for kb := range n {
					buf[kb] = scored{idx: int32(kb), p: probs[pOff+kb]}
				}
				slices.SortFunc(buf[:n], func(a, b scored) int {
					if c := cmp.Compare(b.p, a.p); c != 0 {
						return c
					}
					return cmp.Compare(a.idx, b.idx)
				})
				k := min(cfg.TopK, n)
				for i := range k {
					sel = append(sel, buf[i].idx)
				}
				if cfg.LastBlockDense && !slices.Contains(sel, int32(qb)) {
					if len(sel) > 0 {
						sel[len(sel)-1] = int32(qb)
					} else {
						sel = append(sel, int32(qb))
					}
				}
			} else {
				for kb := 0; kb <= qb; kb++ {
					if probs[pOff+kb] >= cfg.Threshold || (cfg.LastBlockDense && kb == qb) {
						sel = append(sel, int32(kb))
					}
				}
			}
			slices.Sort(sel)
			out[h][qb] = sel
		}
	}
	return out
}

// AttendSeerSparse runs causal block-sparse attention for Q, K, V using SeerAttention's AttnGate
// predictions, writing [seqLen, NumQHeads, HeadDim] into out. If scout is non-nil, the union of
// selected key blocks for the final query block is recorded for layer.
func AttendSeerSparse(cfg SeerGateConfig, w SeerGateWeights, q, k, v []float32, seqLen int, scale float64, out []float32, layer int, scout *SeerBlockScout) {
	probs, numBlocks := PredictSeerGateProbs(cfg, w, q, k, seqLen)
	selected := SelectSeerBlocks(cfg, probs, numBlocks)

	nQ := cfg.NumQHeads
	nK := cfg.NumKHeads
	hd := cfg.HeadDim
	bs := cfg.BlockSize
	groupSize := nQ / nK
	kvStride := nK * hd

	clear(out[:seqLen*nQ*hd])
	for h := range nQ {
		kv := h / groupSize
		for t := range seqLen {
			qb := t / bs
			blocks := selected[h][qb]
			toks := make([]int, 0, len(blocks)*bs)
			for _, b := range blocks {
				start := int(b) * bs
				end := min(start+bs, t+1)
				for p := start; p < end; p++ {
					toks = append(toks, p)
				}
			}
			qh := q[(t*nQ+h)*hd : (t*nQ+h+1)*hd]
			outH := out[(t*nQ+h)*hd : (t*nQ+h+1)*hd]
			nsaAttendTokens(qh, k, v, kvStride, kv, hd, scale, 1.0, toks, outH)
		}
	}

	if scout != nil && numBlocks > 0 {
		lastQB := numBlocks - 1
		seen := make(map[int32]struct{})
		var union []int32
		for h := range nQ {
			for _, b := range selected[h][lastQB] {
				if _, ok := seen[b]; !ok {
					seen[b] = struct{}{}
					union = append(union, b)
				}
			}
		}
		slices.Sort(union)
		scout.Record(layer, union)
	}
}

func seerPoolQAvg(q []float32, seqLen, nQ, hd, bs, numBlocks int) []float64 {
	out := make([]float64, numBlocks*nQ*hd)
	for b := range numBlocks {
		start := b * bs
		end := min(start+bs, seqLen)
		inv := 1.0 / float64(end-start)
		for t := start; t < end; t++ {
			for h := range nQ {
				src := (t*nQ + h) * hd
				dst := (b*nQ + h) * hd
				for d := range hd {
					out[dst+d] += float64(q[src+d])
				}
			}
		}
		for h := range nQ {
			dst := (b*nQ + h) * hd
			for d := range hd {
				out[dst+d] *= inv
			}
		}
	}
	return out
}

func seerPoolKMaxMinAvg(k []float32, seqLen, nK, hd, bs, numBlocks int) []float64 {
	out := make([]float64, numBlocks*nK*3*hd)
	for b := range numBlocks {
		start := b * bs
		end := min(start+bs, seqLen)
		inv := 1.0 / float64(end-start)
		for h := range nK {
			dst := (b*nK + h) * 3 * hd
			// Initialize max/min from first token in block.
			first := (start*nK + h) * hd
			for d := range hd {
				v := float64(k[first+d])
				out[dst+d] = v      // max
				out[dst+hd+d] = v   // min
				out[dst+2*hd+d] = v // avg accumulator
			}
			for t := start + 1; t < end; t++ {
				src := (t*nK + h) * hd
				for d := range hd {
					v := float64(k[src+d])
					if v > out[dst+d] {
						out[dst+d] = v
					}
					if v < out[dst+hd+d] {
						out[dst+hd+d] = v
					}
					out[dst+2*hd+d] += v
				}
			}
			for d := range hd {
				out[dst+2*hd+d] *= inv
			}
		}
	}
	return out
}

func seerMultiHeadLinear(x []float64, weight []float32, numBlocks, inHeads, outHeads, inCh, outCh int) []float64 {
	out := make([]float64, numBlocks*outHeads*outCh)
	rep := outHeads / inHeads
	for b := range numBlocks {
		for oh := range outHeads {
			ih := oh / rep
			xOff := (b*inHeads + ih) * inCh
			wOff := oh * inCh * outCh
			yOff := (b*outHeads + oh) * outCh
			for i := range inCh {
				xv := x[xOff+i]
				wRow := wOff + i*outCh
				for o := range outCh {
					out[yOff+o] += xv * float64(weight[wRow+o])
				}
			}
		}
	}
	return out
}
