package qwen4

import (
	"fmt"
	"math"

	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// gatherNgramRow reads row idx of length headDim into dst from either in-memory NgramTable or mmap'd DiskShards.
func gatherNgramRow(dst []float32, p *archparts.Qwen4PLEWeights, row int64) error {
	hd := p.HeadDim
	if len(p.NgramTable) > 0 {
		off := int(row) * hd
		copy(dst, p.NgramTable[off:off+hd])
		return nil
	}
	for i := range p.DiskShards {
		sh := &p.DiskShards[i]
		if row >= sh.RowStart && row < sh.RowStart+sh.Rows {
			local := int(row - sh.RowStart)
			if sh.RowInto != nil {
				if err := sh.RowInto(local*hd, dst); err != nil {
					return fmt.Errorf("qwen4: ple gguf shard read row %d: %w", row, err)
				}
				if sh.Scale != 0 && sh.Scale != 1 {
					for j := range dst {
						dst[j] *= sh.Scale
					}
				}
				return nil
			}
			vals, err := sh.Tensor.SubF32(local*hd, hd)
			if err != nil {
				return fmt.Errorf("qwen4: ple shard read row %d: %w", row, err)
			}
			copy(dst, vals)
			return nil
		}
	}
	return fmt.Errorf("qwen4: ple row %d out of range", row)
}

func modEuclidean(a, m int64) int64 {
	r := a % m
	if r < 0 {
		r += m
	}
	return r
}

// pleForward computes Qwen4MoeTextPLELayer for one token and adds its output into s.hyper.
func pleForward(id int, s *State, ls *layerState, p *archparts.Qwen4PLEWeights, q4 *archparts.Qwen4Params, hidden int, eps float64) error {
	// Shift token history left and append current token id at the end.
	n := q4.NgramSize
	copy(ls.tokHist[:n-1], ls.tokHist[1:])
	ls.tokHist[n-1] = id

	// Compute shifted[0..n-1] matching _shift_right_ignore_eos.
	var shifted [8]int64
	shifted[0] = int64(id)
	for shift := 1; shift < n; shift++ {
		if ls.segPos >= shift {
			shifted[shift] = int64(ls.tokHist[n-1-shift])
		} else {
			shifted[shift] = int64(q4.EOSTokenID)
		}
	}
	if id == q4.EOSTokenID {
		ls.segPos = 0
	} else {
		ls.segPos++
	}

	// Hash bigrams..n-grams and gather per-head embeddings into s.pleEmb.
	hd := p.HeadDim
	for ngram := 2; ngram <= n; ngram++ {
		startIdx := (ngram - 2) * q4.HeadsPerNgram
		mixed := shifted[0] * p.LayerMultipliers[0]
		for pos := 1; pos < ngram; pos++ {
			mixed ^= shifted[pos] * p.LayerMultipliers[pos]
		}
		for h := range q4.HeadsPerNgram {
			hi := startIdx + h
			row := modEuclidean(mixed, p.HeadVocabSizes[hi]) + p.HeadOffsets[hi]
			if err := gatherNgramRow(s.pleEmb[hi*hd:(hi+1)*hd], p, row); err != nil {
				return err
			}
		}
	}

	hcCount := q4.HCCount
	hcDim := hcCount * hidden

	p.KeyProj.MatmulBTInto(&s.ws, s.pleEmb, s.pleKey, 1)
	groupedRMSNormAddOne(s.pleKey, s.pleKey, p.NormKey, hcCount, hidden, eps)
	p.ValueProj.MatmulBTInto(&s.ws, s.pleEmb, s.pleVal, 1)
	groupedRMSNormAddOne(s.pleQuery, s.hyper, p.NormQuery, hcCount, hidden, eps)

	invSqrtH := float32(1.0 / math.Sqrt(float64(hidden)))
	for st := range hcCount {
		off := st * hidden
		var dot float32
		for j := range hidden {
			dot += s.pleKey[off+j] * s.pleQuery[off+j]
		}
		g := dot * invSqrtH
		var signedSqrt float32
		if g != 0 {
			absG := float64(g)
			sgn := 1.0
			if absG < 0 {
				absG = -absG
				sgn = -1.0
			}
			if absG < 1e-6 {
				absG = 1e-6
			}
			signedSqrt = float32(math.Sqrt(absG) * sgn)
		}
		sg := sigmoid32(signedSqrt)
		for j := range hidden {
			s.pleGated[off+j] = sg * s.pleVal[j]
		}
	}

	groupedRMSNormAddOne(s.pleGNorm, s.pleGated, p.NormConv, hcCount, hidden, eps)

	// Dilated causal depthwise conv1d (kernel=PLEConvKernelSize, dilation=NgramSize, activation=SiLU).
	kSize := q4.PLEConvKernelSize
	dil := q4.NgramSize
	histLen := (kSize - 1) * dil
	for c := range hcDim {
		wOff := c * kSize
		acc := p.Conv1D[wOff+kSize-1] * s.pleGNorm[c]
		for k := 0; k < kSize-1; k++ {
			lag := (kSize - 1 - k) * dil
			if ls.pleConvPos >= lag {
				ringIdx := (ls.pleConvPos - lag) % histLen
				acc += p.Conv1D[wOff+k] * ls.pleConvBuf[ringIdx*hcDim+c]
			}
		}
		s.hyper[c] += s.pleGated[c] + silu32(acc)
	}
	if histLen > 0 {
		slot := ls.pleConvPos % histLen
		copy(ls.pleConvBuf[slot*hcDim:(slot+1)*hcDim], s.pleGNorm)
		ls.pleConvPos++
	}
	return nil
}
