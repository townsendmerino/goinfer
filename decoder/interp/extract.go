package interp

import "math"

// TopKNeurons returns up to k entries of acts with the largest absolute magnitude,
// ordered by |Value| descending and Index ascending on ties. Non-finite values are skipped.
func TopKNeurons(acts []float32, k int) []NeuronSpike {
	if k <= 0 || len(acts) == 0 {
		return nil
	}
	n := min(k, len(acts))
	out := make([]NeuronSpike, 0, n)
	for idx, v := range acts {
		fv := float64(v)
		if math.IsNaN(fv) || math.IsInf(fv, 0) {
			continue
		}
		mag := math.Abs(fv)
		if len(out) == n && mag <= math.Abs(float64(out[len(out)-1].Value)) {
			// Equal magnitude at a higher index loses the ascending-index tie-break.
			continue
		}
		pos := len(out)
		if len(out) < n {
			out = append(out, NeuronSpike{})
		} else {
			pos = n - 1
		}
		for pos > 0 && math.Abs(float64(out[pos-1].Value)) < mag {
			out[pos] = out[pos-1]
			pos--
		}
		out[pos] = NeuronSpike{Index: idx, Value: v}
	}
	return out
}

// SummarizeHeadAttn computes Shannon entropy (in nats) and up to topM highest-weight
// entries over probs[loCol : hiCol+1], where physical column col maps to absolute
// sequence position basePos + col. Entries are ordered by Weight descending and Pos ascending on ties.
func SummarizeHeadAttn(probs []float32, loCol, hiCol, basePos, topM int) HeadAttn {
	if loCol < 0 {
		loCol = 0
	}
	if hiCol >= len(probs) {
		hiCol = len(probs) - 1
	}
	if loCol > hiCol {
		return HeadAttn{}
	}
	var top []AttnWeight
	if topM > 0 {
		capM := min(topM, hiCol-loCol+1)
		top = make([]AttnWeight, 0, capM)
	}
	var ent float64
	for col := loCol; col <= hiCol; col++ {
		w := probs[col]
		fw := float64(w)
		if fw > 0 && !math.IsNaN(fw) && !math.IsInf(fw, 0) {
			ent -= fw * math.Log(fw)
		}
		if topM <= 0 || math.IsNaN(fw) || math.IsInf(fw, 0) {
			continue
		}
		capM := cap(top)
		if len(top) == capM && w <= top[len(top)-1].Weight {
			continue
		}
		pos := len(top)
		if len(top) < capM {
			top = append(top, AttnWeight{})
		} else {
			pos = capM - 1
		}
		for pos > 0 && top[pos-1].Weight < w {
			top[pos] = top[pos-1]
			pos--
		}
		top[pos] = AttnWeight{Pos: basePos + col, Weight: w}
	}
	return HeadAttn{
		Entropy: float32(ent),
		Top:     top,
	}
}

// RouterBoundaryMargin returns the smallest selected expert's score minus the largest
// finite rejected expert's score. It returns 0 when selected is empty, every expert is
// selected, or no finite rejected score exists.
func RouterBoundaryMargin(scores []float32, selected []int) float32 {
	if len(selected) == 0 || len(selected) >= len(scores) {
		return 0
	}
	var maskBuf [256]bool
	var isSel []bool
	if len(scores) <= len(maskBuf) {
		isSel = maskBuf[:len(scores)]
	} else {
		isSel = make([]bool, len(scores))
	}
	minSel := math.Inf(1)
	anySel := false
	for _, e := range selected {
		if e < 0 || e >= len(scores) {
			continue
		}
		isSel[e] = true
		f := float64(scores[e])
		if !math.IsNaN(f) && !math.IsInf(f, 0) && f < minSel {
			minSel = f
			anySel = true
		}
	}
	if !anySel {
		return 0
	}
	maxRej := math.Inf(-1)
	anyRej := false
	for e, sc := range scores {
		if isSel[e] {
			continue
		}
		f := float64(sc)
		if !math.IsNaN(f) && !math.IsInf(f, 0) && f > maxRej {
			maxRej = f
			anyRej = true
		}
	}
	if !anyRej {
		return 0
	}
	return float32(minSel - maxRej)
}
