package clairic

import "math"

func applyLayerNorm(dst, x []float32, ln layerNorm) {
	n := len(x)
	var sum float64
	for _, v := range x {
		sum += float64(v)
	}
	mean := sum / float64(n)
	var varSum float64
	for _, v := range x {
		d := float64(v) - mean
		varSum += d * d
	}
	invStd := 1.0 / math.Sqrt(varSum/float64(n)+1e-5)
	for i, v := range x {
		normed := (float64(v) - mean) * invStd
		dst[i] = float32(normed*float64(ln.weight[i]) + float64(ln.bias[i]))
	}
}

func applyLinear(dst, x []float32, l linearLayer) {
	inDim := l.inDim
	for o := range l.outDim {
		row := l.weight[o*inDim : (o+1)*inDim]
		var acc float64
		for i, w := range row {
			acc += float64(w) * float64(x[i])
		}
		if l.bias != nil {
			acc += float64(l.bias[o])
		}
		dst[o] = float32(acc)
	}
}

func applyLinearBatch(xs [][]float32, l linearLayer) [][]float32 {
	out := make([][]float32, len(xs))
	buf := make([]float32, len(xs)*l.outDim)
	for i, x := range xs {
		row := buf[i*l.outDim : (i+1)*l.outDim]
		applyLinear(row, x, l)
		out[i] = row
	}
	return out
}

func geluExact(x float32) float32 {
	v := float64(x)
	return float32(0.5 * v * (1.0 + math.Erf(v/math.Sqrt2)))
}

func sigmoidf(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func normalizeUnitInPlace(v []float32) {
	var ss float64
	for _, x := range v {
		ss += float64(x) * float64(x)
	}
	inv := float32(1.0 / max(math.Sqrt(ss), 1e-12))
	for i := range v {
		v[i] *= inv
	}
}

func dotF32(a, b []float32) float32 {
	var acc float64
	for i, x := range a {
		acc += float64(x) * float64(b[i])
	}
	return float32(acc)
}

func logSumExp(v []float32) float64 {
	m := math.Inf(-1)
	for _, x := range v {
		if float64(x) > m {
			m = float64(x)
		}
	}
	if math.IsInf(m, -1) {
		return m
	}
	var sum float64
	for _, x := range v {
		sum += math.Exp(float64(x) - m)
	}
	return m + math.Log(sum)
}

func logSoftmax(v []float32) []float64 {
	lse := logSumExp(v)
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x) - lse
	}
	return out
}

func mhaForward(qIn, kIn, vIn [][]float32, w mhaWeights, numHeads int, keyPad []bool) [][]float32 {
	d := w.dim
	hd := d / numHeads
	nq, nk := len(qIn), len(kIn)

	qProj := linearLayer{weight: w.inProjWeight[:d*d], bias: w.inProjBias[:d], outDim: d, inDim: d}
	kProj := linearLayer{weight: w.inProjWeight[d*d : 2*d*d], bias: w.inProjBias[d : 2*d], outDim: d, inDim: d}
	vProj := linearLayer{weight: w.inProjWeight[2*d*d:], bias: w.inProjBias[2*d:], outDim: d, inDim: d}
	outProj := linearLayer{weight: w.outProjWeight, bias: w.outProjBias, outDim: d, inDim: d}

	Q := applyLinearBatch(qIn, qProj)
	K := applyLinearBatch(kIn, kProj)
	V := applyLinearBatch(vIn, vProj)

	scale := 1.0 / math.Sqrt(float64(hd))
	ctx := make([][]float32, nq)
	ctxBuf := make([]float32, nq*d)
	scores := make([]float64, nk)

	for qi := range nq {
		dst := ctxBuf[qi*d : (qi+1)*d]
		for h := range numHeads {
			lo, hi := h*hd, (h+1)*hd
			qHead := Q[qi][lo:hi]
			maxScore := math.Inf(-1)
			for ki := range nk {
				if keyPad != nil && keyPad[ki] {
					scores[ki] = math.Inf(-1)
					continue
				}
				var dot float64
				kHead := K[ki][lo:hi]
				for j := range hd {
					dot += float64(qHead[j]) * float64(kHead[j])
				}
				s := dot * scale
				scores[ki] = s
				if s > maxScore {
					maxScore = s
				}
			}
			var sumExp float64
			for ki := range nk {
				if math.IsInf(scores[ki], -1) {
					scores[ki] = 0
					continue
				}
				e := math.Exp(scores[ki] - maxScore)
				scores[ki] = e
				sumExp += e
			}
			invSum := 1.0 / sumExp
			for j := range hd {
				var acc float64
				for ki := range nk {
					if scores[ki] != 0 {
						acc += (scores[ki] * invSum) * float64(V[ki][lo+j])
					}
				}
				dst[lo+j] = float32(acc)
			}
		}
		ctx[qi] = dst
	}
	return applyLinearBatch(ctx, outProj)
}

func routeLayerForward(q, mem [][]float32, rl routeLayer, numHeads int, tgtKeyPad []bool) [][]float32 {
	rw := rl.selfAttn.dim
	n := len(q)
	normed := make([][]float32, n)
	normBuf := make([]float32, n*rw)
	for i := range n {
		normed[i] = normBuf[i*rw : (i+1)*rw]
		applyLayerNorm(normed[i], q[i], rl.norm1)
	}
	sa := mhaForward(normed, normed, normed, rl.selfAttn, numHeads, tgtKeyPad)
	out := make([][]float32, n)
	outBuf := make([]float32, n*rw)
	for i := range n {
		row := outBuf[i*rw : (i+1)*rw]
		for j := range rw {
			row[j] = q[i][j] + sa[i][j]
		}
		out[i] = row
	}
	for i := range n {
		applyLayerNorm(normed[i], out[i], rl.norm2)
	}
	ca := mhaForward(normed, mem, mem, rl.crossAttn, numHeads, nil)
	for i := range n {
		for j := range rw {
			out[i][j] += ca[i][j]
		}
	}
	ffnMid := make([]float32, rl.linear1.outDim)
	ffnOut := make([]float32, rw)
	for i := range n {
		applyLayerNorm(normed[i], out[i], rl.norm3)
		applyLinear(ffnMid, normed[i], rl.linear1)
		for j, v := range ffnMid {
			ffnMid[j] = geluExact(v)
		}
		applyLinear(ffnOut, ffnMid, rl.linear2)
		for j := range rw {
			out[i][j] += ffnOut[j]
		}
	}
	return out
}

func spanScores(qRows [][]float32, kRows [][]float32, pw int, lengthBias []float32) [][][]float32 {
	scale := float32(1.0 / math.Sqrt(float64(pw)))
	nq, nt := len(qRows), len(kRows)
	w := len(lengthBias)
	negInf := float32(math.Inf(-1))
	out := make([][][]float32, nq)
	for qi := range nq {
		qs, qe := qRows[qi][:pw], qRows[qi][pw:2*pw]
		startScores := make([]float32, nt)
		endScores := make([]float32, nt)
		for ti := range nt {
			startScores[ti] = dotF32(qs, kRows[ti][:pw]) * scale
			endScores[ti] = dotF32(qe, kRows[ti][pw:2*pw]) * scale
		}
		grid := make([][]float32, nt)
		buf := make([]float32, nt*w)
		for ti := range nt {
			row := buf[ti*w : (ti+1)*w]
			st := startScores[ti]
			for l := range w {
				if ti+l >= nt {
					row[l] = negInf
				} else {
					row[l] = st + endScores[ti+l] + lengthBias[l]
				}
			}
			grid[ti] = row
		}
		out[qi] = grid
	}
	return out
}

func composeTwoDigits(dst []float32, d0, d1 []float32, lo, hi int) {
	for v := lo; v <= hi; v++ {
		dst[v-lo] = d0[v/10] + d1[v%10]
	}
}

func composeYears(dst []float32, slots [YearDigits][]float32) {
	inside := dst[:YearOutside]
	for y := YearLow; y <= YearHigh; y++ {
		d0 := y / 1000
		d1 := (y / 100) % 10
		d2 := (y / 10) % 10
		d3 := y % 10
		inside[y-YearLow] = slots[0][d0] + slots[1][d1] + slots[2][d2] + slots[3][d3]
	}
	var total float64
	for p := range YearDigits {
		total += logSumExp(slots[p])
	}
	gap := min(logSumExp(inside)-total, -1e-6)
	dst[YearOutside] = float32(total + math.Log(-math.Expm1(gap)))
}

func temperNumber(logits, spread []float32) []float32 {
	out := make([]float32, len(logits))
	copy(out, logits)
	temp := make([]float64, 1+LexicalDigits)
	for i := range temp {
		temp[i] = math.Exp(EstimateSpreadLimit * math.Tanh(float64(spread[i])/EstimateSpreadLimit))
	}
	for i := range ExponentClasses {
		out[2+i] = float32(float64(out[2+i]) / temp[0])
	}
	for d := range LexicalDigits {
		base := 2 + ExponentClasses + d*10
		inv := 1.0 / temp[1+d]
		for k := range 10 {
			out[base+k] = float32(float64(out[base+k]) * inv)
		}
	}
	return out
}
