package interp

import "math"

// DotF32 computes the inner product of a and b using float64 accumulation.
func DotF32(a, b []float32) float32 {
	n := min(len(a), len(b))
	var sum float64
	for i := range n {
		sum += float64(a[i]) * float64(b[i])
	}
	return float32(sum)
}

// ApplySoftcap applies softcap * tanh(x / softcap) when softcap > 0, else returns x.
func ApplySoftcap(x float32, softcap float64) float32 {
	if softcap <= 0 {
		return x
	}
	return float32(softcap * math.Tanh(float64(x)/softcap))
}

// LinearizedFinalNormDirection folds the frozen scale of the model's final normalization
// at finalH together with any pre-softcap logitScale divisor (0 or 1 = none) into an
// effective linear readout vector wHat (and constant biasDelta for LayerNorm with bias),
// such that DotF32(finalH, wHat) + biasDelta equals the exact pre-softcap logit difference
// associated with uDiff = W_U[winner] - W_U[runnerUp].
func LinearizedFinalNormDirection(finalH, normWeight, normBias, uDiff []float32, isLayerNorm, rmsAddOne bool, eps, logitScale float64) (wHat []float32, biasDelta float32) {
	dim := len(finalH)
	if dim == 0 || len(uDiff) < dim {
		return nil, 0
	}
	invLogitScale := 1.0
	if logitScale != 0 && logitScale != 1 {
		invLogitScale = 1.0 / logitScale
	}
	wHat = make([]float32, dim)
	if len(normWeight) == 0 {
		for i := range dim {
			wHat[i] = float32(float64(uDiff[i]) * invLogitScale)
		}
		return wHat, 0
	}
	if isLayerNorm {
		var mean float64
		for _, v := range finalH {
			mean += float64(v)
		}
		mean /= float64(dim)
		var vr float64
		for _, v := range finalH {
			d := float64(v) - mean
			vr += d * d
		}
		invStd := 1.0 / math.Sqrt(vr/float64(dim)+eps)
		d := make([]float64, dim)
		var meanD float64
		for i := range dim {
			d[i] = float64(normWeight[i]) * float64(uDiff[i])
			meanD += d[i]
		}
		meanD /= float64(dim)
		for i := range dim {
			wHat[i] = float32((d[i] - meanD) * invStd * invLogitScale)
		}
		if len(normBias) >= dim {
			var bd float64
			for i := range dim {
				bd += float64(normBias[i]) * float64(uDiff[i])
			}
			biasDelta = float32(bd * invLogitScale)
		}
		return wHat, biasDelta
	}

	// RMSNorm (with optional Gemma 1+w offset).
	var ss float64
	for _, v := range finalH {
		ss += float64(v) * float64(v)
	}
	rmsScale := 1.0 / math.Sqrt(ss/float64(dim)+eps)
	for i := range dim {
		gw := float64(normWeight[i])
		if rmsAddOne {
			gw += 1.0
		}
		wHat[i] = float32(rmsScale * gw * float64(uDiff[i]) * invLogitScale)
	}
	return wHat, 0
}

// LinearizedRMSDirection folds the frozen RMSNorm scale of preNormVec (with normWeight
// and optional rmsAddOne) into upstream direction wDownstream, returning wUpstream such
// that DotF32(preNormVec, wUpstream) == DotF32(RMSNorm(preNormVec), wDownstream).
func LinearizedRMSDirection(preNormVec, normWeight, wDownstream []float32, rmsAddOne bool, eps float64) []float32 {
	dim := len(preNormVec)
	if dim == 0 || len(normWeight) < dim || len(wDownstream) < dim {
		return nil
	}
	var ss float64
	for _, v := range preNormVec {
		ss += float64(v) * float64(v)
	}
	rmsScale := 1.0 / math.Sqrt(ss/float64(dim)+eps)
	out := make([]float32, dim)
	for i := range dim {
		gw := float64(normWeight[i])
		if rmsAddOne {
			gw += 1.0
		}
		out[i] = float32(rmsScale * gw * float64(wDownstream[i]))
	}
	return out
}

// LayerDownstreamScales returns per-layer cumulative product Pi[l] = prod_{m=l}^{n-1} sigma_m,
// where n is len(sublayers) and sigma_m is sublayers[m].Scalar (treating 0 as 1). A contribution
// added inside layer l before its output scalar is scaled by Pi[l] upon reaching the final pre-norm residual.
func LayerDownstreamScales(sublayers []LayerSublayers) []float32 {
	n := len(sublayers)
	if n == 0 {
		return nil
	}
	pi := make([]float32, n)
	acc := 1.0
	for l := n - 1; l >= 0; l-- {
		sc := float64(sublayers[l].Scalar)
		if sc == 0 {
			sc = 1.0
		}
		acc *= sc
		pi[l] = float32(acc)
	}
	return pi
}
