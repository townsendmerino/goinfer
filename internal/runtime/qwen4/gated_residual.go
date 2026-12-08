package qwen4

import (
	"math"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

func sigmoid32(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(float64(-x))))
}

func silu32(x float32) float32 {
	return x * sigmoid32(x)
}

// groupedRMSNormAddOne applies Qwen4MoeTextRMSNorm with group_size = groupSize and (1+w) weight scaling.
func groupedRMSNormAddOne(dst, src, w []float32, groups, groupSize int, eps float64) {
	for g := range groups {
		off := g * groupSize
		var ss float64
		for i := range groupSize {
			v := float64(src[off+i])
			ss += v * v
		}
		inv := float32(1.0 / math.Sqrt(ss/float64(groupSize)+eps))
		for i := range groupSize {
			dst[off+i] = src[off+i] * inv * (1.0 + w[off+i])
		}
	}
}

// applyGatedResidual computes Qwen4MoeTextGatedResidual:
//   - mixed: [hidden] weighted mean across hc_count streams
//   - inj: [hc_count] injection weights (only filled when w.BlockInject.Rows() > 0)
func applyGatedResidual(ws *linalg.Workspace, mixed, inj, hyper, normBuf, downBuf, upBuf []float32,
	w *archparts.Qwen4GatedResidualWeights, hcCount, hidden int, eps float64) {
	groupedRMSNormAddOne(normBuf, hyper, w.HCNorm, hcCount, hidden, eps)

	w.InputMixDown.MatmulBTInto(ws, normBuf, downBuf, 1)
	invHC := float32(1.0 / float64(hcCount))
	for i := range downBuf {
		downBuf[i] = silu32(downBuf[i] * invHC)
	}
	w.InputMixUp.MatmulBTInto(ws, downBuf, upBuf, 1)
	for i := range upBuf {
		upBuf[i] = sigmoid32(upBuf[i])
	}

	clear(mixed)
	for s := range hcCount {
		off := s * hidden
		for j := range hidden {
			mixed[j] += upBuf[off+j] * normBuf[off+j]
		}
	}
	for j := range hidden {
		mixed[j] *= invHC
	}

	if w.BlockInject.Rows() > 0 {
		w.BlockInject.MatmulBTInto(ws, normBuf, inj, 1)
		for s := range hcCount {
			inj[s] = 2.0 * sigmoid32(inj[s]*invHC)
		}
	}
}

// injectResidual adds subOut * inj[s] into stream s of hyper.
func injectResidual(hyper, subOut, inj []float32, hcCount, hidden int) {
	for s := range hcCount {
		off := s * hidden
		g := inj[s]
		for j := range hidden {
			hyper[off+j] += subOut[j] * g
		}
	}
}
