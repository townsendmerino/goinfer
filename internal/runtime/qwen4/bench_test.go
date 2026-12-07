package qwen4

import (
	"math"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// BenchmarkQwen4GDN_35BShape benchmarks a single Gated-DeltaNet layer at Qwen4-35B-A3B
// dimensions (hidden=2048, nKH=16, nVH=32, kHD=128, vHD=128, K=4) to measure CPU state
// recurrence and scratch overhead.
func BenchmarkQwen4GDN_35BShape(b *testing.B) {
	const (
		hidden = 2048
		nKH    = 16
		nVH    = 32
		kHD    = 128
		vHD    = 128
		kSize  = 4
	)
	kDim, vDim := nKH*kHD, nVH*vHD
	convDim := 2*kDim + vDim
	a := &darch.Architecture{
		HiddenDim: hidden,
		NumLayers: 1,
		NormEps:   1e-6,
		Qwen35: &archparts.Qwen35Params{
			ConvKernel:    kSize,
			KeyHeadDim:    kHD,
			ValueHeadDim:  vHD,
			NumKeyHeads:   nKH,
			NumValueHeads: nVH,
		},
		Qwen4: &archparts.Qwen4Params{
			HCCount:              4,
			HCLowrank:            64,
			OutputGateSigmoid:    true,
			IndexerNHeads:        4,
			IndexerHeadDim:       64,
			IndexerCompressRatio: 4,
			IndexerBudget:        64,
			NgramSize:            3,
			HeadsPerNgram:        2,
			PLEEmbedDim:          128,
			PLEConvKernelSize:    3,
		},
		MoE: &darch.MoEConfig{
			NumExperts:            16,
			TopK:                  4,
			IntermediateDim:       512,
			SharedIntermediateDim: 512,
		},
		LayerIsLinear: func(int) bool { return true },
	}
	fill := func(n int, s float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(float64(i+1))) * s
		}
		return out
	}
	q4 := func(r, c int) linalg.WeightMat {
		return linalg.QuantizeInt4(fill(r*c, 0.02), r, c, 32)
	}
	lw := &darch.LayerWeights{
		Delta: &archparts.DeltaNetWeights{
			InProjQKV: q4(convDim, hidden),
			InProjZ:   q4(vDim, hidden),
			InProjB:   fill(nVH*hidden, 0.01),
			InProjA:   fill(nVH*hidden, 0.01),
			ConvW:     fill(convDim*kSize, 0.1),
			DtBias:    fill(nVH, 0.1),
			NegExpA:   fill(nVH, -0.5),
			NormW:     fill(vHD, 1.0),
			OutProj:   q4(hidden, vDim),
		},
	}
	st := NewState(a)
	x := fill(hidden, 0.1)
	dst := make([]float32, hidden)

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		gdnForward(st, dst, x, a, lw, &st.Layers[0])
	}
}
