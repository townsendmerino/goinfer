package cpuengine

import (
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

func benchFloatSlice(n int, seed int64) []float32 {
	r := rand.New(rand.NewPCG(uint64(seed), 0))
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(r.NormFloat64())
	}
	return s
}

func BenchmarkSwiGLU_Inter4864(b *testing.B) {
	const dim = 4864
	gate := benchFloatSlice(dim, 1)
	up := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		Swiglu(gate, up)
	}
}

func BenchmarkSwiGLU_Inter8960(b *testing.B) {
	const dim = 8960
	gate := benchFloatSlice(dim, 1)
	up := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		Swiglu(gate, up)
	}
}

func BenchmarkAddBias_Dim896(b *testing.B) {
	const dim = 896
	x := benchFloatSlice(dim, 1)
	bias := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		AddBias(x, bias)
	}
}

func BenchmarkAddBias_Dim4864(b *testing.B) {
	const dim = 4864
	x := benchFloatSlice(dim, 1)
	bias := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		AddBias(x, bias)
	}
}

func BenchmarkResidualAdd_Dim896(b *testing.B) {
	const dim = 896
	h := benchFloatSlice(dim, 1)
	sub := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		AddResidual(h, sub)
	}
}

func BenchmarkResidualAdd_Dim2048(b *testing.B) {
	const dim = 2048
	h := benchFloatSlice(dim, 1)
	sub := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		AddResidual(h, sub)
	}
}

func BenchmarkMoE_Combine_Dim2048(b *testing.B) {
	const dim = 2048
	out := benchFloatSlice(dim, 1)
	expOut := benchFloatSlice(dim, 2)
	b.SetBytes(dim * 4)
	for b.Loop() {
		AddScaled(out, expOut, 0.75)
	}
}

func BenchmarkSoftmaxF32_E64(b *testing.B) {
	const E = 64
	logits := benchFloatSlice(E, 1)
	b.SetBytes(E * 4)
	for b.Loop() {
		_ = SoftmaxF32(logits)
	}
}

func BenchmarkDeltaNet_Recurrence_Heads16_Dim128(b *testing.B) {
	const nv = 16
	const nk = 4
	const hk = 128
	const hv = 128
	keyDim := hk * nk
	valueDim := hv * nv
	convDim := 2*keyDim + valueDim

	conv := benchFloatSlice(convDim, 1)
	at := benchFloatSlice(nv, 2)
	bt := benchFloatSlice(nv, 3)
	w := &archparts.DeltaNetWeights{
		DtBias:  benchFloatSlice(nv, 4),
		NegExpA: benchFloatSlice(nv, 5),
	}
	p := archparts.Qwen35Params{
		NumKeyHeads:   nk,
		NumValueHeads: nv,
		KeyHeadDim:    hk,
		ValueHeadDim:  hv,
	}
	st := &DeltaState{
		S: make([]float32, nv*hk*hv),
	}
	sOrig := benchFloatSlice(nv*hk*hv, 6)
	core := make([]float32, valueDim)

	b.SetBytes(int64(nv * hk * hv * 4 * 2))
	for b.Loop() {
		copy(st.S, sOrig)
		DeltaNetRecurrence(core, conv, at, bt, w, p, st)
	}
}

func BenchmarkKDA_Recurrence_Heads16_Dim128(b *testing.B) {
	const H = 16
	const D = 128
	projSize := H * D

	q := benchFloatSlice(projSize, 1)
	k := benchFloatSlice(projSize, 2)
	v := benchFloatSlice(projSize, 3)
	gDecayRaw := benchFloatSlice(projSize, 4)
	betaLogits := benchFloatSlice(H, 5)
	w := &archparts.KDAWeights{
		DtBias: benchFloatSlice(projSize, 6),
		ALog:   benchFloatSlice(H, 7),
	}
	p := archparts.KDAParams{
		NumHeads:   H,
		HeadDim:    D,
		LowerBound: -5.0,
	}
	st := &KDAState{
		S: make([]float32, H*D*D),
	}
	sOrig := benchFloatSlice(H*D*D, 8)
	core := make([]float32, projSize)

	b.SetBytes(int64(H * D * D * 4 * 2))
	for b.Loop() {
		copy(st.S, sOrig)
		KDARecurrence(core, q, k, v, gDecayRaw, betaLogits, w, p, st)
	}
}
