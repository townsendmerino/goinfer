package cpuengine

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

func synthKQuantMat(t *testing.T, r *rand.Rand, kind string, rows, cols int) linalg.WeightMat {
	t.Helper()
	normalF16 := func() (byte, byte) {
		h := uint16(8+r.IntN(6))<<10 | uint16(r.IntN(1024))
		return byte(h), byte(h >> 8)
	}
	switch kind {
	case "q4k":
		rb := linalg.Q4KRowBytes(cols)
		raw := make([]byte, rows*rb)
		for b := 0; b < len(raw); b += 144 {
			raw[b], raw[b+1] = normalF16()
			raw[b+2], raw[b+3] = normalF16()
			for i := 4; i < 144; i++ {
				raw[b+i] = byte(r.IntN(256))
			}
		}
		wm, err := linalg.WrapQ4K(raw, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		return wm
	case "q5k":
		rb := linalg.Q5KRowBytes(cols)
		raw := make([]byte, rows*rb)
		for b := 0; b < len(raw); b += 176 {
			raw[b], raw[b+1] = normalF16()
			raw[b+2], raw[b+3] = normalF16()
			for i := 4; i < 176; i++ {
				raw[b+i] = byte(r.IntN(256))
			}
		}
		wm, err := linalg.WrapQ5K(raw, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		return wm
	case "q6k":
		rb := linalg.Q6KRowBytes(cols)
		raw := make([]byte, rows*rb)
		for b := 0; b < len(raw); b += 210 {
			for i := 0; i < 208; i++ {
				raw[b+i] = byte(r.IntN(256))
			}
			raw[b+208], raw[b+209] = normalF16()
		}
		wm, err := linalg.WrapQ6K(raw, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		return wm
	case "q8_0":
		rb := linalg.Q8_0RowBytes(cols)
		raw := make([]byte, rows*rb)
		for b := 0; b < len(raw); b += 34 {
			raw[b], raw[b+1] = normalF16()
			for i := 2; i < 34; i++ {
				raw[b+i] = byte(r.IntN(256))
			}
		}
		wm, err := linalg.WrapQ8_0(raw, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		return wm
	default:
		t.Fatalf("unknown kind %q", kind)
		return linalg.WeightMat{}
	}
}

func assertBitEqualSlice(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s[%d] = %v (%08x), want %v (%08x)",
				label, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

// TestKQuantBatch_projQKVAndGatedMLPBitIdentity verifies that mixed K-quant and Q8_0 batches in projQKVToken,
// GatedMLPAct and multi-row MatmulKQuantBatch produce bit-identical outputs to separate WeightMat.MatmulBT calls.
func TestKQuantBatch_projQKVAndGatedMLPBitIdentity(t *testing.T) {
	const hidden, qDim, kvDim, inter = 256, 256, 128, 256
	r := rand.New(rand.NewPCG(71, 72))
	randVec := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64()) * 0.25
		}
		return v
	}

	arch := &darch.Architecture{
		NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		HiddenDim: hidden, IntermediateDim: inter, VocabSize: 16, NormEps: 1e-5, Act: darch.ActSiLU,
	}
	lw := &darch.LayerWeights{
		QProj:    synthKQuantMat(t, r, "q5k", qDim, hidden),
		KProj:    synthKQuantMat(t, r, "q4k", kvDim, hidden),
		VProj:    synthKQuantMat(t, r, "q6k", kvDim, hidden),
		GateProj: synthKQuantMat(t, r, "q4k", inter, hidden),
		UpProj:   synthKQuantMat(t, r, "q5k", inter, hidden),
		DownProj: synthKQuantMat(t, r, "q6k", hidden, inter),
	}
	scr := NewDecodeScratch(arch, nil)
	x := randVec(hidden)

	qGot, kGot, vGot := make([]float32, qDim), make([]float32, kvDim), make([]float32, kvDim)
	projQKVToken(testCPUBackend{}, scr, lw, x, qGot, kGot, vGot, nil, projParams{})

	qWant, kWant, vWant := make([]float32, qDim), make([]float32, kvDim), make([]float32, kvDim)
	lw.QProj.MatmulBT(x, qWant, 1)
	lw.KProj.MatmulBT(x, kWant, 1)
	lw.VProj.MatmulBT(x, vWant, 1)
	assertBitEqualSlice(t, "projQKVToken.q", qGot, qWant)
	assertBitEqualSlice(t, "projQKVToken.k", kGot, kWant)
	assertBitEqualSlice(t, "projQKVToken.v", vGot, vWant)

	mlpGot := make([]float32, hidden)
	if err := GatedMLPAct(x, mlpGot, lw, darch.ActSiLU, testCPUBackend{}, scr, nil); err != nil {
		t.Fatal(err)
	}
	gateWant, upWant, mlpWant := make([]float32, inter), make([]float32, inter), make([]float32, hidden)
	lw.GateProj.MatmulBT(x, gateWant, 1)
	lw.UpProj.MatmulBT(x, upWant, 1)
	Swiglu(gateWant, upWant)
	lw.DownProj.MatmulBT(gateWant, mlpWant, 1)
	assertBitEqualSlice(t, "GatedMLPAct", mlpGot, mlpWant)

	const M = 5
	a := randVec(M * hidden)
	q8Mat := synthKQuantMat(t, r, "q8_0", 68, hidden)
	d0, d1, d2, d3 := make([]float32, M*qDim), make([]float32, M*kvDim), make([]float32, M*kvDim), make([]float32, M*68)
	MatmulKQuantBatch(scr.WS, a, M, []linalg.BatchOp{
		{W: &lw.QProj, Dst: d0},
		{W: &lw.KProj, Dst: d1},
		{W: &lw.VProj, Dst: d2},
		{W: &q8Mat, Dst: d3},
	})
	w0, w1, w2, w3 := make([]float32, M*qDim), make([]float32, M*kvDim), make([]float32, M*kvDim), make([]float32, M*68)
	lw.QProj.MatmulBT(a, w0, M)
	lw.KProj.MatmulBT(a, w1, M)
	lw.VProj.MatmulBT(a, w2, M)
	q8Mat.MatmulBT(a, w3, M)
	assertBitEqualSlice(t, "MatmulKQuantBatch.q5k", d0, w0)
	assertBitEqualSlice(t, "MatmulKQuantBatch.q4k", d1, w1)
	assertBitEqualSlice(t, "MatmulKQuantBatch.q6k", d2, w2)
	assertBitEqualSlice(t, "MatmulKQuantBatch.q8_0", d3, w3)
}

// TestKQuantBatch_steadyStateZeroAlloc verifies that MatmulInto, projQKVToken and GatedMLPAct over K-quant weights reuse
// DecodeScratch.WS without heap allocations on serial shapes below Int4ParThreshold.
func TestKQuantBatch_steadyStateZeroAlloc(t *testing.T) {
	const hidden, qDim, kvDim, inter = 256, 128, 64, 128
	r := rand.New(rand.NewPCG(73, 74))
	arch := &darch.Architecture{
		NumLayers: 1, NumHeads: 2, NumKVHeads: 1, HeadDim: 64,
		HiddenDim: hidden, IntermediateDim: inter, VocabSize: 16, NormEps: 1e-5, Act: darch.ActSiLU,
	}
	lw := &darch.LayerWeights{
		QProj:    synthKQuantMat(t, r, "q5k", qDim, hidden),
		KProj:    synthKQuantMat(t, r, "q4k", kvDim, hidden),
		VProj:    synthKQuantMat(t, r, "q6k", kvDim, hidden),
		GateProj: synthKQuantMat(t, r, "q4k", inter, hidden),
		UpProj:   synthKQuantMat(t, r, "q5k", inter, hidden),
		DownProj: synthKQuantMat(t, r, "q6k", hidden, 256),
	}
	// DownProj needs a multiple of 256 columns for Q6_K; match IntermediateDim=256 so GatedMLPAct runs end-to-end below Int4ParThreshold.
	arch.IntermediateDim = 256
	lw.GateProj = synthKQuantMat(t, r, "q4k", 256, hidden)
	lw.UpProj = synthKQuantMat(t, r, "q5k", 256, hidden)

	scr := NewDecodeScratch(arch, nil)
	x := make([]float32, 4*hidden)
	for i := range x {
		x[i] = float32(r.NormFloat64()) * 0.1
	}
	q, k, v := make([]float32, qDim), make([]float32, kvDim), make([]float32, kvDim)
	out := make([]float32, 4*256)
	mlpOut := make([]float32, hidden)

	// Warm scr.WS once for M=4 and M=1.
	MatmulInto(scr.WS, testCPUBackend{}, &lw.QProj, x, out[:4*qDim], 4)
	MatmulInto(scr.WS, testCPUBackend{}, &lw.VProj, x, out[:4*kvDim], 4)
	MatmulInto(scr.WS, testCPUBackend{}, &lw.GateProj, x, out[:4*256], 4)
	projQKVToken(testCPUBackend{}, scr, lw, x[:hidden], q, k, v, nil, projParams{})
	if err := GatedMLPAct(x[:hidden], mlpOut, lw, darch.ActSiLU, testCPUBackend{}, scr, nil); err != nil {
		t.Fatal(err)
	}

	if allocs := testing.AllocsPerRun(50, func() {
		MatmulInto(scr.WS, testCPUBackend{}, &lw.QProj, x, out[:4*qDim], 4)
		MatmulInto(scr.WS, testCPUBackend{}, &lw.VProj, x, out[:4*kvDim], 4)
		MatmulInto(scr.WS, testCPUBackend{}, &lw.GateProj, x, out[:4*256], 4)
	}); allocs != 0 {
		t.Errorf("MatmulInto(M=4, K-quant) allocs = %v, want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		projQKVToken(testCPUBackend{}, scr, lw, x[:hidden], q, k, v, nil, projParams{})
		if err := GatedMLPAct(x[:hidden], mlpOut, lw, darch.ActSiLU, testCPUBackend{}, scr, nil); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Errorf("projQKVToken + GatedMLPAct (K-quant) allocs = %v, want 0", allocs)
	}
}
