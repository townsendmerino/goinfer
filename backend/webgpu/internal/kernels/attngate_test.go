//go:build gpu

package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestAttnGateInPlace_perElementAndPerHead holds DeltaAttnGateShaderWGSL to float64
// ctx[t] / (1 + exp(-gate[gi])) in both modes: per-element (hd == 0, gi = t) and
// per-head (hd > 0, gi = t / hd).
func TestAttnGateInPlace_perElementAndPerHead(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()

	const heads, hd = 4, 16
	const n = heads * hd
	rng := rand.New(rand.NewPCG(7, 13))
	ctxIn := make([]float32, n)
	for i := range ctxIn {
		ctxIn[i] = float32(rng.Float64()*2 - 1)
	}

	cases := []struct {
		name   string
		hdArg  int
		gLen   int
		gateAt func(i int) int
	}{
		{"per-element", 0, n, func(i int) int { return i }},
		{"per-head", hd, heads, func(i int) int { return i / hd }},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gate := make([]float32, tc.gLen)
			for i := range gate {
				gate[i] = float32(rng.Float64()*4 - 2)
			}
			ctxBuf, err := c.UploadF32(ctxIn)
			if err != nil {
				t.Fatal(err)
			}
			defer ctxBuf.Close()
			gateBuf, err := c.UploadF32(gate)
			if err != nil {
				t.Fatal(err)
			}
			defer gateBuf.Close()

			frees, err := c.attnGateInPlace(ctxBuf, gateBuf, n, tc.hdArg)
			if err != nil {
				t.Fatal(err)
			}
			got := c.readF(ctxBuf.buf, n)
			for _, f := range frees {
				f()
			}

			var maxErr, maxRef, maxDiffUngated float64
			for i := range n {
				want := float64(ctxIn[i]) / (1.0 + math.Exp(-float64(gate[tc.gateAt(i)])))
				maxErr = max(maxErr, math.Abs(float64(got[i])-want))
				maxRef = max(maxRef, math.Abs(want))
				maxDiffUngated = max(maxDiffUngated, math.Abs(float64(ctxIn[i])-want))
			}
			if !(maxErr/maxRef <= 1e-5) {
				t.Errorf("%s: max relative error %.3g > 1e-5", tc.name, maxErr/maxRef)
			}
			if maxDiffUngated/maxRef < 0.1 {
				t.Fatalf("%s: test input is insensitive to the gate (ungated diff %.3g)", tc.name, maxDiffUngated/maxRef)
			}
		})
	}
}

// TestRunModelToPrefill_declinesAttnGate verifies that batched prefill declines a layer
// carrying a separate attention output gate so callers fall back to row-by-row decode.
func TestRunModelToPrefill_declinesAttnGate(t *testing.T) {
	rm := RunModel{
		Layers: []RunLayer{{AttnGate: &ResidentW8A8{}}},
	}
	if _, _, ok := RunModelToPrefill(&rm, 64); ok {
		t.Fatal("RunModelToPrefill accepted a layer with AttnGate != nil; want decline")
	}
}

// TestValidateDecodeModel_rejectsQGateAndAttnGate verifies that a layer setting both
// QGate and AttnGate is rejected at runner construction.
func TestValidateDecodeModel_rejectsQGateAndAttnGate(t *testing.T) {
	rm := RunModel{
		Layers: []RunLayer{{QGate: true, AttnGate: &ResidentW8A8{}}},
	}
	if err := validateDecodeModel(rm, 64); err == nil {
		t.Fatal("validateDecodeModel accepted a layer with both QGate and AttnGate; want error")
	}
}
