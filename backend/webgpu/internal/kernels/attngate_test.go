//go:build gpu

package kernels

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestAttnGateInPlace_perElementAndPerHead holds DeltaAttnGateShaderWGSL to float64
// ctx[t] / (1 + exp(-gate[gi])) in both modes: per-element (hd == 0, gi = t) and
// per-head (hd > 0, gi = t / hd), including single-workgroup and multi-workgroup
// non-multiple-of-64 sizes.
func TestAttnGateInPlace_perElementAndPerHead(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()

	rng := rand.New(rand.NewPCG(7, 13))
	cases := []struct {
		name   string
		heads  int
		hd     int
		hdArg  int
		gLen   int
		gateAt func(i, hd int) int
	}{
		{"per-element/64", 4, 16, 0, 64, func(i, _ int) int { return i }},
		{"per-head/64", 4, 16, 16, 4, func(i, hd int) int { return i / hd }},
		{"per-element/132-multiwg", 11, 12, 0, 132, func(i, _ int) int { return i }},
		{"per-head/132-multiwg", 11, 12, 12, 11, func(i, hd int) int { return i / hd }},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.heads * tc.hd
			ctxIn := make([]float32, n)
			for i := range ctxIn {
				ctxIn[i] = float32(rng.Float64()*2 - 1)
			}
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
				want := float64(ctxIn[i]) / (1.0 + math.Exp(-float64(gate[tc.gateAt(i, tc.hd)])))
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

// TestDecodeRunner_attnGatePerHead exercises decodeRunnerBuild.emitAttnMixer's per-head
// gate path (lw.AttnGate.nRows() == nH, gateHD = hd > 0): a per-head [nH, hidden] gate
// must match a broadcast-equivalent per-element [nH*hd, hidden] gate and differ from an
// ungated runner.
func TestDecodeRunner_attnGatePerHead(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()

	const hidden, nH, nKV, hd, inter, vocab = 64, 4, 2, 16, 64, 32
	const qDim, kvDim = nH * hd, nKV * hd
	const eps, scale = float32(1e-5), float32(0.25)

	rng := rand.New(rand.NewPCG(19, 23))
	randF32 := func(n int, mag float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32((rng.Float64()*2 - 1) * mag)
		}
		return out
	}
	upF32 := func(v []float32) *DeviceBuffer {
		b, err := c.UploadF32(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	upW8 := func(rows, cols int) *ResidentW8A8 {
		q := make([]int8, rows*cols)
		for i := range q {
			q[i] = int8(rng.IntN(201) - 100)
		}
		sc := make([]float32, rows)
		for i := range sc {
			sc[i] = 0.01
		}
		w, err := c.UploadW8A8(q, sc, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		return w
	}

	invFreq := make([]float32, hd/2)
	for d := range invFreq {
		invFreq[d] = float32(1.0 / math.Pow(10000, float64(2*d)/float64(hd)))
	}
	kc, err := c.NewKVCache(nil, 4*kvDim)
	if err != nil {
		t.Fatal(err)
	}
	vc, err := c.NewKVCache(nil, 4*kvDim)
	if err != nil {
		t.Fatal(err)
	}
	mw := ModelW{
		FinalNorm: upF32(randF32(hidden, 1.0)),
		LMHead:    upW8(vocab, hidden),
		Layers: []LayerW{{
			Attn: AttnWeights{
				Norm:    upF32(randF32(hidden, 1.0)),
				QProj:   upW8(qDim, hidden),
				KProj:   upW8(kvDim, hidden),
				VProj:   upW8(kvDim, hidden),
				OProj:   upW8(hidden, qDim),
				InvFreq: upF32(invFreq),
				KCache:  kc,
				VCache:  vc,
			},
			MLPNorm: upF32(randF32(hidden, 1.0)),
			Gate:    upW8(inter, hidden),
			Up:      upW8(inter, hidden),
			Down:    upW8(hidden, inter),
		}},
	}
	defer mw.Release()

	// Build a per-head gate [nH, hidden] and its exact broadcast [nH*hd, hidden].
	headQ := make([]int8, nH*hidden)
	headSc := make([]float32, nH)
	for h := range nH {
		headSc[h] = 0.05
		for k := range hidden {
			headQ[h*hidden+k] = int8(rng.IntN(201) - 100)
		}
	}
	elemQ := make([]int8, qDim*hidden)
	elemSc := make([]float32, qDim)
	for h := range nH {
		for d := range hd {
			row := h*hd + d
			elemSc[row] = headSc[h]
			copy(elemQ[row*hidden:(row+1)*hidden], headQ[h*hidden:(h+1)*hidden])
		}
	}
	perHeadW, err := c.UploadW8A8(headQ, headSc, nH, hidden)
	if err != nil {
		t.Fatal(err)
	}
	defer perHeadW.Release()
	perElemW, err := c.UploadW8A8(elemQ, elemSc, qDim, hidden)
	if err != nil {
		t.Fatal(err)
	}
	defer perElemW.Release()

	inputs := [][]float32{randF32(hidden, 1.0), randF32(hidden, 1.0), randF32(hidden, 1.0)}
	runWith := func(gate DecodeWeight) []float32 {
		rm := w8Model(mw)
		rm.Layers[0].AttnGate = gate
		r, err := c.newDecodeRunner(rm, hidden, nH, nKV, hd, inter, 0, eps, scale, false)
		if err != nil {
			t.Fatalf("newDecodeRunner: %v", err)
		}
		defer r.Release()
		var last []float32
		for pos, x := range inputs {
			last, err = r.Run(x, pos, 0)
			if err != nil {
				t.Fatalf("Run(pos=%d): %v", pos, err)
			}
		}
		return last
	}

	gotHead := runWith(perHeadW)
	gotElem := runWith(perElemW)
	gotUngated := runWith(nil)

	relL2 := func(a, b []float32) float64 {
		var dd, bb float64
		for i := range a {
			d := float64(a[i]) - float64(b[i])
			dd += d * d
			bb += float64(b[i]) * float64(b[i])
		}
		return math.Sqrt(dd / bb)
	}
	if r := relL2(gotHead, gotElem); !(r <= 1e-5) {
		t.Errorf("per-head gate vs broadcast per-element gate: relL2=%.3g, want <= 1e-5", r)
	}
	if r := relL2(gotHead, gotUngated); !(r > 0.05) {
		t.Errorf("per-head gate vs ungated: relL2=%.3g, want > 0.05 (gate did not fire)", r)
	}
}

// TestRunModelToPrefill_declinesAttnGate verifies that batched prefill accepts a valid
// minimal dense layer with AttnGate == nil and declines the same layer once AttnGate is set.
func TestRunModelToPrefill_declinesAttnGate(t *testing.T) {
	w := &ResidentW8A8{}
	rm := RunModel{
		LmHead: w,
		Layers: []RunLayer{{
			Q: w, K: w, V: w, O: w,
			Gate: w, Up: w, Down: w,
		}},
	}
	if _, _, ok := RunModelToPrefill(&rm, 64); !ok {
		t.Fatal("RunModelToPrefill declined minimal dense layer with AttnGate == nil; want accept")
	}
	rm.Layers[0].AttnGate = w
	if _, _, ok := RunModelToPrefill(&rm, 64); ok {
		t.Fatal("RunModelToPrefill accepted the same layer with AttnGate != nil; want decline")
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

// TestPostNormEps_decodeAndPrefill verifies that RunModel.PostNormEps (FeatPostNormEps)
// controls PostAttnNorm and PostMLPNorm in both DecodeRunner and batched prefill
// (RunModelToPrefill -> prefillLastRows): with small sublayer outputs and eps=1e-1 vs
// postEps=1e-8, DecodeRunner and batched prefill agree to <=1e-5 relL2 and both diverge
// sharply from the PostNormEps=0 (fallback to eps) baseline.
func TestPostNormEps_decodeAndPrefill(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()

	const hidden, nH, nKV, hd, inter, vocab = 64, 4, 2, 16, 64, 32
	const qDim, kvDim = nH * hd, nKV * hd
	const eps, postEps, scale = float32(1e-1), float32(1e-8), float32(0.25)

	rng := rand.New(rand.NewPCG(29, 31))
	randF32 := func(n int, mag float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32((rng.Float64()*2 - 1) * mag)
		}
		return out
	}
	upF32 := func(v []float32) *DeviceBuffer {
		b, err := c.UploadF32(v)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	upW8 := func(rows, cols int, scVal float32) *ResidentW8A8 {
		q := make([]int8, rows*cols)
		for i := range q {
			q[i] = int8(rng.IntN(201) - 100)
		}
		sc := make([]float32, rows)
		for i := range sc {
			sc[i] = scVal
		}
		w, err := c.UploadW8A8(q, sc, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		return w
	}

	invFreq := make([]float32, hd/2)
	for d := range invFreq {
		invFreq[d] = float32(1.0 / math.Pow(10000, float64(2*d)/float64(hd)))
	}
	kc, err := c.NewKVCache(nil, 4*kvDim)
	if err != nil {
		t.Fatal(err)
	}
	vc, err := c.NewKVCache(nil, 4*kvDim)
	if err != nil {
		t.Fatal(err)
	}
	postAttn := upF32(randF32(hidden, 1.0))
	defer postAttn.Close()
	postMLP := upF32(randF32(hidden, 1.0))
	defer postMLP.Close()
	// Small O/Down weight scales keep pre-post-norm activations around 1e-3 so eps=1e-1 vs postEps=1e-8 is unmistakable.
	mw := ModelW{
		FinalNorm: upF32(randF32(hidden, 1.0)),
		LMHead:    upW8(vocab, hidden, 0.01),
		Layers: []LayerW{{
			Attn: AttnWeights{
				Norm:    upF32(randF32(hidden, 1.0)),
				QProj:   upW8(qDim, hidden, 0.01),
				KProj:   upW8(kvDim, hidden, 0.01),
				VProj:   upW8(kvDim, hidden, 0.01),
				OProj:   upW8(hidden, qDim, 1e-4),
				InvFreq: upF32(invFreq),
				KCache:  kc,
				VCache:  vc,
			},
			MLPNorm: upF32(randF32(hidden, 1.0)),
			Gate:    upW8(inter, hidden, 0.01),
			Up:      upW8(inter, hidden, 0.01),
			Down:    upW8(hidden, inter, 1e-4),
		}},
	}
	defer mw.Release()

	inputs := [][]float32{randF32(hidden, 1.0), randF32(hidden, 1.0), randF32(hidden, 1.0)}
	buildRM := func(pEps float32) RunModel {
		rm := w8Model(mw)
		rm.PostNormEps = pEps
		rm.Layers[0].PostAttnNorm = postAttn.buf
		rm.Layers[0].PostMLPNorm = postMLP.buf
		return rm
	}
	runDecode := func(pEps float32) []float32 {
		rm := buildRM(pEps)
		r, err := c.newDecodeRunner(rm, hidden, nH, nKV, hd, inter, 0, eps, scale, false)
		if err != nil {
			t.Fatalf("newDecodeRunner(postEps=%g): %v", pEps, err)
		}
		defer r.Release()
		var last []float32
		for pos, x := range inputs {
			last, err = r.Run(x, pos, pos)
			if err != nil {
				t.Fatalf("Run(pos=%d): %v", pos, err)
			}
		}
		return last
	}
	runPrefill := func(pEps float32) []float32 {
		rm := buildRM(pEps)
		pm, pp, ok := RunModelToPrefill(&rm, hd)
		if !ok {
			t.Fatalf("RunModelToPrefill declined sandwich-norm dense layer (postEps=%g)", pEps)
		}
		if pm.PostNormEps != pEps {
			t.Fatalf("RunModelToPrefill PostNormEps = %g, want %g", pm.PostNormEps, pEps)
		}
		got, err := c.prefillLastRows(inputs, pm, pp, nil, hidden, nH, nKV, hd, inter, []int{0, 1, 2}, 0, eps, scale, false)
		if err != nil {
			t.Fatalf("prefillLastRows(postEps=%g): %v", pEps, err)
		}
		return got
	}

	decPost := runDecode(postEps)
	decBase := runDecode(0)
	prePost := runPrefill(postEps)
	preBase := runPrefill(0)

	relL2 := func(a, b []float32) float64 {
		var dd, bb float64
		for i := range a {
			d := float64(a[i]) - float64(b[i])
			dd += d * d
			bb += float64(b[i]) * float64(b[i])
		}
		return math.Sqrt(dd / bb)
	}
	t.Logf("relL2(decPost, prePost)=%.4g relL2(decBase, preBase)=%.4g relL2(decPost, decBase)=%.4g relL2(prePost, preBase)=%.4g",
		relL2(decPost, prePost), relL2(decBase, preBase), relL2(decPost, decBase), relL2(prePost, preBase))
	if r := relL2(decPost, prePost); !(r <= 1e-5) {
		t.Errorf("decode vs prefill with PostNormEps=%g: relL2=%.3g, want <= 1e-5", postEps, r)
	}
	if r := relL2(decPost, decBase); !(r > 0.1) {
		t.Errorf("decode PostNormEps=%g vs fallback eps=%g: relL2=%.3g, want > 0.1", postEps, eps, r)
	}
	if r := relL2(prePost, preBase); !(r > 0.1) {
		t.Errorf("prefill PostNormEps=%g vs fallback eps=%g: relL2=%.3g, want > 0.1", postEps, eps, r)
	}
}
