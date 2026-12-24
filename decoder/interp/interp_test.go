package interp

import (
	"math"
	"testing"
)

func TestTraceSpec_activeAndWantsLayer(t *testing.T) {
	t.Parallel()
	var zero TraceSpec
	if zero.Active() {
		t.Fatal("zero TraceSpec reported Active")
	}
	if !zero.WantsLayer(0) || !zero.WantsLayer(42) {
		t.Fatal("empty Layers should match every layer")
	}
	s := TraceSpec{TopNeurons: 4, Layers: []int{1, 3}}
	if !s.Active() {
		t.Fatal("non-zero TopNeurons should be Active")
	}
	if s.WantsLayer(0) || !s.WantsLayer(1) || s.WantsLayer(2) || !s.WantsLayer(3) {
		t.Fatalf("WantsLayer mismatch for %v", s.Layers)
	}
}

func TestTopKNeurons_magnitudeAndTieBreak(t *testing.T) {
	t.Parallel()
	acts := []float32{
		1.5,
		float32(math.NaN()),
		-4.0,
		2.25,
		4.0,
		float32(math.Inf(1)),
		-2.25,
	}
	got := TopKNeurons(acts, 4)
	want := []NeuronSpike{
		{Index: 2, Value: -4.0},
		{Index: 4, Value: 4.0},
		{Index: 3, Value: 2.25},
		{Index: 6, Value: -2.25},
	}
	if len(got) != len(want) {
		t.Fatalf("len(got) = %d, want %d (%v)", len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("got[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
	if out := TopKNeurons(acts, 0); out != nil {
		t.Errorf("k=0 returned %v, want nil", out)
	}
}

func TestSummarizeHeadAttn_entropyAndBaseOffset(t *testing.T) {
	t.Parallel()
	// Active window [1, 4] with basePos=10 -> absolute positions 11..14.
	probs := []float32{0.99, 0.25, 0.25, 0.25, 0.25, 0.99}
	ha := SummarizeHeadAttn(probs, 1, 4, 10, 2)
	wantEnt := math.Log(4)
	if math.Abs(float64(ha.Entropy)-wantEnt) > 1e-5 {
		t.Errorf("uniform entropy = %g, want %g", ha.Entropy, wantEnt)
	}
	// Tie-break keeps ascending absolute positions 11, 12.
	if len(ha.Top) != 2 || ha.Top[0].Pos != 11 || ha.Top[1].Pos != 12 {
		t.Fatalf("tie-broken Top = %+v, want pos 11 and 12", ha.Top)
	}

	peaked := []float32{0, 0.1, 0.7, 0.2}
	ha2 := SummarizeHeadAttn(peaked, 0, 3, 0, 3)
	if len(ha2.Top) != 3 || ha2.Top[0].Pos != 2 || ha2.Top[1].Pos != 3 || ha2.Top[2].Pos != 1 {
		t.Fatalf("peaked Top = %+v, want positions [2, 3, 1]", ha2.Top)
	}
}

func TestRouterBoundaryMargin(t *testing.T) {
	t.Parallel()
	scores := []float32{0.10, 0.45, 0.31, 0.14}
	got := RouterBoundaryMargin(scores, []int{1, 2})
	if math.Abs(float64(got-(0.31-0.14))) > 1e-6 {
		t.Errorf("margin = %g, want %g", got, 0.31-0.14)
	}
	if m := RouterBoundaryMargin(scores, []int{0, 1, 2, 3}); m != 0 {
		t.Errorf("all-selected margin = %g, want 0", m)
	}
	if m := RouterBoundaryMargin(scores, nil); m != 0 {
		t.Errorf("empty-selected margin = %g, want 0", m)
	}
}

func TestAblationSpec_keyMaskedAndLinearizedNorms(t *testing.T) {
	t.Parallel()
	var empty AblationSpec
	if empty.Active() || empty.KeyMasked(0) {
		t.Fatal("empty AblationSpec should be inactive")
	}
	ab := AblationSpec{MaskKeySpans: [][2]int{{2, 5}, {8, 10}}}
	if !ab.Active() || ab.KeyMasked(1) || !ab.KeyMasked(2) || !ab.KeyMasked(4) || ab.KeyMasked(5) || !ab.KeyMasked(9) {
		t.Fatal("KeyMasked interval mismatch")
	}

	// Verify LinearizedFinalNormDirection exactness for LayerNorm with bias and logitScale divisor.
	h := []float32{1.2, -0.4, 0.8, 2.0}
	w := []float32{0.5, 1.5, -1.0, 2.0}
	b := []float32{0.1, -0.2, 0.3, 0.0}
	uDiff := []float32{0.7, -1.1, 0.4, 0.9}
	const eps = 1e-5
	const scale = 2.5

	wHat, biasDelta := LinearizedFinalNormDirection(h, w, b, uDiff, true, false, eps, scale)
	got := DotF32(h, wHat) + biasDelta

	var mean float64
	for _, v := range h {
		mean += float64(v)
	}
	mean /= 4
	var vr float64
	for _, v := range h {
		d := float64(v) - mean
		vr += d * d
	}
	invStd := 1.0 / math.Sqrt(vr/4+eps)
	var direct float64
	for i := range h {
		normed := (float64(h[i])-mean)*invStd*float64(w[i]) + float64(b[i])
		direct += (normed * float64(uDiff[i])) / scale
	}
	if math.Abs(float64(got)-direct) > 1e-5 {
		t.Errorf("LayerNorm linearized margin = %g, want %g", got, direct)
	}
}
