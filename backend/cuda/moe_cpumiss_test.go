//go:build cuda

package cuda

import (
	"math"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestMoECPUMisses_tinyMatchesTheCard decodes a tiny MoE with fewer expert slots (3) than experts (4), once with every
// routed expert computed on the card and once with the missed ones computed on the CPU: the CPU path ran, each position's
// logits agree to rounding, and the greedy token is the same.
func TestMoECPUMisses_tinyMatchesTheCard(t *testing.T) {
	requireCUDADevice(t)
	t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "1")
	t.Setenv("GOINFER_MOE_CACHE_SLOTS", "3")
	m, err := decoder.Load("../../testdata/qwen35-tiny", decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("not CUDA-resident: %s", m.ResidentDecline())
	}
	prompt := []int{1, 7, 42, 100, 5, 200, 13, 88, 3, 71, 128, 9, 250, 17, 60, 200, 33, 4, 99, 150, 21, 8, 180, 77}
	run := func(cpu bool) [][]float32 {
		if !r.SetCPUMissesForTest(cpu) {
			t.Fatal("SetCPUMissesForTest refused this load")
		}
		r.Reset()
		out := make([][]float32, len(prompt))
		for i, tok := range prompt {
			l, err := r.Forward(m.EmbedResidentForTest(tok), i)
			if err != nil {
				t.Fatalf("cpu=%v position %d: %v", cpu, i, err)
			}
			out[i] = slices.Clone(l)
		}
		return out
	}
	card := run(false)
	if r.cpu.experts != 0 {
		t.Fatalf("the CPU computed %d experts with the path off", r.cpu.experts)
	}
	got := run(true)
	if r.cpu.experts == 0 {
		t.Fatal("the CPU computed no expert: no routed expert missed the cache, so the test reads nothing")
	}
	var worst float64
	for i := range card {
		var num, den float64
		for k, v := range card[i] {
			d := float64(got[i][k]) - float64(v)
			num, den = num+d*d, den+float64(v)*float64(v)
		}
		rel := math.Sqrt(num / den)
		worst = max(worst, rel)
		if rel > 1e-4 {
			t.Errorf("position %d: logits differ by relative L2 %.3g, over 1e-4", i, rel)
		}
		if a, b := argmax32(card[i]), argmax32(got[i]); a != b {
			t.Errorf("position %d: greedy token %d on the card, %d with the CPU path", i, a, b)
		}
	}
	t.Logf("%d experts computed on the CPU over %d positions; worst relative L2 %.3g", r.cpu.experts, len(prompt), worst)
}

func argmax32(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
