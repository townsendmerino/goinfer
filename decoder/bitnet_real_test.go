//go:build realckpt

package decoder

import (
	"context"
	"encoding/json"
	"math"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestBitNetReal_gate holds microsoft/bitnet-b1.58-2B-4T on the CPU to transformers' BitNetForCausalLM in float32
// (scripts/pin_bitnet.py real): teacher-forced logits at every position of a 44-token text, over a fixed stride of the
// vocabulary, and a 24-token greedy continuation.
//
// The cosine bars are the reference's own spread, not this forward's: every projection rounds its input to int8, so a 1e-7
// difference that moves one value across a rounding boundary is amplified through the later layers. The reference run with its
// embeddings perturbed by 1e-7 gives a mean of 0.99955 and a minimum of 0.9947 against itself. Position 0, where no value is
// near a boundary, carries the tight bar.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./decoder/ -run TestBitNetReal_gate -v
func TestBitNetReal_gate(t *testing.T) {
	testgate.RequireHeavy(t)
	dir := assetPath(t, "GOINFER_BITNET_2B")
	var g struct {
		IDs             []int       `json:"ids"`
		Argmax          []int       `json:"argmax"`
		Margin          []float64   `json:"margin"`
		SampleIDs       []int       `json:"sample_ids"`
		SampleLogits    [][]float32 `json:"sample_logits"`
		PromptIDs       []int       `json:"prompt_ids"`
		ContinuationIDs []int       `json:"continuation_ids"`
	}
	raw, err := readGolden("testdata/bitnet_real_golden.json.gz")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	m, err := Load(dir, Options{Backend: "cpu", ResidentContext: 256})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	logits, err := m.forwardN(context.Background(), g.IDs, m.NewCache(len(g.IDs)))
	if err != nil {
		t.Fatal(err)
	}
	minCos, sumCos, agree := 1.0, 0.0, 0
	for p, row := range logits {
		got := make([]float32, len(g.SampleIDs))
		for i, id := range g.SampleIDs {
			got[i] = row[id]
		}
		if p == 0 {
			for i, v := range got {
				if d := math.Abs(float64(v - g.SampleLogits[0][i])); !(d <= 1e-3) { // not d > 1e-3: a NaN must fail
					t.Fatalf("position 0: logit %d is %v, reference %v", g.SampleIDs[i], v, g.SampleLogits[0][i])
				}
			}
		}
		cos := cosine32(got, g.SampleLogits[p])
		minCos, sumCos = min(minCos, cos), sumCos+cos
		if a := argmaxF32(row); a == g.Argmax[p] {
			agree++
		} else if g.Margin[p] >= 0.5 { // the spread above moves a logit by up to about that much
			t.Errorf("position %d: argmax %d, reference %d, whose top two are %.4f apart", p, a, g.Argmax[p], g.Margin[p])
		} else {
			t.Logf("position %d: argmax %d, reference %d (the reference's top two are %.4f apart)", p, a, g.Argmax[p], g.Margin[p])
		}
	}
	mean := sumCos / float64(len(logits))
	t.Logf("teacher-forced: %d/%d argmax, cosine min %.6f mean %.6f over %d ids a position", agree, len(logits), minCos, mean, len(g.SampleIDs))
	if !(minCos >= 0.99 && mean >= 0.999) { // a NaN must fail
		t.Errorf("cosine min %.6f mean %.6f, want at least 0.99 and 0.999", minCos, mean)
	}

	c := m.NewCache(len(g.PromptIDs) + len(g.ContinuationIDs))
	var last []float32
	for _, id := range g.PromptIDs {
		if last, err = m.forward(id, c); err != nil {
			t.Fatal(err)
		}
	}
	var out []int
	for i := range g.ContinuationIDs {
		if i > 0 {
			if last, err = m.forward(out[i-1], c); err != nil {
				t.Fatal(err)
			}
		}
		out = append(out, argmaxF32(last))
	}
	if !slices.Equal(out, g.ContinuationIDs) {
		t.Errorf("greedy continuation %v, reference %v", out, g.ContinuationIDs)
	}
	emitParityRow(t, "bitnet", "full-forward-oracle", "transformers 5.11 BitNetForCausalLM float32 (microsoft/bitnet-b1.58-2B-4T)",
		100*float64(agree)/float64(len(logits)), minCos, mean)
}
