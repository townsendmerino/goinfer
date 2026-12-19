package decoder

import (
	"context"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
)

// TestQwen3VLMoe_twoImageDeepstack: in a two-image prompt each image's DeepStack rows land on its own positions. The
// oracle states the same addition with no span arithmetic: one set per layer covering the whole prompt, zero on text rows.
// The two images' sets exchanged must move the logits.
func TestQwen3VLMoe_twoImageDeepstack(t *testing.T) {
	m, g := loadQwen3VLMoeTiny(t)
	one, hidden := g.Image.IDs, g.Hidden
	imgLen := len(g.Image.Merged) / hidden
	pos := slices.Index(one, g.ImageToken)
	ids := slices.Concat(one, one)
	spans := []ImageSpan{{Pos: pos, Len: imgLen}, {Pos: len(one) + pos, Len: imgLen}}
	mp, err := vlprep.MRoPEPositions(ids, spans, [][3]int{g.Image.Grid, g.Image.Grid}, g.Merge, g.ImageToken)
	if err != nil {
		t.Fatal(err)
	}
	second := func(rows []float32) []float32 { // another image's rows: the first's, in reverse
		r := slices.Clone(rows)
		slices.Reverse(r)
		return r
	}
	feats := slices.Concat(g.Image.Merged, second(g.Image.Merged))
	var deep, swapped, whole [][]float32
	for _, set := range g.Image.Deepstack {
		a, b := set, second(set)
		deep = append(deep, slices.Concat(a, b))
		swapped = append(swapped, slices.Concat(b, a))
		w := make([]float32, len(ids)*hidden)
		copy(w[spans[0].Pos*hidden:], a)
		copy(w[spans[1].Pos*hidden:], b)
		whole = append(whole, w)
	}
	prefill := func(ds *deepstackRows) []float32 {
		c := m.NewCache(len(ids))
		c.c.Deepstack = ds
		l, err := m.prefillLogitsQwenVLSpans(context.Background(), ids, spans, feats, mp, c)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(l)
	}
	want := prefill(&deepstackRows{Spans: []ImageSpan{{Pos: 0, Len: len(ids)}}, Rows: whole})
	if got := prefill(&deepstackRows{Spans: spans, Rows: deep}); !slices.Equal(got, want) {
		t.Errorf("two images' DeepStack rows are not on their own positions (cosine %.9f)", logitCosine(got, want))
	}
	if slices.Equal(prefill(&deepstackRows{Spans: spans, Rows: swapped}), want) {
		t.Error("BLIND: the two images' DeepStack sets exchanged read the same logits")
	}
}
