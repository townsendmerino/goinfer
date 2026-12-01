package decoder

import (
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// THE CALL SITE, not just the predicate. attnChunkStart returning the right number proves
// nothing about whether attendQuery consults it — the same gap that made M-25's component test
// vouch for behaviour the system did not produce.
//
// Driven through the real attendQuery with a tiny chunk so the boundary is reachable: key 0
// carries a distinctive value, and a query at a position in the SECOND chunk must not see it.
func TestLlama4_attendQueryHonoursTheChunk(t *testing.T) {
	const (
		nH, nKV, hd = 1, 1, 2
		chunk       = 4
		nLayers     = 1
	)
	arch := &darch.Architecture{
		NumHeads: nH, NumKVHeads: nKV, HeadDim: hd, NumLayers: nLayers,
		AttnScale: 1,
		Llama4:    &archparts.Llama4Params{ChunkSize: chunk, UseRope: []bool{true}},
	}
	// Positions 0..5. Key 0 is the one the chunk mask must exclude for a query at pos 4/5;
	// its VALUE is the marker, so if it is attended the context carries it.
	const nPos = 6
	c := NewKVCache(nLayers, nKV, hd, 0, nPos, nil)
	for p := range nPos {
		k := []float32{1, 0}
		v := []float32{0, 0}
		if p == 0 {
			v = []float32{1000, 1000} // the out-of-chunk marker
		}
		c.Append(0, k, v)
	}
	c.c.Scr = newDecodeScratch(arch, c.c.Knobs)

	attend := func(pos int, a *darch.Architecture) []float32 {
		ctx := make([]float32, nH*hd)
		q := []float32{1, 0}
		attendQuery(q, ctx, c.c.Scr.ScoresBuf(nPos), c, 0, pos, true, a)
		return ctx
	}

	// pos 4 is in the SECOND chunk ([4,7]), so key 0 is masked out.
	got := attend(4, arch)
	if got[0] > 1 {
		t.Errorf("query at pos 4 attended position 0 (ctx=%v): the chunk mask is not applied in "+
			"attendQuery, only computed (M-05)", got)
	}

	// The premise: WITHOUT chunking the same query does see it. If this stops holding the test
	// above passes for the wrong reason — the marker would be invisible either way.
	plain := &darch.Architecture{NumHeads: nH, NumKVHeads: nKV, HeadDim: hd, NumLayers: nLayers, AttnScale: 1}
	if ref := attend(4, plain); ref[0] <= 1 {
		t.Fatalf("premise broke: an unchunked query at pos 4 does not see position 0 either "+
			"(ctx=%v), so this fixture cannot detect the mask", ref)
	}

	// And pos 3 is in the FIRST chunk, so it SHOULD still see position 0 even when chunked —
	// a fix that simply narrowed attention everywhere would pass the first check.
	if got := attend(3, arch); got[0] <= 1 {
		t.Errorf("query at pos 3 (same chunk as 0) does NOT see position 0 (ctx=%v): the mask "+
			"is too tight", got)
	}
}
