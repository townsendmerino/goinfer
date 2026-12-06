package kvmgr

import "testing"

// TestScore_claimedImageOverHeldText: a slot that holds plain tokens where a request claims an image serves none of the
// claim, though the ids agree (an image's placeholder ids are the same for every image): the request's rows there are the
// image encoder's. Score agrees with Hits, whose chain hash carries every claim, and with the recurrent scorer.
func TestScore_claimedImageOverHeldText(t *testing.T) {
	root := Root{Model: "m", Precision: "f32"}
	toks := make([]int, 200)
	for i := range toks {
		toks[i] = 7
	}
	a := NewSlots(1)
	a.Commit(0, root, toks, nil, len(toks), ClassMap{}) // held as text: no image span
	req := Request{Root: root, Tokens: toks, Images: []ImageSpan{{Start: 10, Len: 100, Hash: 0xC0FFEE}}}

	if got := a.Score(0, req, false); got != 10 {
		t.Errorf("Score = %d, want 10: rows from the claimed image's start on are not the held text's", got)
	}
	if got := a.Hits(req, ClassMap{}.ColdClasses(len(toks)))[0]; got != 0 {
		t.Errorf("Hits = %d, want 0 (block 0 holds part of the claim)", got)
	}
	if got := a.Score(0, Request{Root: root, Tokens: toks}, false); got != len(toks)-1 {
		t.Errorf("Score with no claim = %d, want %d: the text request is unaffected", got, len(toks)-1)
	}
}
