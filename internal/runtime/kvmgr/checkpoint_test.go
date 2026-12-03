package kvmgr

import (
	"slices"
	"testing"
)

// A recurrent sequence with a checkpoint at c, the end of its last prompt,
// scores c for a request that matches it through c, carries a token past c and does not extend the whole sequence, when the caller
// restores the checkpoint. Every other request scores as before.
func TestScoreRecurrent_checkpoint(t *testing.T) {
	root := Root{Model: "m"}
	prompt := []int{1, 2, 3, 4, 5, 6}
	held := append(slices.Clone(prompt), 70, 71, 72) // the prompt, then the reply as generated
	c := len(prompt)
	newSlots := func(ckpt int, imgs []ImageSpan) *Slots {
		a := NewSlots(1)
		a.Commit(0, root, held, imgs, c, ClassMap{})
		a.SetCheckpoint(0, ckpt)
		return a
	}
	img := []ImageSpan{{Start: 1, Len: 2, Hash: 9}}
	for _, tc := range []struct {
		name string
		ckpt int
		imgs []ImageSpan
		req  []int
		opt  bool
		want int
	}{
		{"the reply re-rendered differently (B): restore at c", c, nil, []int{1, 2, 3, 4, 5, 6, 70, 99, 100}, true, c},
		{"one token past c", c, nil, []int{1, 2, 3, 4, 5, 6, 99}, true, c},
		{"a strict extension continues the live state", c, nil, append(slices.Clone(held), 80), true, len(held)},
		{"the prompt sent again (identical re-request)", c, nil, prompt, true, 0},
		{"a divergence before c", c, nil, []int{1, 2, 3, 4, 9, 6, 70, 71}, true, 0},
		{"no checkpoint held", 0, nil, []int{1, 2, 3, 4, 5, 6, 70, 99}, true, 0},
		{"the caller does not restore", c, nil, []int{1, 2, 3, 4, 5, 6, 70, 99}, false, 0},
		{"an image span in the sequence the request does not claim", c, img, []int{1, 2, 3, 4, 5, 6, 70, 99}, true, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := newSlots(tc.ckpt, tc.imgs)
			if got := a.Score(0, Request{Root: root, Tokens: tc.req, Checkpoint: tc.opt}, true); got != tc.want {
				t.Errorf("Score = %d, want %d", got, tc.want)
			}
		})
	}
	// The images before c are the sequence's own, the same content: the restore keeps them. An image after c is the suffix's.
	before := []ImageSpan{{Start: 1, Len: 2, Hash: 9}}
	for _, tc := range []struct {
		name   string
		held   []ImageSpan
		claims []ImageSpan
		want   int
	}{
		{"an image before c, the same one", before, before, c},
		{"an image before c, another picture", before, []ImageSpan{{Start: 1, Len: 2, Hash: 8}}, 0},
		{"an image before c the request does not claim", before, nil, 0},
		{"a claim before c the sequence does not hold", nil, before, 0},
		{"a claim across c", nil, []ImageSpan{{Start: 5, Len: 2, Hash: 3}}, 0},
		{"an image after c, the suffix's", nil, []ImageSpan{{Start: 7, Len: 1, Hash: 3}}, c},
		{"the same image before c and a new one after", before, append(slices.Clone(before), ImageSpan{Start: 7, Len: 1, Hash: 3}), c},
		{"a held image with no hash", []ImageSpan{{Start: 1, Len: 2}}, []ImageSpan{{Start: 1, Len: 2}}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := newSlots(c, tc.held)
			req := Request{Root: root, Tokens: []int{1, 2, 3, 4, 5, 6, 70, 99}, Images: tc.claims, Checkpoint: true}
			if got := a.Score(0, req, true); got != tc.want {
				t.Errorf("Score = %d, want %d", got, tc.want)
			}
		})
	}
	// A strict extension of the whole sequence continues the live state when its images are the sequence's; when one past c is
	// another picture it falls back to the checkpoint, whose images still agree.
	ext := append(slices.Clone(held), 80, 81)
	for _, tc := range []struct {
		name   string
		held   []ImageSpan
		claims []ImageSpan
		want   int
	}{
		{"a strict extension with the same image", before, before, len(held)},
		{"a strict extension with another picture before c", before, []ImageSpan{{Start: 1, Len: 2, Hash: 8}}, 0},
		{"a strict extension with another picture past c: the checkpoint", append(slices.Clone(before), ImageSpan{Start: 7, Len: 1, Hash: 3}),
			append(slices.Clone(before), ImageSpan{Start: 7, Len: 1, Hash: 4}), c},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := newSlots(c, tc.held)
			if got := a.Score(0, Request{Root: root, Tokens: ext, Images: tc.claims, Checkpoint: true}, true); got != tc.want {
				t.Errorf("Score = %d, want %d", got, tc.want)
			}
		})
	}
	t.Run("another root", func(t *testing.T) {
		a := newSlots(c, nil)
		if got := a.Score(0, Request{Root: Root{Model: "other"}, Tokens: []int{1, 2, 3, 4, 5, 6, 99}, Checkpoint: true}, true); got != 0 {
			t.Errorf("Score = %d, want 0", got)
		}
	})
	t.Run("a positional model ignores it", func(t *testing.T) {
		a := newSlots(c, nil)
		req := []int{1, 2, 3, 4, 5, 6, 70, 99}
		if got := a.Score(0, Request{Root: root, Tokens: req, Checkpoint: true}, false); got != 7 {
			t.Errorf("Score = %d, want the common prefix 7", got)
		}
	})
}

// The checkpoint belongs to one committed sequence: a commit or a forget of the slot drops it, and its key is (chain hash at c, c).
func TestSetCheckpoint_lifetimeAndKey(t *testing.T) {
	root := Root{Model: "m"}
	a := NewSlots(1)
	a.Commit(0, root, []int{1, 2, 3, 4}, nil, 2, ClassMap{})
	a.SetCheckpoint(0, 2)
	if c, k := a.Seq(0).Checkpoint(); c != 2 || k != checkpointKey(a.Seq(0).rootHash, []int{1, 2}) || k == (Hash{}) {
		t.Fatalf("checkpoint %d %x", c, k)
	}
	b := NewSlots(1)
	b.Commit(0, root, []int{1, 9, 3, 4}, nil, 2, ClassMap{})
	b.SetCheckpoint(0, 2)
	if _, kb := b.Seq(0).Checkpoint(); kb == func() Hash { _, k := a.Seq(0).Checkpoint(); return k }() {
		t.Error("two different prefixes share a key")
	}
	for _, bad := range []int{0, -1, 5} {
		a.SetCheckpoint(0, bad)
		if c, _ := a.Seq(0).Checkpoint(); c != 0 {
			t.Errorf("SetCheckpoint(%d) recorded %d", bad, c)
		}
	}
	a.SetCheckpoint(0, 2)
	a.Commit(0, root, []int{1, 2, 3, 4, 5, 6}, nil, 5, ClassMap{})
	if c, _ := a.Seq(0).Checkpoint(); c != 0 {
		t.Errorf("a commit kept the earlier sequence's checkpoint at %d", c)
	}
	a.SetCheckpoint(0, 5)
	a.Forget(0)
	if s := a.Seq(0); s != nil {
		if c, _ := s.Checkpoint(); c != 0 {
			t.Errorf("a forget kept the checkpoint at %d", c)
		}
	}
}

// A read-only generation's commit keeps the slot's checkpoint (KeepCheckpoint): through the Forget the generation does after its
// acquire, onto the new sequence, under the new sequence's key, when that sequence starts with the checkpoint's tokens; one that
// parts from them before the checkpoint keeps none, and a generation that did not ask keeps none (the commit rule above).
func TestKeepCheckpoint_readOnlyCommit(t *testing.T) {
	root := Root{Model: "m"}
	conv := []int{1, 2, 3, 4, 5, 6}
	for _, tc := range []struct {
		name   string
		keep   bool
		commit []int
		want   int
	}{
		{"read-only, the conversation and an ask", true, []int{1, 2, 3, 4, 5, 6, 7, 70, 71, 72}, 4},
		{"read-only, parting before the checkpoint", true, []int{1, 2, 9, 4, 5, 6, 7}, 0},
		{"read-only, shorter than the checkpoint", true, []int{1, 2, 3}, 0},
		{"a real turn", false, []int{1, 2, 3, 4, 5, 6, 7, 70, 71, 72}, 0},
	} {
		a := NewSlots(1)
		a.Commit(0, root, conv, nil, 4, ClassMap{})
		a.SetCheckpoint(0, 4)
		a.Acquired(0, 4, tc.commit[:min(len(tc.commit), 7)])
		if tc.keep {
			a.KeepCheckpoint(0)
		}
		a.Forget(0)
		a.Commit(0, root, tc.commit, nil, min(len(tc.commit), 7), ClassMap{})
		c, k := a.Seq(0).Checkpoint()
		if c != tc.want {
			t.Errorf("%s: checkpoint %d after the commit, want %d", tc.name, c, tc.want)
		}
		if c > 0 && k != checkpointKey(a.Seq(0).rootHash, tc.commit[:c]) {
			t.Errorf("%s: the kept checkpoint's key is not the new sequence's", tc.name)
		}
	}
}
