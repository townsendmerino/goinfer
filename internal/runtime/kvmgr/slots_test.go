package kvmgr

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
)

// naiveScore is Score written the long way round, from the rules and not from the implementation: walk the two token
// lists, treat each held image span as one unit that either matches a claim whole or stops the walk at its start, and
// stop at a claim the held sequence holds no span for.
func naiveScore(held, req []int, heldImgs, claims []ImageSpan, sameRoot, recurrent bool) int {
	if len(held) == 0 || len(req) == 0 || !sameRoot {
		return 0
	}
	claim := func(pos int) (ImageSpan, bool) {
		for _, c := range claims {
			if c.Start == pos {
				return c, true
			}
		}
		return ImageSpan{}, false
	}
	if recurrent {
		if len(req) <= len(held) || !slices.Equal(held, req[:len(held)]) {
			return 0
		}
		for _, sp := range heldImgs {
			if c, ok := claim(sp.Start); !ok || sp.Hash == 0 || c.Hash != sp.Hash || c.Len != sp.Len {
				return 0
			}
		}
		for _, c := range claims {
			if c.Start >= len(held) {
				continue
			}
			if c.Start+c.Len > len(held) || !slices.ContainsFunc(heldImgs, func(sp ImageSpan) bool { return sp.Start == c.Start && sp.Len == c.Len }) {
				return 0
			}
		}
		return len(held)
	}
	limit := min(len(req)-1, len(held))
	for i := 0; i < limit; {
		at := slices.IndexFunc(heldImgs, func(sp ImageSpan) bool { return sp.Start == i })
		if at >= 0 {
			sp := heldImgs[at]
			c, ok := claim(i)
			if !ok || c.Len != sp.Len || sp.Hash == 0 || c.Hash != sp.Hash || sp.Start+sp.Len > limit {
				return i
			}
			i = sp.Start + sp.Len
			continue
		}
		if _, ok := claim(i); ok { // a claimed image the held sequence holds as text
			return i
		}
		if held[i] != req[i] {
			return i
		}
		i++
	}
	return limit
}

type slotModel struct {
	root    Root
	tokens  []int
	images  []ImageSpan
	classes []Class // per row
}

// TestOracle_slots walks the slot adapter at random against a plain per-slot record and checks, after every
// operation: each slot's length and score, where each block lives ((slot, i*BlockRows)), which blocks are published,
// their reference counts, the index and the cache, and the producer class of every row.
func TestOracle_slots(t *testing.T) {
	roots := []Root{{Model: "m", Precision: "f16"}, {Model: "m", Precision: "f16", Adapter: 3}}
	cm := ClassMap{Floor: 96, MinRows: 16}
	for seed := int64(1); seed <= 8; seed++ {
		t.Run(fmt.Sprintf("seed%d", seed), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(uint64(seed), 0))
			recurrent := seed%4 == 0
			a := NewSlots(1 + rng.IntN(4))
			model := make([]slotModel, a.Count())
			var history [][]int
			randTokens := func(n int) []int {
				out := make([]int, n)
				for i := range out {
					out[i] = rng.IntN(4)
				}
				return out
			}
			request := func() Request {
				r := Request{Root: roots[rng.IntN(len(roots))]}
				if len(history) > 0 && rng.IntN(4) != 0 {
					h := history[rng.IntN(len(history))]
					r.Tokens = append(r.Tokens, h[:rng.IntN(len(h)+1)]...)
				}
				r.Tokens = append(r.Tokens, randTokens(rng.IntN(3*BlockRows))...)
				if n := len(r.Tokens); n > 4 && rng.IntN(3) == 0 {
					at := rng.IntN(n - 3)
					r.Images = []ImageSpan{{Start: at, Len: 1 + rng.IntN(min(n-at, 40)), Hash: uint64(rng.IntN(3))}}
				}
				return r
			}
			check := func(op int) {
				t.Helper()
				m := a.Manager()
				published := 0
				for sl := 0; sl < a.Count(); sl++ {
					mo := model[sl]
					if a.Len(sl) != len(mo.tokens) {
						t.Fatalf("seed %d op %d: slot %d holds %d rows, the model %d", seed, op, sl, a.Len(sl), len(mo.tokens))
					}
					s := a.Seq(sl)
					if s == nil {
						continue
					}
					if want := len(mo.tokens) / BlockRows; s.Published() != want {
						t.Fatalf("seed %d op %d: slot %d has %d published blocks, %d are full", seed, op, sl, s.Published(), want)
					}
					published += s.Published()
					for i, id := range s.Table() {
						b := m.blocks[id]
						if gs, gr := SlotRow(sl, i); int(b.slot) != gs || int(b.at)*BlockRows != gr {
							t.Fatalf("seed %d op %d: block %d of slot %d is recorded at (%d, %d), want (%d, %d)", seed, op, i, sl, b.slot, int(b.at)*BlockRows, gs, gr)
						}
						if pub := i < s.Published(); b.published != pub || b.cached != pub || (pub && b.refs != 0) || (!pub && b.refs != 1) {
							t.Fatalf("seed %d op %d: slot %d block %d: published %v cached %v refs %d, want published %v", seed, op, sl, i, b.published, b.cached, b.refs, pub)
						}
					}
					for p, want := range mo.classes {
						if got := classAt(s.Classes(), p); got != want {
							t.Fatalf("seed %d op %d: slot %d row %d has class %d, the model %d", seed, op, sl, p, got, want)
						}
					}
				}
				inIndex := 0
				for _, ids := range m.index {
					inIndex += len(ids)
				}
				if inIndex != published || m.Cached() != published || m.Blocks() != published+tails(a) {
					t.Fatalf("seed %d op %d: %d blocks published; the index holds %d, the cache %d, %d blocks in use (%d tails)", seed, op, published, inIndex, m.Cached(), m.Blocks(), tails(a))
				}
			}
			for op := range 4000 {
				switch k := rng.IntN(10); {
				case k < 6: // a generation: score every slot, pick, bind, forget, and usually commit
					req := request()
					scores, lens, uses := make([]int, a.Count()), make([]int, a.Count()), make([]uint64, a.Count())
					for sl := range scores {
						scores[sl], lens[sl], uses[sl] = a.Score(sl, req, recurrent), a.Len(sl), a.Use(sl)
						mo := model[sl]
						if want := naiveScore(mo.tokens, req.Tokens, mo.images, req.Images, mo.root == req.Root, recurrent); scores[sl] != want {
							t.Fatalf("seed %d op %d: slot %d scored %d, the rules say %d (held %d, request %d, images %v / %v)", seed, op, sl, scores[sl], want, len(mo.tokens), len(req.Tokens), mo.images, req.Images)
						}
					}
					pick := PickSlot(scores, lens, uses, nil)
					a.SetBound(pick)
					a.Touch(pick)
					reuse := cm.DeclineShortLead(len(req.Tokens), scores[pick])
					announced := rng.IntN(5) != 0
					if announced {
						a.Acquired(pick, reuse, req.Tokens)
					} else {
						a.Unrecorded(pick)
					}
					prev := model[pick]
					a.Forget(pick)
					model[pick] = slotModel{}
					if rng.IntN(6) == 0 || len(req.Tokens) == 0 {
						break // a cancelled generation: the slot stays forgotten
					}
					gen := randTokens(rng.IntN(BlockRows))
					all := append(slices.Clone(req.Tokens), gen...)
					imgs := slices.Clone(req.Images) // a span with hash 0 is held too: it claims nothing and must never match
					a.Commit(pick, req.Root, all, imgs, len(req.Tokens), cm)
					mo := slotModel{root: req.Root, tokens: all, images: imgs, classes: make([]Class, len(all))}
					if announced && reuse < len(req.Tokens) {
						copy(mo.classes, prev.classes[:reuse])
						for p := reuse; p < len(req.Tokens); p++ {
							mo.classes[p] = cm.Pass(len(req.Tokens)-reuse, len(req.Tokens))
						}
						for p := len(req.Tokens); p < len(all); p++ {
							mo.classes[p] = ClassExact
						}
					}
					model[pick] = mo
					history = append(history, all)
					if len(history) > 16 {
						history = history[1:]
					}
					// What was just published is findable by a request with the same key, up to the last full block.
					probe := append(slices.Clone(all), 0)
					var runs []ClassRun
					for p, c := range mo.classes {
						runs = appendClass(runs, ClassRun{Start: p, Len: 1, Class: c})
					}
					want := len(all) / BlockRows * BlockRows
					for moved := true; moved; {
						moved = false
						for _, sp := range imgs {
							if sp.Start < want && sp.Start+sp.Len > want {
								want, moved = sp.Start/BlockRows*BlockRows, true
							}
							if sp.Hash == 0 && sp.Start < want { // an unclaimed image: nothing from its first block on
								want, moved = sp.Start/BlockRows*BlockRows, true
							}
						}
					}
					for p, c := range mo.classes { // a row with no named producer matches nothing, nor does any block after it
						if c == ClassUnknown && p < want {
							want = p / BlockRows * BlockRows
							break
						}
					}
					if got := a.Manager().Lookup(req.Root, probe, imgs, runs); got != want {
						t.Fatalf("seed %d op %d: the index returns %d rows of the %d just committed, want %d", seed, op, got, len(all), want)
					}
				case k < 8: // forget the bound slot
					a.Forget(a.Bound())
					model[a.Bound()] = slotModel{}
				default: // the slot count changes: the bound slot becomes slot 0, the rest are emptied
					n := 1 + rng.IntN(4)
					if n != a.Count() {
						keep := model[a.Bound()]
						a.Resize(n)
						model = make([]slotModel, n)
						model[0] = keep
					}
				}
				check(op)
			}
		})
	}
}

// tails counts the private tail blocks the slots hold.
func tails(a *Slots) int {
	n := 0
	for sl := 0; sl < a.Count(); sl++ {
		if s := a.Seq(sl); s != nil {
			n += len(s.Table()) - s.Published()
		}
	}
	return n
}

func TestPickSlot(t *testing.T) {
	for _, tc := range []struct {
		name         string
		scores, lens []int
		uses         []uint64
		busy         []bool
		want         int
	}{
		{"a continuation wins", []int{3, 170}, []int{170, 172}, []uint64{1, 2}, nil, 1},
		{"a shared lead takes the empty slot", []int{7, 0}, []int{170, 0}, []uint64{1, 0}, nil, 1},
		{"full, a shared lead: least recently used", []int{7, 7, 7}, []int{200, 180, 190}, []uint64{5, 2, 9}, nil, 1},
		{"keep equal to discard reuses", []int{5, 0}, []int{10, 0}, []uint64{1, 0}, nil, 0},
		{"a busy continuation is not taken", []int{3, 170}, []int{170, 172}, []uint64{1, 2}, []bool{false, true}, 0},
		{"all busy", []int{0, 0}, []int{1, 1}, []uint64{1, 2}, []bool{true, true}, -1},
	} {
		if got := PickSlot(tc.scores, tc.lens, tc.uses, tc.busy); got != tc.want {
			t.Errorf("%s: PickSlot = %d, want %d", tc.name, got, tc.want)
		}
	}
}

// A request for 20,000 tokens (Claude Code's first request) and its completion: what the manager adds to a request.
func benchRequest(b *testing.B, n int) {
	rng := rand.New(rand.NewPCG(1, 0))
	prompt := make([]int, n)
	for i := range prompt {
		prompt[i] = rng.IntN(150000)
	}
	gen := prompt[:min(500, n)]
	a := NewSlots(2)
	root := Root{Model: "qwen2.5-7b/int4/metal", Precision: "f16"}
	cm := ClassMap{Floor: 512, MinRows: 16}
	b.ReportAllocs()
	for b.Loop() {
		req := Request{Root: root, Tokens: prompt}
		scores, lens, uses := []int{a.Score(0, req, false), a.Score(1, req, false)}, []int{a.Len(0), a.Len(1)}, []uint64{a.Use(0), a.Use(1)}
		pick := PickSlot(scores, lens, uses, nil)
		a.SetBound(pick)
		a.Touch(pick)
		a.Acquired(pick, cm.DeclineShortLead(n, scores[pick]), prompt)
		a.Forget(pick)
		a.Commit(pick, root, append(slices.Clone(prompt), gen...), nil, n, cm)
	}
}

func BenchmarkRequest_20000(b *testing.B) { benchRequest(b, 20000) }
func BenchmarkRequest_512(b *testing.B)   { benchRequest(b, 512) }

// TestSlots_floor: a slot with a floor serves no shorter prefix, by its own score or as a copy's source. The floor holds through a forget and a commit, follows a
// copy, and goes with a write from position 0 or a restore.
func TestSlots_floor(t *testing.T) {
	root := Root{Model: "m", Precision: "f16"}
	cm := metalClasses
	toks := make([]int, 4*BlockRows)
	for i := range toks {
		toks[i] = i + 1
	}
	short := Request{Root: root, Tokens: append(slices.Clone(toks[:BlockRows]), -1)}
	long := Request{Root: root, Tokens: append(slices.Clone(toks), -1)}
	floor := 2 * BlockRows
	a := NewSlots(3)
	commitPrompt(a, 0, root, toks, nil, cm)
	if got := a.Score(0, short, false); got != BlockRows {
		t.Fatalf("with no floor, a short prefix scores %d, want %d", got, BlockRows)
	}
	hit := func(req Request, s int) int {
		t.Helper()
		return a.Hits(req, cm.ColdClasses(len(req.Tokens)))[s]
	}
	if got := hit(short, 0); got != BlockRows {
		t.Fatalf("with no floor, a short prefix hits %d rows, want %d", got, BlockRows)
	}
	a.SetFloor(0, floor)
	if got := a.Score(0, short, false); got != 0 {
		t.Errorf("below the floor, a prefix scores %d", got)
	}
	if got := hit(short, 0); got != 0 {
		t.Errorf("below the floor, a prefix hits %d rows", got)
	}
	if got := a.Score(0, long, false); got != len(toks) {
		t.Errorf("past the floor, a prefix scores %d, want %d", got, len(toks))
	}
	a.Commit(0, root, toks, nil, len(toks), cm)
	if got := a.Score(0, short, false); got != 0 {
		t.Errorf("after a commit, below the floor, a prefix scores %d", got)
	}
	a.Copied(0, 1, 0, len(toks))
	if got := a.Score(1, short, false); got != 0 {
		t.Errorf("a copy serves %d rows below its source's floor", got)
	}
	if got := a.Score(1, long, false); got != len(toks) {
		t.Errorf("a copy serves %d rows past the floor, want %d", got, len(toks))
	}
	a.Restored(1, root, toks, nil)
	if got := a.Score(1, short, false); got != BlockRows {
		t.Errorf("after a restore, a short prefix scores %d, want %d", got, BlockRows)
	}
	a.Forget(0) // a continuation forgets before it writes, and those rows stay missing
	a.Commit(0, root, toks, nil, len(toks), cm)
	if got := a.Score(0, short, false); got != 0 {
		t.Errorf("after a forget and a commit, below the floor, a prefix scores %d", got)
	}
	a.SetFloor(0, 0) // a write from position 0
	if got := a.Score(0, short, false); got != BlockRows {
		t.Errorf("after a write from position 0, a short prefix scores %d, want %d", got, BlockRows)
	}
	a.Commit(1, root, toks, nil, len(toks), cm)
	a.SetFloor(1, 0)
	a.SetFloor(2, floor) // a slot holding nothing gives a copy nothing, and no floor
	a.Copied(2, 1, 0, len(toks))
	a.Commit(1, root, toks, nil, len(toks), cm)
	if got := a.Score(1, short, false); got != BlockRows {
		t.Errorf("after a copy from an empty slot, a short prefix scores %d, want %d", got, BlockRows)
	}
	// A copy into a slot that holds a floor: from row 0 every row is the source's, so the slot's own floor goes; from further on, the rows below
	// the copy are still the slot's own, and its floor stays.
	a.Commit(0, root, toks, nil, len(toks), cm)
	a.SetFloor(0, 0)
	a.SetFloor(1, floor)
	a.Copied(0, 1, 0, len(toks))
	if got := a.Score(1, short, false); got != BlockRows {
		t.Errorf("after a whole copy from a slot with no floor, a short prefix scores %d, want %d", got, BlockRows)
	}
	a.SetFloor(1, floor)
	a.Copied(0, 1, floor, len(toks))
	if got := a.Score(1, short, false); got != 0 {
		t.Errorf("after a copy past the slot's own floor, a prefix below it scores %d", got)
	}
	a.SetFloor(1, 0)
	a.RaiseFloor(1, floor)
	a.RaiseFloor(1, 0)
	if got := a.Score(1, short, false); got != 0 {
		t.Errorf("a raise lowered the floor: a prefix below it scores %d", got)
	}
	a.SetFloor(a.Bound(), floor)
	a.Resize(2)
	if got := a.Score(0, short, false); got != 0 {
		t.Errorf("after a resize, below the floor of the slot it kept, a prefix scores %d", got)
	}
}

func TestSlots_ephemeralEvictionAndMarkReadOnly(t *testing.T) {
	root := Root{Model: "m", Precision: "f16"}
	cm := ClassMap{}

	a := NewSlots(2)
	mainToks := []int{1, 2, 3, 4, 5, 6, 7, 8}
	a.Acquired(0, 0, mainToks[:6])
	a.Commit(0, root, mainToks, nil, 6, cm)
	a.Touch(0)
	if a.Ephemeral(0) {
		t.Fatalf("main slot marked ephemeral")
	}

	sideToks := []int{9, 10, 11, 12}
	a.Acquired(1, 0, sideToks[:3])
	a.MarkReadOnly(1)
	a.Commit(1, root, sideToks, nil, 3, cm)
	a.Touch(1)
	if !a.Ephemeral(1) {
		t.Fatalf("read-only slot not marked ephemeral")
	}

	// Slot 1 is newer (uses[1] > uses[0]), yet PickSlotEphemeral and PickSpareSlot must pick slot 1 ahead of slot 0.
	lens := []int{a.Len(0), a.Len(1)}
	uses := []uint64{a.Use(0), a.Use(1)}
	ephem := []bool{a.Ephemeral(0), a.Ephemeral(1)}
	if got := PickSpareSlot(lens, uses, nil, ephem); got != 1 {
		t.Fatalf("PickSpareSlot = %d, want 1", got)
	}
	if got := PickSlotEphemeral([]int{0, 0}, lens, nil, uses, nil, ephem, BlockRows); got != 1 {
		t.Fatalf("PickSlotEphemeral = %d, want 1", got)
	}

	// A non-ephemeral continuation wins over an ephemeral fork with equal or slightly higher score.
	if got := PickSlotEphemeral([]int{8, 9}, []int{8, 12}, []int{6, 0}, uses, nil, ephem, BlockRows); got != 0 {
		t.Fatalf("PickSlotEphemeral main vs ephemeral fork = %d, want 0", got)
	}

	// An in-place read-only request on a non-ephemeral main slot keeps the slot non-ephemeral.
	ext := append(slices.Clone(mainToks), 20, 21)
	a.Acquired(0, len(mainToks), ext)
	a.MarkReadOnly(0)
	a.Commit(0, root, append(ext, 22), nil, len(ext), cm)
	if a.Ephemeral(0) {
		t.Fatalf("in-place read-only continuation turned main slot ephemeral")
	}
}
