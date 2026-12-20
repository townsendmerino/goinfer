package cpuengine

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// TestRing_rewindRestoresTheWindow drives a ring through random turns, at each precision: keep a row, write a prompt in
// batches and a reply row by row, truncate. Wherever RewindExact says a cut is exact, the window after it is the one a ring that was
// only ever written that far holds; the kept row is always exact; and the kept rows stay under one window.
func TestRing_rewindRestoresTheWindow(t *testing.T) {
	const w, st, hd = 8, 4, 4
	row := func(p, gen int) []float32 {
		out := make([]float32, st)
		for i := range out {
			out[i] = float32(p*31+i*7+gen*101) / 16
		}
		return out
	}
	newCache := func(q KVQuant) *Cache {
		c := NewCache(1, 1, hd, w, 0, nil)
		c.SetQuant(q, 0)
		c.EnableRings(w, func(int) bool { return false })
		return c
	}
	for _, q := range []KVQuant{KVQF32, KVQF16, KVI8} {
		rng := rand.New(rand.NewPCG(7, uint64(q)))
		c := newCache(q)
		var gens []int // which turn wrote each position
		deep, between := 0, 0
		for turn := range 4000 {
			from := len(gens)
			n := from + 1 + rng.IntN(3*w)
			floor := from + rng.IntN(n-from)
			c.SetRewind(floor)
			if c.RewindFloor() != floor {
				t.Fatalf("quant %d turn %d: floor %d was not kept (ring at %d)", q, turn, floor, from)
			}
			for p := from; p < n; { // the prompt, in passes
				k := min(n-p, 1+rng.IntN(2*w))
				var kb []float32
				for i := range k {
					kb = append(kb, row(p+i, turn)...)
				}
				c.CommitBatch(0, p, k, kb, kb)
				p += k
			}
			end := n + rng.IntN(3*w)
			for p := n; p < end; p++ {
				c.Rings[0].Write(p, row(p, turn), row(p, turn))
				if q == KVQF32 && p >= w {
					c.Rings[0].Window(p-w+1, w) // a wrapped f32 read builds the mirror
				}
			}
			for len(gens) < end {
				gens = append(gens, turn)
			}
			c.PosN = end
			if kept := c.Rings[0].rewind.n; kept > w-1 {
				t.Fatalf("quant %d turn %d: %d rows kept for a window of %d", q, turn, kept, w)
			}
			if !c.RingsRewindExact(floor) && floor > 0 {
				t.Fatalf("quant %d turn %d: the kept row %d is not exact at %d", q, turn, floor, end)
			}
			cut := floor
			if rng.IntN(2) == 0 { // any exact cut that gives something up
				var exact []int
				for p := range end - 1 {
					if c.RingsRewindExact(p) {
						exact = append(exact, p)
					}
				}
				if len(exact) > 0 {
					cut = exact[rng.IntN(len(exact))]
				}
			}
			if end-w > 0 && cut < end-1 {
				deep++
				if cut != floor {
					between++
				}
			}
			if want := c.RingsRewindExact(cut); c.TruncateTo(cut) != want {
				t.Fatalf("quant %d turn %d: TruncateTo(%d) does not agree with RewindExact %v", q, turn, cut, want)
			}
			gens = gens[:cut]
			if cut == 0 {
				continue
			}
			ref := newCache(q)
			for p, g := range gens {
				ref.Rings[0].Write(p, row(p, g), row(p, g))
			}
			k, v, base := c.LayerKV(0)
			rk, rv, rbase := ref.LayerKV(0)
			// The row one before the window is never attended to, and a cut need not bring it back.
			skip := 0
			if cut >= w {
				skip = st
			}
			if base != rbase || !slices.Equal(k[skip:], rk[skip:]) || !slices.Equal(v[skip:], rv[skip:]) {
				t.Fatalf("quant %d turn %d: cut to %d of %d (kept row %d):\n got %v\nwant %v", q, turn, cut, end, floor, k, rk)
			}
			if r := c.Rings[0]; r.Mirrored() && !slices.Equal(r.K[:w*st], r.K[w*st:]) {
				t.Fatalf("quant %d turn %d: the mirror differs after a cut to %d", q, turn, cut)
			}
			if cut > 200 {
				c.TruncateTo(0)
				gens = gens[:0]
			}
		}
		if deep < 500 || between < 100 {
			t.Errorf("quant %d: %d cuts past the window, %d of them not at the kept row: the run checks too little", q, deep, between)
		}
	}
}

// TestRing_setRewindRefusesADroppedRow: a floor whose window the ring has already dropped keeps nothing.
func TestRing_setRewindRefusesADroppedRow(t *testing.T) {
	r := &Ring{W: 4}
	for p := range 10 {
		r.Write(p, []float32{1}, []float32{1})
	}
	if r.SetRewind(5) || r.rewind.floor != 0 {
		t.Error("a ring at 10 with a window of 4 took position 5")
	}
	if !r.SetRewind(10) {
		t.Error("the ring's own end was refused")
	}
}
