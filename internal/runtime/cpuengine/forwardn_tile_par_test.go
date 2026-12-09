package cpuengine

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg/attn"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// f32HeadsCase is one attention sweep for the f32Heads tests: K query rows starting at startPos over startPos+K keys.
type f32HeadsCase struct {
	nH, nKV, hd, K, startPos int
	fused                    bool
	q, keys, vals            []float32
}

func newF32HeadsCase(nH, nKV, hd, K, startPos int, fused bool) *f32HeadsCase {
	c := &f32HeadsCase{nH: nH, nKV: nKV, hd: hd, K: K, startPos: startPos, fused: fused}
	rng := rand.New(rand.NewPCG(7, uint64(nH*1000+nKV*100+K+startPos)))
	fill := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * 0.25)
		}
		return s
	}
	c.q = fill(K * nH * hd)
	c.keys = fill(c.nKeys() * nKV * hd)
	c.vals = fill(c.nKeys() * nKV * hd)
	return c
}

func (c *f32HeadsCase) nKeys() int { return c.startPos + c.K }

func (c *f32HeadsCase) String() string {
	return fmt.Sprintf("nH=%d nKV=%d K=%d startPos=%d fused=%t", c.nH, c.nKV, c.K, c.startPos, c.fused)
}

// pool builds `workers` slots that hold slotRows query rows each, sized as newHeadWorkerPoolK sizes them: the first
// kvSlots of them carry the gather buffers, the rest only what a worker computes in.
func (c *f32HeadsCase) pool(workers, kvSlots, slotRows int) []HeadWorkerScratch {
	nKeys, hd := c.nKeys(), c.hd
	pool := make([]HeadWorkerScratch, workers)
	for i := range pool {
		gather := 0
		if i < kvSlots {
			gather = nKeys
		}
		pool[i] = HeadWorkerScratch{
			mmWS:   SerialMMWorkspace(),
			QH:     make([]float32, slotRows*hd),
			CH:     make([]float32, slotRows*hd),
			KH:     make([]float32, gather*hd),
			VT:     make([]float32, hd*gather),
			Scores: make([]float32, slotRows*nKeys),
			Fused:  newFusedScratch(c.K, slotRows, hd, gather),
		}
	}
	return pool
}

// attend returns the sweep's kvAttend writing into a fresh ctx.
func (c *f32HeadsCase) attend() (*kvAttend, []float32) {
	qDim, kvDim := c.nH*c.hd, c.nKV*c.hd
	ctx := make([]float32, c.K*qDim)
	return &kvAttend{
		q: c.q, ctx: ctx, keys: c.keys, vals: c.vals, rs: kvDim, startPos: c.startPos, K: c.K,
		cache: &Cache{}, arch: &darch.Architecture{NumHeads: c.nH, NumKVHeads: c.nKV, HeadDim: c.hd},
		nH: c.nH, nKV: c.nKV, hd: c.hd, group: c.nH / c.nKV, qDim: qDim, nKeys: c.nKeys(),
		scale: 1.0 / math.Sqrt(float64(c.hd)), fusedOK: c.fused,
	}, ctx
}

// run sweeps through a pool of `workers` slots, the first kvSlots of them able to hold a gathered kv head.
func (c *f32HeadsCase) run(workers, kvSlots, slotRows int) []float32 {
	a, ctx := c.attend()
	a.f32Heads(c.pool(workers, kvSlots, slotRows))
	return ctx
}

func firstBitDiff(a, b []float32) int {
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i
		}
	}
	return -1
}

// TestF32Heads_unitStealingMatchesSerial holds f32Heads's fan-out to its serial arm's bits: (query head, row tile)
// units claimed across the pool, the kv heads taken in waves, give the context that one slot walking whole heads gives.
// The cases are grouped attention (fewer kv heads than workers: one wave), plain multi-head attention on fewer workers
// than kv heads (several waves, the last one short), a head count the workers do not divide, the fused and the
// materialized schedules, slots that hold a whole sweep's rows and slots that hold fewer, a sweep that starts
// mid-prompt, sweeps too short for the kernel to trim a key block (their slots carry no trim buffer), and pools whose
// gather buffers are in every slot, in as many slots as there are kv heads (the batched forward's pool) and in the
// first slot alone (waves of one kv head).
func TestF32Heads_unitStealingMatchesSerial(t *testing.T) {
	const hd = 64
	for _, shape := range []struct{ nH, nKV, K, startPos int }{
		{12, 2, 520, 0},   // grouped: one wave
		{14, 2, 520, 0},   // 14 heads on 5 or 6 workers
		{12, 12, 300, 0},  // multi-head: waves of kvSlots kv heads, the last short
		{12, 2, 200, 700}, // a later chunk of a prompt: every row reads the 700 keys before it
		{4, 4, 96, 0},     // more workers than heads
		{14, 2, 16, 600},  // an image prefill's pass: 16 rows after 600 keys
		{12, 2, 64, 0},    // the longest sweep that is never trimmed
	} {
		for _, fused := range []bool{true, false} {
			c := newF32HeadsCase(shape.nH, shape.nKV, hd, shape.K, shape.startPos, fused)
			want := c.run(1, 1, c.K) // one slot, every head in one tile
			for _, workers := range []int{2, 5, 6, 16} {
				type poolShape struct{ kvSlots, slotRows int }
				shapes := []poolShape{{workers, c.K}, {workers, 256}, {workers, 48}, {min(workers, c.nKV), 256}, {1, 256}}
				for _, ps := range shapes {
					got := c.run(workers, ps.kvSlots, ps.slotRows)
					if i := firstBitDiff(got, want); i >= 0 {
						t.Fatalf("%v, %d workers (%d holding a kv head), slots of %d rows: ctx[%d] (row %d, head %d) is %#x, the serial walk gives %#x",
							c, workers, ps.kvSlots, ps.slotRows, i, i/(c.nH*hd), i%(c.nH*hd)/hd, math.Float32bits(got[i]), math.Float32bits(want[i]))
					}
				}
			}
		}
	}
}

// TestHeadWorkerPool_gatherBuffersFollowTheKVHeads holds the batched forward's pool to its memory shape: the key-sized
// gather buffers are in as many slots as the model has kv heads and in no other, the trim buffer is in the slots of a
// sweep long enough to be trimmed and in no other, f32Heads reads the kv slot count off the pool, and a sweep through
// the pool gives the serial walk's bits. A pool that gave a buffer to every slot would pass the bits and fail the
// shape; one that gave the gather buffers to too few is what the wave width protects against.
func TestHeadWorkerPool_gatherBuffersFollowTheKVHeads(t *testing.T) {
	const hd, workers = 64, 6 // PrefillAttnWorkerCap is never below 6, so the pool has all six slots
	for _, shape := range []struct {
		nH, nKV, K, startPos int
		trim                 bool
	}{
		{12, 2, 300, 0, true}, {14, 2, 300, 0, true}, {12, 12, 300, 0, true}, {4, 4, 300, 0, true},
		{14, 2, 16, 600, false}, // an image prefill's pass: too short a sweep to trim
		{12, 12, 64, 0, false},  // the longest sweep that is never trimmed
		{12, 2, 100, 0, true},
		{12, 2, 80, 0, false}, // a row tile whose own buffers are smaller than the kernel's with the trim buffer
	} {
		for _, fused := range []bool{true, false} {
			c := newF32HeadsCase(shape.nH, shape.nKV, hd, shape.K, shape.startPos, fused)
			nKeys := c.nKeys()
			pool := newHeadWorkerPoolK(nil, workers, c.nKV, c.K, nKeys, hd, fused)
			if len(pool) != workers {
				t.Fatalf("%v: the pool has %d slots, want %d", c, len(pool), workers)
			}
			a, ctx := c.attend()
			wantSlots := min(workers, c.nKV)
			for i := range pool {
				v := pool[i].VT
				if a.fusedOK && pool[i].Fused != nil {
					v = pool[i].Fused.vBlk
				}
				want := 0
				if i < wantSlots {
					want = nKeys * hd
				}
				if len(pool[i].KH) != want || len(v) != want {
					t.Errorf("%v: slot %d holds %d key floats and %d value floats, want %d of each (%d of %d slots hold a kv head)",
						c, i, len(pool[i].KH), len(v), want, wantSlots, workers)
				}
				// The trim changes no bit, so a scratch that lost its buffer would pass every identity gate and only run slower,
				// and one that kept a buffer it cannot use would pass them and only hold more memory.
				if f := pool[i].Fused; f != nil && f.sc.CanTrim(hd) != shape.trim {
					t.Errorf("%v: slot %d's fused scratch has a trim buffer: %t, want %t", c, i, f.sc.CanTrim(hd), shape.trim)
				}
			}
			if got := a.kvSlots(pool); got != wantSlots {
				t.Errorf("%v: f32Heads reads %d kv slots off the pool, want %d", c, got, wantSlots)
			}
			a.f32Heads(pool)
			if i := firstBitDiff(ctx, c.run(1, 1, c.K)); i >= 0 {
				t.Fatalf("%v: the sweep through the batched forward's pool differs from the serial walk at ctx[%d]", c, i)
			}
		}
	}
}

// fusedScratchAllocated is the bytes a fused scratch holds.
func fusedScratchAllocated(f *fusedScratch) int {
	sc := f.sc
	return 4*(len(sc.SBlk)+len(sc.Tmp)+len(sc.Acc)+len(sc.MRun)+len(sc.LRun)+len(sc.VPart)+len(f.vBlk)) + 8*(len(f.lo)+len(f.hi))
}

// TestFusedScratch_trimBufferFollowsTheSweep holds a slot's fused scratch to the shape it is built for: the trim buffer
// where the sweep can be trimmed and the scratch is no larger for it, and nowhere else. The kernel trims a key block
// only when attn.FusedAttnTrimMin keys lie past the rows it folds, so a sweep of no more rows than that (decode's one
// row, an image prefill's 16-row pass) gets no buffer. In every shape the byte count the pool's budget charges is what
// the constructor allocates and the scratch fits the shape it was built for.
func TestFusedScratch_trimBufferFollowsTheSweep(t *testing.T) {
	for _, c := range []struct {
		rows, kt, hd, nKeys int
		trim                bool
	}{
		{1, 1, 64, 700, false},                         // decode
		{16, 16, 64, 616, false},                       // an image prefill's pass
		{16, 16, 128, 0, false},                        // its slots past the kv head count gather nothing
		{attn.FusedAttnTrimMin, 64, 16, 300, false},    // the longest sweep that is never trimmed, at a head dim with room for the buffer
		{attn.FusedAttnTrimMin + 1, 64, 16, 300, true}, // one row more
		{512, 512, 64, 512, true},                      // a 512-token prompt
		{2048, 537, 128, 3900, true},                   // a long prompt's chunk in its row tile
		{2048, 84, 64, 25000, true},                    // the shortest row tile at head dim 64 whose scratch is no larger with the buffer
		{2048, 83, 64, 25300, false},                   // one row shorter: the tile-sized buffers are the smaller
		{2048, 118, 128, 17700, true},                  // the same pair at head dim 128
		{2048, 117, 128, 17900, false},
		{2048, 16, 64, 3900, false}, // a row-tile knob below the kernel's own fold
	} {
		f := newFusedScratch(c.rows, c.kt, c.hd, c.nKeys)
		if got := f.sc.CanTrim(c.hd); got != c.trim {
			t.Errorf("a %d-row sweep in tiles of %d at head dim %d: trim buffer %t, want %t", c.rows, c.kt, c.hd, got, c.trim)
		}
		if got, want := fusedScratchAllocated(f), fusedScratchBytes(c.rows, c.kt, c.hd, c.nKeys); got != want {
			t.Errorf("a %d-row sweep in tiles of %d at head dim %d over %d keys: the scratch holds %d bytes, the budget charges %d",
				c.rows, c.kt, c.hd, c.nKeys, got, want)
		}
		if !f.fits(c.rows, c.kt, c.hd, c.nKeys) {
			t.Errorf("a %d-row sweep in tiles of %d at head dim %d over %d keys: the scratch does not fit the shape it was built for",
				c.rows, c.kt, c.hd, c.nKeys)
		}
	}
	// Reuse: a scratch built without the buffer is not kept for a shape that takes it, and one built with it serves both.
	const hd = 16
	short, long := newFusedScratch(attn.FusedAttnTrimMin, 64, hd, 300), newFusedScratch(attn.FusedAttnTrimMin+1, 64, hd, 300)
	if short.fits(attn.FusedAttnTrimMin+1, 64, hd, 300) {
		t.Error("a scratch built without the trim buffer, for a sweep too short to trim, fits a sweep one row longer that takes it")
	}
	if !long.fits(attn.FusedAttnTrimMin, 64, hd, 300) {
		t.Error("a scratch built with the trim buffer does not fit the shorter sweep")
	}
}

// TestFusedScratch_neverAboveTheTileSizedShape holds the memory rule fusedSlotTrims keeps: whatever the sweep, the row
// tile and the head dim, a slot's fused scratch is no larger than the kernel's five buffers at the row tile plus the
// gathered V and the row bounds, which is what a slot held before the kernel folded its rows 32 at a time. The grid
// crosses the row tiles where the two shapes change order. It also has to find slots that trim and slots far smaller
// than that bound, or it would pass on a constructor that never took the kernel's own scratch.
func TestFusedScratch_neverAboveTheTileSizedShape(t *testing.T) {
	trims, smaller := 0, 0
	for _, hd := range []int{16, 32, 64, 96, 128, 256} {
		for _, rows := range []int{1, 16, 64, 65, 100, 512, 2048} {
			for _, kt := range []int{1, 16, 31, 32, 33, 47, 48, 60, 61, 64, 65, 83, 84, 100, 117, 118, 159, 160, 256, 537, 2048} {
				if kt > rows {
					continue
				}
				for _, nKeys := range []int{0, 3900} {
					bound := 4*(kt*FusedKeyBlock+2*kt*hd+2*kt+hd*nKeys) + 2*8*kt
					got := fusedScratchAllocated(newFusedScratch(rows, kt, hd, nKeys))
					if got > bound {
						t.Errorf("a %d-row sweep in tiles of %d at head dim %d over %d keys: the scratch holds %d bytes, above the tile-sized shape's %d",
							rows, kt, hd, nKeys, got, bound)
					}
					if fusedSlotTrims(rows, kt, hd) {
						trims++
					}
					if 2*got < bound {
						smaller++
					}
				}
			}
		}
	}
	if trims == 0 || smaller == 0 {
		t.Fatalf("%d shapes trim and %d are under half the tile-sized shape: the grid does not reach the kernel's own scratch", trims, smaller)
	}
}

// TestDecodeScratch_headWorkerPool_fusedScratchFollowsTheSweep holds the decode pool's reuse of its fused scratch: built
// without a trim buffer for a one-row sweep and kept across calls, rebuilt with one when a sweep long enough to be
// trimmed asks, and kept again when the short sweep returns.
func TestDecodeScratch_headWorkerPool_fusedScratchFollowsTheSweep(t *testing.T) {
	const nH, nKeys, hd = 2, 700, 64
	var s DecodeScratch
	pool := s.HeadWorkerPool(nH, 1, nKeys, hd, true, false)
	if len(pool) == 0 || pool[0].Fused == nil {
		t.Fatalf("the decode pool has %d slots and no fused scratch in the first", len(pool))
	}
	for i := range pool {
		if pool[i].Fused.sc.CanTrim(hd) {
			t.Errorf("slot %d: a one-row sweep's scratch has a trim buffer", i)
		}
	}
	short := pool[0].Fused
	if pool = s.HeadWorkerPool(nH, 1, nKeys, hd, true, false); pool[0].Fused != short {
		t.Error("the one-row scratch was rebuilt for the same shape")
	}
	pool = s.HeadWorkerPool(nH, 200, nKeys, hd, true, false)
	for i := range pool {
		if !pool[i].Fused.sc.CanTrim(hd) {
			t.Errorf("slot %d: a 200-row sweep's scratch has no trim buffer", i)
		}
	}
	long := pool[0].Fused
	if long == short {
		t.Error("the one-row scratch was kept for a 200-row sweep")
	}
	if pool = s.HeadWorkerPool(nH, 1, nKeys, hd, true, false); pool[0].Fused != long {
		t.Error("the 200-row scratch was rebuilt for a one-row sweep, which it fits")
	}
}

// TestF32Heads_comparisonSeesTheWrongKVSlot is the break-it-first for the wave's slot mapping: a unit that reads its K
// and V from a slot holding another kv head must not give the serial walk's bits, on either schedule. Without this the
// test above could pass on data whose kv heads happen to be interchangeable.
func TestF32Heads_comparisonSeesTheWrongKVSlot(t *testing.T) {
	const hd = 64
	for _, fused := range []bool{true, false} {
		c := newF32HeadsCase(12, 2, hd, 200, 0, fused)
		want := c.run(1, 1, c.K)
		a, ctx := c.attend()
		pool := c.pool(3, 3, c.K)
		a.gatherKV(&pool[0], 0)
		a.gatherKV(&pool[1], 1)
		qhead := a.group // the first query head of kv head 1
		head := func(x []float32) []float32 {
			out := make([]float32, 0, c.K*hd)
			for r := range c.K {
				b := r*a.qDim + qhead*hd
				out = append(out, x[b:b+hd]...)
			}
			return out
		}
		a.oneHeadTile(qhead, 0, c.K, &pool[1], &pool[2], pool[2].mmWS.MatmulBT)
		if i := firstBitDiff(head(ctx), head(want)); i >= 0 {
			t.Fatalf("%v: head %d from its own kv slot differs from the serial walk at %d", c, qhead, i)
		}
		a.oneHeadTile(qhead, 0, c.K, &pool[0], &pool[2], pool[2].mmWS.MatmulBT)
		if firstBitDiff(head(ctx), head(want)) < 0 {
			t.Fatalf("%v: head %d read from kv head 0's slot and still matched the serial walk", c, qhead)
		}
	}
}

// TestAttnStealTile holds the row tile f32Heads cuts: never above what the slots hold, never below attnStealMinTile
// unless the slots or the sweep are smaller, and short enough that a wave has about attnStealUnits units a worker.
func TestAttnStealTile(t *testing.T) {
	for _, c := range []struct{ K, heads, workers, slotTile, want int }{
		{2048, 14, 6, 537, 288}, // a long prompt's chunk: 8 tiles a head
		{512, 14, 6, 512, 64},
		{512, 12, 6, 512, 64},
		{512, 6, 6, 512, 32},  // one wave of a multi-head model
		{512, 2, 6, 512, 32},  // its short last wave
		{2048, 14, 6, 16, 16}, // a row-tile knob below the minimum is kept
		{1, 14, 6, 1, 1},      // decode
		{20, 14, 6, 20, 20},   // a sweep shorter than the minimum tile
	} {
		got := attnStealTile(c.K, c.heads, c.workers, c.slotTile)
		if got != c.want {
			t.Errorf("attnStealTile(K=%d, heads=%d, workers=%d, slotTile=%d) = %d, want %d", c.K, c.heads, c.workers, c.slotTile, got, c.want)
		}
		if got < 1 || got > c.slotTile {
			t.Errorf("attnStealTile(K=%d, heads=%d, workers=%d, slotTile=%d) = %d: outside [1, slotTile]", c.K, c.heads, c.workers, c.slotTile, got)
		}
	}
}
