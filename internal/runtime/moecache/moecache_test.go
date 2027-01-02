package moecache

import (
	"slices"
	"testing"
)

func TestSlotCache_LRUAndRollback(t *testing.T) {
	c := NewSlotCache(8, 3)

	// Cold fill of 3 slots.
	for wantSlot, exp := range []uint32{2, 5, 1} {
		s, hit := c.Admit(exp)
		if hit || s != wantSlot {
			t.Fatalf("Admit(%d) = (%d, %v), want (%d, false)", exp, s, hit, wantSlot)
		}
	}
	// Hit on expert 2 refreshes its recency, making expert 5 the oldest.
	if s, hit := c.Admit(2); !hit || s != 0 {
		t.Fatalf("Admit(2) = (%d, %v), want (0, true)", s, hit)
	}
	// Miss on expert 7 evicts expert 5 (slot 1).
	if s, hit := c.Admit(7); hit || s != 1 {
		t.Fatalf("Admit(7) = (%d, %v), want (1, false)", s, hit)
	}
	// Expert 5 is now a miss and evicts expert 1 (slot 2).
	if s, hit := c.Admit(5); hit || s != 2 {
		t.Fatalf("Admit(5) = (%d, %v), want (2, false)", s, hit)
	}

	if c.Hits() != 1 || c.Misses() != 5 {
		t.Fatalf("stats = (%d, %d), want (1, 5)", c.Hits(), c.Misses())
	}

	// Rollback of slot 2 (expert 5) makes expert 5 miss into empty slot 2 next time.
	c.Rollback([]PendingAdmit{{Slot: 2, Expert: 5}})
	if s, hit := c.Admit(5); hit || s != 2 {
		t.Fatalf("after Rollback Admit(5) = (%d, %v), want (2, false)", s, hit)
	}

	c.RecordStageDemand([]uint32{2, 5, 2, 7})
	if c.Stages() != 1 || c.Distinct() != 3 {
		t.Fatalf("demand = (%d, %d), want (1, 3)", c.Stages(), c.Distinct())
	}

	resized := NewSlotCache(8, 4)
	resized.CopyStatsFrom(c)
	if resized.Hits() != c.Hits() || resized.Misses() != c.Misses() || resized.Stages() != 1 || resized.Distinct() != 3 {
		t.Fatalf("CopyStatsFrom mismatch: got (%d,%d,%d,%d)", resized.Hits(), resized.Misses(), resized.Stages(), resized.Distinct())
	}
	resized.ResetStats()
	if resized.Hits() != 0 || resized.Misses() != 0 || resized.Stages() != 0 || resized.Distinct() != 0 {
		t.Fatalf("ResetStats left non-zero counters")
	}
}

func TestTouchSlot_movesToTheFrontWithoutAllocating(t *testing.T) {
	lru := make([]int, 0, 4)
	for _, c := range []struct {
		slot int
		want []int
	}{{2, []int{2}}, {0, []int{0, 2}}, {3, []int{3, 0, 2}}, {3, []int{3, 0, 2}}, {0, []int{0, 3, 2}}, {2, []int{2, 0, 3}}} {
		if lru = TouchSlot(lru, c.slot); !slices.Equal(lru, c.want) {
			t.Fatalf("after slot %d: %v, want %v", c.slot, lru, c.want)
		}
	}
	if n := testing.AllocsPerRun(100, func() { lru = TouchSlot(lru, lru[len(lru)-1]) }); n != 0 {
		t.Errorf("touching a held slot allocates %v times", n)
	}
}

func TestClaimBatch_MatchesSequentialAndPanicsOverCapacity(t *testing.T) {
	requests := [][]int{
		{0, 1, 2, 3},
		{2, 2, 3},
		{1, 4},
		{4, 0},
	}

	seqSlots := []int{-1, -1, -1, -1}
	seqWhere := map[int]int{}
	var seqLRU []int
	var seqHits, seqCold, seqEvict int

	batSlots := []int{-1, -1, -1, -1}
	batWhere := map[int]int{}
	var batLRU []int
	var batHits, batCold, batEvict int

	for reqIdx, ids := range requests {
		wantOut := make([]int, len(ids))
		for i, e := range ids {
			if s, ok := seqWhere[e]; ok {
				seqHits++
				seqLRU = TouchSlot(seqLRU, s)
				wantOut[i] = s
				continue
			}
			s := PickSlot(seqSlots, seqLRU)
			if old := seqSlots[s]; old >= 0 {
				delete(seqWhere, old)
				seqEvict++
			} else {
				seqCold++
			}
			seqSlots[s] = e
			seqWhere[e] = s
			seqLRU = TouchSlot(seqLRU, s)
			wantOut[i] = s
		}

		var claim BatchClaim
		claim, batLRU = ClaimBatch(ids, batSlots, batWhere, batLRU)
		batHits += claim.Hits
		batCold += claim.ColdStarts
		batEvict += claim.Evictions
		for _, ms := range claim.Misses {
			batWhere[ms.Expert] = ms.Slot
		}

		if !slices.Equal(wantOut, claim.Slots) {
			t.Fatalf("req %d slots = %v, want %v", reqIdx, claim.Slots, wantOut)
		}
		if !slices.Equal(seqLRU, batLRU) || !slices.Equal(seqSlots, batSlots) {
			t.Fatalf("req %d state mismatch: seqLRU=%v batLRU=%v", reqIdx, seqLRU, batLRU)
		}
		if seqHits != batHits || seqCold != batCold || seqEvict != batEvict {
			t.Fatalf("req %d counters mismatch", reqIdx)
		}
	}

	defer func() {
		if recover() == nil {
			t.Fatal("ClaimBatch accepted 5 distinct misses into 4 slots without panicking")
		}
	}()
	ClaimBatch([]int{0, 1, 2, 3, 4}, []int{-1, -1, -1, -1}, map[int]int{}, nil)
}

func TestPoolFittedRun_AndGrouping(t *testing.T) {
	routes := [][]uint32{
		{3, 1},
		{1, 4},
		{4, 2},
		{5, 6},
	}
	end, union := PoolFittedRun(0, len(routes), 4, 2, func(i int) []uint32 { return routes[i] })
	if end != 3 || !slices.Equal(union, []int{3, 1, 4, 2}) {
		t.Fatalf("PoolFittedRun = (%d, %v), want (3, [3 1 4 2])", end, union)
	}

	flat := []uint32{3, 1, 1, 4, 4, 3}
	wgt := []float32{0.7, 0.3, 0.6, 0.4, 0.2, 0.8}
	experts, byE := GroupByExpert(flat, 3, 2)
	if !slices.Equal(experts, []uint32{1, 3, 4}) || len(byE[3]) != 2 || byE[3][1] != (Pair{Row: 2, Rank: 1}) {
		t.Fatalf("GroupByExpert = (%v, %v)", experts, byE)
	}

	weighted := GroupWeightedByExpert(flat, wgt, 3, 2, 5)
	if len(weighted[4]) != 2 || weighted[4][0].Weight != 0.4 || weighted[4][1].Row != 2 {
		t.Fatalf("GroupWeightedByExpert[4] = %+v", weighted[4])
	}

	entries := SlotBatchEntries([][]uint32{{2, 0}, {2, 1}, {2, 0}}, 2, 2)
	// Slot 2 has pairs 0, 2, 4 -> two entries [2,2,0,2] and [2,1,4,0]; slot 0 has pairs 1, 5 -> [0,2,1,5]; slot 1 has pair 3 -> [1,1,3,0].
	wantEntries := []uint32{2, 2, 0, 2, 2, 1, 4, 0, 0, 2, 1, 5, 1, 1, 3, 0}
	if !slices.Equal(entries, wantEntries) {
		t.Fatalf("SlotBatchEntries = %v, want %v", entries, wantEntries)
	}
}

// TestClaimBatch_panicsWhenAMissWouldEvictAnEarlierHit: the capacity guard counts a hit's slot as the batch's too. With
// slots holding experts 0 and 1, the batch {1, 2, 3} hits 1, evicts 0 for 2, and would then evict 1's slot for 3, routing
// two of the batch's experts to one slot; it panics instead.
func TestClaimBatch_panicsWhenAMissWouldEvictAnEarlierHit(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("ClaimBatch routed 3 distinct experts (1 hit, 2 misses) into 2 slots without panicking")
		}
	}()
	ClaimBatch([]int{1, 2, 3}, []int{0, 1}, map[int]int{0: 0, 1: 1}, []int{0, 1})
}

// TestAdmissionOrder_laterPassHitsTheCache runs passes whose experts outnumber the slots through a cache, as an expert-major
// prefill does. In ascending ID order no pass after the first takes a hit: the experts the pass before left resident are
// evicted before they are reached. In AdmissionOrder each later pass takes a hit on every slot, residents lead the order,
// and the order is a permutation of the pass's experts.
func TestAdmissionOrder_laterPassHitsTheCache(t *testing.T) {
	const nExperts, nSlots, rows, topK, passes = 64, 8, 96, 4, 4
	routing := func(pass int) []uint32 {
		idx := make([]uint32, rows*topK)
		s := uint32(pass*977 + 1)
		for m := range rows {
			for j := range topK {
				s = s*1664525 + 1013904223
				// Experts 0..15 take most pairs in every pass, so the most-used experts recur; rank j draws from its own residue class
				// so a row's experts are distinct.
				e := (s >> 8) % 16
				if (s>>4)%4 == 0 {
					e = (s >> 8) % nExperts
				}
				idx[m*topK+j] = e/topK*topK + uint32(j)
			}
		}
		return idx
	}
	run := func(ordered bool) (laterHits uint64) {
		c := NewSlotCache(nExperts, nSlots)
		for p := range passes {
			experts, byExpert := GroupByExpert(routing(p), rows, topK)
			if len(experts) <= 2*nSlots {
				t.Fatalf("VOID: pass %d routes to %d experts, not more than twice the %d slots", p, len(experts), nSlots)
			}
			if ordered {
				want := slices.Clone(experts)
				nRes := 0
				for _, e := range experts {
					if c.Resident(e) {
						nRes++
					}
				}
				AdmissionOrder(experts, byExpert, c)
				for i, e := range experts {
					if c.Resident(e) != (i < nRes) {
						t.Fatalf("pass %d: position %d of the order holds expert %d (resident %v); the %d residents must lead", p, i, e, c.Resident(e), nRes)
					}
				}
				got := slices.Clone(experts)
				slices.Sort(got)
				if !slices.Equal(got, want) {
					t.Fatalf("pass %d: the order is not a permutation of the pass's experts", p)
				}
			}
			h0 := c.Hits()
			for _, e := range experts {
				c.Admit(e)
			}
			if p > 0 {
				laterHits += c.Hits() - h0
			}
		}
		return laterHits
	}
	if h := run(false); h != 0 {
		t.Fatalf("ascending order took %d hits after the first pass; the test's premise is that it takes none", h)
	}
	if h, want := run(true), uint64((passes-1)*nSlots); h != want {
		t.Fatalf("AdmissionOrder took %d hits after the first pass, want %d (every slot, every later pass)", h, want)
	}
}

// TestSlotCache_resized: a smaller cache holds the most recently used experts, a larger one every expert in its own slot, and
// both go on evicting in the original's order.
func TestSlotCache_resized(t *testing.T) {
	c := NewSlotCache(16, 4)
	for _, e := range []uint32{3, 5, 7, 9, 3} { // recency, oldest first: 5 7 9 3
		c.Admit(e)
	}
	small, moves := c.Resized(2)
	if want := []SlotMove{{From: 0, To: 0}, {From: 3, To: 1}}; !slices.Equal(moves, want) {
		t.Errorf("shrink moves %v, want %v", moves, want)
	}
	if !small.Resident(3) || !small.Resident(9) || small.Resident(5) || small.Resident(7) {
		t.Error("the smaller cache does not hold exactly the two most recently used experts")
	}
	if small.Hits() != c.Hits() || small.Misses() != c.Misses() || !c.Resident(5) {
		t.Error("the counters moved, or the original changed")
	}
	if slot, hit := small.Admit(11); hit || slot != 1 { // 9 is older than 3
		t.Errorf("after a shrink expert 11 took slot %d (hit %v), want the older expert's, 1", slot, hit)
	}
	big, moves := small.Resized(5)
	if want := []SlotMove{{From: 0, To: 0}, {From: 1, To: 1}}; !slices.Equal(moves, want) {
		t.Errorf("grow moves %v, want %v", moves, want)
	}
	if slot, hit := big.Admit(3); !hit || slot != 0 {
		t.Errorf("expert 3 after the growth: slot %d, hit %v", slot, hit)
	}
	if slot, hit := big.Admit(1); hit || slot != 2 {
		t.Errorf("a new expert took slot %d, want the first empty one, 2", slot)
	}
	if _, moves := NewSlotCache(8, 3).Resized(2); len(moves) != 0 {
		t.Errorf("an empty cache moved %v", moves)
	}
}
