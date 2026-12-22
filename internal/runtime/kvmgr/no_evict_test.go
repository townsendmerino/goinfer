package kvmgr

import "testing"

func TestNoEvictAvailableBlocks(t *testing.T) {
	// Pool of 9 blocks (null 0 + usable 1..8).
	// Slot 0 (main): blocks [1, 2, 3]
	// Slot 1 (ephemeral, idle): shares [1, 2] with slot 0, owns [4]
	// Slot 2 (ephemeral, idle): owns [5, 6]
	// Slot 3 (ephemeral, busy): owns [7]
	// Block 8 is free (free = 1).
	p := NewBlockPool(9, nil)
	for range 7 {
		if _, ok := p.Take(); !ok {
			t.Fatal("unexpected empty pool")
		}
	}
	// Slot 1 shares blocks 1 and 2 with slot 0.
	p.Ref(1)
	p.Ref(2)
	// Slot 2 shares block 5 with slot 1 as well? No, test a block shared by two idle ephemeral slots separately below.
	tabs := [][]int32{
		{1, 2, 3, 0},
		{1, 2, 4, 0},
		{5, 6, 0, 0},
		{7, 0, 0, 0},
	}
	ephem := []bool{false, true, true, true}
	busy := []bool{false, false, false, true}

	// Target slot 1:
	// - Free: block 8 (1)
	// - Slot 1 + idle ephemeral slot 2 hold:
	//   block 1 (reclaim=1 < refs=2 -> NOT freed because main slot 0 holds it)
	//   block 2 (reclaim=1 < refs=2 -> NOT freed because main slot 0 holds it)
	//   block 4 (reclaim=1 == refs=1 -> freed: +1)
	//   block 5 (reclaim=1 == refs=1 -> freed: +1)
	//   block 6 (reclaim=1 == refs=1 -> freed: +1)
	// - Busy ephemeral slot 3 (block 7) is NOT reclaimable.
	// Total available = 1 + 3 = 4.
	got := NoEvictAvailableBlocks(p.Free(), len(tabs),
		func(s int) bool { return s == 1 || (!busy[s] && ephem[s]) },
		func(s int) []int32 { return tabs[s] },
		p.Refs)
	if got != 4 {
		t.Fatalf("NoEvictAvailableBlocks = %d, want 4", got)
	}

	// If block 4 is ALSO shared by idle ephemeral slot 2 (refs=2, both reclaimable), it still counts once!
	p.Ref(4)
	tabs[2][2] = 4
	got2 := NoEvictAvailableBlocks(p.Free(), len(tabs),
		func(s int) bool { return s == 1 || (!busy[s] && ephem[s]) },
		func(s int) []int32 { return tabs[s] },
		p.Refs)
	if got2 != 4 {
		t.Fatalf("NoEvictAvailableBlocks with ephem-ephem shared block = %d, want 4", got2)
	}

	// If block 4 is shared with busy slot 3 instead (refs=3, only 2 reclaimable), it is NOT freed (avail drops to 3).
	p.Ref(4)
	tabs[3][1] = 4
	got3 := NoEvictAvailableBlocks(p.Free(), len(tabs),
		func(s int) bool { return s == 1 || (!busy[s] && ephem[s]) },
		func(s int) []int32 { return tabs[s] },
		p.Refs)
	if got3 != 3 {
		t.Fatalf("NoEvictAvailableBlocks with busy-shared block = %d, want 3", got3)
	}
}
