package kvmgr

import "testing"

func TestManager_pinAndUnpinBlocks(t *testing.T) {
	t.Parallel()
	m := New(2)
	id0, err := m.alloc(-1, -1)
	if err != nil {
		t.Fatalf("alloc 0: %v", err)
	}
	id1, err := m.alloc(-1, -1)
	if err != nil {
		t.Fatalf("alloc 1: %v", err)
	}
	// Publish both and drop their active refs so both sit in the LRU cache.
	m.blocks[id0].published = true
	m.blocks[id1].published = true
	m.unref(id0)
	m.unref(id1)
	if m.Cached() != 2 {
		t.Fatalf("Cached() = %d, want 2", m.Cached())
	}

	// Pin id0; it should leave the cache and block eviction.
	pinned := m.PinBlocks([]int32{id0, 999, -1})
	if len(pinned) != 1 || pinned[0] != id0 {
		t.Fatalf("PinBlocks = %v, want [%d]", pinned, id0)
	}
	if m.Cached() != 1 {
		t.Fatalf("Cached() after pin = %d, want 1", m.Cached())
	}

	// Allocating a new block should evict id1 (unpinned), leaving id0 intact.
	id2, err := m.alloc(-1, -1)
	if err != nil {
		t.Fatalf("alloc 2: %v", err)
	}
	if id2 != id1 {
		t.Fatalf("expected unpinned block %d to be evicted, got %d", id1, id2)
	}

	// Unpin id0 -> returns to LRU cache.
	m.UnpinBlocks(pinned)
	if m.Cached() != 1 {
		t.Fatalf("Cached() after unpin = %d, want 1", m.Cached())
	}
}
