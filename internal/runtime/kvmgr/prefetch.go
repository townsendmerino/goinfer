package kvmgr

// PinBlocks increments the reference count of each valid, non-free block in ids so it cannot be
// evicted from the LRU cache while an asynchronous lookahead prefetch is in flight. It returns the
// subset of ids that were pinned, which the caller must pass to UnpinBlocks once consumed.
func (m *Manager) PinBlocks(ids []int32) []int32 {
	if m == nil || len(ids) == 0 {
		return nil
	}
	var pinned []int32
	for _, id := range ids {
		if id < 0 || int(id) >= len(m.blocks) {
			continue
		}
		b := &m.blocks[id]
		if !b.inUse && !b.cached {
			continue
		}
		m.ref(id)
		pinned = append(pinned, id)
	}
	return pinned
}

// UnpinBlocks releases one reference on each block in ids, returning unreferenced published blocks
// to the LRU cache (or freeing private ones).
func (m *Manager) UnpinBlocks(ids []int32) {
	if m == nil {
		return
	}
	for _, id := range ids {
		if id < 0 || int(id) >= len(m.blocks) {
			continue
		}
		if m.blocks[id].refs <= 0 {
			continue
		}
		m.unref(id)
	}
}

// PinBlocks pins blocks in the underlying Manager against eviction during lookahead prefetch.
func (s *Slots) PinBlocks(ids []int32) []int32 {
	if s == nil {
		return nil
	}
	return s.m.PinBlocks(ids)
}

// UnpinBlocks releases lookahead prefetch pins in the underlying Manager.
func (s *Slots) UnpinBlocks(ids []int32) {
	if s == nil {
		return
	}
	s.m.UnpinBlocks(ids)
}
