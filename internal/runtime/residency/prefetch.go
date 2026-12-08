package residency

import "github.com/townsendmerino/goinfer/decoder/resident"

// BlockScout predicts which KV block IDs a future layer (layer + lookahead) will attend to.
type BlockScout interface {
	ScoutBlocks(layer, lookahead int) []int32
}

// PrefetchLookahead queries scout for upcoming KV block IDs at layer+lookahead, pins them in kvmgr
// so they cannot be evicted mid-transfer, and asks a resident implementing resident.KVPrefetcher to
// stage them into slot. If the resident does not implement KVPrefetcher, it is a no-op. On error,
// any pinned blocks are unpinned before returning so the caller can fall back to synchronous load.
func (h *Host) PrefetchLookahead(slot, layer, lookahead int, scout BlockScout) ([]int32, error) {
	if h == nil || h.Resident == nil || scout == nil {
		return nil, nil
	}
	pf, ok := h.Resident.(resident.KVPrefetcher)
	if !ok {
		return nil, nil
	}
	ids := scout.ScoutBlocks(layer, lookahead)
	if len(ids) == 0 {
		return nil, nil
	}
	var pinned []int32
	if h.KV != nil && *h.KV != nil {
		pinned = (*h.KV).PinBlocks(ids)
	}
	if err := pf.PrefetchKVBlocks(slot, layer+lookahead, ids); err != nil {
		h.ReleasePrefetch(pinned)
		return nil, err
	}
	return pinned, nil
}

// ReleasePrefetch unpins blocks previously returned by PrefetchLookahead once the target layer
// has consumed them.
func (h *Host) ReleasePrefetch(pinned []int32) {
	if h == nil || len(pinned) == 0 || h.KV == nil || *h.KV == nil {
		return
	}
	(*h.KV).UnpinBlocks(pinned)
}
