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

// PrefetchWindow coordinates per-layer lookahead prefetching across a forward pass without adding
// state to Host. During layer l, PrefetchNext(l) prefetches and pins blocks for l+lookahead; once
// layer l completes, FinishLayer(l) unpins any blocks previously pinned for l. Close releases any
// remaining pinned blocks on early return or error.
type PrefetchWindow struct {
	host      *Host
	slot      int
	lookahead int
	numLayers int
	scout     BlockScout
	inFlight  map[int][]int32
}

// NewPrefetchWindow creates a lookahead coordinator for a forward pass on slot across numLayers.
func NewPrefetchWindow(host *Host, slot, lookahead, numLayers int, scout BlockScout) *PrefetchWindow {
	return &PrefetchWindow{
		host:      host,
		slot:      slot,
		lookahead: lookahead,
		numLayers: numLayers,
		scout:     scout,
	}
}

// PrefetchNext scouts and pins KV blocks for layer+lookahead. No-op when lookahead <= 0 or
// layer+lookahead is past the final layer.
func (w *PrefetchWindow) PrefetchNext(layer int) error {
	if w == nil || w.host == nil || w.scout == nil || w.lookahead <= 0 {
		return nil
	}
	target := layer + w.lookahead
	if target < 0 || target >= w.numLayers {
		return nil
	}
	pinned, err := w.host.PrefetchLookahead(w.slot, layer, w.lookahead, w.scout)
	if err != nil {
		return err
	}
	if len(pinned) > 0 {
		if w.inFlight == nil {
			w.inFlight = make(map[int][]int32)
		}
		w.inFlight[target] = append(w.inFlight[target], pinned...)
	}
	return nil
}

// FinishLayer unpins any blocks that were prefetched for layer.
func (w *PrefetchWindow) FinishLayer(layer int) {
	if w == nil || len(w.inFlight) == 0 {
		return
	}
	if pinned, ok := w.inFlight[layer]; ok {
		w.host.ReleasePrefetch(pinned)
		delete(w.inFlight, layer)
	}
}

// Close releases all remaining pinned blocks (for example on early return or error).
func (w *PrefetchWindow) Close() {
	if w == nil || len(w.inFlight) == 0 {
		return
	}
	for layer, pinned := range w.inFlight {
		w.host.ReleasePrefetch(pinned)
		delete(w.inFlight, layer)
	}
}
