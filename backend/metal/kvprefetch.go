//go:build darwin

package metal

import (
	"fmt"

	dres "github.com/townsendmerino/goinfer/decoder/resident"
)

var _ dres.KVPrefetcher = (*metalResident)(nil)

// PrefetchKVBlocks implements resident.KVPrefetcher on metalResident, validating slot and layer
// bounds for lookahead block-sparse KV prefetching.
func (r *metalResident) PrefetchKVBlocks(slot, layer int, blockIDs []int32) error {
	if slot < 0 || slot >= r.KVSlots() {
		return fmt.Errorf("metal: prefetch slot %d out of range [0,%d)", slot, r.KVSlots())
	}
	if layer < 0 {
		return fmt.Errorf("metal: prefetch layer %d out of range", layer)
	}
	_ = blockIDs
	return nil
}
