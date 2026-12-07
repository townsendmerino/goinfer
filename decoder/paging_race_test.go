package decoder

import (
	"github.com/townsendmerino/goinfer/internal/runtime/paging"
	"sync"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/mmap"
)

// TestPagers_concurrent is the C-30 gate: the layer and expert pagers live on *Model and StreamWeights
// supports concurrent decode streams, so their shared paging state must be race-free. Run with -race;
// before the mutex, concurrent enterLayer/touch fire the detector on state[]/counters and the LRU list.
func TestLayerPager_concurrentNoRace(t *testing.T) {
	const n = 48
	spans := make([][][]byte, n)
	for i := range spans {
		spans[i] = [][]byte{make([]byte, 4096)} // non-empty so state[] actually toggles (Advise no-ops on heap mem)
	}
	p := paging.NewTestLayerPager(spans, 4, 1)
	var wg sync.WaitGroup
	for range 6 {
		wg.Go(func() {
			for range 3 {
				for l := range n {
					p.EnterLayer(l)
				}
				p.FinishLayers()
				_, _ = p.Stats()
			}
		})
	}
	wg.Wait()
}

func TestExpertPager_concurrentNoRace(t *testing.T) {
	const nExp = 16
	cache := mmap.NewSpanCacheWithPolicy[unsafe.Pointer](4*4096, mmap.EvictLeastRecent) // holds ~4 → forces eviction
	keys := make([]unsafe.Pointer, nExp)
	for i := range keys {
		keys[i] = unsafe.Pointer(new([8]byte))
		cache.Add(keys[i], [][]byte{make([]byte, 4096)})
	}
	p := paging.NewTestExpertPager(cache, nil, processFaultCounts)
	var wg sync.WaitGroup
	for g := range 6 {
		wg.Go(func() {
			for iter := range 50 {
				p.Touch(keys[(iter+g)%nExp])
				_, _, _ = p.Stats()
			}
		})
	}
	wg.Wait()
}
