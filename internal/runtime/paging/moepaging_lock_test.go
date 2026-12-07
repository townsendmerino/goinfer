package paging

import (
	"testing"
	"time"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/mmap"
)

// TestExpertPager_lockExcludesOnlyInPoolMode holds Lock on one goroutine and takes it on another. In mmap mode the second
// Lock must return at once, so concurrent streams' MoE FFNs do not wait on each other; in pool mode it must wait for the
// Unlock, because a miss refills a slot's buffer in place.
func TestExpertPager_lockExcludesOnlyInPoolMode(t *testing.T) {
	noFaults := func() (int64, int64, bool) { return 0, 0, false }
	for _, tc := range []struct {
		name     string
		pager    *ExpertPager
		excludes bool
	}{
		{"mmap", NewTestExpertPager(mmap.NewSpanCacheWithPolicy[unsafe.Pointer](4096, mmap.EvictLeastRecent), nil, noFaults), false},
		{"pool", NewTestExpertPager(nil, &ExpertBufferPool{}, noFaults), true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := tc.pager
			p.Lock()
			second := make(chan struct{})
			go func() {
				p.Lock()
				close(second)
				p.Unlock()
			}()
			var waited bool
			select {
			case <-second:
			case <-time.After(200 * time.Millisecond):
				waited = true
			}
			p.Unlock()
			<-second
			if waited != tc.excludes {
				if tc.excludes {
					t.Fatal("pool mode: a second stream's Lock returned while the first held it; a slot refill could change bytes under a reader")
				}
				t.Fatal("mmap mode: a second stream's Lock waited for the first; the mapped bytes never move, so streams must not serialize")
			}
		})
	}
}
