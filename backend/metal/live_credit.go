//go:build darwin

package metal

import (
	"time"

	"github.com/townsendmerino/goinfer/backend/metal/internal/towers"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// liveCredit is how much of a built resident's need the live memory reading already excludes for certain: the weights the build wrote
// into buffers of its own. Weights aliased from a mapped file, the KV and scratch buffers and a paged expert pool are not in it, since
// each can still read as available.
type liveCredit struct {
	written int64     // the bytes the build wrote
	built   time.Time // when it finished
}

// newLiveCredit reads r's buffers at the end of its build. slots is the expert slots a layer the need was priced at.
func newLiveCredit(r *resident, slots int) liveCredit {
	n := r.d.OwnBytes(mem.LineDense)
	if slots == 0 {
		n += r.d.OwnBytes(mem.LineExperts)
	}
	return liveCredit{written: n, built: time.Now()}
}

// now is what a reading taken now excludes of them: half, since the reading counts an inactive app page at half and a weight's
// pages can be inactive, and none while a reading can predate the build.
func (c liveCredit) now() int64 {
	if time.Since(c.built) < towers.LiveReadingMaxAge {
		return 0
	}
	return c.written / 2
}
