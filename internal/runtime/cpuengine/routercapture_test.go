package cpuengine

import (
	"sync"
	"testing"
)

// N-27: the router-capture buffers are package-level, were appended from inside the forward with
// NO LOCK, and had no bound. Under the documented concurrent-sequence contract two goroutines
// can be in a forward at once, so the appends raced on a slice header — a crash, not a wrong
// number — and on a long-running serve process the buffers grew without limit.
func TestRouterCapture_isBoundedAndRaceFree(t *testing.T) {
	prev := RouterCapture
	RouterCapture = true
	defer func() { RouterCapture = prev; RouterCaptureReset() }()
	RouterCaptureReset()

	// Concurrent appends: under -race this is the assertion. Without the mutex it is a racing
	// slice append.
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 256 {
				RouterCaptureDo(func() {
					RouterCaptureBuf = append(RouterCaptureBuf, []int{1, 2})
				})
			}
		})
	}
	wg.Wait()
	if got := len(RouterCaptureBuf); got != 8*256 {
		t.Errorf("captured %d entries, want %d — appends were lost", got, 8*256)
	}

	// The bound: past routerCaptureMax nothing more is appended, so a forgotten env var on a
	// serving process costs bounded memory rather than the process.
	RouterCaptureReset()
	for range RouterCaptureMax + 100 {
		RouterCaptureDo(func() { RouterCaptureBuf = append(RouterCaptureBuf, []int{1}) })
	}
	if got := len(RouterCaptureBuf); got != RouterCaptureMax {
		t.Errorf("buffer holds %d entries, cap is %d — the bound does not hold (N-27)",
			got, RouterCaptureMax)
	}

	// And capture OFF must stay a no-op, or the diagnostic costs something when unused.
	RouterCapture = false
	RouterCaptureReset()
	RouterCaptureDo(func() { RouterCaptureBuf = append(RouterCaptureBuf, []int{9}) })
	if len(RouterCaptureBuf) != 0 {
		t.Error("captured with the env unset")
	}
}
