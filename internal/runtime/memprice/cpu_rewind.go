package memprice

import darch "github.com/townsendmerino/goinfer/decoder/arch"

// CPURewind says how far a CPU session's next turn can step back from the end of the last one.
type CPURewind struct {
	Recurrent bool  // the model's recurrent state cannot step back: only an exact continuation is reused
	Window    int   // the sliding window past which a step back needs kept rows; 0 = any step back is exact
	Ctx       int   // the context Bytes is priced at: two windows, past which it does not grow, or the model's maximum
	Bytes     int64 // the most one conversation keeps for it
	Fits      bool  // that much memory is available beside one conversation's KV at Ctx; the caller's to fill
}

// CPURewindOf prices a's step back on a CPU cache at the given K/V precision. maxPositions is the model's maximum context,
// 0 when unknown; a window it cannot pass reads as none.
func CPURewindOf(a *darch.Architecture, maxPositions int, recurrent, f16, i8 bool) CPURewind {
	r := CPURewind{Recurrent: recurrent}
	for l := range a.NumLayers {
		if a.RingLayerAt(l) && (maxPositions <= 0 || maxPositions > a.SlidingWindow) {
			r.Window = a.SlidingWindow
		}
	}
	if r.Window == 0 || recurrent {
		return r
	}
	r.Ctx = 2 * r.Window
	if maxPositions > 0 {
		r.Ctx = min(r.Ctx, maxPositions)
	}
	r.Bytes = CPURewindBytesForCtx(a, r.Ctx, f16, i8)
	return r
}
