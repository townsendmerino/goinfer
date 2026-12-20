package decoder

import (
	"context"

	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// keepRewind has the session's sliding-window rings keep what the next turn needs to resume inside this prompt, of n rows
// with from of them reused, however long the reply: at the scope's Keep, or at the prompt's last row when the route gave none,
// so that a repeat of the prompt has a row to compute. A row inside an image moves to the image's start. It runs after the rewind
// and before the prefill. A read-only request leaves the row the last real turn kept.
//
// The rows are memory beside what the request's admission priced, so they are kept only when they fit beside it; without
// them the next turn that does not extend this one exactly is read again.
func (s *Session) keepRewind(ctx context.Context, from, n, maxTokens int, spans []ImageSpan) {
	c := &s.cache.c
	sc := kvScopeOf(ctx)
	if !c.LocalAny || n == 0 || sc.ReadOnly {
		return
	}
	row := n - 1
	if sc.Keep > 0 && sc.Keep < n {
		row = sc.Keep
	}
	for _, sp := range spans {
		if sp.Pos < row && row < sp.Pos+sp.Len {
			row = sp.Pos
		}
	}
	if row = max(row, from); s.cache.hasRecurrentState() || s.m.prefillRefusal(n, maxTokens, false, sc.Share, true) != "" {
		row = 0 // a recurrent state cannot go back to it
	}
	c.SetRewind(row)
}

// DropRewind frees the rows keepRewind's turn kept and returns their bytes. The session's tokens and cache stay; a turn that
// would have gone back to those rows is read whole. The session must be idle.
func (s *Session) DropRewind() int64 {
	n := s.cache.c.RewindBytes()
	if n > 0 {
		s.cache.c.SetRewind(0)
	}
	return n
}

// ReturnFreedMemory returns memory just freed to the OS and has the next admission read what is available afresh.
func ReturnFreedMemory() {
	releaseHostMemory()
	resetAvailProbeCache()
}

// SessionRewind is how far a CPU session steps back (Model.SessionRewind).
type SessionRewind = memprice.CPURewind

// SessionRewind reports what this model's CPU sessions reuse when a turn does not extend the last one exactly.
func (m *Model) SessionRewind() SessionRewind {
	if m == nil || m.w == nil || m.w.Arch == nil {
		return SessionRewind{}
	}
	r := memprice.CPURewindOf(m.w.Arch, m.Config().MaxPositions, m.hasRecurrentState(), m.hostKVF16(), m.kvI8)
	r.Fits = r.Bytes == 0 || m.prefillRefusal(r.Ctx, 0, false, 1, true) == ""
	return r
}
