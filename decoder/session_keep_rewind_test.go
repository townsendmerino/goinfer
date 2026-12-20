package decoder

import (
	"context"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// rewindTurn runs one turn of n tokens over a prompt of promptLen and returns the session and the turn.
func rewindTurn(t *testing.T, m *Model, s *Session, ctx context.Context, prompt []int, n int) *Generation {
	t.Helper()
	ch, g := s.Generate(ctx, prompt, n, SamplingParams{LogitProcessor: func(_ []int, l []float32) {
		for id := range 4 {
			l[id] = -1e9
		}
	}})
	for range ch {
	}
	if g.Err() != nil {
		t.Fatal(g.Err())
	}
	return g
}

func countUp(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = 4 + i%100
	}
	return out
}

// TestKeepRewind_bytesArePriced: what a session holds after a prompt and reply long past the window is what the plan prices for it.
func TestKeepRewind_bytesArePriced(t *testing.T) {
	for _, path := range []string{"testdata/gptoss_tiny.gguf", "../testdata/mistral-tiny-window", "../testdata/flint-tiny"} {
		for _, kv := range []string{"f32", "f16", "i8"} {
			if kv != "f32" && path == "testdata/gptoss_tiny.gguf" {
				continue // its CPU cache stays f32
			}
			m, err := Load(path, Options{Backend: "cpu", KVQuant: kv, DirectLoad: true})
			if err != nil {
				t.Fatal(err)
			}
			w := m.w.Arch.SlidingWindow
			s := m.NewSession(0)
			rewindTurn(t, m, s, context.Background(), countUp(2*w), 2*w)
			got, want := s.cache.c.RewindBytes(), memprice.CPURewindBytesForCtx(m.w.Arch, 4*w, m.hostKVF16(), m.kvI8)
			if got != want || want == 0 {
				t.Errorf("%s %s: %d bytes kept, %d priced", path, kv, got, want)
			}
			if one := memprice.CPURewindBytesForCtx(m.w.Arch, w, m.hostKVF16(), m.kvI8); one != 0 {
				t.Errorf("%s %s: %d bytes priced for a context the window holds", path, kv, one)
			}
			m.Close()
		}
	}
}

// TestKeepRewind_onlyWithRoom: when the kept rows do not fit beside an admitted request, the turn runs and keeps none, so the next
// one is read whole; the model says so.
func TestKeepRewind_onlyWithRoom(t *testing.T) {
	m, err := Load("../testdata/mistral-tiny-window", Options{Backend: "cpu", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	w := m.w.Arch.SlidingWindow
	p := countUp(3 * w)
	// The least memory that admits the request; the kept rows need more.
	lo, hi := int64(1), int64(1)<<40
	probe := func(v int64) bool {
		defer injectHostRAMAvailable(t, v)()
		return m.AdmitPrefillMemory(len(p), 2*w, false) == nil
	}
	for lo < hi {
		if mid := lo + (hi-lo)/2; probe(mid) {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	p2 := append(p[:len(p):len(p)], 120, 121, 122)
	for _, tc := range []struct {
		name  string
		avail int64
		want  int
	}{{"room for the request alone", lo, 0}, {"room", 1 << 40, len(p) - 1}} {
		restore := injectHostRAMAvailable(t, tc.avail)
		s := m.NewSession(0)
		rewindTurn(t, m, s, context.Background(), p, 2*w)
		if kept := s.cache.c.RewindBytes() > 0; kept != (tc.want > 0) {
			t.Errorf("%s: rows kept: %v", tc.name, kept)
		}
		g := rewindTurn(t, m, s, context.Background(), p2, 1)
		restore()
		if g.PrefillReused != tc.want {
			t.Errorf("%s: the next turn reused %d, want %d", tc.name, g.PrefillReused, tc.want)
		}
	}
	defer injectHostRAMAvailable(t, 1<<10)()
	if m.SessionRewind().Fits {
		t.Error("SessionRewind says the rows fit in 1 KiB")
	}
}

// TestKeepRewind_readOnlyTurnLeavesTheRow: a side request on the conversation does not move the row its next real turn goes back to.
func TestKeepRewind_readOnlyTurnLeavesTheRow(t *testing.T) {
	m, err := Load("../testdata/mistral-tiny-window", Options{Backend: "cpu", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	w := m.w.Arch.SlidingWindow
	s, p := m.NewSession(0), countUp(3*w)
	rewindTurn(t, m, s, context.Background(), p, 2*w)
	ask := append(append([]int{}, s.Tokens()...), countUp(2*w)...)
	rewindTurn(t, m, s, WithKVScope(context.Background(), KVScope{ReadOnly: true}), ask, w)
	if g := rewindTurn(t, m, s, context.Background(), append(p[:len(p):len(p)], 120, 121), 1); g.PrefillReused != len(p)-1 {
		t.Errorf("the next real turn reused %d, want %d", g.PrefillReused, len(p)-1)
	}
}
