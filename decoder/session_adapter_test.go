package decoder

import (
	"bytes"
	"context"
	"math"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/giwkv"
)

// TestSession_snapshotAdapterContinuation drives the adapter × snapshot cell through real
// generation: a session built under a real compute-time adapter is snapshotted, restored, and
// continued, and the K/V it ends with must equal a session that was never snapshotted. The
// bookkeeping tests in cachestate_test.go use stand-in runtimes and a weightless model; this one
// runs the adapter's deltas through the forward, so a restore that dropped the adapter, or reused a
// prefix built under another one, shows up in the cache.
//
// The cache, not the tokens: the synthetic model's weights are periodic, and greedy decoding picks
// the same token under every adapter, so tokens cannot tell the projections apart. The adapter
// targets v_proj, so the V rows differ by adapter at every position.
func TestSession_snapshotAdapterContinuation(t *testing.T) {
	base, writeAdapter := loraFixture(t)
	be, _ := NewBackend("")
	w, err := loadWeights(base, weightLoadOpts{needCanonical: true})
	if err != nil {
		t.Fatalf("loadWeights: %v", err)
	}
	m := &Model{w: w, be: be, eosIDs: w.Cfg.EOSIDs(), adapters: newAdapterRegistry()}
	defer m.Close()
	if err := m.LoadAdapter("a", writeAdapter(0)); err != nil {
		t.Fatalf("LoadAdapter a: %v", err)
	}
	if err := m.LoadAdapter("b", writeAdapter(3)); err != nil {
		t.Fatalf("LoadAdapter b: %v", err)
	}

	ctx := context.Background()
	greedy := SamplingParams{}
	const n = 10
	prompt := []int{1, 5, 3, 9, 2, 7}

	// kv flattens every layer's K and V up to the cache position.
	kv := func(s *Session) []float32 {
		c := s.cache
		var out []float32
		for l := 0; l < c.c.NumLayers; l++ {
			out = append(out, c.c.KeysBuf[l][:c.c.PosN*c.c.KVDim]...)
			out = append(out, c.c.ValsBuf[l][:c.c.PosN*c.c.KVDim]...)
		}
		return out
	}
	dist := func(x, y []float32) float64 {
		if len(x) != len(y) {
			return math.Inf(1)
		}
		d := 0.0
		for i := range x {
			d = math.Max(d, math.Abs(float64(x[i]-y[i])))
		}
		return d
	}
	// fresh runs prompt from a new session under adapter (or the base for ""), with no snapshot
	// anywhere: the reference every restored continuation is compared with.
	fresh := func(adapter string, prompt []int) []float32 {
		s := m.NewSession(0)
		if adapter != "" {
			if err := s.UseAdapter(adapter); err != nil {
				t.Fatal(err)
			}
		}
		gen(t, func() (<-chan int, *Generation) { return s.Generate(ctx, prompt, n, greedy) })
		return kv(s)
	}
	// same is within float noise: a fresh run prefills turn2 in one pass, while the snapshotted
	// session built its first turn by prefill plus decode steps, so the sums are ordered differently.
	const same, apart = 1e-4, 1e-2

	// The first turn, under a, then a snapshot of it.
	s := m.NewSession(0)
	if err := s.UseAdapter("a"); err != nil {
		t.Fatal(err)
	}
	gen(t, func() (<-chan int, *Generation) { return s.Generate(ctx, prompt, n, greedy) })
	seq := slices.Clone(s.Tokens())
	turn2 := append(slices.Clone(seq), 4, 11)
	blob := s.Snapshot("id")
	if blob == nil {
		t.Fatal("Snapshot refused a session under a compute-time adapter")
	}

	wantA, wantB, wantBase := fresh("a", turn2), fresh("b", turn2), fresh("", turn2)
	// Not vacuous: the three projections must leave caches far apart, or a wrong binding could pass.
	for _, p := range []struct {
		name string
		x, y []float32
	}{{"a/base", wantA, wantBase}, {"a/b", wantA, wantB}, {"b/base", wantB, wantBase}} {
		if d := dist(p.x, p.y); d < apart {
			t.Fatalf("%s caches differ by only %g; the test cannot tell the adapters apart", p.name, d)
		}
	}

	t.Run("restored without rebinding continues under the recorded adapter", func(t *testing.T) {
		r, err := m.LoadSession(blob, "id")
		if err != nil {
			t.Fatalf("LoadSession: %v", err)
		}
		gen(t, func() (<-chan int, *Generation) { return r.Generate(ctx, turn2, n, greedy) })
		if d := dist(kv(r), wantA); d > same {
			t.Errorf("K/V differs by %g from the reference (adapter a, never snapshotted)", d)
		}
	})
	t.Run("restored then bound to another adapter matches that adapter from cold", func(t *testing.T) {
		r, err := m.LoadSession(blob, "id")
		if err != nil {
			t.Fatalf("LoadSession: %v", err)
		}
		if err := r.UseAdapter("b"); err != nil {
			t.Fatal(err)
		}
		gen(t, func() (<-chan int, *Generation) { return r.Generate(ctx, turn2, n, greedy) })
		if d := dist(kv(r), wantB); d > same {
			t.Errorf("K/V differs by %g from the reference (adapter b from cold): the prefix built under a was reused", d)
		}
	})
	t.Run("restored then cleared to the base matches the base from cold", func(t *testing.T) {
		r, err := m.LoadSession(blob, "id")
		if err != nil {
			t.Fatalf("LoadSession: %v", err)
		}
		r.ClearAdapter()
		gen(t, func() (<-chan int, *Generation) { return r.Generate(ctx, turn2, n, greedy) })
		if d := dist(kv(r), wantBase); d > same {
			t.Errorf("K/V differs by %g from the reference (base from cold): the prefix built under a was reused", d)
		}
	})
}

// TestSession_snapshotAfterRebindRestoresCold: a session built under the base and then bound to b, with no turn run under b,
// restores bound to b and holding no rows, so its next turn, not rebound, equals a cold session's under b (as the same
// session's does in memory). A session whose bound and built adapters agree snapshots to the same bytes as before.
func TestSession_snapshotAfterRebindRestoresCold(t *testing.T) {
	base, writeAdapter := loraFixture(t)
	be, _ := NewBackend("")
	w, err := loadWeights(base, weightLoadOpts{needCanonical: true})
	if err != nil {
		t.Fatalf("loadWeights: %v", err)
	}
	m := &Model{w: w, be: be, eosIDs: w.Cfg.EOSIDs(), adapters: newAdapterRegistry()}
	defer m.Close()
	if err := m.LoadAdapter("b", writeAdapter(3)); err != nil {
		t.Fatalf("LoadAdapter b: %v", err)
	}
	ctx := context.Background()
	greedy := SamplingParams{}
	kv := func(s *Session) []float32 {
		c := s.cache
		var out []float32
		for l := 0; l < c.c.NumLayers; l++ {
			out = append(out, c.c.KeysBuf[l][:c.c.PosN*c.c.KVDim]...)
			out = append(out, c.c.ValsBuf[l][:c.c.PosN*c.c.KVDim]...)
		}
		return out
	}
	// boundEncoding is a snapshot that records the adapter bound now.
	boundEncoding := func(s *Session) []byte {
		name := ""
		if s.cache.lora != nil {
			name = s.cache.lora.name
		}
		return giwkv.Encode(&s.cache.c, "id", name, s.tokens, false)
	}
	prompt := []int{1, 5, 3, 9, 2, 7}

	for _, adapter := range []string{"", "b"} {
		s := m.NewSession(0)
		if adapter != "" {
			if err := s.UseAdapter(adapter); err != nil {
				t.Fatal(err)
			}
		}
		gen(t, func() (<-chan int, *Generation) { return s.Generate(ctx, prompt, 6, greedy) })
		if !bytes.Equal(s.Snapshot("id"), boundEncoding(s)) {
			t.Errorf("adapter %q: a session whose bound and built adapters agree snapshots differently", adapter)
		}
	}

	s := m.NewSession(0)
	gen(t, func() (<-chan int, *Generation) { return s.Generate(ctx, prompt, 6, greedy) })
	turn2 := append(slices.Clone(s.Tokens()), 4, 11)
	if err := s.UseAdapter("b"); err != nil { // bound, but no turn has run under it
		t.Fatal(err)
	}
	blob := s.Snapshot("id")
	if blob == nil {
		t.Fatal("Snapshot refused")
	}
	ref := m.NewSession(0)
	if err := ref.UseAdapter("b"); err != nil {
		t.Fatal(err)
	}
	wantIDs := gen(t, func() (<-chan int, *Generation) { return ref.Generate(ctx, turn2, 6, greedy) })
	r, err := m.LoadSession(blob, "id")
	if err != nil {
		t.Fatalf("LoadSession: %v", err)
	}
	if r.cache.lora == nil || r.cache.lora.name != "b" || len(r.Tokens()) != 0 {
		t.Fatalf("restored session: bound %v, %d tokens; want bound to b, holding none", r.cache.lora, len(r.Tokens()))
	}
	// Not rebound: the restored session's next turn runs under b, from cold.
	if gotIDs := gen(t, func() (<-chan int, *Generation) { return r.Generate(ctx, turn2, 6, greedy) }); !slices.Equal(gotIDs, wantIDs) {
		t.Errorf("restored session emitted %v, a cold session under b %v", gotIDs, wantIDs)
	}
	got, want := kv(r), kv(ref)
	d := math.Inf(1)
	if len(got) == len(want) {
		d = 0
		for i := range got {
			d = math.Max(d, math.Abs(float64(got[i]-want[i])))
		}
	}
	if d > 1e-4 {
		t.Errorf("the restored session's K/V differs by %g from adapter b from cold: the base-built prefix was reused under b", d)
	}
}
