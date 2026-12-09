package residency

import (
	"errors"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

type fakePrefetchResident struct {
	calls []struct {
		slot, layer int
		ids         []int32
	}
	err error
}

func (f *fakePrefetchResident) Forward([]float32, int) ([]float32, error)      { return nil, nil }
func (f *fakePrefetchResident) ForwardN([][]float32, int) ([][]float32, error) { return nil, nil }
func (f *fakePrefetchResident) UploadKV(int, int, []float32, []float32) error  { return nil }
func (f *fakePrefetchResident) TruncateTo(int)                                 {}
func (f *fakePrefetchResident) Reset()                                         {}
func (f *fakePrefetchResident) Close() error                                   { return nil }
func (f *fakePrefetchResident) PrefetchKVBlocks(slot, layer int, blockIDs []int32) error {
	f.calls = append(f.calls, struct {
		slot, layer int
		ids         []int32
	}{slot: slot, layer: layer, ids: blockIDs})
	return f.err
}

type fakeScout struct{ ids []int32 }

func (s fakeScout) ScoutBlocks(_, _ int) []int32 { return s.ids }

func TestHost_PrefetchLookahead(t *testing.T) {
	t.Parallel()
	slots := kvmgr.NewSlots(1)
	res := &fakePrefetchResident{}
	h := &Host{Resident: res, KV: &slots}

	pinned, err := h.PrefetchLookahead(0, 3, 2, fakeScout{ids: []int32{1, 2}})
	if err != nil {
		t.Fatalf("PrefetchLookahead: %v", err)
	}
	if len(res.calls) != 1 || res.calls[0].layer != 5 || len(res.calls[0].ids) != 2 {
		t.Fatalf("unexpected PrefetchKVBlocks calls: %+v", res.calls)
	}
	h.ReleasePrefetch(pinned)

	// Error path unpins and returns error.
	res.err = errors.New("busy")
	if _, err := h.PrefetchLookahead(0, 3, 2, fakeScout{ids: []int32{1}}); err == nil {
		t.Fatal("expected error from PrefetchLookahead")
	}
}

func TestPrefetchWindow_MultiLayerLifecycle(t *testing.T) {
	t.Parallel()
	slots := kvmgr.NewSlots(1)
	res := &fakePrefetchResident{}
	h := &Host{Resident: res, KV: &slots}

	// Simulate 4 layers with lookahead=1.
	w := NewPrefetchWindow(h, 0, 1, 4, fakeScout{ids: []int32{0, 2}})
	defer w.Close()

	for l := range 4 {
		if err := w.PrefetchNext(l); err != nil {
			t.Fatalf("layer %d PrefetchNext: %v", l, err)
		}
		w.FinishLayer(l)
	}
	// Layers 0, 1, 2 should prefetch targets 1, 2, 3; layer 3 is at the end so no prefetch.
	if len(res.calls) != 3 {
		t.Fatalf("got %d PrefetchKVBlocks calls, want 3: %+v", len(res.calls), res.calls)
	}
	for i, wantLayer := range []int{1, 2, 3} {
		if res.calls[i].layer != wantLayer {
			t.Fatalf("call %d target layer = %d, want %d", i, res.calls[i].layer, wantLayer)
		}
	}
	if len(w.inFlight) != 0 {
		t.Fatalf("expected all in-flight prefetches released, got %v", w.inFlight)
	}

	// Early-exit Close() releases any in-flight layers cleanly.
	w2 := NewPrefetchWindow(h, 0, 2, 6, fakeScout{ids: []int32{1}})
	if err := w2.PrefetchNext(0); err != nil {
		t.Fatalf("w2 PrefetchNext(0): %v", err)
	}
	if err := w2.PrefetchNext(1); err != nil {
		t.Fatalf("w2 PrefetchNext(1): %v", err)
	}
	w2.Close()
	if len(w2.inFlight) != 0 {
		t.Fatalf("Close left in-flight entries: %v", w2.inFlight)
	}
}
