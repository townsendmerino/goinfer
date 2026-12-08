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
