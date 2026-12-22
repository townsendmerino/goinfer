package decoder

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/residency"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

func (f *snapFake) MarshalKVSnapshot(h ResidentKVSnapshot, w io.Writer) error {
	s := h.(*snapFakeSnap)
	var hdr [8]byte
	binary.LittleEndian.PutUint64(hdr[:], uint64(len(s.hist)))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	for _, v := range s.hist {
		binary.LittleEndian.PutUint64(hdr[:], v)
		if _, err := w.Write(hdr[:]); err != nil {
			return err
		}
	}
	return nil
}

func (f *snapFake) UnmarshalKVSnapshot(r io.Reader) (ResidentKVSnapshot, error) {
	var hdr [8]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	n := int(binary.LittleEndian.Uint64(hdr[:]))
	hist := make([]uint64, n)
	for i := range hist {
		if _, err := io.ReadFull(r, hdr[:]); err != nil {
			return nil, err
		}
		hist[i] = binary.LittleEndian.Uint64(hdr[:])
	}
	return &snapFakeSnap{f: f, rows: n, hist: hist}, nil
}

// TestKV7_optionKVDiskBytes_resident verifies that KVDiskBytes + KVDiskDir spill evicted host snapshots to disk
// and promote them back when a later request matches the evicted prefix.
func TestKV7_optionKVDiskBytes_resident(t *testing.T) {
	dir := t.TempDir()
	// Host budget holds 1 snapshot of 512 rows (512 KiB); disk holds up to 4 MiB.
	const hostBudget = 512 * 1024
	const diskBudget = 4 * 1024 * 1024
	be := &snapFakeBackend{}
	name := fmt.Sprintf("fake-snap-disk-%d", mc3FakeBackends.Add(1))
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be.Backend = cpu
		return be, nil
	})
	m, err := Load(tinyFixture(t), Options{
		Backend:     name,
		KVHostBytes: hostBudget,
		KVDiskBytes: diskBudget,
		KVDiskDir:   dir,
	})
	if err != nil {
		t.Fatalf("Load with snapshot fake: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if !m.ResidentActive() {
		t.Fatal("fixture is not resident-eligible")
	}
	testgate.SetForTest(t, &kvSnapMinPrompt, 256)
	testgate.SetForTest(t, &stderrKV, io.Discard)

	_, _, _, _, _, _, vocab := m.Dims()
	p1 := snapToks(512+30, 1, vocab)
	p2 := snapToks(512+30, 2, vocab)

	// 1. Cold prefill p1 -> snapshot 1 held in RAM.
	snapRun(t, m, "shared", p1)
	// 2. Cold prefill p2 -> evicts snapshot 1 to disk.
	snapRun(t, m, "shared", p2)

	stats, ok := m.KVSnapshotStats()
	if !ok || stats.Spilled == 0 || stats.DiskHeld == 0 {
		t.Fatalf("expected spilled snapshot on disk, got ok=%v stats=%+v", ok, stats)
	}

	// 3. Request p1 again (with a slightly extended tail) -> promotes snapshot 1 from disk and restores it.
	p1Next := append(slices.Clone(p1[:512]), snapToks(30, 3, vocab)...)
	_, gen := snapRun(t, m, "shared", p1Next)
	if gen.KVSnapRestored == 0 {
		t.Fatalf("expected KVSnapRestored > 0 after disk promotion, got %+v", gen)
	}
	stats, _ = m.KVSnapshotStats()
	if stats.DiskPromoted == 0 {
		t.Fatalf("expected DiskPromoted > 0, got %+v", stats)
	}

	// 4. Cold restart: close model and reload on the same KVDiskDir; first request for p1 must restore from disk.
	if err := m.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	m2, err := Load(tinyFixture(t), Options{
		Backend:     name,
		KVHostBytes: hostBudget,
		KVDiskBytes: diskBudget,
		KVDiskDir:   dir,
	})
	if err != nil {
		t.Fatalf("cold reload Load: %v", err)
	}
	t.Cleanup(func() { _ = m2.Close() })
	stats2, ok := m2.KVSnapshotStats()
	if !ok || stats2.DiskHeld == 0 {
		t.Fatalf("expected persisted disk snapshots after cold reload, got ok=%v stats=%+v", ok, stats2)
	}
	_, gen2 := snapRun(t, m2, "shared", p1Next)
	if gen2.KVSnapRestored == 0 {
		t.Fatalf("expected KVSnapRestored > 0 on first request after cold reload, got %+v", gen2)
	}
	stats2, _ = m2.KVSnapshotStats()
	if stats2.DiskPromoted == 0 {
		t.Fatalf("expected DiskPromoted > 0 after cold reload, got %+v", stats2)
	}
}

// TestKV7_optionKVDiskBytes_coldRestartWithoutRAMOverflow verifies that a single-session server
// whose snapshots never overflow KVHostBytes still persists live host snapshots on clean Close
// and restores them on the first matching request after reload.
func TestKV7_optionKVDiskBytes_coldRestartWithoutRAMOverflow(t *testing.T) {
	dir := t.TempDir()
	const hostBudget = 16 * 1024 * 1024 // roomy: no RAM eviction
	const diskBudget = 16 * 1024 * 1024
	be := &snapFakeBackend{}
	name := fmt.Sprintf("fake-snap-disk-flush-%d", mc3FakeBackends.Add(1))
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be.Backend = cpu
		return be, nil
	})
	m, err := Load(tinyFixture(t), Options{
		Backend:     name,
		KVHostBytes: hostBudget,
		KVDiskBytes: diskBudget,
		KVDiskDir:   dir,
	})
	if err != nil {
		t.Fatalf("Load #1: %v", err)
	}
	testgate.SetForTest(t, &kvSnapMinPrompt, 256)
	testgate.SetForTest(t, &stderrKV, io.Discard)

	_, _, _, _, _, _, vocab := m.Dims()
	p1 := snapToks(512+30, 11, vocab)
	snapRun(t, m, "shared", p1)
	st1, ok := m.KVSnapshotStats()
	if !ok || st1.Held == 0 || st1.Evicted != 0 || st1.DiskHeld != 0 {
		t.Fatalf("expected held RAM snapshot with 0 evictions and 0 disk entries before Close, got ok=%v stats=%+v", ok, st1)
	}
	if err := m.Close(); err != nil {
		t.Fatalf("Close #1: %v", err)
	}

	m2, err := Load(tinyFixture(t), Options{
		Backend:     name,
		KVHostBytes: hostBudget,
		KVDiskBytes: diskBudget,
		KVDiskDir:   dir,
	})
	if err != nil {
		t.Fatalf("Load #2: %v", err)
	}
	t.Cleanup(func() { _ = m2.Close() })
	st2, ok := m2.KVSnapshotStats()
	if !ok || st2.DiskHeld == 0 {
		t.Fatalf("expected flushed snapshot on cold reload, got ok=%v stats=%+v", ok, st2)
	}
	p1Next := append(slices.Clone(p1[:512]), snapToks(30, 12, vocab)...)
	_, gen2 := snapRun(t, m2, "shared", p1Next)
	if gen2.KVSnapRestored == 0 {
		t.Fatalf("expected KVSnapRestored > 0 on cold reload without RAM overflow, got %+v", gen2)
	}
	st2, _ = m2.KVSnapshotStats()
	if st2.DiskPromoted == 0 {
		t.Fatalf("expected DiskPromoted > 0 on cold reload, got %+v", st2)
	}
}

type prefetchRecorderResident struct {
	calls []struct {
		slot, layer int
		ids         []int32
	}
}

func (f *prefetchRecorderResident) Forward([]float32, int) ([]float32, error)      { return nil, nil }
func (f *prefetchRecorderResident) ForwardN([][]float32, int) ([][]float32, error) { return nil, nil }
func (f *prefetchRecorderResident) UploadKV(int, int, []float32, []float32) error  { return nil }
func (f *prefetchRecorderResident) TruncateTo(int)                                 {}
func (f *prefetchRecorderResident) Reset()                                         {}
func (f *prefetchRecorderResident) Close() error                                   { return nil }
func (f *prefetchRecorderResident) PrefetchKVBlocks(slot, layer int, blockIDs []int32) error {
	f.calls = append(f.calls, struct {
		slot, layer int
		ids         []int32
	}{slot: slot, layer: layer, ids: slices.Clone(blockIDs)})
	return nil
}

// TestSparseScouts_PrefetchWindowEndToEnd verifies that both NSABlockScout (from AttendNSARows)
// and SeerBlockScout (from AttendSeerSparse) drive residency.PrefetchWindow across a multi-layer
// pass and deliver the expected sparse block IDs to resident.KVPrefetcher.
func TestSparseScouts_PrefetchWindowEndToEnd(t *testing.T) {
	t.Parallel()

	t.Run("nsa", func(t *testing.T) {
		const (
			numLayers   = 3
			nH, nKV, hd = 2, 1, 4
			bs          = 4
			blockCounts = 2
			windowSize  = 4
			pos         = 15 // 4 blocks: 0, 1, 2, 3
		)
		scale := 1.0 / math.Sqrt(float64(hd))
		q := make([]float32, nH*hd)
		for h := range nH {
			q[h*hd] = 1.0
		}
		gates := make([]float32, nH*3) // equal sigmoid(0)=0.5 weights
		keys := make([]float32, (pos+1)*nKV*hd)
		vals := make([]float32, (pos+1)*nKV*hd)
		for p := 0; p <= pos; p++ {
			if p/bs == 1 {
				keys[p*hd] = 6.0 // block 1 strongly aligned
			} else {
				keys[p*hd] = -1.0
			}
			vals[p*hd] = 1.0
		}
		ctx := make([]float32, nH*hd)
		scout := cpuengine.NewNSABlockScout(numLayers)

		slots := kvmgr.NewSlots(1)
		res := &prefetchRecorderResident{}
		h := &residency.Host{Resident: res, KV: &slots}
		win := residency.NewPrefetchWindow(h, 0, 1, numLayers, scout)
		defer win.Close()

		for l := range numLayers {
			cpuengine.AttendNSARows(nH, nKV, hd, bs, blockCounts, windowSize, scale, pos, q, gates, keys, vals, nKV*hd, ctx, l, scout)
			if err := win.PrefetchNext(l); err != nil {
				t.Fatalf("layer %d PrefetchNext: %v", l, err)
			}
			win.FinishLayer(l)
		}
		if len(res.calls) != numLayers-1 {
			t.Fatalf("got %d PrefetchKVBlocks calls, want %d", len(res.calls), numLayers-1)
		}
		for i, c := range res.calls {
			if c.layer != i+1 || len(c.ids) == 0 || !slices.Contains(c.ids, int32(1)) {
				t.Fatalf("call %d = %+v, expected target layer %d containing block 1", i, c, i+1)
			}
		}
	})

	t.Run("seer", func(t *testing.T) {
		const (
			numLayers = 3
			seqLen    = 16 // 4 blocks of 4
		)
		cfg := cpuengine.SeerGateConfig{
			BlockSize:      4,
			HeadDim:        4,
			GateHiddenDim:  4,
			NumQHeads:      2,
			NumKHeads:      1,
			TopK:           2,
			LastBlockDense: true,
		}
		scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))
		q := make([]float32, seqLen*cfg.NumQHeads*cfg.HeadDim)
		k := make([]float32, seqLen*cfg.NumKHeads*cfg.HeadDim)
		v := make([]float32, seqLen*cfg.NumKHeads*cfg.HeadDim)
		for p := range seqLen {
			for h := range cfg.NumQHeads {
				q[(p*cfg.NumQHeads+h)*cfg.HeadDim] = 1.0
			}
			if p/cfg.BlockSize == 1 {
				k[p*cfg.HeadDim] = 8.0
			} else {
				k[p*cfg.HeadDim] = -2.0
			}
			v[p*cfg.HeadDim] = 1.0
		}
		wK := make([]float32, cfg.NumQHeads*3*cfg.HeadDim*cfg.GateHiddenDim)
		for h := range cfg.NumQHeads {
			for d := range cfg.HeadDim {
				wK[h*(3*cfg.HeadDim*cfg.GateHiddenDim)+(2*cfg.HeadDim+d)*cfg.GateHiddenDim+d] = 1.0
			}
		}
		w := cpuengine.SeerGateWeights{MaskLinearK: wK, KLinearHeads: cfg.NumQHeads}
		out := make([]float32, seqLen*cfg.NumQHeads*cfg.HeadDim)
		scout := cpuengine.NewSeerBlockScout(numLayers)

		slots := kvmgr.NewSlots(1)
		res := &prefetchRecorderResident{}
		h := &residency.Host{Resident: res, KV: &slots}
		win := residency.NewPrefetchWindow(h, 0, 1, numLayers, scout)
		defer win.Close()

		for l := range numLayers {
			cpuengine.AttendSeerSparse(cfg, w, q, k, v, seqLen, scale, out, l, scout)
			if err := win.PrefetchNext(l); err != nil {
				t.Fatalf("layer %d PrefetchNext: %v", l, err)
			}
			win.FinishLayer(l)
		}
		if len(res.calls) != numLayers-1 {
			t.Fatalf("got %d PrefetchKVBlocks calls, want %d", len(res.calls), numLayers-1)
		}
		for i, c := range res.calls {
			if c.layer != i+1 || !slices.Equal(c.ids, []int32{1, 3}) {
				t.Fatalf("call %d = %+v, want target layer %d with blocks [1 3]", i, c, i+1)
			}
		}
	})
}
