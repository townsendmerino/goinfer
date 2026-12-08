package decoder

import (
	"encoding/binary"
	"fmt"
	"io"
	"slices"
	"testing"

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
}
