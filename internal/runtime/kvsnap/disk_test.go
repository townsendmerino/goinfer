package kvsnap

import (
	"encoding/binary"
	"io"
	"testing"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

type testDiskSnap struct {
	rows     int
	bytes    int64
	payload  []byte
	released bool
}

func (s *testDiskSnap) Rows() int           { return s.rows }
func (s *testDiskSnap) Bytes() int64        { return s.bytes }
func (s *testDiskSnap) Serves(end int) bool { return !s.released && end > 0 && end <= s.rows }
func (s *testDiskSnap) Release()            { s.released = true }

type testCodec struct{}

func (testCodec) Marshal(snap resident.KVSnapshot, w io.Writer) error {
	s := snap.(*testDiskSnap)
	var hdr [16]byte
	binary.LittleEndian.PutUint64(hdr[0:8], uint64(s.rows))
	binary.LittleEndian.PutUint64(hdr[8:16], uint64(s.bytes))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	_, err := w.Write(s.payload)
	return err
}

func (testCodec) Unmarshal(r io.Reader) (resident.KVSnapshot, error) {
	var hdr [16]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	payload, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	return &testDiskSnap{
		rows:    int(binary.LittleEndian.Uint64(hdr[0:8])),
		bytes:   int64(binary.LittleEndian.Uint64(hdr[8:16])),
		payload: payload,
	}, nil
}

func seqTokens(start, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = start + i
	}
	return out
}

func TestKVSnapDisk_spillAndPromote(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	st := NewStore(100)
	if err := st.ConfigureDisk(dir, 500, testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk: %v", err)
	}
	defer st.ReleaseAll()

	root := kvmgr.Root{Model: "m1"}
	p1 := seqTokens(100, kvmgr.BlockRows*2+1)
	p2 := seqTokens(200, kvmgr.BlockRows*2+1)

	e1 := &Entry{
		Root:    root,
		IDs:     p1[:kvmgr.BlockRows*2],
		Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 2),
		Handle:  &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 60, payload: []byte("snap-1-payload")},
	}
	st.Add(e1, nil, 0, 0)

	// Reserve 60 bytes for e2 -> evicts e1 from RAM to disk.
	if !st.Reserve(60, true) {
		t.Fatal("Reserve(60, true) failed")
	}
	e2 := &Entry{
		Root:    root,
		IDs:     p2[:kvmgr.BlockRows*2],
		Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 2),
		Handle:  &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 60, payload: []byte("snap-2-payload")},
	}
	st.Add(e2, nil, 0, 60)

	stats := st.Stats()
	if stats.Spilled != 1 || stats.DiskHeld != 1 || stats.Held != 1 {
		t.Fatalf("unexpected stats after spill: %+v", stats)
	}

	// SelectRestore for p1 should promote e1 back from disk into RAM (evicting e2 to disk).
	got, q := st.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false)
	if got == nil || q != kvmgr.BlockRows*2 {
		t.Fatalf("SelectRestore(p1) = (%v, %d), want non-nil and %d", got, q, kvmgr.BlockRows*2)
	}
	if string(got.Handle.(*testDiskSnap).payload) != "snap-1-payload" {
		t.Fatalf("promoted payload mismatch: %q", got.Handle.(*testDiskSnap).payload)
	}

	stats = st.Stats()
	if stats.DiskPromoted != 1 || stats.Spilled != 2 || stats.DiskHeld != 1 {
		t.Fatalf("unexpected stats after promote: %+v", stats)
	}
}

func TestKVSnapDisk_evictsOldestAtDiskCap(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	st := NewStore(60)
	// Disk budget (65) admits 60-byte host entry; file size is 8 + 16 + 14 = 38 bytes, so only 1 spilled file fits.
	if err := st.ConfigureDisk(dir, 65, testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk: %v", err)
	}
	defer st.ReleaseAll()

	root := kvmgr.Root{Model: "m1"}
	for i := range 3 {
		p := seqTokens(1000*(i+1), kvmgr.BlockRows+1)
		if !st.Reserve(60, true) {
			t.Fatalf("Reserve iter %d failed", i)
		}
		st.Add(&Entry{
			Root:   root,
			IDs:    p[:kvmgr.BlockRows],
			Handle: &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("0123456789abcd")},
		}, nil, 0, 60)
	}

	stats := st.Stats()
	if stats.Spilled != 2 || stats.DiskEvicted != 1 || stats.DiskHeld != 1 {
		t.Fatalf("unexpected disk eviction stats: %+v", stats)
	}
}
