package kvsnap

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

type testDiskSnap struct {
	rows     int
	bytes    int64
	payload  []byte
	released atomic.Bool
}

func (s *testDiskSnap) Rows() int           { return s.rows }
func (s *testDiskSnap) Bytes() int64        { return s.bytes }
func (s *testDiskSnap) Serves(end int) bool { return !s.released.Load() && end > 0 && end <= s.rows }
func (s *testDiskSnap) Release()            { s.released.Store(true) }

type testCodec struct {
	marshalCalls   atomic.Int64
	unmarshalCalls atomic.Int64
	marshalGate    chan struct{} // when non-nil, Marshal blocks until closed or sent
}

func (c *testCodec) Marshal(snap resident.KVSnapshot, w io.Writer) error {
	c.marshalCalls.Add(1)
	if c.marshalGate != nil {
		<-c.marshalGate
	}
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

func (c *testCodec) Unmarshal(r io.Reader) (resident.KVSnapshot, error) {
	c.unmarshalCalls.Add(1)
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

func shardDirFor(base, fp string) string {
	h := diskFingerprintHash(fp)
	return filepath.Join(base, hex.EncodeToString(h[:8]))
}

func listKVSnapFiles(t *testing.T, dir string) []string {
	t.Helper()
	ents, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", dir, err)
	}
	var out []string
	for _, ent := range ents {
		if !ent.IsDir() && strings.HasSuffix(ent.Name(), ".kvsnap") {
			out = append(out, filepath.Join(dir, ent.Name()))
		}
	}
	return out
}

func TestKVSnapDisk_spillAndPromote(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	codec := &testCodec{}
	st := NewStore(100)
	if err := st.ConfigureDisk(dir, 64<<10, "model-1", codec); err != nil {
		t.Fatalf("ConfigureDisk: %v", err)
	}
	defer st.Close()

	root := kvmgr.Root{Model: "m1", Precision: "f16"}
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
	st.FlushDisk()

	stats := st.Stats()
	if stats.Spilled != 1 || stats.DiskHeld != 1 || stats.Held != 1 {
		t.Fatalf("unexpected stats after spill: %+v", stats)
	}

	// Verify 4096-byte page alignment of the spilled file on disk.
	files := listKVSnapFiles(t, shardDirFor(dir, "model-1"))
	if len(files) != 1 {
		t.Fatalf("expected 1 .kvsnap file in shard dir, got %d", len(files))
	}
	hdr, _, _, err := readDiskHeaderAndMeta(files[0], diskFingerprintHash("model-1"))
	if err != nil {
		t.Fatalf("readDiskHeaderAndMeta: %v", err)
	}
	if hdr.MetaOffset%diskPageAlign != 0 || hdr.PayloadOffset%diskPageAlign != 0 {
		t.Fatalf("sections not 4096-aligned: metaOff=%d payloadOff=%d", hdr.MetaOffset, hdr.PayloadOffset)
	}

	// SelectRestore for p1 promotes e1 non-destructively from disk into RAM (evicting e2 to disk).
	got, q := st.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false)
	if got == nil || q != kvmgr.BlockRows*2 {
		t.Fatalf("SelectRestore(p1) = (%v, %d), want non-nil and %d", got, q, kvmgr.BlockRows*2)
	}
	if string(got.Handle.(*testDiskSnap).payload) != "snap-1-payload" {
		t.Fatalf("promoted payload mismatch: %q", got.Handle.(*testDiskSnap).payload)
	}
	st.FlushDisk()

	stats = st.Stats()
	if stats.DiskPromoted != 1 || stats.Spilled != 2 || stats.DiskHeld != 2 {
		t.Fatalf("unexpected stats after non-destructive promote: %+v", stats)
	}
}

func TestKVSnapDisk_coldRestartRoundTripAndNonDestructivePromote(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	const fp = "llama-8b-q4k@metal|f16"
	root := kvmgr.Root{Model: "llama/32x4096/128256@metal", Namespace: "tenant-a", Precision: "f16"}
	p1 := seqTokens(1000, kvmgr.BlockRows*2+1)
	p2 := seqTokens(2000, kvmgr.BlockRows*2+1)
	wantPayload := bytes.Repeat([]byte{0xA5, 0x3C, 0x7E, 0x11}, 1024)

	// Session 1: spill p1 to disk and close cleanly.
	codec1 := &testCodec{}
	st1 := NewStore(100)
	if err := st1.ConfigureDisk(dir, 1<<20, fp, codec1); err != nil {
		t.Fatalf("ConfigureDisk #1: %v", err)
	}
	st1.Add(&Entry{
		Root:     root,
		IDs:      p1[:kvmgr.BlockRows*2],
		Classes:  kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 2),
		Preamble: true,
		Handle:   &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 60, payload: wantPayload},
	}, nil, 0, 0)
	if !st1.Reserve(60, true) {
		t.Fatal("Reserve failed")
	}
	st1.Add(&Entry{
		Root:    root,
		IDs:     p2[:kvmgr.BlockRows*2],
		Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 2),
		Handle:  &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 60, payload: []byte("other")},
	}, nil, 0, 60)
	st1.Close()

	// Session 2: cold boot on same dir must index header with 0 payload unmarshals, then promote bit-exact payload.
	codec2 := &testCodec{}
	st2 := NewStore(100)
	if err := st2.ConfigureDisk(dir, 1<<20, fp, codec2); err != nil {
		t.Fatalf("ConfigureDisk #2: %v", err)
	}
	if codec2.unmarshalCalls.Load() != 0 {
		t.Fatalf("boot scan invoked Unmarshal %d times, want 0", codec2.unmarshalCalls.Load())
	}
	st2Stats := st2.Stats()
	if st2Stats.DiskHeld != 1 || st2Stats.Held != 0 || st2Stats.DiskUsed == 0 {
		t.Fatalf("unexpected stats after cold boot scan: %+v", st2Stats)
	}
	got, q := st2.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false)
	if got == nil || q != kvmgr.BlockRows*2 || !got.Preamble {
		t.Fatalf("cold restart SelectRestore = (%v, %d), want non-nil preamble %d rows", got, q, kvmgr.BlockRows*2)
	}
	if !bytes.Equal(got.Handle.(*testDiskSnap).payload, wantPayload) {
		t.Fatal("cold restart promoted payload is not bit-exact")
	}
	if codec2.unmarshalCalls.Load() != 1 {
		t.Fatalf("expected 1 Unmarshal on promote, got %d", codec2.unmarshalCalls.Load())
	}
	st2.Close()

	// Session 3: because session 2's promotion was non-destructive, p1 is STILL present and promotable.
	codec3 := &testCodec{}
	st3 := NewStore(100)
	if err := st3.ConfigureDisk(dir, 1<<20, fp, codec3); err != nil {
		t.Fatalf("ConfigureDisk #3: %v", err)
	}
	defer st3.Close()
	if st3.Stats().DiskHeld != 1 {
		t.Fatalf("expected non-destructive entry to survive second restart, stats=%+v", st3.Stats())
	}
	got3, q3 := st3.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false)
	if got3 == nil || q3 != kvmgr.BlockRows*2 || !bytes.Equal(got3.Handle.(*testDiskSnap).payload, wantPayload) {
		t.Fatalf("second cold restart promote failed: got=%v q=%d", got3, q3)
	}
}

func TestKVSnapDisk_corruptionSelfHealingHeaderAndPayload(t *testing.T) {
	t.Parallel()
	const fp = "corrupt-test-fp"
	root := kvmgr.Root{Model: "m1", Precision: "f16"}
	p1 := seqTokens(100, kvmgr.BlockRows+1)
	p2 := seqTokens(500, kvmgr.BlockRows+1)

	spillOne := func(t *testing.T, dir string) string {
		t.Helper()
		st := NewStore(60)
		if err := st.ConfigureDisk(dir, 1<<20, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		st.Add(&Entry{
			Root:    root,
			IDs:     p1[:kvmgr.BlockRows],
			Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("healthy-payload-bytes")},
		}, nil, 0, 0)
		if !st.Reserve(60, true) {
			t.Fatal("Reserve failed")
		}
		st.Add(&Entry{
			Root:   root,
			IDs:    p2[:kvmgr.BlockRows],
			Handle: &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("evictor")},
		}, nil, 0, 60)
		st.Close()
		files := listKVSnapFiles(t, shardDirFor(dir, fp))
		if len(files) != 1 {
			t.Fatalf("expected 1 spilled file, got %d", len(files))
		}
		return files[0]
	}

	t.Run("header_bit_flip_swept_on_boot", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		path := spillOne(t, dir)
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("ReadFile: %v", err)
		}
		raw[20] ^= 0x01 // flip 1 bit inside fixed header
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}

		st := NewStore(100)
		if err := st.ConfigureDisk(dir, 1<<20, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk after header corruption: %v", err)
		}
		defer st.Close()
		if stats := st.Stats(); stats.DiskHeld != 0 || stats.DiskUsed != 0 {
			t.Fatalf("corrupt header entry was not rejected: %+v", stats)
		}
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("corrupt header file was not auto-removed (stat err=%v)", err)
		}
	})

	t.Run("metadata_bit_flip_swept_on_boot", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		path := spillOne(t, dir)
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("ReadFile: %v", err)
		}
		raw[diskPageAlign+4] ^= 0x80 // flip 1 bit inside metadata section
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}

		st := NewStore(100)
		if err := st.ConfigureDisk(dir, 1<<20, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk after metadata corruption: %v", err)
		}
		defer st.Close()
		if stats := st.Stats(); stats.DiskHeld != 0 || stats.DiskUsed != 0 {
			t.Fatalf("corrupt metadata entry was not rejected: %+v", stats)
		}
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("corrupt metadata file was not auto-removed (stat err=%v)", err)
		}
	})

	t.Run("truncated_payload_self_healed", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		path := spillOne(t, dir)
		codec := &testCodec{}
		st := NewStore(100)
		if err := st.ConfigureDisk(dir, 1<<20, fp, codec); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		defer st.Close()
		fi, err := os.Stat(path)
		if err != nil {
			t.Fatalf("Stat: %v", err)
		}
		if err := os.Truncate(path, fi.Size()-5); err != nil {
			t.Fatalf("Truncate: %v", err)
		}
		if got, q := st.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false); got != nil || q != 0 {
			t.Fatalf("truncated payload promoted: got=%v q=%d", got, q)
		}
		if codec.unmarshalCalls.Load() != 0 {
			t.Fatalf("codec.Unmarshal called %d times on truncated payload, want 0", codec.unmarshalCalls.Load())
		}
		if stats := st.Stats(); stats.DiskHeld != 0 || stats.DiskUsed != 0 {
			t.Fatalf("truncated file not self-healed: %+v", stats)
		}
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("truncated file was not auto-removed (stat err=%v)", err)
		}
	})

	t.Run("payload_bit_flip_rejected_before_unmarshal_and_self_healed", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		path := spillOne(t, dir)
		hdr, _, _, err := readDiskHeaderAndMeta(path, diskFingerprintHash(fp))
		if err != nil {
			t.Fatalf("readDiskHeaderAndMeta: %v", err)
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("ReadFile: %v", err)
		}
		raw[hdr.PayloadOffset+8] ^= 0xFF // flip 1 byte in payload section
		if err := os.WriteFile(path, raw, 0o600); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}

		// Boot scan reads header/metadata ONLY, so it indexes the entry without reading payload.
		codec := &testCodec{}
		st := NewStore(100)
		if err := st.ConfigureDisk(dir, 1<<20, fp, codec); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		defer st.Close()
		if st.Stats().DiskHeld != 1 {
			t.Fatalf("expected boot scan to index header without reading payload, stats=%+v", st.Stats())
		}

		// Promote must catch payload SHA-256 mismatch BEFORE calling Unmarshal, auto-remove file, and zero DiskUsed.
		got, q := st.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false)
		if got != nil || q != 0 {
			t.Fatalf("corrupt payload promoted: got=%v q=%d", got, q)
		}
		if codec.unmarshalCalls.Load() != 0 {
			t.Fatalf("codec.Unmarshal was called %d times on corrupt payload, want 0", codec.unmarshalCalls.Load())
		}
		if stats := st.Stats(); stats.DiskHeld != 0 || stats.DiskUsed != 0 || stats.Declined["disk"] != 1 {
			t.Fatalf("corrupt payload not self-healed cleanly: %+v", stats)
		}
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("corrupt payload file was not auto-removed (stat err=%v)", err)
		}
	})
}

func TestKVSnapDisk_fingerprintAndClassMapIsolation(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	const fpA = "model-A|q4k|f16"
	const fpB = "model-B|q8_0|f16"
	rootA := kvmgr.Root{Model: "mA", Precision: "f16"}
	p1 := seqTokens(100, kvmgr.BlockRows*2+1)
	p2 := seqTokens(500, kvmgr.BlockRows*2+1)

	// Model A spills a ClassExact snapshot.
	stA := NewStore(60)
	if err := stA.ConfigureDisk(dir, 1<<20, fpA, &testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk A: %v", err)
	}
	stA.Add(&Entry{
		Root:    rootA,
		IDs:     p1[:kvmgr.BlockRows*2],
		Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 2), // ClassExact
		Handle:  &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 60, payload: []byte("model-A-data")},
	}, nil, 0, 0)
	if !stA.Reserve(60, true) {
		t.Fatal("Reserve A failed")
	}
	stA.Add(&Entry{
		Root:   rootA,
		IDs:    p2[:kvmgr.BlockRows*2],
		Handle: &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 60, payload: []byte("evictor")},
	}, nil, 0, 60)
	stA.Close()

	filesA := listKVSnapFiles(t, shardDirFor(dir, fpA))
	if len(filesA) != 1 {
		t.Fatalf("expected 1 file in shard A, got %d", len(filesA))
	}

	// Model B opens the same base dir: must see 0 entries and must NOT wipe shard A.
	stB := NewStore(100)
	if err := stB.ConfigureDisk(dir, 1<<20, fpB, &testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk B: %v", err)
	}
	if stB.Stats().DiskHeld != 0 {
		t.Fatalf("model B indexed model A's entries: %+v", stB.Stats())
	}
	if got, _ := stB.SelectRestore(rootA, p1, 0, 0, kvmgr.ClassMap{}, false); got != nil {
		t.Fatal("model B restored model A's snapshot")
	}
	// Plant model A's snapshot file directly into model B's shard dir and reopen B: must still be ignored (and not wiped).
	rawA, err := os.ReadFile(filesA[0])
	if err != nil {
		t.Fatalf("ReadFile A: %v", err)
	}
	planted := filepath.Join(shardDirFor(dir, fpB), filepath.Base(filesA[0]))
	if err := os.WriteFile(planted, rawA, 0o600); err != nil {
		t.Fatalf("WriteFile planted: %v", err)
	}
	stB.Close()

	stB2 := NewStore(100)
	if err := stB2.ConfigureDisk(dir, 1<<20, fpB, &testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk B2: %v", err)
	}
	defer stB2.Close()
	if stB2.Stats().DiskHeld != 0 {
		t.Fatalf("model B2 accepted planted foreign-fingerprint file: %+v", stB2.Stats())
	}
	if _, err := os.Stat(planted); err != nil {
		t.Fatalf("model B2 deleted foreign-fingerprint file: %v", err)
	}
	if len(listKVSnapFiles(t, shardDirFor(dir, fpA))) != 1 {
		t.Fatal("model B wiped model A's shard dir")
	}

	// Model A reopens and requests with a DIFFERENT ClassMap (ClassFast) -> must refuse promotion.
	stA2 := NewStore(100)
	if err := stA2.ConfigureDisk(dir, 1<<20, fpA, &testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk A2: %v", err)
	}
	defer stA2.Close()
	fastCM := kvmgr.ClassMap{Floor: 16, MinRows: 16}
	if got, _ := stA2.SelectRestore(rootA, p1, 0, 0, fastCM, false); got != nil {
		t.Fatal("promoted ClassExact snapshot for ClassFast request")
	}
	// Exact ClassMap still succeeds.
	if got, q := stA2.SelectRestore(rootA, p1, 0, 0, kvmgr.ClassMap{}, false); got == nil || q != kvmgr.BlockRows*2 {
		t.Fatalf("expected matching ClassMap promote to succeed, got=(%v, %d)", got, q)
	}

	// PurgeDisk on B must not touch A's shard.
	stB2.PurgeDisk()
	if len(listKVSnapFiles(t, shardDirFor(dir, fpA))) != 1 {
		t.Fatal("PurgeDisk on model B removed files from model A's shard")
	}
	stA2.PurgeDisk()
	if stats := stA2.Stats(); stats.DiskHeld != 0 || stats.DiskUsed != 0 {
		t.Fatalf("PurgeDisk on model A left stats=%+v", stats)
	}
	if len(listKVSnapFiles(t, shardDirFor(dir, fpA))) != 0 {
		t.Fatal("PurgeDisk on model A left files on disk")
	}
}

func TestKVSnapDisk_evictsOldestAtDiskCapAndAcrossRestart(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	const fp = "lru-cap-fp"
	root := kvmgr.Root{Model: "m1", Precision: "f16"}

	// First measure exact file size of one entry by spilling 1 into a roomy store.
	probe := NewStore(60)
	if err := probe.ConfigureDisk(dir, 1<<20, fp, &testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk probe: %v", err)
	}
	p0 := seqTokens(1000, kvmgr.BlockRows+1)
	p1 := seqTokens(2000, kvmgr.BlockRows+1)
	p2 := seqTokens(3000, kvmgr.BlockRows+1)
	p3 := seqTokens(4000, kvmgr.BlockRows+1)
	for i, p := range [][]int{p0, p1, p2, p3} {
		if !probe.Reserve(60, true) {
			t.Fatalf("Reserve %d failed", i)
		}
		probe.Add(&Entry{
			Root:    root,
			IDs:     p[:kvmgr.BlockRows],
			Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("0123456789abcd")},
		}, nil, 0, 60)
		probe.FlushDisk()
	}
	// p0, p1, p2 are now spilled to disk (3 files); p3 is in RAM.
	stats := probe.Stats()
	if stats.DiskHeld != 3 {
		t.Fatalf("expected 3 spilled entries, got %+v", stats)
	}
	oneFile := stats.DiskUsed / 3

	// Touch p0 via non-destructive promote (with a slightly later mtime) so p0 becomes MRU and p1 is LRU.
	time.Sleep(15 * time.Millisecond)
	if got, _ := probe.SelectRestore(root, p0, 0, 0, kvmgr.ClassMap{}, false); got == nil {
		t.Fatal("failed to promote p0")
	}
	probe.Close() // p0, p1, p2, p3 are now all on disk; p0 and p3 are newest, p1 is oldest.

	// Plant stale temp files (both legacy top-level and shard-level .tmp.*) and verify startup sweeps them.
	legacySnap := filepath.Join(dir, "snap-1.kvsnap")
	legacyTmp := filepath.Join(dir, "snap-2.kvsnap.tmp")
	shardDir := shardDirFor(dir, fp)
	ownTmp := filepath.Join(shardDir, fmt.Sprintf(".deadbeef.tmp.%d.99", os.Getpid()))
	oldOtherTmp := filepath.Join(shardDir, ".deadbeef.tmp.999999.1")
	for _, f := range []string{legacySnap, legacyTmp, ownTmp, oldOtherTmp} {
		if err := os.WriteFile(f, []byte("junk"), 0o600); err != nil {
			t.Fatalf("WriteFile(%s): %v", f, err)
		}
	}
	staleTime := time.Now().Add(-10 * time.Minute)
	if err := os.Chtimes(oldOtherTmp, staleTime, staleTime); err != nil {
		t.Fatalf("Chtimes: %v", err)
	}

	// Reopen with tight disk budget fitting exactly 2 files: must evict oldest entries on boot and keep p0 & p3.
	tightBudget := oneFile*2 + 64
	reopened := NewStore(60)
	if err := reopened.ConfigureDisk(dir, tightBudget, fp, &testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk tight: %v", err)
	}
	defer reopened.Close()

	for _, f := range []string{legacySnap, legacyTmp, ownTmp, oldOtherTmp} {
		if _, err := os.Stat(f); !os.IsNotExist(err) {
			t.Fatalf("stale/legacy file %s was not swept on startup (err=%v)", f, err)
		}
	}
	rstats := reopened.Stats()
	if rstats.DiskHeld != 2 || rstats.DiskUsed > tightBudget {
		t.Fatalf("tight restart budget not enforced: stats=%+v budget=%d", rstats, tightBudget)
	}
	if got, _ := reopened.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false); got != nil {
		t.Fatal("oldest LRU entry p1 survived tight disk cap across restart")
	}
	if got, _ := reopened.SelectRestore(root, p0, 0, 0, kvmgr.ClassMap{}, false); got == nil {
		t.Fatal("recently promoted entry p0 was evicted across restart")
	}
}

func TestKVSnapDisk_asyncWriterConcurrencyAndBackpressure(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	const fp = "race-and-backpressure-fp"
	root := kvmgr.Root{Model: "m1", Precision: "f16"}

	t.Run("backpressure_drops_without_stalling", func(t *testing.T) {
		t.Parallel()
		gate := make(chan struct{})
		codec := &testCodec{marshalGate: gate}
		st := NewStore(60)
		if err := st.ConfigureDisk(dir, 4<<20, fp+"-bp", codec); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}

		// Evict 12 entries while the background writer is blocked on the first job:
		// 1 active + 4 queued fit; the rest must drop immediately with disk_busy rather than deadlocking.
		done := make(chan struct{})
		go func() {
			for i := range 13 {
				p := seqTokens(10000+i*256, kvmgr.BlockRows+1)
				if !st.Reserve(60, true) {
					t.Errorf("Reserve %d failed", i)
					return
				}
				st.Add(&Entry{
					Root:    root,
					IDs:     p[:kvmgr.BlockRows],
					Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
					Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("bp-payload")},
				}, nil, 0, 60)
			}
			close(done)
		}()

		select {
		case <-done:
		case <-time.After(3 * time.Second):
			close(gate)
			t.Fatal("Reserve/Add stalled while background disk writer was blocked")
		}
		if busy := st.Stats().Declined["disk_busy"]; busy == 0 {
			close(gate)
			t.Fatalf("expected disk_busy backpressure drops > 0, got stats=%+v", st.Stats())
		}
		close(gate)
		st.Close()
	})

	t.Run("concurrent_promote_while_in_flight_under_race", func(t *testing.T) {
		t.Parallel()
		gate := make(chan struct{})
		codec := &testCodec{marshalGate: gate}
		st := NewStore(60)
		if err := st.ConfigureDisk(dir, 4<<20, fp+"-inflight", codec); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		defer st.Close()

		p1 := seqTokens(100, kvmgr.BlockRows+1)
		p2 := seqTokens(500, kvmgr.BlockRows+1)
		st.Add(&Entry{
			Root:    root,
			IDs:     p1[:kvmgr.BlockRows],
			Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("in-flight-payload")},
		}, nil, 0, 0)
		if !st.Reserve(60, true) {
			t.Fatal("Reserve failed")
		}
		st.Add(&Entry{
			Root:    root,
			IDs:     p2[:kvmgr.BlockRows],
			Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("second")},
		}, nil, 0, 60)

		// Launch concurrent readers trying to promote p1 while its write is still blocked in the background writer.
		var wg sync.WaitGroup
		var promoted atomic.Int64
		for range 4 {
			wg.Go(func() {
				if e, q := st.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false); e != nil && q == kvmgr.BlockRows {
					promoted.Add(1)
				}
			})
		}
		time.Sleep(10 * time.Millisecond)
		close(gate) // unblock the writer
		wg.Wait()

		if promoted.Load() == 0 {
			t.Fatal("no concurrent reader promoted in-flight snapshot")
		}
	})

	t.Run("concurrent_spill_promote_stats_stress", func(t *testing.T) {
		t.Parallel()
		st := NewStore(120)
		if err := st.ConfigureDisk(dir, 512<<10, fp+"-stress", &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		prompts := make([][]int, 8)
		for i := range prompts {
			prompts[i] = seqTokens(20000+i*512, kvmgr.BlockRows+1)
		}
		var wg sync.WaitGroup
		for g := range 6 {
			wg.Go(func() {
				for iter := range 25 {
					p := prompts[(g+iter)%len(prompts)]
					if iter%2 == 0 {
						if st.Reserve(60, true) {
							st.Add(&Entry{
								Root:    root,
								IDs:     p[:kvmgr.BlockRows],
								Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
								Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("stress-payload")},
							}, nil, 0, 60)
						}
					} else {
						_, _ = st.SelectRestore(root, p, 0, 0, kvmgr.ClassMap{}, false)
					}
					_ = st.Stats()
				}
			})
		}
		wg.Wait()
		st.Close()
	})
}
