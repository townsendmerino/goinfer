package kvsnap

import (
	"bytes"
	"crypto/sha256"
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
	releases atomic.Int64
}

func (s *testDiskSnap) Rows() int    { return s.rows }
func (s *testDiskSnap) Bytes() int64 { return s.bytes }
func (s *testDiskSnap) Serves(end int) bool {
	return s.releases.Load() == 0 && end > 0 && end <= s.rows
}
func (s *testDiskSnap) Release() { s.releases.Add(1) }

type testCodec struct {
	marshalCalls   atomic.Int64
	unmarshalCalls atomic.Int64
	marshalStarted chan struct{} // when non-nil, closed (via Once) when Marshal enters
	startOnce      sync.Once
	marshalGate    chan struct{} // when non-nil, Marshal blocks until closed or sent
}

func (c *testCodec) Marshal(snap resident.KVSnapshot, w io.Writer) error {
	c.marshalCalls.Add(1)
	if c.marshalStarted != nil {
		c.startOnce.Do(func() { close(c.marshalStarted) })
	}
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
	if st2Stats.DiskHeld != 2 || st2Stats.Held != 0 || st2Stats.DiskUsed == 0 {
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
	if st3.Stats().DiskHeld != 2 {
		t.Fatalf("expected non-destructive entries to survive second restart, stats=%+v", st3.Stats())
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

	// Model A persists a ClassExact snapshot on Close.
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

func TestKVSnapDisk_preambleWriteThroughWithoutRAMOverflow(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	const fp = "preamble-wt-fp"
	root := kvmgr.Root{Model: "m1", Precision: "f16"}
	pPre := seqTokens(100, kvmgr.BlockRows*2+1)
	pTurn := seqTokens(500, kvmgr.BlockRows*2+1)
	wantPayload := []byte("system-preamble-bytes")

	codec1 := &testCodec{}
	st1 := NewStore(1 << 20) // huge RAM budget: zero evictions
	if err := st1.ConfigureDisk(dir, 4<<20, fp, codec1); err != nil {
		t.Fatalf("ConfigureDisk #1: %v", err)
	}

	preSnap := &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 128, payload: wantPayload}
	preEntry := &Entry{
		Root:     root,
		IDs:      pPre[:kvmgr.BlockRows*2],
		Classes:  kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 2),
		Preamble: true,
		Handle:   preSnap,
	}
	st1.Add(preEntry, nil, 0, 0)
	st1.FlushDisk()

	// Preamble must be persisted on disk while remaining live and unreleased in RAM.
	stats := st1.Stats()
	if stats.Held != 1 || stats.DiskHeld != 1 || stats.DiskUsed == 0 || stats.Spilled != 1 || stats.Evicted != 0 {
		t.Fatalf("unexpected stats after preamble write-through: %+v", stats)
	}
	if !st1.Holds(preEntry) {
		t.Fatal("preamble entry no longer held in RAM after write-through")
	}
	if got := preSnap.releases.Load(); got != 0 {
		t.Fatalf("live preamble handle released %d times during write-through, want 0", got)
	}
	if files := listKVSnapFiles(t, shardDirFor(dir, fp)); len(files) != 1 {
		t.Fatalf("expected 1 persisted preamble file on disk before Close, got %d", len(files))
	}

	// Non-preamble entry stays in RAM without write-through until eviction or Close.
	turnSnap := &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 128, payload: []byte("turn-bytes")}
	st1.Add(&Entry{
		Root:    root,
		IDs:     pTurn[:kvmgr.BlockRows*2],
		Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 2),
		Handle:  turnSnap,
	}, nil, 0, 0)
	st1.FlushDisk()
	if stats := st1.Stats(); stats.Held != 2 || stats.DiskHeld != 1 {
		t.Fatalf("non-preamble entry unexpectedly wrote through: %+v", stats)
	}

	st1.Close()
	if preSnap.releases.Load() != 1 || turnSnap.releases.Load() != 1 {
		t.Fatalf("expected exact-once release on Close: pre=%d turn=%d", preSnap.releases.Load(), turnSnap.releases.Load())
	}

	// Cold reopen must restore the bit-exact preamble from disk.
	codec2 := &testCodec{}
	st2 := NewStore(1 << 20)
	if err := st2.ConfigureDisk(dir, 4<<20, fp, codec2); err != nil {
		t.Fatalf("ConfigureDisk #2: %v", err)
	}
	defer st2.Close()
	if codec2.unmarshalCalls.Load() != 0 {
		t.Fatalf("boot scan unmarshaled %d times, want 0", codec2.unmarshalCalls.Load())
	}
	got, q := st2.SelectRestore(root, pPre, 0, 0, kvmgr.ClassMap{}, false)
	if got == nil || q != kvmgr.BlockRows*2 || !got.Preamble {
		t.Fatalf("cold reopen SelectRestore(preamble) = (%v, %d), want preamble %d rows", got, q, kvmgr.BlockRows*2)
	}
	if !bytes.Equal(got.Handle.(*testDiskSnap).payload, wantPayload) {
		t.Fatalf("preamble payload mismatch: %q", got.Handle.(*testDiskSnap).payload)
	}
}

func TestKVSnapDisk_writeThroughHandleLifetimeUnderRace(t *testing.T) {
	t.Parallel()
	root := kvmgr.Root{Model: "m1", Precision: "f16"}
	p1 := seqTokens(100, kvmgr.BlockRows+1)
	p2 := seqTokens(500, kvmgr.BlockRows+1)

	runBlockedCase := func(t *testing.T, name string, detach func(st *Store, pre *Entry)) {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			started := make(chan struct{})
			gate := make(chan struct{})
			codec := &testCodec{marshalStarted: started, marshalGate: gate}
			st := NewStore(100)
			if err := st.ConfigureDisk(dir, 4<<20, "wt-life-"+name, codec); err != nil {
				t.Fatalf("ConfigureDisk: %v", err)
			}
			defer st.Close()

			snap := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("preamble-race-bytes")}
			pre := &Entry{
				Root:     root,
				IDs:      p1[:kvmgr.BlockRows],
				Classes:  kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
				Preamble: true,
				Handle:   snap,
			}
			st.Add(pre, nil, 0, 0)

			// Wait until background writer has entered Marshal on snap.
			select {
			case <-started:
			case <-time.After(3 * time.Second):
				close(gate)
				t.Fatal("background writer did not enter Marshal")
			}

			// Detach pre from RAM while Marshal is still blocked.
			detach(st, pre)

			if st.Holds(pre) {
				close(gate)
				t.Fatal("detached preamble is still in Store.list")
			}
			if got := snap.releases.Load(); got != 0 {
				close(gate)
				t.Fatalf("handle released %d times while Marshal was still in flight, want 0", got)
			}

			// Unblock Marshal and flush: handle must now be released exactly once.
			close(gate)
			st.FlushDisk()
			if got := snap.releases.Load(); got != 1 {
				t.Fatalf("handle release count after Marshal completed = %d, want 1", got)
			}
			// Closing store must not double-release.
			st.Close()
			if got := snap.releases.Load(); got != 1 {
				t.Fatalf("handle release count after Close = %d, want 1", got)
			}
		})
	}

	runBlockedCase(t, "drop_while_marshaling", func(st *Store, pre *Entry) {
		st.Drop(pre)
	})
	runBlockedCase(t, "evict_while_marshaling", func(st *Store, _ *Entry) {
		if !st.Reserve(60, true) {
			t.Fatal("Reserve(60, true) failed")
		}
		st.Add(&Entry{
			Root:    root,
			IDs:     p2[:kvmgr.BlockRows],
			Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("evictor")},
		}, nil, 0, 60)
	})
	runBlockedCase(t, "replace_while_marshaling", func(st *Store, pre *Entry) {
		st.Add(&Entry{
			Root:    root,
			IDs:     p2[:kvmgr.BlockRows],
			Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 30, payload: []byte("replacement")},
		}, pre, 0, 0)
	})

	t.Run("drop_after_marshal_completes", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		st := NewStore(100)
		if err := st.ConfigureDisk(dir, 4<<20, "wt-life-after", &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		snap := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("after-marshal")}
		pre := &Entry{
			Root:     root,
			IDs:      p1[:kvmgr.BlockRows],
			Classes:  kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Preamble: true,
			Handle:   snap,
		}
		st.Add(pre, nil, 0, 0)
		st.FlushDisk()
		if got := snap.releases.Load(); got != 0 {
			t.Fatalf("live preamble released %d times after Marshal, want 0", got)
		}
		st.Drop(pre)
		if got := snap.releases.Load(); got != 1 {
			t.Fatalf("dropped preamble release count = %d, want 1", got)
		}
		st.Close()
		if got := snap.releases.Load(); got != 1 {
			t.Fatalf("release count after Close = %d, want 1", got)
		}
	})
}

func TestKVSnapDisk_closeFlushesLiveRAMRespectingBudget(t *testing.T) {
	t.Parallel()
	root := kvmgr.Root{Model: "m1", Precision: "f16"}

	t.Run("flushes_all_without_overflow", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		const fp = "close-flush-all"
		p1 := seqTokens(100, kvmgr.BlockRows+1)
		p2 := seqTokens(500, kvmgr.BlockRows+1)

		st1 := NewStore(1 << 20)
		if err := st1.ConfigureDisk(dir, 4<<20, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk #1: %v", err)
		}
		s1 := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("live-1")}
		s2 := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("live-2")}
		st1.Add(&Entry{Root: root, IDs: p1[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows), Handle: s1}, nil, 0, 0)
		st1.Add(&Entry{Root: root, IDs: p2[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows), Handle: s2}, nil, 0, 0)
		if st1.Stats().DiskHeld != 0 {
			t.Fatalf("expected 0 disk entries before Close, got %+v", st1.Stats())
		}
		st1.Close()
		if s1.releases.Load() != 1 || s2.releases.Load() != 1 {
			t.Fatalf("expected exact-once release on Close: s1=%d s2=%d", s1.releases.Load(), s2.releases.Load())
		}

		st2 := NewStore(1 << 20)
		if err := st2.ConfigureDisk(dir, 4<<20, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk #2: %v", err)
		}
		defer st2.Close()
		if st2.Stats().DiskHeld != 2 {
			t.Fatalf("expected 2 flushed entries on reopen, got %+v", st2.Stats())
		}
		g1, q1 := st2.SelectRestore(root, p1, 0, 0, kvmgr.ClassMap{}, false)
		g2, q2 := st2.SelectRestore(root, p2, 0, 0, kvmgr.ClassMap{}, false)
		if g1 == nil || q1 != kvmgr.BlockRows || string(g1.Handle.(*testDiskSnap).payload) != "live-1" {
			t.Fatalf("reopen restore p1 failed: got=%v q=%d", g1, q1)
		}
		if g2 == nil || q2 != kvmgr.BlockRows || string(g2.Handle.(*testDiskSnap).payload) != "live-2" {
			t.Fatalf("reopen restore p2 failed: got=%v q=%d", g2, q2)
		}
	})

	t.Run("many_live_entries_exceeding_queue_and_disk_budget", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		const fp = "close-flush-cap"

		// Measure exact disk size of one entry first.
		probeDir := t.TempDir()
		probe := NewStore(1 << 20)
		if err := probe.ConfigureDisk(probeDir, 1<<20, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk probe: %v", err)
		}
		probe.Add(&Entry{
			Root:    root,
			IDs:     seqTokens(100, kvmgr.BlockRows),
			Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("fixed-len-00")},
		}, nil, 0, 0)
		probe.Close()
		probeFiles := listKVSnapFiles(t, shardDirFor(probeDir, fp))
		if len(probeFiles) != 1 {
			t.Fatalf("expected 1 probe file, got %d", len(probeFiles))
		}
		fi, err := os.Stat(probeFiles[0])
		if err != nil {
			t.Fatalf("Stat probe: %v", err)
		}
		tightBudget := fi.Size()*3 + 64 // fits exactly 3 files

		// Add 8 live entries (> diskWriterQueueCap=4) under huge RAM budget.
		// MRU order at Close is p7 (newest), p6, p5, ..., p0 (oldest).
		st := NewStore(1 << 20)
		if err := st.ConfigureDisk(dir, tightBudget, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		prompts := make([][]int, 8)
		snaps := make([]*testDiskSnap, 8)
		for i := range 8 {
			prompts[i] = seqTokens(1000*(i+1), kvmgr.BlockRows+1)
			snaps[i] = &testDiskSnap{
				rows:    kvmgr.BlockRows,
				bytes:   100,
				payload: fmt.Appendf(nil, "fixed-len-%02d", i),
			}
			st.Add(&Entry{
				Root:    root,
				IDs:     prompts[i][:kvmgr.BlockRows],
				Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
				Handle:  snaps[i],
			}, nil, 0, 0)
		}

		closed := make(chan struct{})
		go func() {
			st.Close()
			close(closed)
		}()
		select {
		case <-closed:
		case <-time.After(5 * time.Second):
			t.Fatal("Close deadlocked flushing > diskWriterQueueCap live RAM entries")
		}
		for i, s := range snaps {
			if got := s.releases.Load(); got != 1 {
				t.Fatalf("snap[%d] release count = %d, want 1", i, got)
			}
		}

		// Reopen: the 3 MRU entries (p7, p6, p5) must survive; older p0..p4 must NOT have evicted them.
		reopened := NewStore(1 << 20)
		if err := reopened.ConfigureDisk(dir, tightBudget, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk reopen: %v", err)
		}
		defer reopened.Close()
		rstats := reopened.Stats()
		if rstats.DiskHeld != 3 || rstats.DiskUsed > tightBudget {
			t.Fatalf("unexpected stats after tight Close flush: %+v budget=%d", rstats, tightBudget)
		}
		for i := 5; i < 8; i++ {
			got, q := reopened.SelectRestore(root, prompts[i], 0, 0, kvmgr.ClassMap{}, false)
			want := fmt.Sprintf("fixed-len-%02d", i)
			if got == nil || q != kvmgr.BlockRows || string(got.Handle.(*testDiskSnap).payload) != want {
				t.Fatalf("MRU entry p%d missing or wrong after Close flush: got=%v q=%d", i, got, q)
			}
		}
		for i := 0; i < 5; i++ {
			if got, _ := reopened.SelectRestore(root, prompts[i], 0, 0, kvmgr.ClassMap{}, false); got != nil {
				t.Fatalf("older entry p%d survived past tight budget", i)
			}
		}
	})

	t.Run("close_protects_live_preamble_already_on_disk_over_stale_disk_entry", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		const fp = "close-protect-live-pre"

		// Measure 1-file size.
		probeDir := t.TempDir()
		probe := NewStore(1 << 20)
		if err := probe.ConfigureDisk(probeDir, 1<<20, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk probe: %v", err)
		}
		probe.Add(&Entry{
			Root:    root,
			IDs:     seqTokens(100, kvmgr.BlockRows),
			Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle:  &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("fixed-len-00")},
		}, nil, 0, 0)
		probe.Close()
		fi, err := os.Stat(listKVSnapFiles(t, shardDirFor(probeDir, fp))[0])
		if err != nil {
			t.Fatalf("Stat probe: %v", err)
		}
		twoFileBudget := fi.Size()*2 + 64

		// RAM holds 200 bytes (2 entries of 100B). Disk fits 2 files.
		st := NewStore(200)
		if err := st.ConfigureDisk(dir, twoFileBudget, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		pPre := seqTokens(1000, kvmgr.BlockRows+1)
		pStale := seqTokens(2000, kvmgr.BlockRows+1)
		pLive := seqTokens(3000, kvmgr.BlockRows+1)

		// 1. Add preamble pPre (writes through to disk, stays live in RAM).
		st.Add(&Entry{
			Root: root, IDs: pPre[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Preamble: true, Handle: &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("fixed-len-01")},
		}, nil, 0, 0)
		st.FlushDisk()

		// 2. Add pStale, then evict pStale by reserving for pLive (pStale spills AFTER pPre, so pStale is ahead of pPre on disk).
		st.Add(&Entry{
			Root: root, IDs: pStale[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle: &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("fixed-len-02")},
		}, nil, 0, 0)
		if !st.Reserve(100, true) {
			t.Fatal("Reserve(100, true) failed")
		}
		st.Add(&Entry{
			Root: root, IDs: pLive[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle: &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("fixed-len-03")},
		}, nil, 0, 100)
		st.FlushDisk()

		// 3. Close flushes pLive: must evict stale pStale, NOT live pPre!
		st.Close()

		reopened := NewStore(200)
		if err := reopened.ConfigureDisk(dir, twoFileBudget, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk reopen: %v", err)
		}
		defer reopened.Close()
		if reopened.Stats().DiskHeld != 2 {
			t.Fatalf("expected 2 surviving files, got %+v", reopened.Stats())
		}
		if got, _ := reopened.SelectRestore(root, pLive, 0, 0, kvmgr.ClassMap{}, false); got == nil {
			t.Fatal("live pLive missing after Close")
		}
		if got, _ := reopened.SelectRestore(root, pPre, 0, 0, kvmgr.ClassMap{}, false); got == nil {
			t.Fatal("live preamble pPre was evicted ahead of stale pStale during Close")
		}
		if got, _ := reopened.SelectRestore(root, pStale, 0, 0, kvmgr.ClassMap{}, false); got != nil {
			t.Fatal("stale pStale survived instead of being evicted for pLive")
		}
	})
}

func TestKVSnapDisk_corruptPromoteRetriesNextValidCandidate(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	const fp = "corrupt-retry-fp"
	root := kvmgr.Root{Model: "m1", Precision: "f16"}
	prompt := seqTokens(100, kvmgr.BlockRows*4+1) // 257 tokens
	classes128 := kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 2)
	classes256 := kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 4)

	// Persist both a 128-row preamble snapshot and a deeper 256-row snapshot for the same prefix.
	st1 := NewStore(1 << 20)
	if err := st1.ConfigureDisk(dir, 4<<20, fp, &testCodec{}); err != nil {
		t.Fatalf("ConfigureDisk #1: %v", err)
	}
	st1.Add(&Entry{
		Root:     root,
		IDs:      prompt[:kvmgr.BlockRows*2],
		Classes:  classes128,
		Preamble: true,
		Handle:   &testDiskSnap{rows: kvmgr.BlockRows * 2, bytes: 100, payload: []byte("preamble-128-ok")},
	}, nil, 0, 0)
	st1.Add(&Entry{
		Root:    root,
		IDs:     prompt[:kvmgr.BlockRows*4],
		Classes: classes256,
		Handle:  &testDiskSnap{rows: kvmgr.BlockRows * 4, bytes: 200, payload: []byte("deep-256-corrupt")},
	}, nil, 0, 0)
	st1.Close()

	// Locate the 256-row file by its content key and corrupt 1 byte inside its payload.
	fpHash := diskFingerprintHash(fp)
	deepKey := diskContentKey(fpHash, root, prompt[:kvmgr.BlockRows*4], classes256, kvmgr.BlockRows*4, false)
	deepPath := filepath.Join(shardDirFor(dir, fp), hex.EncodeToString(deepKey[:])+".kvsnap")
	hdr, _, _, err := readDiskHeaderAndMeta(deepPath, fpHash)
	if err != nil {
		t.Fatalf("readDiskHeaderAndMeta(deep): %v", err)
	}
	raw, err := os.ReadFile(deepPath)
	if err != nil {
		t.Fatalf("ReadFile(deep): %v", err)
	}
	raw[hdr.PayloadOffset+4] ^= 0xFF
	if err := os.WriteFile(deepPath, raw, 0o600); err != nil {
		t.Fatalf("WriteFile(deep): %v", err)
	}

	// Reopen: boot scan indexes both entries with 0 unmarshals.
	codec := &testCodec{}
	st2 := NewStore(1 << 20)
	if err := st2.ConfigureDisk(dir, 4<<20, fp, codec); err != nil {
		t.Fatalf("ConfigureDisk #2: %v", err)
	}
	defer st2.Close()
	if st2.Stats().DiskHeld != 2 {
		t.Fatalf("expected 2 indexed disk entries on boot, got %+v", st2.Stats())
	}

	// Single SelectRestore must self-heal the corrupt 256-row file and immediately promote the valid 128-row preamble.
	got, q := st2.SelectRestore(root, prompt, 0, 0, kvmgr.ClassMap{}, false)
	if got == nil || q != kvmgr.BlockRows*2 || !got.Preamble {
		t.Fatalf("SelectRestore = (%v, %d), want valid 128-row preamble on same turn", got, q)
	}
	if string(got.Handle.(*testDiskSnap).payload) != "preamble-128-ok" {
		t.Fatalf("promoted fallback payload = %q, want preamble-128-ok", got.Handle.(*testDiskSnap).payload)
	}
	if codec.unmarshalCalls.Load() != 1 {
		t.Fatalf("expected 1 Unmarshal call (0 on corrupt 256-row, 1 on valid 128-row), got %d", codec.unmarshalCalls.Load())
	}
	if _, err := os.Stat(deepPath); !os.IsNotExist(err) {
		t.Fatalf("corrupt 256-row file was not auto-removed (stat err=%v)", err)
	}
	stats := st2.Stats()
	if stats.DiskHeld != 1 || stats.Declined["disk"] != 1 || stats.DiskPromoted != 1 {
		t.Fatalf("unexpected stats after corrupt-promote fallback: %+v", stats)
	}
}

func TestKVSnapDisk_concurrentCloseAndConfigureDiskUnderRace(t *testing.T) {
	t.Parallel()
	root := kvmgr.Root{Model: "m1", Precision: "f16"}
	p1 := seqTokens(100, kvmgr.BlockRows+1)
	p2 := seqTokens(500, kvmgr.BlockRows+1)

	t.Run("concurrent_close_and_flush_while_marshaling", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		const fp = "race-close-close"
		started := make(chan struct{})
		gate := make(chan struct{})
		codec := &testCodec{marshalStarted: started, marshalGate: gate}

		st := NewStore(1 << 20)
		if err := st.ConfigureDisk(dir, 4<<20, fp, codec); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		s1 := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("preamble-1")}
		s2 := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("live-2")}
		st.Add(&Entry{
			Root: root, IDs: p1[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Preamble: true, Handle: s1,
		}, nil, 0, 0)
		st.Add(&Entry{
			Root: root, IDs: p2[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle: s2,
		}, nil, 0, 0)

		select {
		case <-started:
		case <-time.After(3 * time.Second):
			close(gate)
			t.Fatal("writer did not enter Marshal")
		}

		var wg sync.WaitGroup
		wg.Go(func() { st.Close() })
		wg.Go(func() { st.Close() })
		wg.Go(func() { st.FlushDisk() })
		time.Sleep(10 * time.Millisecond)
		close(gate)
		wg.Wait()

		if s1.releases.Load() != 1 || s2.releases.Load() != 1 {
			t.Fatalf("expected exact-once release after concurrent Close: s1=%d s2=%d", s1.releases.Load(), s2.releases.Load())
		}

		reopened := NewStore(1 << 20)
		if err := reopened.ConfigureDisk(dir, 4<<20, fp, &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk reopen: %v", err)
		}
		defer reopened.Close()
		if reopened.Stats().DiskHeld != 2 {
			t.Fatalf("expected both live entries persisted across concurrent Close, got %+v", reopened.Stats())
		}
	})

	t.Run("close_racing_with_configure_disk", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		const fp = "race-close-cfg"
		started := make(chan struct{})
		gate := make(chan struct{})
		codec := &testCodec{marshalStarted: started, marshalGate: gate}

		st := NewStore(1 << 20)
		if err := st.ConfigureDisk(dir, 4<<20, fp, codec); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		s1 := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("preamble-cfg")}
		s2 := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 100, payload: []byte("live-cfg")}
		st.Add(&Entry{
			Root: root, IDs: p1[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Preamble: true, Handle: s1,
		}, nil, 0, 0)
		st.Add(&Entry{
			Root: root, IDs: p2[:kvmgr.BlockRows], Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle: s2,
		}, nil, 0, 0)

		select {
		case <-started:
		case <-time.After(3 * time.Second):
			close(gate)
			t.Fatal("writer did not enter Marshal")
		}

		var wg sync.WaitGroup
		var cfgErr error
		wg.Go(func() { st.Close() })
		wg.Go(func() { cfgErr = st.ConfigureDisk(dir, 4<<20, fp, &testCodec{}) })
		time.Sleep(10 * time.Millisecond)
		close(gate)
		wg.Wait()

		if cfgErr != nil {
			t.Fatalf("concurrent ConfigureDisk failed: %v", cfgErr)
		}
		st.Close()
		if s1.releases.Load() != 1 || s2.releases.Load() != 1 {
			t.Fatalf("expected exact-once release after Close+ConfigureDisk race: s1=%d s2=%d", s1.releases.Load(), s2.releases.Load())
		}
	})
}

func TestKVSnapDisk_oversizedWriteThroughExactOnceRelease(t *testing.T) {
	t.Parallel()
	root := kvmgr.Root{Model: "m1", Precision: "f16"}

	t.Run("early_oversized_before_marshal_releases_before_flush_returns", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		started := make(chan struct{})
		gate := make(chan struct{})
		codec := &testCodec{marshalStarted: started, marshalGate: gate}

		// Budget = 9000 admits enqueueLocked (>= 2*4096 = 8192, snap.Bytes=60 <= 9000),
		// but 1024 token IDs take > 8192 bytes of metadata -> payloadOff = 16384 > 9000,
		// triggering early errDiskOversized BEFORE codec.Marshal is entered.
		st := NewStore(1 << 20)
		if err := st.ConfigureDisk(dir, 9000, "early-oversized-fp", codec); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		defer st.Close()

		// Hold the single writer goroutine in Marshal on a normal small preamble first.
		pSmall := seqTokens(1, kvmgr.BlockRows)
		smallSnap := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("small")}
		st.Add(&Entry{
			Root: root, IDs: pSmall, Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Preamble: true, Handle: smallSnap,
		}, nil, 0, 0)
		select {
		case <-started:
		case <-time.After(3 * time.Second):
			close(gate)
			t.Fatal("writer did not enter Marshal for small preamble")
		}

		// Enqueue the oversized preamble behind it, then Drop it while queued.
		pBig := seqTokens(10000, kvmgr.BlockRows*16) // 1024 tokens -> meta > 8 KiB
		bigSnap := &testDiskSnap{rows: kvmgr.BlockRows * 16, bytes: 60, payload: []byte("big")}
		bigEntry := &Entry{
			Root: root, IDs: pBig, Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows * 16),
			Preamble: true, Handle: bigSnap,
		}
		st.Add(bigEntry, nil, 0, 0)
		st.Drop(bigEntry)
		if got := bigSnap.releases.Load(); got != 0 {
			close(gate)
			t.Fatalf("queued oversized handle released early: %d", got)
		}

		close(gate)
		st.FlushDisk()
		// Must already be released synchronously BEFORE FlushDisk returns.
		if got := bigSnap.releases.Load(); got != 1 {
			t.Fatalf("oversized handle release count immediately after FlushDisk = %d, want 1", got)
		}
		if st.Stats().Declined["disk_budget"] == 0 {
			t.Fatalf("expected disk_budget decline for oversized write-through, stats=%+v", st.Stats())
		}
		st.Close()
		if got := bigSnap.releases.Load(); got != 1 {
			t.Fatalf("oversized handle release count after Close = %d, want 1", got)
		}
		if got := smallSnap.releases.Load(); got != 1 {
			t.Fatalf("small handle release count after Close = %d, want 1", got)
		}
	})

	t.Run("post_marshal_oversized_evicted_releases_exact_once", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		st := NewStore(60)
		if err := st.ConfigureDisk(dir, 10000, "post-oversized-fp", &testCodec{}); err != nil {
			t.Fatalf("ConfigureDisk: %v", err)
		}
		defer st.Close()

		p1 := seqTokens(100, kvmgr.BlockRows)
		p2 := seqTokens(500, kvmgr.BlockRows)
		// Payload 4096 B -> file size 8192 + 16 + 4096 = 12304 > 10000.
		bigSnap := &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: bytes.Repeat([]byte{0x5A}, 4096)}
		st.Add(&Entry{
			Root: root, IDs: p1, Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Preamble: true, Handle: bigSnap,
		}, nil, 0, 0)
		if !st.Reserve(60, true) {
			t.Fatal("Reserve failed")
		}
		st.Add(&Entry{
			Root: root, IDs: p2, Classes: kvmgr.ClassMap{}.ColdClasses(kvmgr.BlockRows),
			Handle: &testDiskSnap{rows: kvmgr.BlockRows, bytes: 60, payload: []byte("small")},
		}, nil, 0, 60)

		st.FlushDisk()
		if got := bigSnap.releases.Load(); got != 1 {
			t.Fatalf("post-marshal oversized handle release count = %d, want 1", got)
		}
		if st.Stats().Declined["disk_budget"] == 0 {
			t.Fatalf("expected disk_budget decline, stats=%+v", st.Stats())
		}
	})
}

func TestKVSnapDisk_insertCommittedRespectsProtectedEntries(t *testing.T) {
	t.Parallel()
	keyA := sha256.Sum256([]byte("A"))
	keyB := sha256.Sum256([]byte("B"))
	keyC := sha256.Sum256([]byte("C"))
	keyStale := sha256.Sum256([]byte("stale"))

	t.Run("refuses_commit_when_all_entries_protected", func(t *testing.T) {
		t.Parallel()
		d := &diskTier{
			budget: 20000,
			used:   20000,
			entries: []*diskEntry{
				{key: keyA, path: "/tmp/a.kvsnap", bytes: 10000},
				{key: keyB, path: "/tmp/b.kvsnap", bytes: 10000},
			},
		}
		job := diskWriteJob{
			key:       keyC,
			finalPath: "/tmp/c.kvsnap",
			protected: map[[sha256.Size]byte]struct{}{keyA: {}, keyB: {}},
		}
		toRemove, committed := d.insertCommittedLocked(job, 9000)
		if committed {
			t.Fatal("committed job despite requiring eviction of protected entries")
		}
		if len(toRemove) != 1 || toRemove[0] != "/tmp/c.kvsnap" {
			t.Fatalf("toRemove = %v, want [/tmp/c.kvsnap]", toRemove)
		}
		if len(d.entries) != 2 || d.used != 20000 {
			t.Fatalf("protected entries modified: len=%d used=%d", len(d.entries), d.used)
		}
	})

	t.Run("atomic_refusal_does_not_evict_stale_when_still_over_budget", func(t *testing.T) {
		t.Parallel()
		d := &diskTier{
			budget: 20000,
			used:   17000,
			entries: []*diskEntry{
				{key: keyA, path: "/tmp/a.kvsnap", bytes: 12000},
				{key: keyStale, path: "/tmp/stale.kvsnap", bytes: 5000},
			},
		}
		job := diskWriteJob{
			key:       keyC,
			finalPath: "/tmp/c.kvsnap",
			protected: map[[sha256.Size]byte]struct{}{keyA: {}},
		}
		// Even evicting stale (5000) leaves 12000 + 9000 = 21000 > 20000 -> must not evict stale either.
		toRemove, committed := d.insertCommittedLocked(job, 9000)
		if committed {
			t.Fatal("committed job that cannot fit alongside protected entry")
		}
		if len(toRemove) != 1 || toRemove[0] != "/tmp/c.kvsnap" {
			t.Fatalf("toRemove = %v, want [/tmp/c.kvsnap]", toRemove)
		}
		if len(d.entries) != 2 || d.used != 17000 {
			t.Fatalf("stale entry was needlessly evicted on failed commit: len=%d used=%d", len(d.entries), d.used)
		}
	})

	t.Run("evicts_only_unprotected_stale_entry_when_room_exists", func(t *testing.T) {
		t.Parallel()
		d := &diskTier{
			budget: 20000,
			used:   18000,
			entries: []*diskEntry{
				{key: keyStale, path: "/tmp/stale.kvsnap", bytes: 8000},
				{key: keyA, path: "/tmp/a.kvsnap", bytes: 10000}, // intentionally at tail behind stale
			},
		}
		job := diskWriteJob{
			key:       keyC,
			finalPath: "/tmp/c.kvsnap",
			protected: map[[sha256.Size]byte]struct{}{keyA: {}},
		}
		toRemove, committed := d.insertCommittedLocked(job, 9000)
		if !committed {
			t.Fatal("expected commit to succeed by evicting unprotected stale entry")
		}
		if len(toRemove) != 1 || toRemove[0] != "/tmp/stale.kvsnap" {
			t.Fatalf("toRemove = %v, want [/tmp/stale.kvsnap]", toRemove)
		}
		if len(d.entries) != 2 || d.used != 19000 || d.findEntryLocked(keyA) == nil || d.findEntryLocked(keyC) == nil {
			t.Fatalf("unexpected entries after protected-aware eviction: len=%d used=%d", len(d.entries), d.used)
		}
	})
}
