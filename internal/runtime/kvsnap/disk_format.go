package kvsnap

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"io"
	"os"
	"time"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

const (
	diskFormatMagic      = "GIKVSN02"
	diskFormatVersion    = uint32(2)
	diskPageAlign        = uint64(4096)
	diskFixedHeaderBytes = 512
	diskHeaderDigestOff  = 480
	diskFlagPreamble     = uint32(1 << 0)
	diskMaxMetaBytes     = uint64(64 << 20)
	diskBufSize          = 256 << 10
)

var (
	errDiskCorrupt             = errors.New("kvsnap: corrupt disk snapshot")
	errDiskFingerprintMismatch = errors.New("kvsnap: disk snapshot fingerprint mismatch")
	errDiskMismatch            = errors.New("kvsnap: disk snapshot metadata mismatch")
	errDiskOversized           = errors.New("kvsnap: disk snapshot exceeds budget")
)

var diskZeroPage [diskPageAlign]byte

type diskHeader struct {
	Version          uint32
	Flags            uint32
	Rows             uint32
	MetaOffset       uint64
	MetaLen          uint64
	PayloadOffset    uint64
	PayloadLen       uint64
	CreatedUnixNano  int64
	Restores         uint64
	ModelFingerprint [sha256.Size]byte
	ContentKey       [sha256.Size]byte
	MetaSHA256       [sha256.Size]byte
	PayloadSHA256    [sha256.Size]byte
}

type diskMeta struct {
	Root     kvmgr.Root
	Classes  []kvmgr.ClassRun
	IDs      []int
	Rows     int
	Preamble bool
	Restores int
	Created  time.Time
}

func diskFingerprintHash(fingerprint string) [sha256.Size]byte {
	h := sha256.New()
	_, _ = h.Write([]byte("GIKVSN02-FP\x00"))
	_, _ = h.Write([]byte(fingerprint))
	var out [sha256.Size]byte
	h.Sum(out[:0])
	return out
}

func diskContentKey(fp [sha256.Size]byte, root kvmgr.Root, ids []int, classes []kvmgr.ClassRun, rows int, preamble bool) [sha256.Size]byte {
	h := sha256.New()
	var buf [8]byte
	writeU64 := func(v uint64) {
		binary.LittleEndian.PutUint64(buf[:], v)
		_, _ = h.Write(buf[:])
	}
	writeStr := func(s string) {
		writeU64(uint64(len(s)))
		_, _ = h.Write([]byte(s))
	}
	_, _ = h.Write([]byte("GIKVSN02-KEY\x00"))
	_, _ = h.Write(fp[:])
	writeStr(root.Model)
	writeStr(root.Namespace)
	writeU64(root.Adapter)
	writeStr(root.Precision)
	writeU64(uint64(int64(rows)))
	if preamble {
		_, _ = h.Write([]byte{1})
	} else {
		_, _ = h.Write([]byte{0})
	}
	writeU64(uint64(len(classes)))
	for _, r := range classes {
		writeU64(uint64(int64(r.Start)))
		writeU64(uint64(int64(r.Len)))
		_, _ = h.Write([]byte{byte(r.Class)})
	}
	writeU64(uint64(len(ids)))
	for _, id := range ids {
		writeU64(uint64(int64(id)))
	}
	var out [sha256.Size]byte
	h.Sum(out[:0])
	return out
}

func alignUp(v, align uint64) (uint64, bool) {
	if align == 0 {
		return 0, false
	}
	rem := align - 1
	if v > ^uint64(0)-rem {
		return 0, false
	}
	return (v + rem) &^ rem, true
}

func encodeDiskHeader(h diskHeader) [diskFixedHeaderBytes]byte {
	var raw [diskFixedHeaderBytes]byte
	copy(raw[0:8], diskFormatMagic)
	binary.LittleEndian.PutUint32(raw[8:12], h.Version)
	binary.LittleEndian.PutUint32(raw[12:16], h.Flags)
	binary.LittleEndian.PutUint32(raw[16:20], h.Rows)
	binary.LittleEndian.PutUint64(raw[24:32], h.MetaOffset)
	binary.LittleEndian.PutUint64(raw[32:40], h.MetaLen)
	binary.LittleEndian.PutUint64(raw[40:48], h.PayloadOffset)
	binary.LittleEndian.PutUint64(raw[48:56], h.PayloadLen)
	binary.LittleEndian.PutUint64(raw[56:64], uint64(h.CreatedUnixNano))
	binary.LittleEndian.PutUint64(raw[64:72], h.Restores)
	copy(raw[72:104], h.ModelFingerprint[:])
	copy(raw[104:136], h.ContentKey[:])
	copy(raw[136:168], h.MetaSHA256[:])
	copy(raw[168:200], h.PayloadSHA256[:])
	sum := sha256.Sum256(raw[:diskHeaderDigestOff])
	copy(raw[diskHeaderDigestOff:diskFixedHeaderBytes], sum[:])
	return raw
}

func parseDiskHeader(raw []byte) (diskHeader, error) {
	if len(raw) != diskFixedHeaderBytes {
		return diskHeader{}, fmt.Errorf("%w: header length %d", errDiskCorrupt, len(raw))
	}
	if string(raw[0:8]) != diskFormatMagic {
		return diskHeader{}, fmt.Errorf("%w: invalid magic", errDiskCorrupt)
	}
	ver := binary.LittleEndian.Uint32(raw[8:12])
	if ver != diskFormatVersion {
		return diskHeader{}, fmt.Errorf("%w: unsupported version %d", errDiskCorrupt, ver)
	}
	wantSum := sha256.Sum256(raw[:diskHeaderDigestOff])
	if [sha256.Size]byte(raw[diskHeaderDigestOff:diskFixedHeaderBytes]) != wantSum {
		return diskHeader{}, fmt.Errorf("%w: header digest mismatch", errDiskCorrupt)
	}
	var h diskHeader
	h.Version = ver
	h.Flags = binary.LittleEndian.Uint32(raw[12:16])
	h.Rows = binary.LittleEndian.Uint32(raw[16:20])
	h.MetaOffset = binary.LittleEndian.Uint64(raw[24:32])
	h.MetaLen = binary.LittleEndian.Uint64(raw[32:40])
	h.PayloadOffset = binary.LittleEndian.Uint64(raw[40:48])
	h.PayloadLen = binary.LittleEndian.Uint64(raw[48:56])
	h.CreatedUnixNano = int64(binary.LittleEndian.Uint64(raw[56:64]))
	h.Restores = binary.LittleEndian.Uint64(raw[64:72])
	copy(h.ModelFingerprint[:], raw[72:104])
	copy(h.ContentKey[:], raw[104:136])
	copy(h.MetaSHA256[:], raw[136:168])
	copy(h.PayloadSHA256[:], raw[168:200])
	return h, nil
}

func encodeDiskMeta(m diskMeta) []byte {
	size := 4 + len(m.Root.Model) +
		4 + len(m.Root.Namespace) +
		8 +
		4 + len(m.Root.Precision) +
		4 + len(m.Classes)*12 +
		4 + len(m.IDs)*8
	buf := make([]byte, 0, size)
	appendStr := func(s string) {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(len(s)))
		buf = append(buf, s...)
	}
	appendStr(m.Root.Model)
	appendStr(m.Root.Namespace)
	buf = binary.LittleEndian.AppendUint64(buf, m.Root.Adapter)
	appendStr(m.Root.Precision)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(len(m.Classes)))
	for _, r := range m.Classes {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(int32(r.Start)))
		buf = binary.LittleEndian.AppendUint32(buf, uint32(int32(r.Len)))
		buf = append(buf, byte(r.Class), 0, 0, 0)
	}
	buf = binary.LittleEndian.AppendUint32(buf, uint32(len(m.IDs)))
	for _, id := range m.IDs {
		buf = binary.LittleEndian.AppendUint64(buf, uint64(int64(id)))
	}
	return buf
}

func decodeDiskMeta(b []byte, h diskHeader) (diskMeta, error) {
	pos := 0
	readU32 := func() (uint32, bool) {
		if pos+4 > len(b) {
			return 0, false
		}
		v := binary.LittleEndian.Uint32(b[pos : pos+4])
		pos += 4
		return v, true
	}
	readU64 := func() (uint64, bool) {
		if pos+8 > len(b) {
			return 0, false
		}
		v := binary.LittleEndian.Uint64(b[pos : pos+8])
		pos += 8
		return v, true
	}
	readStr := func() (string, bool) {
		n, ok := readU32()
		if !ok || int(n) < 0 || pos+int(n) > len(b) {
			return "", false
		}
		s := string(b[pos : pos+int(n)])
		pos += int(n)
		return s, true
	}

	model, ok := readStr()
	if !ok {
		return diskMeta{}, fmt.Errorf("%w: truncated root model", errDiskCorrupt)
	}
	ns, ok := readStr()
	if !ok {
		return diskMeta{}, fmt.Errorf("%w: truncated root namespace", errDiskCorrupt)
	}
	adapter, ok := readU64()
	if !ok {
		return diskMeta{}, fmt.Errorf("%w: truncated root adapter", errDiskCorrupt)
	}
	prec, ok := readStr()
	if !ok {
		return diskMeta{}, fmt.Errorf("%w: truncated root precision", errDiskCorrupt)
	}
	nClasses, ok := readU32()
	if !ok || uint64(nClasses)*12 > uint64(len(b)-pos) {
		return diskMeta{}, fmt.Errorf("%w: truncated class runs", errDiskCorrupt)
	}
	classes := make([]kvmgr.ClassRun, nClasses)
	for i := range classes {
		start, _ := readU32()
		length, _ := readU32()
		cls := kvmgr.Class(b[pos])
		pos += 4
		classes[i] = kvmgr.ClassRun{
			Start: int(int32(start)),
			Len:   int(int32(length)),
			Class: cls,
		}
	}
	nIDs, ok := readU32()
	if !ok || uint64(nIDs)*8 != uint64(len(b)-pos) {
		return diskMeta{}, fmt.Errorf("%w: token id section length mismatch", errDiskCorrupt)
	}
	ids := make([]int, nIDs)
	for i := range ids {
		v, _ := readU64()
		ids[i] = int(int64(v))
	}
	return diskMeta{
		Root: kvmgr.Root{
			Model:     model,
			Namespace: ns,
			Adapter:   adapter,
			Precision: prec,
		},
		Classes:  classes,
		IDs:      ids,
		Rows:     int(h.Rows),
		Preamble: h.Flags&diskFlagPreamble != 0,
		Restores: int(h.Restores),
		Created:  time.Unix(0, h.CreatedUnixNano),
	}, nil
}

func validateDiskSectionBounds(h diskHeader, fileSize int64) error {
	if fileSize < 0 {
		return fmt.Errorf("%w: negative file size", errDiskCorrupt)
	}
	fsize := uint64(fileSize)
	if h.MetaOffset < diskPageAlign || h.MetaOffset%diskPageAlign != 0 {
		return fmt.Errorf("%w: unaligned metadata offset %d", errDiskCorrupt, h.MetaOffset)
	}
	if h.MetaLen == 0 || h.MetaLen > diskMaxMetaBytes {
		return fmt.Errorf("%w: invalid metadata length %d", errDiskCorrupt, h.MetaLen)
	}
	if h.MetaOffset > fsize || h.MetaLen > fsize-h.MetaOffset {
		return fmt.Errorf("%w: metadata exceeds file length", errDiskCorrupt)
	}
	minPayloadOff, ok := alignUp(h.MetaOffset+h.MetaLen, diskPageAlign)
	if !ok || h.PayloadOffset < minPayloadOff || h.PayloadOffset%diskPageAlign != 0 {
		return fmt.Errorf("%w: unaligned payload offset %d", errDiskCorrupt, h.PayloadOffset)
	}
	if h.PayloadOffset > fsize || h.PayloadLen > fsize-h.PayloadOffset {
		return fmt.Errorf("%w: payload exceeds file length", errDiskCorrupt)
	}
	return nil
}

type countingHashWriter struct {
	w io.Writer
	h hash.Hash
	n uint64
}

func (c *countingHashWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	if n > 0 {
		_, _ = c.h.Write(p[:n])
		c.n += uint64(n)
	}
	return n, err
}

func writeDiskSnapshotFile(
	tmpPath, finalPath string,
	fp [sha256.Size]byte,
	key [sha256.Size]byte,
	meta diskMeta,
	handle resident.KVSnapshot,
	codec SnapshotCodec,
	budget int64,
	releaseHandle func(),
) (int64, error) {
	metaBytes := encodeDiskMeta(meta)
	metaLen := uint64(len(metaBytes))
	metaOff := diskPageAlign
	payloadOff, ok := alignUp(metaOff+metaLen, diskPageAlign)
	if !ok {
		return 0, fmt.Errorf("%w: metadata alignment overflow", errDiskCorrupt)
	}
	if budget > 0 && payloadOff > uint64(budget) {
		return 0, errDiskOversized
	}

	f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return 0, err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	bw := bufio.NewWriterSize(f, diskBufSize)
	if _, err := bw.Write(diskZeroPage[:]); err != nil {
		_ = f.Close()
		return 0, err
	}
	if _, err := bw.Write(metaBytes); err != nil {
		_ = f.Close()
		return 0, err
	}
	if pad := payloadOff - (metaOff + metaLen); pad > 0 {
		if _, err := bw.Write(diskZeroPage[:pad]); err != nil {
			_ = f.Close()
			return 0, err
		}
	}

	cw := &countingHashWriter{w: bw, h: sha256.New()}
	merr := codec.Marshal(handle, cw)
	if releaseHandle != nil {
		releaseHandle()
	}
	if merr != nil {
		_ = f.Close()
		return 0, merr
	}
	totalSize := payloadOff + cw.n
	if totalSize > uint64(^uint64(0)>>1) || (budget > 0 && int64(totalSize) > budget) {
		_ = f.Close()
		return 0, errDiskOversized
	}
	if err := bw.Flush(); err != nil {
		_ = f.Close()
		return 0, err
	}

	var flags uint32
	if meta.Preamble {
		flags |= diskFlagPreamble
	}
	var payloadSum [sha256.Size]byte
	cw.h.Sum(payloadSum[:0])
	hdr := diskHeader{
		Version:          diskFormatVersion,
		Flags:            flags,
		Rows:             uint32(meta.Rows),
		MetaOffset:       metaOff,
		MetaLen:          metaLen,
		PayloadOffset:    payloadOff,
		PayloadLen:       cw.n,
		CreatedUnixNano:  meta.Created.UnixNano(),
		Restores:         uint64(max(meta.Restores, 0)),
		ModelFingerprint: fp,
		ContentKey:       key,
		MetaSHA256:       sha256.Sum256(metaBytes),
		PayloadSHA256:    payloadSum,
	}
	rawHdr := encodeDiskHeader(hdr)
	if _, err := f.WriteAt(rawHdr[:], 0); err != nil {
		_ = f.Close()
		return 0, err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return 0, err
	}
	if err := f.Close(); err != nil {
		return 0, err
	}
	if err := os.Rename(tmpPath, finalPath); err != nil {
		return 0, err
	}
	cleanup = false
	return int64(totalSize), nil
}

// readDiskHeaderAndMeta reads and verifies only the fixed header and metadata section of path,
// without reading any payload bytes.
func readDiskHeaderAndMeta(path string, expectedFP [sha256.Size]byte) (diskHeader, diskMeta, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return diskHeader{}, diskMeta{}, 0, err
	}
	defer func() { _ = f.Close() }()
	return readDiskHeaderAndMetaFromFile(f, expectedFP)
}

func readDiskHeaderAndMetaFromFile(f *os.File, expectedFP [sha256.Size]byte) (diskHeader, diskMeta, int64, error) {
	fi, err := f.Stat()
	if err != nil {
		return diskHeader{}, diskMeta{}, 0, err
	}
	var rawHdr [diskFixedHeaderBytes]byte
	if _, err := io.ReadFull(f, rawHdr[:]); err != nil {
		return diskHeader{}, diskMeta{}, 0, fmt.Errorf("%w: truncated header: %v", errDiskCorrupt, err)
	}
	hdr, err := parseDiskHeader(rawHdr[:])
	if err != nil {
		return diskHeader{}, diskMeta{}, 0, err
	}
	if hdr.ModelFingerprint != expectedFP {
		return diskHeader{}, diskMeta{}, 0, errDiskFingerprintMismatch
	}
	if err := validateDiskSectionBounds(hdr, fi.Size()); err != nil {
		return diskHeader{}, diskMeta{}, 0, err
	}
	if _, err := f.Seek(int64(hdr.MetaOffset), io.SeekStart); err != nil {
		return diskHeader{}, diskMeta{}, 0, err
	}
	metaBytes := make([]byte, hdr.MetaLen)
	if _, err := io.ReadFull(f, metaBytes); err != nil {
		return diskHeader{}, diskMeta{}, 0, fmt.Errorf("%w: truncated metadata: %v", errDiskCorrupt, err)
	}
	if sha256.Sum256(metaBytes) != hdr.MetaSHA256 {
		return diskHeader{}, diskMeta{}, 0, fmt.Errorf("%w: metadata digest mismatch", errDiskCorrupt)
	}
	meta, err := decodeDiskMeta(metaBytes, hdr)
	if err != nil {
		return diskHeader{}, diskMeta{}, 0, err
	}
	wantKey := diskContentKey(expectedFP, meta.Root, meta.IDs, meta.Classes, meta.Rows, meta.Preamble)
	if hdr.ContentKey != wantKey {
		return diskHeader{}, diskMeta{}, 0, fmt.Errorf("%w: content key mismatch", errDiskCorrupt)
	}
	return hdr, meta, fi.Size(), nil
}

// readVerifiedDiskPayload verifies the header, metadata, expected identity/classes, and payload
// SHA-256 digest before invoking codec.Unmarshal on the payload stream.
func readVerifiedDiskPayload(
	path string,
	expectedFP [sha256.Size]byte,
	expectedRoot kvmgr.Root,
	expectedClasses []kvmgr.ClassRun,
	codec SnapshotCodec,
) (resident.KVSnapshot, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()

	hdr, meta, _, err := readDiskHeaderAndMetaFromFile(f, expectedFP)
	if err != nil {
		return nil, err
	}
	if meta.Root != expectedRoot || !ClassesEqual(meta.Classes, expectedClasses) {
		return nil, errDiskMismatch
	}

	// Verify the full payload digest before handing any bytes to codec.Unmarshal.
	if _, err := f.Seek(int64(hdr.PayloadOffset), io.SeekStart); err != nil {
		return nil, err
	}
	h1 := sha256.New()
	n1, err := io.CopyBuffer(h1, io.LimitReader(f, int64(hdr.PayloadLen)), make([]byte, diskBufSize))
	if err != nil {
		return nil, fmt.Errorf("%w: read payload: %v", errDiskCorrupt, err)
	}
	if uint64(n1) != hdr.PayloadLen {
		return nil, fmt.Errorf("%w: truncated payload (%d of %d bytes)", errDiskCorrupt, n1, hdr.PayloadLen)
	}
	var sum1 [sha256.Size]byte
	h1.Sum(sum1[:0])
	if sum1 != hdr.PayloadSHA256 {
		return nil, fmt.Errorf("%w: payload digest mismatch", errDiskCorrupt)
	}

	if _, err := f.Seek(int64(hdr.PayloadOffset), io.SeekStart); err != nil {
		return nil, err
	}
	h2 := sha256.New()
	lr := io.LimitReader(bufio.NewReaderSize(f, diskBufSize), int64(hdr.PayloadLen))
	tr := io.TeeReader(lr, h2)
	snap, err := codec.Unmarshal(tr)
	if err != nil {
		return nil, fmt.Errorf("%w: unmarshal payload: %v", errDiskCorrupt, err)
	}
	if _, err := io.Copy(io.Discard, tr); err != nil {
		snap.Release()
		return nil, fmt.Errorf("%w: verify payload tail: %v", errDiskCorrupt, err)
	}
	var sum2 [sha256.Size]byte
	h2.Sum(sum2[:0])
	if sum2 != hdr.PayloadSHA256 {
		snap.Release()
		return nil, fmt.Errorf("%w: payload changed during read", errDiskCorrupt)
	}
	return snap, nil
}
