package kvsnap

import (
	"bufio"
	"cmp"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

const diskMagic = "GIKVSNP1"

// SnapshotCodec serializes and restores a resident.KVSnapshot for local disk spillover.
type SnapshotCodec interface {
	Marshal(snap resident.KVSnapshot, w io.Writer) error
	Unmarshal(r io.Reader) (resident.KVSnapshot, error)
}

type diskEntry struct {
	id       uint64
	path     string
	root     kvmgr.Root
	ids      []int
	classes  []kvmgr.ClassRun
	preamble bool
	rows     int
	bytes    int64
	last     uint64
	restores int
	created  time.Time
}

type diskTier struct {
	dir     string
	budget  int64
	used    int64
	codec   SnapshotCodec
	nextID  uint64
	entries []*diskEntry
}

// ConfigureDisk enables local SSD spillover for evicted prefix snapshots under dir, bounded by budget bytes.
// Passing dir == "", budget <= 0, or codec == nil disables disk spillover. Nil-safe.
func (s *Store) ConfigureDisk(dir string, budget int64, codec SnapshotCodec) error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.disk != nil {
		s.disk.clear()
		s.disk = nil
	}
	if dir == "" || budget <= 0 || codec == nil {
		return nil
	}
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return fmt.Errorf("kvsnap: create disk spill dir: %w", err)
	}
	s.disk = &diskTier{
		dir:    dir,
		budget: budget,
		codec:  codec,
	}
	return nil
}

func (d *diskTier) spill(x *Entry) (ok bool, evicted int) {
	if d == nil || x.Bytes() > d.budget {
		return false, 0
	}
	d.nextID++
	id := d.nextID
	finalPath := filepath.Join(d.dir, fmt.Sprintf("snap-%d.kvsnap", id))
	tmpPath := finalPath + ".tmp"

	f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return false, 0
	}
	bw := bufio.NewWriterSize(f, 64<<10)
	_, werr := bw.WriteString(diskMagic)
	if werr == nil {
		werr = d.codec.Marshal(x.Handle, bw)
	}
	if werr == nil {
		werr = bw.Flush()
	}
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		_ = os.Remove(tmpPath)
		return false, 0
	}
	fi, serr := os.Stat(tmpPath)
	if serr != nil || fi.Size() > d.budget {
		_ = os.Remove(tmpPath)
		return false, 0
	}
	if rerr := os.Rename(tmpPath, finalPath); rerr != nil {
		_ = os.Remove(tmpPath)
		return false, 0
	}

	fileBytes := fi.Size()
	for d.used+fileBytes > d.budget && len(d.entries) > 0 {
		d.removeAt(len(d.entries) - 1)
		evicted++
	}
	de := &diskEntry{
		id:       id,
		path:     finalPath,
		root:     x.Root,
		ids:      slices.Clone(x.IDs),
		classes:  slices.Clone(x.Classes),
		preamble: x.Preamble,
		rows:     x.Rows(),
		bytes:    fileBytes,
		last:     x.last,
		restores: x.restores,
		created:  x.created,
	}
	d.entries = append([]*diskEntry{de}, d.entries...)
	d.used += fileBytes
	return true, evicted
}

func (d *diskTier) removeAt(idx int) {
	de := d.entries[idx]
	d.entries = append(d.entries[:idx], d.entries[idx+1:]...)
	d.used -= de.bytes
	_ = os.Remove(de.path)
}

func (d *diskTier) clear() {
	if d == nil {
		return
	}
	for _, de := range d.entries {
		_ = os.Remove(de.path)
	}
	d.entries = nil
	d.used = 0
}

func (d *diskTier) selectAndDetach(root kvmgr.Root, prompt []int, currentReuse, minTail int, cm kvmgr.ClassMap, recurrent bool) (*diskEntry, int) {
	if d == nil || len(d.entries) == 0 {
		return nil, 0
	}
	type diskMatch struct {
		idx int
		lcp int
	}
	var cands []diskMatch
	for i, de := range d.entries {
		if de.root != root {
			continue
		}
		if n := kvmgr.CommonPrefixLen(de.ids, prompt); n >= kvmgr.BlockRows {
			cands = append(cands, diskMatch{idx: i, lcp: n})
		}
	}
	if len(cands) == 0 {
		return nil, 0
	}
	slices.SortStableFunc(cands, func(a, b diskMatch) int {
		return cmp.Compare(min(b.lcp, d.entries[b.idx].rows), min(a.lcp, d.entries[a.idx].rows))
	})

	n := len(prompt)
	for _, c := range cands {
		de := d.entries[c.idx]
		cq := min(c.lcp, de.rows) / kvmgr.BlockRows * kvmgr.BlockRows
		cq = min(cq, (n-1)/kvmgr.BlockRows*kvmgr.BlockRows)
		cq = cm.CapHit(n, cq)
		if cq <= currentReuse {
			continue
		}
		if recurrent && cq != de.rows {
			continue
		}
		if recurrent && n-cq < minTail {
			continue
		}
		if !ClassesEqual(ClipRuns(de.classes, cq), ClipRuns(cm.ColdClasses(n), cq)) {
			continue
		}
		d.entries = append(d.entries[:c.idx], d.entries[c.idx+1:]...)
		d.used -= de.bytes
		return de, cq
	}
	return nil, 0
}

func readSpilledSnapshot(path string, codec SnapshotCodec) (resident.KVSnapshot, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() {
		_ = f.Close()
		_ = os.Remove(path)
	}()

	br := bufio.NewReaderSize(f, 64<<10)
	var hdr [len(diskMagic)]byte
	if _, err := io.ReadFull(br, hdr[:]); err != nil {
		return nil, err
	}
	if string(hdr[:]) != diskMagic {
		return nil, errors.New("kvsnap: invalid disk snapshot header")
	}
	return codec.Unmarshal(br)
}
