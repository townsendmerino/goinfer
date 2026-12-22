package kvsnap

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

const (
	diskWriterQueueCap = 4
	staleTmpAge        = 5 * time.Minute
)

// SnapshotCodec serializes and restores a resident.KVSnapshot for persistent disk storage.
type SnapshotCodec interface {
	Marshal(snap resident.KVSnapshot, w io.Writer) error
	Unmarshal(r io.Reader) (resident.KVSnapshot, error)
}

type diskEntry struct {
	key      [sha256.Size]byte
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

type diskPending struct {
	key      [sha256.Size]byte
	root     kvmgr.Root
	ids      []int
	classes  []kvmgr.ClassRun
	preamble bool
	rows     int
	done     chan struct{}
}

type diskWriteJob struct {
	key       [sha256.Size]byte
	tmpPath   string
	finalPath string
	meta      diskMeta
	entry     *Entry
	handle    resident.KVSnapshot
	maxBytes  int64
	protected map[[sha256.Size]byte]struct{}
	done      chan struct{}
}

type diskTier struct {
	dir         string
	shardDir    string
	fingerprint [sha256.Size]byte
	budget      int64
	used        int64
	tick        uint64
	codec       SnapshotCodec
	entries     []*diskEntry
	pending     map[[sha256.Size]byte]*diskPending
	writeCh     chan diskWriteJob
	tmpSeq      atomic.Uint64
	closed      bool
	closeDone   chan struct{}
	closeOnce   sync.Once
	wg          sync.WaitGroup
}

// ConfigureDisk enables persistent sharded disk storage under dir for evicted snapshots,
// write-through Preamble snapshots, and live host snapshots flushed on Close/ReleaseAll, bounded
// by budget bytes and isolated by fingerprint. Boot indexing reads only fixed headers and metadata
// without loading payload bytes into RAM or GPU memory. Passing dir == "", budget <= 0, or
// codec == nil drains any active writer and disables disk storage without deleting persisted files.
// Nil-safe.
func (s *Store) ConfigureDisk(dir string, budget int64, fingerprint string, codec SnapshotCodec) error {
	if s == nil {
		return nil
	}
	s.diskOpMu.Lock()
	defer s.diskOpMu.Unlock()

	if old := s.detachDisk(); old != nil {
		old.stopWriter()
	}
	if dir == "" || budget <= 0 || codec == nil {
		return nil
	}
	fp := diskFingerprintHash(fingerprint)
	fp16 := hex.EncodeToString(fp[:8])
	shardDir := filepath.Join(dir, fp16)
	if err := os.MkdirAll(shardDir, 0o750); err != nil {
		return fmt.Errorf("kvsnap: create disk spill dir: %w", err)
	}

	sweepLegacyTopLevel(dir)
	entries, used, toRemove := scanShardDir(shardDir, fp, budget)
	for _, p := range toRemove {
		_ = os.Remove(p)
	}

	d := &diskTier{
		dir:         dir,
		shardDir:    shardDir,
		fingerprint: fp,
		budget:      budget,
		used:        used,
		tick:        uint64(len(entries)),
		codec:       codec,
		entries:     entries,
		pending:     make(map[[sha256.Size]byte]*diskPending),
		writeCh:     make(chan diskWriteJob, diskWriterQueueCap),
		closeDone:   make(chan struct{}),
	}
	d.wg.Add(1)
	go d.writerLoop(s)

	s.mu.Lock()
	s.disk = d
	s.mu.Unlock()
	return nil
}

// FlushDisk blocks until all queued asynchronous disk writes (including any active Close flush)
// have finished committing. Nil-safe.
func (s *Store) FlushDisk() {
	if s == nil {
		return
	}
	for {
		s.mu.Lock()
		if cd := s.closingDisk; cd != nil {
			wait := cd.closeDone
			s.mu.Unlock()
			<-wait
			continue
		}
		d := s.disk
		if d == nil || len(d.pending) == 0 {
			s.mu.Unlock()
			return
		}
		var done chan struct{}
		for _, pe := range d.pending {
			done = pe.done
			break
		}
		s.mu.Unlock()
		<-done
	}
}

// PurgeDisk flushes pending disk writes, empties the disk index, and removes this store's
// persisted snapshot files from its shard directory without touching other models' shards.
// Nil-safe.
func (s *Store) PurgeDisk() {
	if s == nil {
		return
	}
	s.FlushDisk()
	s.mu.Lock()
	d := s.disk
	if d == nil {
		s.mu.Unlock()
		return
	}
	shardDir := d.shardDir
	paths := make([]string, 0, len(d.entries))
	for _, de := range d.entries {
		paths = append(paths, de.path)
	}
	d.entries = nil
	d.used = 0
	s.mu.Unlock()

	for _, p := range paths {
		_ = os.Remove(p)
	}
	if ents, err := os.ReadDir(shardDir); err == nil {
		for _, ent := range ents {
			if ent.IsDir() {
				continue
			}
			name := ent.Name()
			if strings.HasSuffix(name, ".kvsnap") || strings.Contains(name, ".tmp.") || strings.HasSuffix(name, ".tmp") {
				_ = os.Remove(filepath.Join(shardDir, name))
			}
		}
	}
}

func (s *Store) detachDisk() *diskTier {
	for {
		s.mu.Lock()
		if cd := s.closingDisk; cd != nil {
			wait := cd.closeDone
			s.mu.Unlock()
			<-wait
			continue
		}
		d := s.disk
		if d != nil {
			d.closed = true
			s.disk = nil
		}
		s.mu.Unlock()
		return d
	}
}

func (d *diskTier) waitPending(s *Store) {
	for {
		s.mu.Lock()
		if len(d.pending) == 0 {
			s.mu.Unlock()
			return
		}
		var done chan struct{}
		for _, pe := range d.pending {
			done = pe.done
			break
		}
		s.mu.Unlock()
		<-done
	}
}

// closeDiskAndFlushLiveLocked flushes live RAM snapshots in MRU order and shuts down the active
// disk tier. Must be called with s.diskOpMu held.
func (s *Store) closeDiskAndFlushLiveLocked() {
	s.mu.Lock()
	d := s.disk
	if d == nil {
		s.mu.Unlock()
		return
	}
	d.closed = true
	s.disk = nil
	s.closingDisk = d
	live := slices.Clone(s.list)
	s.mu.Unlock()
	defer func() {
		d.stopWriter()
		s.mu.Lock()
		if s.closingDisk == d {
			s.closingDisk = nil
		}
		s.mu.Unlock()
		close(d.closeDone)
	}()

	// Finish any already-queued writes before sizing the remaining disk budget for live RAM entries.
	d.waitPending(s)

	// Move live RAM entries that are already on disk ahead of older disk entries so new writes
	// during Close never evict a live RAM snapshot before evicting stale disk-only snapshots.
	s.mu.Lock()
	for i := len(live) - 1; i >= 0; i-- {
		x := live[i]
		if x.ramDetached {
			continue
		}
		key := diskContentKey(d.fingerprint, x.Root, x.IDs, x.Classes, x.Rows(), x.Preamble)
		if existing := d.findEntryLocked(key); existing != nil {
			d.touchLocked(existing)
		}
	}
	s.mu.Unlock()

	protected := make(map[[sha256.Size]byte]struct{}, len(live))
	var protectedBytes int64
	var keptPaths []string

	for _, x := range live {
		s.mu.Lock()
		if x.ramDetached {
			s.mu.Unlock()
			continue
		}
		rows := x.Rows()
		key := diskContentKey(d.fingerprint, x.Root, x.IDs, x.Classes, rows, x.Preamble)
		if _, dup := protected[key]; dup {
			s.mu.Unlock()
			continue
		}
		if existing := d.findEntryLocked(key); existing != nil {
			if protectedBytes+existing.bytes <= d.budget {
				protected[key] = struct{}{}
				protectedBytes += existing.bytes
				keptPaths = append(keptPaths, existing.path)
			}
			s.mu.Unlock()
			continue
		}
		avail := d.budget - protectedBytes
		if avail < int64(2*diskPageAlign) || x.Bytes() > avail {
			s.mu.Unlock()
			continue
		}
		protSnap := maps.Clone(protected)
		job := d.prepareJobLocked(s, x, key, rows, avail, protSnap)
		s.mu.Unlock()

		// Safe blocking send outside s.mu: Close owns d exclusively and writerLoop drains writeCh.
		d.writeCh <- job
		<-job.done

		s.mu.Lock()
		if committed := d.findEntryLocked(key); committed != nil {
			protected[key] = struct{}{}
			protectedBytes += committed.bytes
			keptPaths = append(keptPaths, committed.path)
		}
		s.mu.Unlock()
	}

	if len(keptPaths) > 0 {
		// Step forward from now so flushed live entries stay strictly newer than any previously
		// spilled stale entries while preserving MRU order (keptPaths[0] newest).
		base := time.Now()
		n := len(keptPaths)
		for rank, p := range keptPaths {
			t := base.Add(time.Duration(n-rank) * 100 * time.Microsecond)
			_ = os.Chtimes(p, t, t)
		}
	}
}

func (d *diskTier) stopWriter() {
	if d == nil {
		return
	}
	d.closeOnce.Do(func() {
		close(d.writeCh)
	})
	d.wg.Wait()
}

func sweepLegacyTopLevel(dir string) {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, ent := range ents {
		if ent.IsDir() {
			continue
		}
		name := ent.Name()
		if strings.HasPrefix(name, "snap-") && (strings.HasSuffix(name, ".kvsnap") || strings.HasSuffix(name, ".kvsnap.tmp")) {
			_ = os.Remove(filepath.Join(dir, name))
		}
	}
}

func scanShardDir(shardDir string, expectedFP [sha256.Size]byte, budget int64) (entries []*diskEntry, used int64, toRemove []string) {
	ents, err := os.ReadDir(shardDir)
	if err != nil {
		return nil, 0, nil
	}
	ownPIDTag := fmt.Sprintf(".tmp.%d.", os.Getpid())
	type scanned struct {
		entry *diskEntry
		mtime time.Time
	}
	var found []scanned
	seen := make(map[[sha256.Size]byte]int)

	for _, ent := range ents {
		if ent.IsDir() {
			continue
		}
		name := ent.Name()
		path := filepath.Join(shardDir, name)
		if strings.HasSuffix(name, ".tmp") || strings.Contains(name, ".tmp.") {
			info, ierr := ent.Info()
			stale := strings.HasSuffix(name, ".tmp") ||
				strings.Contains(name, ownPIDTag) ||
				(ierr == nil && time.Since(info.ModTime()) > staleTmpAge)
			if stale {
				toRemove = append(toRemove, path)
			}
			continue
		}
		if !strings.HasSuffix(name, ".kvsnap") {
			continue
		}
		hdr, meta, fileBytes, rerr := readDiskHeaderAndMeta(path, expectedFP)
		if rerr != nil {
			if errors.Is(rerr, errDiskFingerprintMismatch) {
				continue
			}
			toRemove = append(toRemove, path)
			continue
		}
		info, ierr := ent.Info()
		mtime := meta.Created
		if ierr == nil {
			mtime = info.ModTime()
		}
		de := &diskEntry{
			key:      hdr.ContentKey,
			path:     path,
			root:     meta.Root,
			ids:      meta.IDs,
			classes:  meta.Classes,
			preamble: meta.Preamble,
			rows:     meta.Rows,
			bytes:    fileBytes,
			restores: meta.Restores,
			created:  meta.Created,
		}
		if prevIdx, dup := seen[de.key]; dup {
			if mtime.After(found[prevIdx].mtime) {
				toRemove = append(toRemove, found[prevIdx].entry.path)
				found[prevIdx] = scanned{entry: de, mtime: mtime}
			} else {
				toRemove = append(toRemove, path)
			}
			continue
		}
		seen[de.key] = len(found)
		found = append(found, scanned{entry: de, mtime: mtime})
	}

	slices.SortFunc(found, func(a, b scanned) int {
		if c := b.mtime.Compare(a.mtime); c != 0 {
			return c
		}
		if c := b.entry.created.Compare(a.entry.created); c != 0 {
			return c
		}
		return cmp.Compare(a.entry.path, b.entry.path)
	})

	entries = make([]*diskEntry, 0, len(found))
	for _, sc := range found {
		if used+sc.entry.bytes > budget {
			toRemove = append(toRemove, sc.entry.path)
			continue
		}
		entries = append(entries, sc.entry)
		used += sc.entry.bytes
	}
	n := uint64(len(entries))
	for i, de := range entries {
		de.last = n - uint64(i)
	}
	return entries, used, toRemove
}

func (d *diskTier) findEntryLocked(key [sha256.Size]byte) *diskEntry {
	for _, de := range d.entries {
		if de.key == key {
			return de
		}
	}
	return nil
}

func (d *diskTier) touchLocked(de *diskEntry) {
	d.tick++
	de.last = d.tick
	idx := slices.Index(d.entries, de)
	if idx > 0 {
		copy(d.entries[1:idx+1], d.entries[:idx])
		d.entries[0] = de
	}
}

func (d *diskTier) removeByKeyLocked(key [sha256.Size]byte) (string, bool) {
	for i, de := range d.entries {
		if de.key == key {
			d.entries = append(d.entries[:i], d.entries[i+1:]...)
			d.used -= de.bytes
			if d.used < 0 {
				d.used = 0
			}
			return de.path, true
		}
	}
	return "", false
}

func (d *diskTier) prepareJobLocked(
	s *Store,
	x *Entry,
	key [sha256.Size]byte,
	rows int,
	maxBytes int64,
	protected map[[sha256.Size]byte]struct{},
) diskWriteJob {
	keyHex := hex.EncodeToString(key[:])
	finalPath := filepath.Join(d.shardDir, keyHex+".kvsnap")
	seq := d.tmpSeq.Add(1)
	tmpPath := filepath.Join(d.shardDir, fmt.Sprintf(".%s.tmp.%d.%d", keyHex, os.Getpid(), seq))
	done := make(chan struct{})
	ids := slices.Clone(x.IDs)
	classes := slices.Clone(x.Classes)
	x.inFlightWrites++
	d.pending[key] = &diskPending{
		key:      key,
		root:     x.Root,
		ids:      ids,
		classes:  classes,
		preamble: x.Preamble,
		rows:     rows,
		done:     done,
	}
	s.st.Spilled++
	return diskWriteJob{
		key:       key,
		tmpPath:   tmpPath,
		finalPath: finalPath,
		meta: diskMeta{
			Root:     x.Root,
			Classes:  classes,
			IDs:      ids,
			Rows:     rows,
			Preamble: x.Preamble,
			Restores: x.restores,
			Created:  x.created,
		},
		entry:     x,
		handle:    x.Handle,
		maxBytes:  maxBytes,
		protected: protected,
		done:      done,
	}
}

// enqueueLocked attempts a non-blocking enqueue of x to the bounded background writer.
// When accepted, x.inFlightWrites is incremented so x.Handle stays alive until both RAM and
// the background writer are done with it. Must be called with s.mu held.
func (d *diskTier) enqueueLocked(s *Store, x *Entry) bool {
	if d == nil || d.closed || x.Bytes() > d.budget || uint64(d.budget) < 2*diskPageAlign {
		return false
	}
	rows := x.Rows()
	key := diskContentKey(d.fingerprint, x.Root, x.IDs, x.Classes, rows, x.Preamble)
	if existing := d.findEntryLocked(key); existing != nil {
		d.touchLocked(existing)
		return false
	}
	if _, inFlight := d.pending[key]; inFlight {
		return false
	}

	job := d.prepareJobLocked(s, x, key, rows, d.budget, nil)
	select {
	case d.writeCh <- job:
		return true
	default:
		delete(d.pending, key)
		x.inFlightWrites--
		if s.st.Spilled > 0 {
			s.st.Spilled--
		}
		s.st.Declined["disk_busy"]++
		return false
	}
}

func (d *diskTier) writerLoop(s *Store) {
	defer d.wg.Done()
	for job := range d.writeCh {
		d.executeJob(s, job)
	}
}

func (d *diskTier) executeJob(s *Store, job diskWriteJob) {
	var releaseOnce sync.Once
	release := func() {
		releaseOnce.Do(func() {
			var shouldRelease bool
			if job.entry != nil {
				s.mu.Lock()
				job.entry.inFlightWrites--
				if job.entry.ramDetached && job.entry.inFlightWrites == 0 && !job.entry.handleReleased {
					job.entry.handleReleased = true
					shouldRelease = true
				}
				s.mu.Unlock()
			} else {
				shouldRelease = true
			}
			if shouldRelease && job.handle != nil {
				job.handle.Release()
			}
		})
	}
	defer release()

	maxBytes := job.maxBytes
	if maxBytes <= 0 || maxBytes > d.budget {
		maxBytes = d.budget
	}
	fileBytes, err := writeDiskSnapshotFile(
		job.tmpPath,
		job.finalPath,
		d.fingerprint,
		job.key,
		job.meta,
		job.handle,
		d.codec,
		maxBytes,
		release,
	)
	// Ensure inFlightWrites is decremented and any deferred Handle.Release completes
	// BEFORE close(job.done) wakes FlushDisk/Close callers (including on early errors).
	release()

	var toRemove []string
	s.mu.Lock()
	delete(d.pending, job.key)
	if err != nil {
		if s.st.Spilled > 0 {
			s.st.Spilled--
		}
		if errors.Is(err, errDiskOversized) {
			s.st.Declined["disk_budget"]++
		} else {
			s.st.Declined["disk_write"]++
		}
	} else {
		var committed bool
		toRemove, committed = d.insertCommittedLocked(job, fileBytes)
		if committed {
			s.st.DiskEvicted += len(toRemove)
		} else {
			if s.st.Spilled > 0 {
				s.st.Spilled--
			}
			s.st.Declined["disk_budget"]++
		}
	}
	s.mu.Unlock()

	close(job.done)
	for _, p := range toRemove {
		_ = os.Remove(p)
	}
}

func (d *diskTier) insertCommittedLocked(job diskWriteJob, fileBytes int64) ([]string, bool) {
	_, _ = d.removeByKeyLocked(job.key)
	if d.used+fileBytes > d.budget {
		var evictable int64
		for _, e := range d.entries {
			if _, prot := job.protected[e.key]; !prot {
				evictable += e.bytes
			}
		}
		if d.used-evictable+fileBytes > d.budget {
			return []string{job.finalPath}, false
		}
	}
	var evicted []string
	for d.used+fileBytes > d.budget && len(d.entries) > 0 {
		victimIdx := -1
		for i := len(d.entries) - 1; i >= 0; i-- {
			if _, prot := job.protected[d.entries[i].key]; !prot {
				victimIdx = i
				break
			}
		}
		if victimIdx < 0 {
			return append(evicted, job.finalPath), false
		}
		last := d.entries[victimIdx]
		d.entries = append(d.entries[:victimIdx], d.entries[victimIdx+1:]...)
		d.used -= last.bytes
		if d.used < 0 {
			d.used = 0
		}
		evicted = append(evicted, last.path)
	}
	d.tick++
	de := &diskEntry{
		key:      job.key,
		path:     job.finalPath,
		root:     job.meta.Root,
		ids:      job.meta.IDs,
		classes:  job.meta.Classes,
		preamble: job.meta.Preamble,
		rows:     job.meta.Rows,
		bytes:    fileBytes,
		last:     d.tick,
		restores: job.meta.Restores,
		created:  job.meta.Created,
	}
	d.entries = append([]*diskEntry{de}, d.entries...)
	d.used += fileBytes
	return evicted, true
}

func (d *diskTier) selectLocked(root kvmgr.Root, prompt []int, currentReuse, minTail int, cm kvmgr.ClassMap, recurrent bool) (de *diskEntry, pendingDone chan struct{}, cq int) {
	if d == nil || (len(d.entries) == 0 && len(d.pending) == 0) {
		return nil, nil, 0
	}
	type diskCand struct {
		entry   *diskEntry
		pending *diskPending
		rows    int
		classes []kvmgr.ClassRun
		lcp     int
	}
	var cands []diskCand
	for _, e := range d.entries {
		if e.root != root {
			continue
		}
		if n := kvmgr.CommonPrefixLen(e.ids, prompt); n >= kvmgr.BlockRows {
			cands = append(cands, diskCand{
				entry:   e,
				rows:    e.rows,
				classes: e.classes,
				lcp:     n,
			})
		}
	}
	for _, pe := range d.pending {
		if pe.root != root {
			continue
		}
		if n := kvmgr.CommonPrefixLen(pe.ids, prompt); n >= kvmgr.BlockRows {
			cands = append(cands, diskCand{
				pending: pe,
				rows:    pe.rows,
				classes: pe.classes,
				lcp:     n,
			})
		}
	}
	if len(cands) == 0 {
		return nil, nil, 0
	}
	slices.SortStableFunc(cands, func(a, b diskCand) int {
		return cmp.Compare(min(b.lcp, b.rows), min(a.lcp, a.rows))
	})

	n := len(prompt)
	for _, c := range cands {
		q := min(c.lcp, c.rows) / kvmgr.BlockRows * kvmgr.BlockRows
		q = min(q, (n-1)/kvmgr.BlockRows*kvmgr.BlockRows)
		q = cm.CapHit(n, q)
		if q <= currentReuse {
			continue
		}
		if recurrent && q != c.rows {
			continue
		}
		if recurrent && n-q < minTail {
			continue
		}
		if !ClassesEqual(ClipRuns(c.classes, q), ClipRuns(cm.ColdClasses(n), q)) {
			continue
		}
		if c.pending != nil {
			return nil, c.pending.done, 0
		}
		return c.entry, nil, q
	}
	return nil, nil, 0
}
