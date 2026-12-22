// Package sessions holds serve's prefix-keyed KV session LRU, tiered cold-disk demotion, and snapshot persistence.
package sessions

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/scheduler"
)

// LRU keeps up to size prefilled KV sessions and hands each request the one that already holds its prompt as a
// prefix, so a continuing chat (or an agent loop with a fixed system prompt and tool specs) prefills only the new
// suffix instead of the whole history. It is the serve layer over decoder.Session: the decoder does the exact prefix
// reuse, the LRU decides which session to reuse and which to evict.
//
// Not goroutine-safe. Every access, including the optional tiered-KV demotion (see EnableTiering) from its background
// ticker, must be serialized under the owner's lock, held around LRU operations only, not across a generation: a
// session a generation is using is checked out instead (see busy).
type LRU struct {
	model   *decoder.Model
	size    int
	capHint int
	fp      string             // model fingerprint stamped into / checked against snapshots
	adapter string             // compute-time LoRA adapter name bound to every session here; "" = base
	order   []*decoder.Session // most-recently-used first; resident in RAM; len <= size

	// Tiered KV: demote idle warm sessions from RAM to NVMe. The zero value is disabled, in which case behavior is
	// the plain RAM-only LRU. EnableTiering turns it on (demoteAfter > 0 is the switch).
	demoteAfter time.Duration                  // idle threshold; a session untouched this long is demoted
	demotedMax  int                            // cap on the on-disk cold tier (older cold sessions are evicted)
	dir         string                         // where cold blobs are written (the model's -session-dir subdir)
	cold        []*coldSession                 // demoted (on-disk) sessions, most-recently-demoted first
	touched     map[*decoder.Session]time.Time // last-acquire time per resident session
	seq         int                            // monotonic counter for unique cold-blob filenames
	now         func() time.Time               // clock seam (SetClock overrides in tests); defaults to time.Now

	// busy holds the sessions an in-flight generation has checked out. A busy session is never handed out, evicted,
	// demoted or saved, and its tokens are never read here (its generation is writing them) until Checkin.
	busy map[*decoder.Session]bool

	// first is the length of the first prompt of the conversation each resident session holds: kept by a request
	// that keeps all of it but its last token (that conversation's own continuation or rollback), set to the
	// prompt's length by any other. A session loaded from disk or faulted back from the cold tier has none (0)
	// before the request that takes it. PickFor reads it.
	first map[*decoder.Session]int

	// ephemeral marks sessions committed by read-only side requests so capacity evictions drop them ahead of
	// non-ephemeral conversations and main turns are not tie-blocked by ephemeral forks.
	ephemeral map[*decoder.Session]bool
}

// coldSession is a demoted session: its KV lives in a .giw-kv blob on disk and its RAM is freed. Only its token
// sequence (so the LRU can still prefix-match it) and the blob path stay resident.
type coldSession struct {
	tokens []int
	path   string
}

// ColdInfo describes one demoted on-disk session for tests and diagnostics.
type ColdInfo struct {
	Tokens []int
	Path   string
}

// KV snapshots and cold blobs are the conversation, not a cache of public data: a .giw-kv blob replays what the user
// said and what the model answered. They are written owner-only at both levels, directory and files, since a readable
// directory lists the session ids.
const (
	DirPerm  = 0o700
	FilePerm = 0o600
	SnapExt  = ".giw-kv"
)

// New returns an LRU holding up to size resident sessions for model m and fingerprint fp.
func New(m *decoder.Model, size, capHint int, fp string) *LRU {
	if size < 0 {
		size = 0
	}
	return &LRU{model: m, size: size, capHint: capHint, fp: fp, now: time.Now}
}

// SetAdapter binds every session created or restored by this LRU to the named compute-time LoRA adapter ("" for base).
func (l *LRU) SetAdapter(name string) { l.adapter = name }

// SetClock overrides the clock used for idle-demotion timestamps (for tests).
func (l *LRU) SetClock(now func() time.Time) { l.now = now }

// Order returns the current resident sessions, most recently used first.
func (l *LRU) Order() []*decoder.Session { return l.order }

// Busy reports whether s is currently checked out by an in-flight generation.
func (l *LRU) Busy(s *decoder.Session) bool { return l.busy[s] }

// FirstPrompt returns the recorded first-prompt length for resident session s (0 when unknown).
func (l *LRU) FirstPrompt(s *decoder.Session) int { return l.first[s] }

// Ephemeral reports whether s currently holds a read-only side request's state.
func (l *LRU) Ephemeral(s *decoder.Session) bool { return l.ephemeral[s] }

// Dir is the folder this LRU writes its cold blobs to, as EnableTiering set it ("" while tiering is off).
func (l *LRU) Dir() string { return l.dir }

// Cold returns the demoted on-disk sessions, most recently demoted first.
func (l *LRU) Cold() []ColdInfo {
	if len(l.cold) == 0 {
		return nil
	}
	out := make([]ColdInfo, len(l.cold))
	for i, c := range l.cold {
		out[i] = ColdInfo{Tokens: c.tokens, Path: c.path}
	}
	return out
}

// newSession creates an empty session bound to this LRU's compute-time adapter, so every session it hands out
// projects through the right fine-tune. Base LRUs (adapter == "") get a plain session. UseAdapter cannot fail here:
// the adapter was registered on the shared model at load, before any LRU referenced it.
func (l *LRU) newSession() *decoder.Session {
	s := l.model.NewSession(l.capHint)
	l.bindAdapter(s)
	return s
}

// bindAdapter activates this LRU's adapter on s (no-op for a base LRU). Applied to freshly created and
// fault-back-restored sessions alike, since a snapshot carries KV but not the active adapter.
func (l *LRU) bindAdapter(s *decoder.Session) {
	if l.adapter == "" {
		s.ClearAdapter()
		return
	}
	_ = s.UseAdapter(l.adapter)
}

// EnableTiering turns on tiered KV: resident sessions idle longer than after are demoted to .giw-kv blobs under dir
// (freeing RAM) and faulted back on the next matching request; capacity evictions also tier the coldest session to
// disk instead of discarding it. dir is the model's -session-dir subdir; max bounds the on-disk tier (oldest cold
// sessions beyond it are deleted). Stale cold blobs from a previous run are removed — the cold tier is in-process
// (the resident tier is what Save/Load persists across restarts). No-op when after <= 0 or size == 0.
func (l *LRU) EnableTiering(dir string, after time.Duration, max int) {
	if after <= 0 || l.size == 0 {
		return
	}
	if max < 1 {
		max = 1
	}
	l.dir, l.demoteAfter, l.demotedMax = dir, after, max
	if l.touched == nil {
		l.touched = make(map[*decoder.Session]time.Time, l.size)
	}
	// Drop any orphaned cold blobs from a prior process (not in our index).
	old, _ := filepath.Glob(filepath.Join(dir, "cold-*"+SnapExt))
	for _, p := range old {
		_ = os.Remove(p)
	}
}

// DropRewinds frees what every idle session keeps to go back past its sliding window (decoder.Session.DropRewind), and
// returns the bytes freed.
func (l *LRU) DropRewinds() int64 {
	var n int64
	for _, s := range l.order {
		if !l.busy[s] {
			n += s.DropRewind()
		}
	}
	return n
}

// tiering reports whether tiered KV is active.
func (l *LRU) tiering() bool { return l.demoteAfter > 0 }

// mark records that s was just acquired (for the idle-demotion clock). No-op when tiering is off.
func (l *LRU) mark(s *decoder.Session) {
	if l.touched != nil {
		l.touched[s] = l.now()
	}
}

// Acquire returns the session to generate prompt against and marks it most recently used. It reuses whichever
// session's stored tokens share the longest prefix with prompt, not only an exact continuation: the decoder's own
// rewindForReuse truncates that session's cache to the shared length and prefills just the divergent suffix. That
// covers a stop-string hit, a max_tokens cut mid-word, or an edited last message, each of which commits a few tokens
// the client's next prompt cannot reproduce. A prompt that merely shares a system-prompt preamble with some other
// conversation's session does not hijack it: BestExtend requires beating what that session shares with every other
// known session, so distinct conversations keep their own slots. Anything else gets a fresh slot, evicting the
// coldest idle session when full.
//
// With size 0 reuse is disabled: every call gets a throwaway session.
func (l *LRU) Acquire(prompt []int) *decoder.Session {
	return l.AcquireScope(prompt, false)
}

// AcquireScope is Acquire that marks read-only side requests ephemeral: when a spare or ephemeral slot is free, a
// read-only request leaves active conversations untouched and copies any shareable prefix into the ephemeral slot;
// subsequent evictions drop idle ephemeral sessions ahead of main conversations.
func (l *LRU) AcquireScope(prompt []int, readOnly bool) *decoder.Session {
	if l.size == 0 {
		return l.newSession()
	}
	hasSpare := len(l.order) < l.size || l.hasIdleEphemeral()
	lists, firsts := make([][]int, len(l.order)), make([]int, len(l.order))
	for i, s := range l.order {
		if l.busy[s] { // a busy session's tokens are being written by its own generation: never read them
			continue
		}
		if readOnly {
			if hasSpare && !l.ephemeral[s] {
				continue
			}
		} else if l.ephemeral[s] {
			continue
		}
		lists[i], firsts[i] = s.Tokens(), l.first[s]
	}
	var s *decoder.Session
	own := false
	wasMain := false
	if i := PickFor(lists, firsts, prompt, hasSpare); i >= 0 {
		own = scheduler.KeepsFirst(firsts[i], scheduler.CommonPrefix(lists[i], prompt))
		wasMain = !l.ephemeral[l.order[i]] && own
		moveToFront(l.order, i)
		l.mark(l.order[0])
		s = l.order[0]
	} else if !readOnly && l.tiering() {
		// No resident match. With tiered KV, the continuation may belong to a session
		// we demoted to disk — fault it back rather than re-prefilling from cold.
		s = l.faultBack(prompt)
	}
	if s == nil {
		donor, hit := l.donorFor(prompt)
		if donor != nil && len(l.order) >= l.size && l.coldestIdle() >= 0 && l.order[l.coldestIdle()] == donor {
			// the session fresh would evict holds the hit: take it in place, cut back to exactly the rows a copy gives
			moveToFront(l.order, slices.Index(l.order, donor))
			l.mark(donor)
			donor.KeepPrefix(hit)
			s = donor
		} else {
			s = l.fresh()
			if donor != nil && donor != s {
				if err := s.CopyPrefixFrom(donor, hit); err != nil {
					fmt.Fprintf(os.Stderr, "kv share: a copy was declined (%v); the rows were prefilled\n", err)
				}
			}
		}
	}
	if !own {
		if l.first == nil {
			l.first = map[*decoder.Session]int{}
		}
		l.first[s] = len(prompt)
	}
	if readOnly && !wasMain {
		if l.ephemeral == nil {
			l.ephemeral = map[*decoder.Session]bool{}
		}
		l.ephemeral[s] = true
	} else if !readOnly {
		delete(l.ephemeral, s)
	}
	l.checkout(s)
	return s
}

type session = decoder.Session

// ErrKVNoEvictDeclined aliases decoder.ErrKVNoEvictDeclined for callers of LRU.AcquireNoEvict.
var ErrKVNoEvictDeclined = decoder.ErrKVNoEvictDeclined

// AcquireNoEvict acquires a session for an ephemeral NoEvict request without evicting, overwriting, or demoting any
// non-ephemeral session. It returns a throwaway session when size == 0, reuses or resets an idle ephemeral session, or
// allocates into a free slot when len(order) < size. When every slot holds a non-ephemeral session (or all slots are
// busy), it returns (nil, decoder.ErrKVNoEvictDeclined) without mutating l.order, l.busy, or any session.
func (l *LRU) AcquireNoEvict(prompt []int) (*decoder.Session, error) {
	if l.size == 0 {
		return l.newSession(), nil
	}
	hasRoom := len(l.order) < l.size
	if !hasRoom && !l.hasIdleEphemeral() {
		return nil, decoder.ErrKVNoEvictDeclined
	}
	lists, firsts := make([][]int, len(l.order)), make([]int, len(l.order))
	for i, s := range l.order {
		if l.busy[s] || !l.ephemeral[s] {
			continue
		}
		lists[i], firsts[i] = s.Tokens(), l.first[s]
	}
	var s *decoder.Session
	own := false
	if i := PickFor(lists, firsts, prompt, true); i >= 0 {
		own = scheduler.KeepsFirst(firsts[i], scheduler.CommonPrefix(lists[i], prompt))
		moveToFront(l.order, i)
		l.mark(l.order[0])
		s = l.order[0]
	}
	if s == nil {
		donor, hit := l.donorFor(prompt)
		if donor != nil && !hasRoom && l.ephemeral[donor] && l.coldestIdle() >= 0 && l.order[l.coldestIdle()] == donor {
			moveToFront(l.order, slices.Index(l.order, donor))
			l.mark(donor)
			donor.KeepPrefix(hit)
			s = donor
		} else {
			s = l.freshNoEvict()
			if s == nil {
				return nil, decoder.ErrKVNoEvictDeclined
			}
			if donor != nil && donor != s {
				if err := s.CopyPrefixFrom(donor, hit); err != nil {
					fmt.Fprintf(os.Stderr, "kv share: a copy was declined (%v); the rows were prefilled\n", err)
				}
			}
		}
	}
	if !own {
		if l.first == nil {
			l.first = map[*decoder.Session]int{}
		}
		l.first[s] = len(prompt)
	}
	if l.ephemeral == nil {
		l.ephemeral = map[*decoder.Session]bool{}
	}
	l.ephemeral[s] = true
	l.checkout(s)
	return s, nil
}

func (l *LRU) freshNoEvict() *decoder.Session {
	if len(l.order) < l.size {
		s := l.newSession()
		l.order = append([]*decoder.Session{s}, l.order...)
		l.mark(s)
		return s
	}
	for i, s := range slices.Backward(l.order) {
		if !l.busy[s] && l.ephemeral[s] {
			s.Reset()
			moveToFront(l.order, i)
			l.mark(s)
			return s
		}
	}
	return nil
}

func (l *LRU) hasIdleEphemeral() bool {
	for _, s := range l.order {
		if !l.busy[s] && l.ephemeral[s] {
			return true
		}
	}
	return false
}

// donorFor is the idle session that can give prompt the most rows by copy (decoder.Session.SharedHit), and how many: a
// new conversation that opens like an earlier one then prefills only what differs. A busy session is never read; there
// is no donor when the model's sharing is off.
func (l *LRU) donorFor(prompt []int) (*decoder.Session, int) {
	if l.model.KVShareOff() {
		return nil, 0
	}
	hits, busy := make([]int, len(l.order)), l.busyFlags()
	for i, d := range l.order {
		if !busy[i] {
			hits[i] = d.SharedHit(prompt)
		}
	}
	i, hit := scheduler.PickDonor(hits, busy)
	if i < 0 {
		return nil, 0
	}
	return l.order[i], hit
}

// busyFlags is which sessions of order a generation holds, in order.
func (l *LRU) busyFlags() []bool {
	busy := make([]bool, len(l.order))
	for i, s := range l.order {
		busy[i] = l.busy[s]
	}
	return busy
}

// checkout marks s as held by an in-flight generation (see busy).
func (l *LRU) checkout(s *decoder.Session) {
	if l.busy == nil {
		l.busy = map[*decoder.Session]bool{}
	}
	l.busy[s] = true
}

// Checkin returns a session Acquire handed out, once its generation has finished with it (the generation's stream has
// closed, so the session is reconciled). Its idle clock restarts now. A transient session (fresh, with every resident
// one busy) was never in the LRU and is simply dropped.
func (l *LRU) Checkin(s *decoder.Session) {
	if s == nil {
		return
	}
	delete(l.busy, s)
	if slices.Contains(l.order, s) {
		l.mark(s)
	} else {
		delete(l.first, s)
		delete(l.ephemeral, s)
	}
}

// coldestIdle is the index of the least recently used session no generation holds, preferring ephemeral side-request
// sessions before non-ephemeral conversations, or -1 when every one is busy.
func (l *LRU) coldestIdle() int {
	for i, s := range slices.Backward(l.order) {
		if !l.busy[s] && l.ephemeral[s] {
			return i
		}
	}
	return scheduler.ColdestIdle(l.busyFlags())
}

// fresh returns an empty session at the front: a new one if there's room, else the evicted-and-reset coldest session
// (reusing its backing arrays). With tiered KV the coldest is first demoted to disk (so its KV survives, faultable on
// a later continuation) and its now-empty backing arrays reused for the new slot.
func (l *LRU) fresh() *decoder.Session {
	if len(l.order) < l.size {
		s := l.newSession()
		l.order = append([]*decoder.Session{s}, l.order...)
		l.mark(s)
		return s
	}
	c := l.coldestIdle()
	if c < 0 {
		// Every resident session is held by a running generation (reachable only when more generations run at once
		// than -kv-sessions keeps; serve caps -max-concurrent there). Serve this one from a transient session that
		// never joins the LRU, rather than take a session out from under a generation.
		return l.newSession()
	}
	if l.tiering() {
		if s, ok := l.tierOut(c); ok {
			s.Reset() // reuse the demoted session's backing arrays for the fresh slot
			l.order = append([]*decoder.Session{s}, l.order...)
			l.mark(s)
			return s
		}
		// coldest idle couldn't be tiered (non-persistable cache / IO error): fall
		// through to the original in-place reset eviction below.
	}
	s := l.order[c] // coldest idle
	s.Reset()
	moveToFront(l.order, c)
	l.mark(s)
	return s
}

// --- tiered KV: demote idle / overflow sessions to disk, fault back on demand ---

// DemoteIdle moves every resident session untouched for longer than demoteAfter into the on-disk cold tier, freeing
// its RAM, and returns the number demoted. The server calls it from a background ticker under the LRU lock; it is a
// no-op when tiering is off. Sessions whose cache cannot be serialized (a recurrent hybrid cache) are left resident.
func (l *LRU) DemoteIdle() int {
	if !l.tiering() {
		return 0
	}
	cutoff := l.now().Add(-l.demoteAfter)
	n := 0
	// Walk coldest->newest and remove in place; tierOut deletes index i, leaving
	// the lower indices we haven't visited yet unchanged.
	for i, v := range slices.Backward(l.order) {
		if l.busy[v] {
			continue // held by a running generation: never idle, never touched here
		}
		t, ok := l.touched[v]
		if ok && t.After(cutoff) {
			continue // still warm
		}
		if _, done := l.tierOut(i); done {
			n++ // freed session dropped (RAM reclaimed by GC), not reused
		}
	}
	return n
}

// tierOut snapshots order[i] to a fresh cold blob, removes it from the resident order, and records it in the cold
// tier. It returns the removed *decoder.Session (whose backing arrays the caller may Reset+reuse) and true on success.
// It returns (nil, false) without modifying order when the session is empty, its cache is non-persistable, or the
// write fails — the caller then keeps/evicts it the ordinary way.
func (l *LRU) tierOut(i int) (*decoder.Session, bool) {
	s := l.order[i]
	if len(s.Tokens()) == 0 {
		return nil, false // nothing worth preserving
	}
	blob := s.Snapshot(l.fp)
	if blob == nil {
		return nil, false // recurrent/hybrid cache: not persistable (Snapshot refuses)
	}
	if err := os.MkdirAll(l.dir, DirPerm); err != nil {
		fmt.Fprintf(os.Stderr, "tiered-kv: mkdir %s: %v\n", l.dir, err)
		return nil, false
	}
	l.seq++
	path := filepath.Join(l.dir, fmt.Sprintf("cold-%06d%s", l.seq, SnapExt))
	if err := os.WriteFile(path, blob, FilePerm); err != nil {
		fmt.Fprintf(os.Stderr, "tiered-kv: write %s: %v\n", path, err)
		return nil, false
	}
	l.cold = append([]*coldSession{{tokens: slices.Clone(s.Tokens()), path: path}}, l.cold...)
	l.order = append(l.order[:i], l.order[i+1:]...)
	delete(l.touched, s)
	delete(l.first, s)
	delete(l.ephemeral, s)
	l.evictColdOverflow()
	return s, true
}

// faultBack restores a demoted session whose tokens are a prefix of prompt, making room in the resident tier (tiering
// the coldest, or evicting it if that fails), and returns it marked most-recently-used. nil if no cold session matches
// or its blob is unreadable/stale (caller falls back to a cold prefill).
func (l *LRU) faultBack(prompt []int) *decoder.Session {
	lists := make([][]int, len(l.cold))
	for i, c := range l.cold {
		lists[i] = c.tokens
	}
	i := scheduler.BestExtend(lists, prompt)
	if i < 0 {
		return nil
	}
	c := l.cold[i]
	s, err := l.readCold(c)
	l.dropCold(i) // remove from index + delete blob whether or not it loaded
	if err != nil {
		fmt.Fprintf(os.Stderr, "tiered-kv: fault-back %s: %v\n", filepath.Base(c.path), err)
		return nil
	}
	l.makeRoom()
	l.order = append([]*decoder.Session{s}, l.order...)
	l.mark(s)
	return s
}

// readCold deserializes a cold session's blob back into a live *decoder.Session.
func (l *LRU) readCold(c *coldSession) (*decoder.Session, error) {
	data, err := os.ReadFile(c.path)
	if err != nil {
		return nil, err
	}
	s, err := l.model.LoadSession(data, l.fp)
	if err != nil {
		return nil, err
	}
	l.bindAdapter(s) // the snapshot restores its own adapter; this binds the LRU's, so a mismatch goes cold
	return s, nil
}

// makeRoom ensures the resident tier has space for one more session, tiering the coldest to disk (preferred) or, if
// that fails, evicting it outright.
func (l *LRU) makeRoom() {
	if len(l.order) < l.size {
		return
	}
	i := l.coldestIdle()
	if i < 0 {
		return // every resident session is busy: the LRU runs one over size until one is checked in and evicted
	}
	if _, ok := l.tierOut(i); ok {
		return
	}
	delete(l.touched, l.order[i]) // couldn't tier: drop the coldest idle session to free the slot
	delete(l.first, l.order[i])
	delete(l.ephemeral, l.order[i])
	l.order = append(l.order[:i], l.order[i+1:]...)
}

// dropCold removes cold[i] from the index and deletes its blob.
func (l *LRU) dropCold(i int) {
	_ = os.Remove(l.cold[i].path)
	l.cold = append(l.cold[:i], l.cold[i+1:]...)
}

// evictColdOverflow trims the cold tier to demotedMax, deleting the oldest blobs.
func (l *LRU) evictColdOverflow() {
	for len(l.cold) > l.demotedMax {
		l.dropCold(len(l.cold) - 1)
	}
}

// RemoveColdFiles deletes every cold blob this LRU has on disk (in-process tier teardown — the resident tier is what
// Save persists across restarts).
func (l *LRU) RemoveColdFiles() {
	for i := range l.cold {
		_ = os.Remove(l.cold[i].path)
	}
	l.cold = nil
}

// moveToFront promotes s[i] to index 0, shifting the rest right (LRU recency).
func moveToFront[T any](s []T, i int) {
	if i <= 0 {
		return
	}
	v := s[i]
	copy(s[1:i+1], s[:i])
	s[0] = v
}

// --- disk persistence (-session-dir) ---

// Save writes each live session to dir as a CRC-guarded .giw-kv snapshot, replacing any prior snapshots there. Each is
// stamped with the model fingerprint so a later load against a different model rejects it. Best-effort: a failed write
// is logged, not fatal — a snapshot is a cache, never a source of truth.
func (l *LRU) Save(dir string) error {
	if err := os.MkdirAll(dir, DirPerm); err != nil {
		return err
	}
	// Drop stale snapshots first so an eviction since last save doesn't leave an
	// orphan that reloads as a phantom session.
	old, _ := filepath.Glob(filepath.Join(dir, "session-*"+SnapExt))
	for _, p := range old {
		_ = os.Remove(p)
	}
	saved := 0
	for i, s := range l.order {
		if l.busy[s] || len(s.Tokens()) == 0 {
			continue // a busy session is mid-generation (a drained shutdown has none)
		}
		blob := s.Snapshot(l.fp)
		if blob == nil {
			// Snapshot refuses recurrent state (Mamba-2 / DeltaNet / LFM2 conv / MLA latent), which cannot be
			// restored from a KV blob.
			continue
		}
		p := filepath.Join(dir, fmt.Sprintf("session-%02d%s", i, SnapExt))
		if err := os.WriteFile(p, blob, FilePerm); err != nil {
			fmt.Fprintf(os.Stderr, "session snapshot %s: %v\n", p, err)
			continue
		}
		saved++
	}
	fmt.Fprintf(os.Stderr, "saved %d KV session(s) to %s\n", saved, dir)
	return nil
}

// Load restores sessions from dir's .giw-kv snapshots (most positions first, up to size). Snapshots from a different
// model/geometry are skipped with a log, not an error. Returns the number loaded.
func (l *LRU) Load(dir string) int {
	paths, _ := filepath.Glob(filepath.Join(dir, "session-*"+SnapExt))
	slices.Sort(paths) // session-00 first
	loaded := 0
	for _, p := range paths {
		if len(l.order) >= l.size {
			break
		}
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		s, err := l.model.LoadSession(data, l.fp)
		if err != nil {
			fmt.Fprintf(os.Stderr, "skip %s: %v\n", filepath.Base(p), err)
			continue
		}
		l.bindAdapter(s) // the snapshot restores its own adapter; this binds the LRU's, so a mismatch goes cold
		l.order = append(l.order, s)
		loaded++
	}
	if loaded > 0 {
		fmt.Fprintf(os.Stderr, "restored %d KV session(s) from %s\n", loaded, dir)
	}
	return loaded
}

// DirOK rejects an obviously-unsafe -session-dir (a path that exists but isn't a directory).
func DirOK(dir string) error {
	if dir == "" {
		return nil
	}
	if fi, err := os.Stat(dir); err == nil && !fi.IsDir() {
		return fmt.Errorf("-session-dir %q is not a directory", dir)
	}
	return nil
}

// Pick is scheduler.PickSession with no first prompts known.
func Pick(lists [][]int, prompt []int, spare bool) int {
	return scheduler.PickSession(lists, nil, prompt, spare)
}

// PickFor is scheduler.PickSession: the session Acquire reuses for prompt, or -1 for a fresh one.
func PickFor(lists [][]int, firsts []int, prompt []int, spare bool) int {
	return scheduler.PickSession(lists, firsts, prompt, spare)
}
