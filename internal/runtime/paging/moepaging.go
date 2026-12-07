package paging

import (
	"fmt"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
	"runtime"
	"sync"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/mmap"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
)

// ExpertPager bounds the resident RAM of a MoE model's expert weights by paging them on demand out of the read-only.
// giw mapping (docs/ideas-weight-memory.md). The router's top-k selection is the demand signal: a 35B-A3B holds ~32 GB
// of experts but activates only K*L per token. The generic span-residency pager (touch faults in with WILLNEED, eviction
// over budget releases with DONTNEED) lives in aikit/mmap.SpanCache, which this pager runs with the frequency-aware
// EvictLeastRecent policy (newExpertPager). This type holds the MoE-specific half: which experts alias the mapping and
// the touch hook the router calls (moeMLP in mlp.go for [NumExperts]expertWeights families, gemma4MoEFFN for gemma4's
// fused gate||up + down experts). Releasing is lossless: the mapping is read-only and file-backed, so an evicted expert
// re-faults from disk and output stays bit-identical; only the cold-miss fault costs.
//
// Only experts whose quantized weights alias the mapping are managed; heap-backed weights (a GGUF load) and the
// always-on shared expert are left alone.
//
// Two backing modes, chosen once at build time (newExpertPager):
//   - mmap+madvise (the default except on darwin): cache aliases the read-only mapping directly, WILLNEED faults it in,
//     DONTNEED releases it. Zero-copy, but on darwin DONTNEED is a no-op (madvise_darwin.go), so this mode has no real
//     RAM cap on macOS.
//   - owned-buffer pread (the darwin default; Options.MoEPager elsewhere): pool holds a fixed set of owned buffers it
//     fills via pread, giving a firm cap on every platform at the cost of a memcpy per miss and losing .giw zero-copy
//     aliasing.
//
// Guarded by two mutexes (mu and readMu, below): the pager lives on *Model and StreamWeights supports concurrent decode
// streams, so its shared LRU state is locked (SpanCache is not internally locked, and pool needs protection for a
// different reason).
type ExpertPager struct {
	// mu guards touch()'s own mutation (cache.Touch or pool.ensure), held internally for the duration of that one call in
	// either mode. touch() is therefore safe to call from any goroutine with no outer locking
	// (TestExpertPager_concurrentNoRace). It does not by itself protect a caller's reads of the WeightMat fields after
	// touch() returns: see readMu.
	mu sync.Mutex
	// readMu is pool mode's additional requirement, on top of mu: a slot's owned buffer is
	// mutable storage a competing miss can refill mid-read, unlike an mmap alias (whose bytes
	// never move) — so pool-mode callers must hold readMu across touch() AND every subsequent
	// matmul read of the repointed WeightMat fields, for the duration of one MoE FFN call (see
	// expertBufferPool's doc comment). Lock/Unlock export this, in pool mode only. A distinct
	// mutex from mu (never nested on the same object).
	readMu   sync.Mutex
	cache    *mmap.SpanCache[unsafe.Pointer] // mmap+madvise mode; nil if pool is set
	pool     *ExpertBufferPool               // owned-buffer pread mode; nil if cache is set
	nExperts int                             // mapping-backed experts under management (for the banner)
	total    int64                           // total mapped expert bytes (for the banner)

	// minfltBase and majfltBase are the process-wide getrusage(RUSAGE_SELF) minor and major page-fault counts at pager
	// creation; faultDelta reports faults since. They are process-wide on purpose: getrusage cannot attribute a fault to a
	// mapping, so the delta is contaminated by whatever else the process does. That suits an A/B run with nothing else
	// happening, and it must not be read as per-pager. faultsOK false means the platform has no probe
	// (faultcount_other.go); pagerSummary then omits the term.
	minfltBase, majfltBase int64
	faultsOK               bool
	faultCounts            func() (int64, int64, bool)
}

// Lock and Unlock wrap Touch and the matmul reads that follow it, for the duration of one MoE FFN call (see readMu's doc
// comment). They exclude other streams only in pool mode, where a miss refills a slot in place. In mmap mode they do
// nothing: an expert's WeightMat aliases the read-only mapping and is never repointed, and an evicted page re-faults
// from the file with the same bytes, so concurrent streams' FFNs need not wait on each other. The mode is fixed at
// construction, so a Lock and its Unlock always agree.
func (p *ExpertPager) Lock() {
	if p.pool != nil {
		p.readMu.Lock()
	}
}

func (p *ExpertPager) Unlock() {
	if p.pool != nil {
		p.readMu.Unlock()
	}
}

// DefaultMoEPagerMode is the registered default pager mode: darwin, where MADV_DONTNEED is a no-op and mmap mode therefore
// cannot enforce its budget, gets the owned-buffer pool; every other platform keeps mmap mode, where DONTNEED works and
// the alias is free. It is the one source for the default: serve's --moe-pager default and a library Load with
// Options.MoEPager unset both resolve here.
func DefaultMoEPagerMode(goos string) string {
	if goos == "darwin" {
		return "pool"
	}
	return "mmap"
}

// UseMoEPagerPool reports whether the CPU expert pager uses the owned-buffer pool: an explicit
// Options.MoEPager wins; otherwise GOINFER_MOE_PREAD_CPU ("1"/"0") when set — preadCPU, read once at Load
// (loadKnob), so Options.Knobs can set it per model; otherwise the platform default.
func UseMoEPagerPool(opt, preadCPU string) bool {
	switch opt {
	case "pool":
		return true
	case "mmap":
		return false
	}
	switch preadCPU {
	case "1":
		return true
	case "0":
		return false
	}
	return DefaultMoEPagerMode(runtime.GOOS) == "pool"
}

// pagedExpertSpan is the part of wm the pager registers for one projection: its row4 span when present, which is the only one
// the M==1 decode kernel reads (MatmulBTW4A8Into), else its canonical span; nil for a weight the mapping does not back.
func pagedExpertSpan(wm *linalg.WeightMat, base, end uintptr) []byte {
	if s := wm.MappedSpanRow4(base, end); len(s) > 0 {
		return s
	}
	return wm.MappedSpan(base, end)
}

// forEachRoutedExpert calls fn once per routed expert of w with its identity key (the value the forward touches) and its
// projections: a Mixtral-style expert's gate, up and down, or a Gemma 4 expert's fused gate‖up and down (keyed by the
// gate‖up element, gemma4MoEFFN's identity). The always-on shared expert is not a routed expert.
func forEachRoutedExpert(w *darch.Weights, fn func(key unsafe.Pointer, wms ...*linalg.WeightMat)) {
	for li := range w.Layers {
		if w.Arch != nil && w.Arch.WeightLayerOf(li) != li {
			continue
		}
		exps := w.Layers[li].Experts
		for ei := range exps {
			ex := &exps[ei]
			fn(unsafe.Pointer(ex), &ex.Gate, &ex.Up, &ex.Down)
		}
		if gm := w.Layers[li].Gemma4MoE; gm != nil {
			for ei := range gm.ExpertsGateUp {
				fn(unsafe.Pointer(&gm.ExpertsGateUp[ei]), &gm.ExpertsGateUp[ei], &gm.ExpertsDown[ei])
			}
		}
	}
}

// MappedExpertBytes is a pager's expert accounting without building one: the routed-expert bytes mapping backs (the spans
// pagedExpertSpan picks), the largest expert, and how many experts it backs.
func MappedExpertBytes(w *darch.Weights, mapping []byte) (total, maxExpert int64, n int) {
	if w == nil || w.Arch == nil || w.Arch.MoE == nil || len(mapping) == 0 {
		return 0, 0, 0
	}
	base := uintptr(unsafe.Pointer(&mapping[0]))
	end := base + uintptr(len(mapping))
	forEachRoutedExpert(w, func(_ unsafe.Pointer, wms ...*linalg.WeightMat) {
		var b int64
		for _, wm := range wms {
			b += int64(len(pagedExpertSpan(wm, base, end)))
		}
		if b == 0 {
			return
		}
		total, n = total+b, n+1
		maxExpert = max(maxExpert, b)
	})
	return total, maxExpert, n
}

// PagerBudget is the byte budget a pager over total expert bytes takes when asked for budget: the request, or aikit's auto
// budget when it is 0, never more than exists and never less than one expert.
func PagerBudget(budget, total, maxExpert int64) int64 {
	if budget <= 0 {
		budget = mmap.AutoBudget()
	}
	return max(min(budget, total), maxExpert)
}

// NewExpertPager builds a pager over the experts of an mmap-backed MoE model, or returns nil when paging does not apply
// (not MoE, not mmap-backed, or no expert weights alias the mapping). budget <= 0 selects an automatic budget (about half
// of available RAM); it is clamped to [one expert, total expert bytes]. giwPath is the .giw file the mapping was built
// from (Model.GiwPath), used only when pool mode is requested, to open an independent fd for pread (the mmap's own fd is
// closed right after mapping).
func NewExpertPager(w *darch.Weights, mapping []byte, budget int64, giwPath string, pool bool, faultCounts func() (int64, int64, bool)) *ExpertPager {
	if w.Arch.MoE == nil || len(mapping) == 0 {
		return nil
	}
	base := uintptr(unsafe.Pointer(&mapping[0]))
	end := base + uintptr(len(mapping))

	type member struct {
		key   unsafe.Pointer
		spans [][]byte
	}
	var members []member
	var poolMembers []PoolMember
	var total, maxExpert int64
	// addExpert registers one expert under a stable identity (the address of its primary weight struct, the value the
	// forward touches), collecting only the projections that alias the mapping. MappedSpan returns nil for heap-backed
	// (GGUF) weights and the always-on shared expert, so those are skipped.
	//
	// A kind-4 tensor carries two on-disk representations,
	// but the M==1 decode kernel (MatmulBTW4A8Into) reads only row4 whenever it is present, and this arch's forward is
	// always M==1. Register only the span that will be read: row4 when present, canonical otherwise, never both.
	// SpanCache.Touch issues MADV_WILLNEED on every span under a key, so registering both prefetches both copies from disk
	// for twice the I/O per miss.
	addExpert := func(key unsafe.Pointer, wms ...*linalg.WeightMat) {
		var spans [][]byte
		var fields []ExpertField
		var n int64
		pageable := true
		for _, wm := range wms {
			s := pagedExpertSpan(wm, base, end)
			if len(s) == 0 {
				continue
			}
			spans = append(spans, s)
			n += int64(len(s))
			if f, ok := BuildExpertField(wm, base, end); ok {
				fields = append(fields, f)
			} else {
				pageable = false // a field that mapped for madvise purposes didn't resolve for pread — don't offer this member to pool mode
			}
		}
		if n == 0 {
			return // heap-backed — nothing to page
		}
		members = append(members, member{key, spans})
		if pageable && len(fields) == len(wms) {
			poolMembers = append(poolMembers, PoolMember{key, fields})
		}
		total += n
		if n > maxExpert {
			maxExpert = n
		}
	}
	forEachRoutedExpert(w, addExpert)
	if total == 0 {
		return nil // no mapping-backed experts to manage
	}
	budget = PagerBudget(budget, total, maxExpert)
	if faultCounts == nil {
		faultCounts = probe.FaultCounts
	}
	minfltBase, majfltBase, faultsOK := faultCounts()
	if pool && giwPath != "" && len(poolMembers) == len(members) {
		pool, err := NewExpertBufferPool(giwPath, poolMembers, budget, w.Arch.MoE.TopK)
		if err != nil {
			logs.Warnf("decoder: MoE pread pool init failed (%v), falling back to mmap paging", err)
		} else {
			return &ExpertPager{pool: pool, nExperts: len(poolMembers), total: total,
				minfltBase: minfltBase, majfltBase: majfltBase, faultsOK: faultsOK, faultCounts: faultCounts}
		}
	}
	// Frequency-aware (classic LRU tail) eviction: the router's demand is skewed frequency, not a scan, so the hot set must
	// stay resident. SpanCache's default is scan-resistant (evict-most-recent), right for a cyclic scan but evicting exactly
	// the hot experts here; EvictLeastRecent restores it (aikit mmap.EvictPolicy).
	cache := mmap.NewSpanCacheWithPolicy[unsafe.Pointer](budget, mmap.EvictLeastRecent)
	for _, m := range members {
		cache.Add(m.key, m.spans)
	}
	return &ExpertPager{cache: cache, nExperts: len(members), total: total,
		minfltBase: minfltBase, majfltBase: majfltBase, faultsOK: faultsOK, faultCounts: faultCounts}
}

// Touch records that the expert at key is needed now: it becomes most-recently-used and, if it was not resident, is
// faulted in (mmap mode, evicting the LRU tail to stay within budget) or refilled into an owned pread slot (pool mode).
// A no-op for experts the pager does not manage. Safe to call directly and concurrently (mu is held internally), but in
// pool mode the caller must also hold Lock() across this call and its subsequent reads of the repointed WeightMat
// fields, or a concurrent touch() can repoint them mid-read (see readMu).
func (p *ExpertPager) Touch(key unsafe.Pointer) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.pool != nil {
		if err := p.pool.Ensure(key); err != nil {
			// No error return here (matching the mmap path, which cannot fail either) --
			// a pread failure mid-forward isn't recoverable at this call depth. Leaving the
			// WeightMat fields at their last-good contents and logging is the least-bad
			// option; this should only happen on real I/O failure or on-disk corruption.
			logs.Warnf("decoder: MoE pread refill failed for expert: %v", err)
		}
		return
	}
	p.cache.Touch(key)
}

// Stats returns cumulative (hits, misses, evictions) over all touch calls. A
// non-zero eviction count means the budget was actually enforced (the LRU tail was
// released), as opposed to mere cold-start misses.
func (p *ExpertPager) Stats() (hits, misses, evictions int64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.pool != nil {
		return p.pool.Stats()
	}
	return p.cache.Stats()
}

// AdvisedBytes returns cumulative bytes fetched from disk over every miss: WILLNEED-hinted bytes in mmap mode, pread'd
// bytes in pool mode. It is a contamination-proof I/O check, independent of whatever else the machine's disk is doing: a
// member registering redundant spans (see addExpert) shows up directly as bytes-per-miss above the expected per-expert
// working set.
func (p *ExpertPager) AdvisedBytes() int64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.pool != nil {
		return p.pool.bytesRead
	}
	return p.cache.AdvisedBytes()
}

// FaultDelta reports this process's minor and major page faults since the pager was created, for comparing mmap mode
// (WILLNEED-triggered page faults) with pool mode (pread, which should add near none). The count is process-wide, not
// pager-attributed: see minfltBase.
func (p *ExpertPager) FaultDelta() (minflt, majflt int64, ok bool) {
	if !p.faultsOK {
		return 0, 0, false
	}
	fc := p.faultCounts
	if fc == nil {
		fc = probe.FaultCounts
	}
	nowMin, nowMaj, ok := fc()
	if !ok {
		return 0, 0, false
	}
	return nowMin - p.minfltBase, nowMaj - p.majfltBase, true
}

// Close releases the pager's resources — currently only meaningful in pool mode (the
// independent pread fd; mmap mode owns nothing beyond the mapping itself, which the caller
// unmaps separately).
func (p *ExpertPager) Close() error {
	if p.pool != nil {
		return p.pool.Close()
	}
	return nil
}

// Budget is the resident-bytes cap this pager was built with, in either mode; moeworkingset.go's working-set prediction
// asks it too, so the mode dispatch lives in one place.
func (p *ExpertPager) Budget() int64 {
	if p.pool != nil {
		return p.pool.Budget()
	}
	return p.cache.Budget()
}

// ExpertPagerSummary is a one-line description of a built pager for the load banner.
func ExpertPagerSummary(p *ExpertPager) string {
	if p == nil {
		return ""
	}
	mode := "mmap"
	if p.pool != nil {
		mode = "pread"
	}
	return fmt.Sprintf("expert paging (%s): %d experts, %s total, %s budget",
		mode, p.nExperts, mem.GiB(p.total), mem.GiB(p.Budget()))
}

// PoolMode reports whether this pager is backed by the owned-buffer pread pool.
func (p *ExpertPager) PoolMode() bool { return p.pool != nil }

// TotalMappedBytes returns the total mapped expert weight bytes under management.
func (p *ExpertPager) TotalMappedBytes() int64 { return p.total }

// ExpertCount returns the number of managed experts.
func (p *ExpertPager) ExpertCount() int { return p.nExperts }

// NewTestExpertPager wraps an already-built SpanCache or ExpertBufferPool for tests.
func NewTestExpertPager(cache *mmap.SpanCache[unsafe.Pointer], pool *ExpertBufferPool, faultCounts func() (int64, int64, bool)) *ExpertPager {
	if faultCounts == nil {
		faultCounts = probe.FaultCounts
	}
	minflt, majflt, ok := faultCounts()
	return &ExpertPager{
		cache:       cache,
		pool:        pool,
		minfltBase:  minflt,
		majfltBase:  majflt,
		faultsOK:    ok,
		faultCounts: faultCounts,
	}
}
