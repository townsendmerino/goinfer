package decoder

import (
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"math"
	"math/rand"
	"runtime"
	"sync/atomic"
	"testing"
)

// syntheticGroupedArch returns an Architecture whose GQA ratio is exactly attnGroupedNEONSize (6), the group
// size aikit's NEON port covers, so a test against it exercises kvAttend.groupedHeads rather than silently falling
// back to kvAttend.oneHead (bit-identity would hide a dispatch that never happened).
func syntheticGroupedArch(hd int) *darch.Architecture {
	return &darch.Architecture{
		NumHeads:   attnGroupedNEONSize * 2, // two kv heads' worth
		NumKVHeads: 2,
		HeadDim:    hd,
		AttnScale:  1 / math.Sqrt(float64(hd)),
	}
}

func syntheticDecodeCache(t *testing.T, arch *darch.Architecture, nKeys int, seed int64) (*KVCache, []float32) {
	t.Helper()
	kvDim := arch.NumKVHeads * arch.HeadDim
	cache := NewKVCache(1, arch.NumKVHeads, arch.HeadDim, 0, nKeys+1, nil)
	rng := rand.New(rand.NewSource(seed))
	for range nKeys {
		k := make([]float32, kvDim)
		v := make([]float32, kvDim)
		for j := range k {
			k[j] = float32(rng.NormFloat64()) * 0.1
			v[j] = float32(rng.NormFloat64()) * 0.1
		}
		cache.Append(0, k, v)
	}
	q := make([]float32, arch.NumHeads*arch.HeadDim)
	for i := range q {
		q[i] = float32(rng.NormFloat64()) * 0.1
	}
	return cache, q
}

func runDecodeAttend(t *testing.T, arch *darch.Architecture, cache *KVCache, q []float32, nKeys int) []float32 {
	t.Helper()
	hd := arch.HeadDim
	qDim := arch.NumHeads * hd
	keys, vals := cache.Keys(0), cache.Vals(0)
	ctx := make([]float32, qDim)
	pool := []headWorkerScratch{{
		QH: make([]float32, hd), CH: make([]float32, hd),
		Scores:      make([]float32, nKeys),
		AvAcc:       make([]float64, hd),
		GroupScores: make([]float32, nKeys*attnGroupedNEONSize),
		GroupCtx:    make([]float32, hd*attnGroupedNEONSize),
		GroupAvAcc:  make([]float64, hd*attnGroupedNEONSize),
	}}
	// pos = nKeys-1 (0-indexed): this decode step attends to every key already
	// appended, matching attendToken's own convention (Append happens
	// before the attend for the position being decoded).
	attendBatchedHeads(q, ctx, keys, vals, 0, cache, 0, nKeys-1, 1, true, arch, true, pool)
	return ctx
}

// withGroupedKernels forces the grouped path's platform gate on for one test: these tests exist to exercise and
// wire-prove the grouped path (Go fallback included), whatever this architecture's shipped default is.
func withGroupedKernels(t *testing.T) {
	t.Helper()
	prev := cpuengine.AttnGroupedKernels
	cpuengine.AttnGroupedKernels = true
	t.Cleanup(func() { cpuengine.AttnGroupedKernels = prev })
}

// TestAttendGroupedHeads_matchesPerHead pins two things: the grouped path is bit-identical to the per-head path
// (compared directly, not against a stored golden), and the wiring proof, that attnGroupedRuns is nonzero with
// grouping on at a shape that is actually eligible for it.
func TestAttendGroupedHeads_matchesPerHead(t *testing.T) {
	withGroupedKernels(t)
	arch := syntheticGroupedArch(64)
	const nKeys = 200 // >= attnGroupedMinKeys, so the grouped path is eligible
	cache, q := syntheticDecodeCache(t, arch, nKeys, 0x5119)

	t.Setenv("GOINFER_ATTN_GROUPED", "0")
	before := atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
	ungrouped := runDecodeAttend(t, arch, cache, q, nKeys)
	if got := atomic.LoadInt64(&cpuengine.AttnGroupedRuns) - before; got != 0 {
		t.Fatalf("GOINFER_ATTN_GROUPED=0: attnGroupedRuns advanced by %d, want 0", got)
	}

	t.Setenv("GOINFER_ATTN_GROUPED", "1")
	before = atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
	grouped := runDecodeAttend(t, arch, cache, q, nKeys)
	// Two kv heads' worth of grouped calls, one per kv head (NumKVHeads=2).
	if got := atomic.LoadInt64(&cpuengine.AttnGroupedRuns) - before; got != int64(arch.NumKVHeads) {
		t.Fatalf("GOINFER_ATTN_GROUPED=1: attnGroupedRuns advanced by %d, want %d (one per kv head) — the grouped path did not actually run", got, arch.NumKVHeads)
	}

	for i := range ungrouped {
		if math.Float32bits(ungrouped[i]) != math.Float32bits(grouped[i]) {
			t.Fatalf("idx %d: ungrouped %v (%08x) vs grouped %v (%08x) — not bit-identical",
				i, ungrouped[i], math.Float32bits(ungrouped[i]), grouped[i], math.Float32bits(grouped[i]))
		}
	}
}

// TestAttendGroupedHeads_belowNWinGateStaysUngrouped is the nWin gate check: below attnGroupedMinKeys the grouped
// path must not run even when enabled.
func TestAttendGroupedHeads_belowNWinGateStaysUngrouped(t *testing.T) {
	arch := syntheticGroupedArch(64)
	nKeys := attnGroupedMinKeys - 1
	cache, q := syntheticDecodeCache(t, arch, nKeys, 0x511A)

	t.Setenv("GOINFER_ATTN_GROUPED", "1")
	before := atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
	runDecodeAttend(t, arch, cache, q, nKeys)
	if got := atomic.LoadInt64(&cpuengine.AttnGroupedRuns) - before; got != 0 {
		t.Fatalf("nKeys=%d (< attnGroupedMinKeys=%d), GOINFER_ATTN_GROUPED=1: attnGroupedRuns advanced by %d, want 0 — the nWin gate did not hold",
			nKeys, attnGroupedMinKeys, got)
	}
}

// TestAttendGroupedHeads_concurrentWorkers exercises the ACTUAL fan-out path (len(pool) > 1, one goroutine per
// worker) rather than the serial pool[0] arm every other test in this file takes: `go test -race` must see the
// concurrent grouped calls' writes, which a single-slot pool never reaches. Two workers, two kv heads: each
// worker's contiguous head range is exactly one kv group, so both take the grouped path.
func TestAttendGroupedHeads_concurrentWorkers(t *testing.T) {
	withGroupedKernels(t)
	arch := syntheticGroupedArch(64)
	const nKeys = 200
	cache, q := syntheticDecodeCache(t, arch, nKeys, 0x511C)
	hd := arch.HeadDim
	qDim := arch.NumHeads * hd
	keys, vals := cache.Keys(0), cache.Vals(0)

	newPool := func() []headWorkerScratch {
		pool := make([]headWorkerScratch, arch.NumKVHeads)
		for i := range pool {
			pool[i] = headWorkerScratch{
				QH: make([]float32, hd), CH: make([]float32, hd),
				Scores:      make([]float32, nKeys),
				AvAcc:       make([]float64, hd),
				GroupScores: make([]float32, nKeys*attnGroupedNEONSize),
				GroupCtx:    make([]float32, hd*attnGroupedNEONSize),
				GroupAvAcc:  make([]float64, hd*attnGroupedNEONSize),
			}
		}
		// Arm B (kvAttend.groupedLayer) uses pool[0] as the "leader" slot holding
		// the full-width combined buffers every worker's slice scatters into
		// — see headWorkerScratch's own doc. Only slot 0 needs them.
		pool[0].GroupScoresCombined = make([]float32, nKeys*attnGroupedNEONSize)
		return pool
	}

	t.Setenv("GOINFER_ATTN_GROUPED", "0")
	ungrouped := make([]float32, qDim)
	attendBatchedHeads(q, ungrouped, keys, vals, 0, cache, 0, nKeys-1, 1, true, arch, true, newPool())

	t.Setenv("GOINFER_ATTN_GROUPED", "1")
	before := atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
	grouped := make([]float32, qDim)
	attendBatchedHeads(q, grouped, keys, vals, 0, cache, 0, nKeys-1, 1, true, arch, true, newPool())
	if got := atomic.LoadInt64(&cpuengine.AttnGroupedRuns) - before; got != int64(arch.NumKVHeads) {
		t.Fatalf("concurrent workers: attnGroupedRuns advanced by %d, want %d", got, arch.NumKVHeads)
	}

	for i := range ungrouped {
		if math.Float32bits(ungrouped[i]) != math.Float32bits(grouped[i]) {
			t.Fatalf("idx %d: ungrouped %v vs grouped %v — not bit-identical under concurrent fan-out", i, ungrouped[i], grouped[i])
		}
	}
}

// TestAttendGroupedLayer_manyWorkers exercises Arm B (kvAttend.groupedLayer)
// with a full-size worker pool (maxAttnWorkers=6) and shapes that do NOT
// divide evenly by the worker count (nKeys=203, hd=97), so the QK key-range
// and AV dim-range splits both have a ragged last slice — exactly where an
// off-by-one in runSplit's range arithmetic or the scatter-copy offsets
// would show up. Compares directly against the ungrouped per-head path,
// not a stored golden.
func TestAttendGroupedLayer_manyWorkers(t *testing.T) {
	withGroupedKernels(t)
	arch := syntheticGroupedArch(97) // hd=97: not a multiple of 6, forces a ragged AV dim split
	const nKeys = 203                // not a multiple of 6 either, and >= attnGroupedMinKeys
	cache, q := syntheticDecodeCache(t, arch, nKeys, 0x511D)
	hd := arch.HeadDim
	qDim := arch.NumHeads * hd
	keys, vals := cache.Keys(0), cache.Vals(0)

	newPool := func(n int) []headWorkerScratch {
		pool := make([]headWorkerScratch, n)
		for i := range pool {
			pool[i] = headWorkerScratch{
				QH: make([]float32, hd), CH: make([]float32, hd),
				Scores:      make([]float32, nKeys),
				AvAcc:       make([]float64, hd),
				GroupScores: make([]float32, nKeys*attnGroupedNEONSize),
				GroupCtx:    make([]float32, hd*attnGroupedNEONSize),
				GroupAvAcc:  make([]float64, hd*attnGroupedNEONSize),
			}
		}
		pool[0].GroupScoresCombined = make([]float32, nKeys*attnGroupedNEONSize)
		return pool
	}

	t.Setenv("GOINFER_ATTN_GROUPED", "0")
	ungrouped := make([]float32, qDim)
	attendBatchedHeads(q, ungrouped, keys, vals, 0, cache, 0, nKeys-1, 1, true, arch, true, newPool(1))

	t.Setenv("GOINFER_ATTN_GROUPED", "1")
	pool := newPool(maxAttnWorkers)
	before := atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
	grouped := make([]float32, qDim)
	attendBatchedHeads(q, grouped, keys, vals, 0, cache, 0, nKeys-1, 1, true, arch, true, pool)
	if got := atomic.LoadInt64(&cpuengine.AttnGroupedRuns) - before; got != int64(arch.NumKVHeads) {
		t.Fatalf("attnGroupedRuns advanced by %d, want %d — Arm B did not fire as expected", got, arch.NumKVHeads)
	}

	for i := range ungrouped {
		if math.Float32bits(ungrouped[i]) != math.Float32bits(grouped[i]) {
			t.Fatalf("idx %d: ungrouped %v vs grouped(ArmB) %v — not bit-identical with a ragged key/dim split", i, ungrouped[i], grouped[i])
		}
	}
}

// TestAttendGroupedHeads_wrongGroupSizeStaysUngrouped: a GQA ratio the grouped kernels gain nothing at must never take the grouped
// path, even above the key-count floor and with grouping enabled. Three heads a group gain nothing on any architecture, and 2, 4 and
// 8 nothing outside amd64.
func TestAttendGroupedHeads_wrongGroupSizeStaysUngrouped(t *testing.T) {
	withGroupedKernels(t)
	groups := []int{1, 3}
	if runtime.GOARCH != "amd64" {
		groups = append(groups, 2, 4, 8)
	}
	for _, group := range groups {
		arch := &darch.Architecture{NumHeads: 2 * group, NumKVHeads: 2, HeadDim: 64, AttnScale: 1 / math.Sqrt(64)}
		const nKeys = 200
		cache, q := syntheticDecodeCache(t, arch, nKeys, 0x511B)

		t.Setenv("GOINFER_ATTN_GROUPED", "1")
		before := atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
		runDecodeAttend(t, arch, cache, q, nKeys)
		if got := atomic.LoadInt64(&cpuengine.AttnGroupedRuns) - before; got != 0 {
			t.Fatalf("group=%d: AttnGroupedRuns advanced by %d, want 0", group, got)
		}
	}
}

// TestAttendGroupedHeads_amd64Groups: on amd64 2, 4 and 8 heads a group take the grouped path too, f32 and binary16 cache, one
// worker and many, and equal the per-head path bit for bit. The head widths cover value slices that divide the head evenly (64,
// 128), leave a short last slice (72) and cannot be cut in whole blocks at all (97).
func TestAttendGroupedHeads_amd64Groups(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("only amd64 groups 2, 4 and 8 heads")
	}
	withGroupedKernels(t)
	const nKeys = 203
	for _, group := range []int{2, 4, 8} {
		for _, hd := range []int{64, 72, 97, 128} {
			for _, f16 := range []bool{false, true} {
				arch := &darch.Architecture{NumLayers: 1, NumHeads: 2 * group, NumKVHeads: 2, HeadDim: hd, AttnScale: 1 / math.Sqrt(float64(hd))}
				kvDim, qDim := arch.NumKVHeads*hd, arch.NumHeads*hd
				cc := cpuengine.NewCacheForArch(arch, nKeys+1, false, f16, nil)
				rng := rand.New(rand.NewSource(int64(0x5140 + 1000*group + hd)))
				draw := func(n int) []float32 {
					x := make([]float32, n)
					for i := range x {
						x[i] = float32(rng.NormFloat64()) * 0.1
					}
					return x
				}
				for range nKeys {
					cc.Append(0, draw(kvDim), draw(kvDim))
				}
				q := draw(qDim)
				ap := cpuengine.AttnParamsFor(arch, cc, true)
				syncCPUHooks()
				run := func(workers int) []float32 {
					pool := make([]headWorkerScratch, workers)
					for i := range pool { // no grouped scratch: the path grows its own
						pool[i] = headWorkerScratch{QH: make([]float32, hd), CH: make([]float32, hd), Scores: make([]float32, nKeys), AvAcc: make([]float64, hd)}
					}
					ctx := make([]float32, qDim)
					rs := cc.RowStride(kvDim)
					if f16 {
						cpuengine.AttendBatchedHeadsKV(q, ctx, nil, nil, cc.KeysH[0][:nKeys*rs], cc.ValsH[0][:nKeys*rs], rs, 0, cc, 0, nKeys-1, 1, ap, arch, true, pool)
					} else {
						k, v, _ := cc.LayerRows(0, kvDim)
						cpuengine.AttendBatchedHeadsKV(q, ctx, k[:nKeys*rs], v[:nKeys*rs], nil, nil, rs, 0, cc, 0, nKeys-1, 1, ap, arch, true, pool)
					}
					return ctx
				}
				t.Setenv("GOINFER_ATTN_GROUPED", "0")
				want := run(1)
				t.Setenv("GOINFER_ATTN_GROUPED", "1")
				for _, workers := range []int{1, maxAttnWorkers} {
					before := atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
					got := run(workers)
					if n := atomic.LoadInt64(&cpuengine.AttnGroupedRuns) - before; n != int64(arch.NumKVHeads) {
						t.Fatalf("group=%d hd=%d f16=%v workers=%d: AttnGroupedRuns advanced by %d, want %d", group, hd, f16, workers, n, arch.NumKVHeads)
					}
					for i := range want {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("group=%d hd=%d f16=%v workers=%d idx=%d: grouped %v, per head %v", group, hd, f16, workers, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

// TestAttendGroupedHeads_f16AndGroup7 verifies that grouped GQA decode attention dispatches and stays bit-identical
// to the ungrouped per-head path for binary16 KV caches (KVQF16, CPU --kv auto's default) across both G=6 and G=7.
func TestAttendGroupedHeads_f16AndGroup7(t *testing.T) {
	withGroupedKernels(t)
	const nKeys, hd = 203, 64
	for _, group := range []int{6, 7} {
		arch := &darch.Architecture{
			NumLayers:  1,
			NumHeads:   group * 2,
			NumKVHeads: 2,
			HeadDim:    hd,
			AttnScale:  1 / math.Sqrt(float64(hd)),
		}
		kvDim := arch.NumKVHeads * hd
		cc := cpuengine.NewCacheForArch(arch, nKeys+1, false, true, nil)
		rng := rand.New(rand.NewSource(int64(0x5130 + group)))
		for range nKeys {
			k, v := make([]float32, kvDim), make([]float32, kvDim)
			for j := range k {
				k[j] = float32(rng.NormFloat64()) * 0.1
				v[j] = float32(rng.NormFloat64()) * 0.1
			}
			cc.Append(0, k, v)
		}
		q := make([]float32, arch.NumHeads*hd)
		for i := range q {
			q[i] = float32(rng.NormFloat64()) * 0.1
		}
		newPool := func(n int) []headWorkerScratch {
			pool := make([]headWorkerScratch, n)
			for i := range pool {
				pool[i] = headWorkerScratch{
					QH: make([]float32, hd), CH: make([]float32, hd),
					Scores:      make([]float32, nKeys),
					AvAcc:       make([]float64, hd),
					GroupScores: make([]float32, nKeys*group),
					GroupCtx:    make([]float32, hd*group),
					GroupAvAcc:  make([]float64, hd*group),
				}
			}
			pool[0].GroupScoresCombined = make([]float32, arch.NumKVHeads*group*nKeys)
			return pool
		}
		rs := cc.RowStride(kvDim)
		keysH, valsH := cc.KeysH[0][:nKeys*rs], cc.ValsH[0][:nKeys*rs]
		qDim := arch.NumHeads * hd
		ap := cpuengine.AttnParamsFor(arch, cc, true)
		syncCPUHooks()

		t.Setenv("GOINFER_ATTN_GROUPED", "0")
		ungrouped := make([]float32, qDim)
		cpuengine.AttendBatchedHeadsKV(q, ungrouped, nil, nil, keysH, valsH, rs, 0, cc, 0, nKeys-1, 1, ap, arch, true, newPool(1))

		for _, workers := range []int{1, maxAttnWorkers} {
			t.Setenv("GOINFER_ATTN_GROUPED", "1")
			before := atomic.LoadInt64(&cpuengine.AttnGroupedRuns)
			grouped := make([]float32, qDim)
			cpuengine.AttendBatchedHeadsKV(q, grouped, nil, nil, keysH, valsH, rs, 0, cc, 0, nKeys-1, 1, ap, arch, true, newPool(workers))
			if got := atomic.LoadInt64(&cpuengine.AttnGroupedRuns) - before; got != int64(arch.NumKVHeads) {
				t.Fatalf("group=%d workers=%d f16: AttnGroupedRuns advanced by %d, want %d", group, workers, got, arch.NumKVHeads)
			}
			for i := range ungrouped {
				if math.Float32bits(ungrouped[i]) != math.Float32bits(grouped[i]) {
					t.Fatalf("group=%d workers=%d idx=%d: ungrouped %08x vs grouped %08x", group, workers, i, math.Float32bits(ungrouped[i]), math.Float32bits(grouped[i]))
				}
			}
		}
	}
}
