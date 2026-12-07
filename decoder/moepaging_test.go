package decoder

import (
	"context"
	"fmt"
	"github.com/townsendmerino/goinfer/internal/runtime/paging"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/mmap"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// The pager's generic span-residency cache (eviction over budget, WILLNEED/DONTNEED,
// stats) now lives in aikit/mmap.SpanCache and is gated there; the expert pager runs
// it with the frequency-aware policy (TestSpanCache_evictsLeastRecentWithPolicy),
// distinct from the ANN paths' scan-resistant default. The page-granular re-fault
// safety the whole pager rests on is gated by aikit's TestMadvise_dontneedRefaultsIntact.
// This file keeps only the goinfer-specific end-to-end gate.

// TestExpertPaging_bitExact is the end-to-end correctness gate for idea #2: paging
// experts out of the read-only mapping must not change a single output token. It
// loads a real large-expert MoE .giw (GOINFER_MOE_GIW) twice — fully resident and
// with a small expert-cache budget (forcing the LRU to evict and the decode to
// re-fault evicted experts) — and asserts the greedy decodes are byte-identical and
// that eviction actually happened (evictions > 0, not just cold-start misses).
// Skipped without the asset (no small MoE .giw round-trips on this box — the tiny
// hybrid fixture's DeltaNet weights aren't .giw-serializable and its experts are
// sub-page anyway).
func TestExpertPaging_bitExact(t *testing.T) {
	giwPath := os.Getenv("GOINFER_MOE_GIW")
	if giwPath == "" {
		t.Skip("set GOINFER_MOE_GIW=<large-expert MoE .giw> for the end-to-end paging gate")
	}

	full, err := Load(giwPath, Options{})
	if err != nil {
		t.Fatalf("load full .giw: %v", err)
	}
	defer full.Close()

	// A 512 MB expert cache is a small fraction of a multi-GB MoE, so the LRU evicts
	// across tokens and cold experts re-fault — exercising the path under test —
	// while still holding roughly a token's working set, so the decode stays fast
	// enough to run many tokens. (Correctness doesn't depend on the budget; this is
	// chosen to force eviction at a sane speed.)
	const budget = 512 << 20
	// AcceptSlowMoE: the 512 MB budget is chosen to FORCE eviction, which the load-time working-set guard
	// predicts is slower than its 2.0 tok/s floor on a big MoE; throughput is not what this gate checks, and
	// without it the load returns an error.
	paged, err := Load(giwPath, Options{StreamWeights: true, WeightCacheBytes: budget, AcceptSlowMoE: true})
	if err != nil {
		t.Fatalf("load paged .giw: %v", err)
	}
	defer paged.Close()
	if paged.pager == nil {
		t.Fatal("paged load built no pager (expected mmap-backed MoE experts)")
	}

	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8}
	a := greedyN(t, full, prompt, 24)
	b := greedyN(t, paged, prompt, 24)
	if len(a) == 0 {
		t.Fatal("no tokens generated")
	}
	if !slicesEqualInt(a, b) {
		t.Fatalf("paging changed the decode:\n full:  %v\n paged: %v", a, b)
	}
	hits, misses, evictions := paged.pager.Stats()
	if evictions == 0 {
		t.Fatalf("pager evicted nothing (hits=%d misses=%d) — budget too large to exercise eviction", hits, misses)
	}
	t.Logf("paged decode byte-identical over %d tokens at %d MB budget; pager hits=%d misses=%d evictions=%d (evict/re-fault proven lossless on a real %s MoE)",
		len(a), budget>>20, hits, misses, evictions, "35B-class")
}

// greedyN generates n tokens and, per-token, writes a live progress line straight to
// stderr (not t.Logf, which the testing package buffers until the whole test function
// returns — useless for a heavy-model test that can run tens of minutes with zero
// visibility otherwise). One line per token, cheap relative to the multi-second-per-token
// cost these paged/resident real-checkpoint tests already pay.
func greedyN(t *testing.T, m *Model, prompt []int, n int) []int {
	t.Helper()
	start := time.Now()
	out, gen := m.Generate(context.Background(), prompt, n, SamplingParams{Temperature: 0})
	var got []int
	for tok := range out {
		got = append(got, tok)
		fmt.Fprintf(os.Stderr, "  [%s] token %d/%d (id %d)\n", time.Since(start).Round(time.Second), len(got), n, tok)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("generate: %v", err)
	}
	return got
}

func slicesEqualInt(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// newRealMmapPager builds a real, working *expertPager over n keys, each backed by a
// genuinely mmap'd (file-backed) span of spanBytes — bypassing newExpertPager's own
// tensor-introspection (WeightMat.MappedSpan requires quantized storage AND a span that
// survives page-rounding, neither of which a tiny synthetic fixture's few-KB expert
// tensors can satisfy; see M-34's own investigation). SpanCache.Touch issues real
// MADV_WILLNEED/DONTNEED against these spans, so they must be real mmap'd, file-backed
// memory — not a heap slice, which DONTNEED would corrupt.
func newRealMmapPager(t *testing.T, keys []unsafe.Pointer, spanBytes int64) *expertPager {
	t.Helper()
	path := filepath.Join(t.TempDir(), "pager.bin")
	if err := os.WriteFile(path, make([]byte, spanBytes*int64(len(keys))), 0o644); err != nil {
		t.Fatalf("write backing file: %v", err)
	}
	data, err := mmap.MapReadOnly(path)
	if err != nil {
		t.Fatalf("mmap: %v", err)
	}
	t.Cleanup(func() { _ = mmap.Unmap(data) })
	// budget = one span: the smallest budget that can ever be resident, maximizing the
	// chance a touch is actually exercised (not just present).
	cache := mmap.NewSpanCacheWithPolicy[unsafe.Pointer](spanBytes, mmap.EvictLeastRecent)
	for i, k := range keys {
		cache.Add(k, [][]byte{data[int64(i)*spanBytes : int64(i+1)*spanBytes]})
	}
	return paging.NewTestExpertPager(cache, nil, processFaultCounts)
}

// TestExpertPaging_touchesEveryFamilyThatBuildsAPager pins that every family whose loader builds a pager
// also calls pager.touch from its own MoE forward loop. newExpertPager registers every w.Layers[li].Experts
// entry for any mmap-backed MoE, but a forward that indexes lw.Experts directly without touch enforces no RAM
// bound under -stream-weights while the banner claims one (gpt-oss, Llama 4 and Nemotron 3 Nano did this;
// audit M-34). It drives each family's real MoE forward function directly (hand-built minimal
// Architecture/LayerWeights, as TestNemotron3NanoMoE_forward does) with m.pager wired to a real mmap-backed
// pager keyed by the addresses (&lw.Experts[e]) the code touches, and asserts pager.Stats() shows nonzero
// hits+misses.
func TestExpertPaging_touchesEveryFamilyThatBuildsAPager(t *testing.T) {
	const hidden, inter = 2, 2
	newExperts := func() []archparts.ExpertWeights {
		return []archparts.ExpertWeights{
			{
				Gate: linalg.WrapF32([]float32{1, 0, 0, 1}, inter, hidden),
				Up:   linalg.WrapF32([]float32{1, 0, 0, 1}, inter, hidden),
				Down: linalg.WrapF32([]float32{1, 1, 1, 1}, hidden, inter),
			},
			{
				Gate: linalg.WrapF32([]float32{2, 0, 0, 2}, inter, hidden),
				Up:   linalg.WrapF32([]float32{2, 0, 0, 2}, inter, hidden),
				Down: linalg.WrapF32([]float32{1, 0, 0, 1}, hidden, inter),
			},
		}
	}
	keysOf := func(exps []archparts.ExpertWeights) []unsafe.Pointer {
		ks := make([]unsafe.Pointer, len(exps))
		for i := range exps {
			ks[i] = unsafe.Pointer(&exps[i])
		}
		return ks
	}

	t.Run("gpt-oss", func(t *testing.T) {
		experts := newExperts()
		arch := &darch.Architecture{
			HiddenDim: hidden,
			MoE:       &MoEConfig{NumExperts: 2, TopK: 2, IntermediateDim: inter},
			GPTOSS:    &archparts.GPTOSSParams{SwigluAlpha: 1.702, SwigluLimit: 7.0},
		}
		lw := &darch.LayerWeights{
			Router:  linalg.WrapF32([]float32{2, 0, 0, 1}, 2, hidden),
			Experts: experts,
		}
		pager := newRealMmapPager(t, keysOf(experts), 16384)
		m := &Model{be: &cpuBackend{}, w: &darch.Weights{Arch: arch}, pager: pager}
		if _, err := m.gptOssMoE([]float32{1, 1}, lw, arch); err != nil {
			t.Fatalf("gptOssMoE: %v", err)
		}
		hits, misses, _ := pager.Stats()
		if hits+misses == 0 {
			t.Fatal("pager.Stats() = 0 touches after gptOssMoE — gpt-oss still bypasses the pager (M-34)")
		}
		t.Logf("gpt-oss: hits=%d misses=%d", hits, misses)
	})

	t.Run("llama4", func(t *testing.T) {
		experts := newExperts()
		arch := &darch.Architecture{
			HiddenDim: hidden,
			MoE:       &MoEConfig{NumExperts: 2, TopK: 1, IntermediateDim: inter, SharedIntermediateDim: inter},
		}
		lw := &darch.LayerWeights{
			Router:  linalg.WrapF32([]float32{2, 0, 0, 1}, 2, hidden),
			Experts: experts,
			SharedExpert: archparts.ExpertWeights{
				Gate: linalg.WrapF32([]float32{1, 1, 1, 1}, inter, hidden),
				Up:   linalg.WrapF32([]float32{1, 1, 1, 1}, inter, hidden),
				Down: linalg.WrapF32([]float32{1, 0, 0, 1}, hidden, inter),
			},
		}
		pager := newRealMmapPager(t, keysOf(experts), 16384)
		m := &Model{be: &cpuBackend{}, pager: pager}
		out := make([]float32, hidden)
		m.llama4MoE([]float32{1, 1}, out, lw, arch)
		hits, misses, _ := pager.Stats()
		if hits+misses == 0 {
			t.Fatal("pager.Stats() = 0 touches after llama4MoE — Llama 4 still bypasses the pager (M-34)")
		}
		t.Logf("llama4: hits=%d misses=%d", hits, misses)
	})

	t.Run("nemotron3nano", func(t *testing.T) {
		experts := newExperts()
		arch := &darch.Architecture{
			HiddenDim: hidden,
			MoE: &MoEConfig{
				NumExperts: 2, TopK: 2, NormTopKProb: true, IntermediateDim: inter,
				RouterSigmoid: true, RoutedScale: 1.0,
			},
		}
		// nemotronExpertFFN reads only Up/Down (no Gate) — matches nemotronMoE's real shape.
		experts[0].Gate, experts[1].Gate = linalg.WeightMat{}, linalg.WeightMat{}
		lw := &darch.LayerWeights{
			Router:     linalg.WrapF32([]float32{2, 0, 0, 1}, 2, hidden),
			RouterBias: []float32{0, 0},
			Experts:    experts,
		}
		pager := newRealMmapPager(t, keysOf(experts), 16384)
		m := &Model{be: &cpuBackend{}, pager: pager}
		_ = m.nemotronMoE([]float32{1, 1}, lw, arch, hidden)
		hits, misses, _ := pager.Stats()
		if hits+misses == 0 {
			t.Fatal("pager.Stats() = 0 touches after nemotronMoE — Nemotron 3 Nano still bypasses the pager (M-34)")
		}
		t.Logf("nemotron3nano: hits=%d misses=%d", hits, misses)
	})

	t.Run("inkling2_loop", func(t *testing.T) {
		m, err := Load(inkling2TinyDir+"/inkling2-loop-tiny.gguf", Options{Quant: "int8", DirectLoad: true})
		if err != nil {
			t.Fatalf("load inkling2: %v", err)
		}
		defer m.Close()
		var keys []unsafe.Pointer
		for li := range m.w.Layers {
			if m.w.Arch.WeightLayerOf(li) != li {
				continue
			}
			for ei := range m.w.Layers[li].Experts {
				keys = append(keys, unsafe.Pointer(&m.w.Layers[li].Experts[ei]))
			}
		}
		pager := newRealMmapPager(t, keys, 16384)
		m.pager = pager
		if _, err := m.forward(3, m.NewCache(4)); err != nil {
			t.Fatalf("forward: %v", err)
		}
		hits, misses, evictions := pager.Stats()
		wantTouches := int64(m.w.Arch.NumLayers * m.w.Arch.MoE.TopK)
		if hits+misses != wantTouches {
			t.Fatalf("pager.Stats() = %d touches (hits=%d misses=%d), want %d across all visits", hits+misses, hits, misses, wantTouches)
		}
		if evictions == 0 {
			t.Fatalf("pager evicted nothing across %d visits", m.w.Arch.NumLayers)
		}
		t.Logf("inkling2_loop: hits=%d misses=%d evictions=%d", hits, misses, evictions)
	})
}

// TestExpertPager_deduplicatesLoopedPhysicalLayers verifies that MappedExpertBytes and NewExpertPager register each
// physical layer's experts once on an Inkling 2 loop model rather than once per visit.
func TestExpertPager_deduplicatesLoopedPhysicalLayers(t *testing.T) {
	const rows, cols, nExp = 256, 256, 2 // 64 KiB per int8 matrix (> 16 KiB arm64 page)
	perMat := rows * cols
	totalMats := 2 * nExp * 3 // 2 physical layers * 2 experts * 3 projections
	path := filepath.Join(t.TempDir(), "experts.bin")
	if err := os.WriteFile(path, make([]byte, totalMats*perMat), 0o644); err != nil {
		t.Fatal(err)
	}
	mapping, err := mmap.MapReadOnly(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = mmap.Unmap(mapping) })

	scales := make([]float32, rows)
	off := 0
	nextMat := func() linalg.WeightMat {
		b := mapping[off : off+perMat]
		off += perMat
		q8 := unsafe.Slice((*int8)(unsafe.Pointer(&b[0])), perMat)
		return linalg.WrapInt8(q8, scales, rows, cols, false)
	}
	ink := &archparts.Inkling2Params{
		PhysLayers: 2, SWA: []bool{true, false}, BlockSize: 1,
		LoopStart: 1, LoopEnd: 2, LoopPasses: 3, // physical layer 1 visited 3 times -> 4 visits total
	}
	phys := make([]darch.LayerWeights, 2)
	for l := range phys {
		phys[l].Experts = make([]archparts.ExpertWeights, nExp)
		for e := range nExp {
			phys[l].Experts[e] = archparts.ExpertWeights{Gate: nextMat(), Up: nextMat(), Down: nextMat()}
		}
	}
	visits := ink.Visits()
	layers := make([]darch.LayerWeights, len(visits))
	for v, vis := range visits {
		layers[v] = phys[vis.Phys]
	}
	w := &darch.Weights{
		Arch: &darch.Architecture{
			NumLayers: len(visits),
			MoE:       &MoEConfig{NumExperts: nExp, TopK: 1, IntermediateDim: rows},
			Inkling2:  ink,
		},
		Layers: layers,
	}
	_, _, count := paging.MappedExpertBytes(w, mapping)
	if want := 2 * nExp; count != want {
		t.Fatalf("MappedExpertBytes counted %d experts, want %d physical experts (not %d across %d visits)",
			count, want, len(visits)*nExp, len(visits))
	}
	p := paging.NewExpertPager(w, mapping, 0, path, false, nil)
	if p == nil {
		t.Fatal("NewExpertPager returned nil")
	}
	defer p.Close()
	if got, want := p.ExpertCount(), 2*nExp; got != want {
		t.Fatalf("NewExpertPager manages %d experts, want %d", got, want)
	}
}

// TestExpertBufferPool_capNeverExceedsBudget covers the direction decoder/moepool_test.go's pool tests do not:
// every slot-count test there is minSlots-driven (TestExpertBufferPool_topKNeverSelfEvicts gives a budget of
// ONE expert so minSlots has to override it); this gives a budget generous enough that IT, not minSlots,
// decides the slot count. Read moepool_test.go before adding pool tests here: most of a first pass duplicated it.

func TestExpertBufferPool_capNeverExceedsBudget(t *testing.T) {
	const nMembers, fieldBytes = 10, 64
	// newExpertBufferPool opens the path unconditionally (even though this test never calls
	// ensure(), so nothing is ever actually read from it) — a real, if empty-content, file is
	// still required for the constructor itself to succeed.
	path := filepath.Join(t.TempDir(), "pool.bin")
	if err := os.WriteFile(path, make([]byte, nMembers*fieldBytes), 0o644); err != nil {
		t.Fatalf("write backing file: %v", err)
	}
	ids := make([]int, nMembers)
	members := make([]poolMember, nMembers)
	for i := range nMembers {
		members[i] = poolMember{
			Key:    unsafe.Pointer(&ids[i]),
			Fields: []expertField{paging.NewInt8ExpertField(nil, int64(i*fieldBytes), fieldBytes, nil, 0, 0)},
		}
	}
	// budget for 3 slots' worth; minSlots=1 so the budget, not the floor, decides slot count.
	pool, err := paging.NewExpertBufferPool(path, members, int64(3*fieldBytes), 1)
	if err != nil {
		t.Fatalf("newExpertBufferPool: %v", err)
	}
	defer pool.Close()
	if got, want := pool.SlotCount(), 3; got != want {
		t.Fatalf("slot count = %d, want %d (budget/fieldBytes)", got, want)
	}
	if pool.Budget() != int64(3*fieldBytes) {
		t.Errorf("budget() = %d, want %d", pool.Budget(), 3*fieldBytes)
	}
}

// TestExpertPager_faultDelta gates the fault counter faultDelta() reports: loose on the EXACT count (real OS
// fault behavior is not something to pin a number to); it proves only that the deltas are non-negative and
// monotonically sane, and that it declines when the platform has no probe.
func TestExpertPager_faultDelta(t *testing.T) {
	const nKeys, spanBytes = 4, 16384
	ids := make([]int, nKeys)
	keys := make([]unsafe.Pointer, nKeys)
	for i := range keys {
		keys[i] = unsafe.Pointer(&ids[i])
	}
	pager := newRealMmapPager(t, keys, spanBytes)
	minflt, majflt, ok := pager.FaultDelta()
	if !ok {
		t.Skip("no fault-count probe on this platform (faultcount_other.go) — nothing to check")
	}
	if minflt < 0 || majflt < 0 {
		t.Fatalf("faultDelta returned negative counts: minflt=%d majflt=%d", minflt, majflt)
	}
	for _, k := range keys {
		pager.Touch(k)
	}
	minflt2, majflt2, ok2 := pager.FaultDelta()
	if !ok2 {
		t.Fatal("faultDelta became unavailable after touch() calls — was available before")
	}
	if minflt2 < minflt || majflt2 < majflt {
		t.Fatalf("fault counts went BACKWARDS after touching %d keys: before=(%d,%d) after=(%d,%d) — getrusage is documented cumulative-since-process-start, a decrease means something is wrong with the read, not with the machine",
			nKeys, minflt, majflt, minflt2, majflt2)
	}
}
