package mem

import (
	"fmt"
	"math/rand/v2"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

// genDevice is a generated DeviceLoad on its backend's tier: KV linear per position (on Metal's 8-position grid), or (CUDA,
// CtxSearch) whole 64-position blocks beside a constant, so non-decreasing either way; a third of the loads are MoE. Only Metal
// holds a host copy.
func genDevice(r *rand.Rand) (DeviceLoad, PlanRequest) {
	be := []string{"cpu", "cuda", "metal", "webgpu"}[r.IntN(4)]
	l := DeviceLoad{Backend: be, Tier: map[string]Tier{"cpu": HostAnon, "cuda": VRAM, "metal": Unified, "webgpu": VRAM}[be],
		DenseBytes: r.Int64N(16 * genGiB), CtxStep: 1}
	perPos := r.Int64N(1<<18) + 1
	l.KV = func(ctx int) int64 { return perPos * int64(ctx) }
	switch be {
	case "cuda":
		base := r.Int64N(64 << 20)
		l.CtxSearch, l.FixedSlack = true, r.Int64N(256<<20)
		l.KV = func(ctx int) int64 { return base + perPos*64*int64((ctx+63)/64) }
	case "metal":
		l.CtxStep, l.CtxCeiling = 8, []int{16384, 32768}[r.IntN(2)]
		l.HostFixed = r.Int64N(4 * genGiB)
	case "webgpu":
		l.CtxCeiling = []int{16384, 32768, 65536}[r.IntN(3)]
	}
	if r.IntN(3) == 0 {
		l.NExperts, l.TopK = []int{8, 64, 128}[r.IntN(3)], []int{2, 8}[r.IntN(2)]
		l.ExpertBytesFull = int64(l.NExperts) * (r.Int64N(64<<20) + 1)
		if be == "metal" {
			all := l.HostFixed + r.Int64N(genGiB)
			l.HostAll = func() int64 { return all }
		}
	}
	req := PlanRequest{Ctx: []int{4096, 16384, 32768, 131072}[r.IntN(4)], CtxPinned: r.IntN(3) == 0, Slots: []int{0, 0, 16}[r.IntN(3)],
		ExtraBytes: []int64{0, 256 << 20}[r.IntN(2)]}
	return l, req
}

func planAnswer(p DevicePlan) string {
	return fmt.Sprintf("%d %d %d %d %d %d %q", p.Placement, p.Ctx, p.Slots, p.ExpertBytesUsed, p.KVBytes, p.HostCopyBytes, p.Reason)
}

func metalAnswer(a MetalCtx) string {
	return fmt.Sprintf("%d %d %d %q", a.Ctx, a.Slots, a.KVBytes, a.Why)
}

// genMetalCtx is a generated Metal context query on a Metal load (linear KV on the 8-position grid). Each early answer (fit off,
// paged experts, an unknown budget, no resident path, a candidate at the floor) is drawn rarely, so most draws run the search.
func genMetalCtx(r *rand.Rand) MetalCtxLoad {
	l, _ := genDevice(r)
	perPos := r.Int64N(1<<18) + 1
	l.Backend, l.Tier, l.CtxStep, l.CtxCeiling, l.CtxSearch, l.FixedSlack = "metal", Unified, 8, 32768, false, 0
	l.KV = func(ctx int) int64 { return perPos * int64((ctx+7)/8*8) }
	if l.HostAll == nil && l.NExperts > 0 {
		all := l.HostFixed + r.Int64N(genGiB)
		l.HostAll = func() int64 { return all }
	}
	rare := func() bool { return r.IntN(20) == 0 }
	return MetalCtxLoad{Load: l, KVSlot: l.KV, Floor: 4096, Candidate: []int{8192, 16384, 16384, 512}[r.IntN(4)], Lower: []int{0, 0, 0, 8192}[r.IntN(4)],
		Slots: 1 + r.IntN(4), FitDisabled: rare(), PagedMoE: rare(), FreeKnown: !rare(), Ineligible: rare(),
		ExtraBytes: []int64{0, 512 << 20}[r.IntN(2)], ExtraKVPerPosition: []int64{0, 4096}[r.IntN(2)], Pad: 8}
}

func deviceAnswers(seed uint64, n int) string {
	r := rand.New(rand.NewPCG(seed, 5))
	p := DefaultPolicy()
	var b strings.Builder
	for range n {
		l, req := genDevice(r)
		m := Machine{Free: map[Tier]int64{VRAM: r.Int64N(64 * genGiB), Unified: r.Int64N(32 * genGiB)}}
		b.WriteString(planAnswer(SolvePlacement(l, req, m, p)) + " | " + metalAnswer(SolveMetalCtx(genMetalCtx(r), m, p)) + "\n")
	}
	return b.String()
}

// TestSolvePlacement_pure (G-MM1b-2, I4) is TestSolve_pure for the device planner and the Metal context fit.
func TestSolvePlacement_pure(t *testing.T) {
	const n = 10000
	want := deviceAnswers(9, n)
	if deviceAnswers(9, n) != want {
		t.Fatal("a second run in the same goroutine answered differently")
	}
	var wg sync.WaitGroup
	got := make([]string, 16)
	for g := range got {
		wg.Go(func() { got[g] = deviceAnswers(9, n) })
	}
	wg.Wait()
	for g, a := range got {
		if a != want {
			t.Fatalf("goroutine %d answered differently", g)
		}
	}
}

// placementRank orders placements from worst to best.
func placementRank(p Placement) int {
	switch p {
	case Declined:
		return 0
	case WeightPaged:
		return 1
	case ExpertCached:
		return 2
	default:
		return 3
	}
}

// monotoneBreak walks n generated loads over free memory through solve and SolveMetalCtx and returns the first break of I5, or
// "": for every load, MoE included, the placement never moves down the order; within a placement the context never shrinks, nor
// the slots at the same context; and the Metal context never shrinks (G-MA-2). The walk is 16 MiB steps to 64 GiB, then 64 KiB
// steps over 16 MiB before each of a draw's first change points, where a KV step's sawtooth lives. searched counts the Metal
// draws whose answer passed the floor.
func monotoneBreak(n int, solve func(DeviceLoad, PlanRequest, Machine, Policy) DevicePlan) (brk string, searched int) {
	type draw struct {
		l   DeviceLoad
		req PlanRequest
		mc  MetalCtxLoad
	}
	r := rand.New(rand.NewPCG(13, 7))
	draws := make([]draw, n)
	for i := range draws {
		l, req := genDevice(r)
		draws[i] = draw{l, req, genMetalCtx(r)}
	}
	// The walks share nothing the generators did not fix above, so they take every core, and the answer is still the lowest break.
	type result struct {
		brk     string
		reached bool
	}
	results := make([]result, n)
	var next, lowest atomic.Int64
	lowest.Store(int64(n))
	var wg sync.WaitGroup
	for range runtime.GOMAXPROCS(0) {
		wg.Go(func() {
			for {
				i := next.Add(1) - 1
				if i >= int64(n) || i > lowest.Load() {
					return
				}
				d := draws[i]
				results[i].brk, results[i].reached = walkLoad(int(i), d.l, d.req, d.mc, solve)
				for results[i].brk != "" {
					low := lowest.Load()
					if i >= low || lowest.CompareAndSwap(low, i) {
						break
					}
				}
			}
		})
	}
	wg.Wait()
	for _, res := range results {
		if res.brk != "" {
			return res.brk, searched
		}
		if res.reached {
			searched++
		}
	}
	return "", searched
}

// walkLoad is monotoneBreak on input i: its break, or "", and whether its Metal answer passed the floor.
func walkLoad(i int, l DeviceLoad, req PlanRequest, mc MetalCtxLoad, solve func(DeviceLoad, PlanRequest, Machine, Policy) DevicePlan) (brk string, reached bool) {
	p := DefaultPolicy()
	const steps, step, fine, fineSteps = 4096, int64(16 << 20), int64(64 << 10), 256
	walk := func(frees []int64) (string, []int64) {
		var prev DevicePlan
		var prevM MetalCtx
		var changes []int64
		for j, f := range frees {
			m := Machine{Free: map[Tier]int64{HostAnon: f, VRAM: f, Unified: f}}
			d, a := solve(l, req, m, p), SolveMetalCtx(mc, m, p)
			reached = reached || a.Ctx > mc.Floor
			if j == 0 {
				prev, prevM = d, a
				continue
			}
			if d != prev || a != prevM {
				changes = append(changes, f)
			}
			was := frees[j-1]
			switch {
			case placementRank(d.Placement) < placementRank(prev.Placement):
				return fmt.Sprintf("input %d: the plan got worse from %d to %d free: %s -> %s", i, was, f, planAnswer(prev), planAnswer(d)), nil
			case d.Placement == prev.Placement && (d.Placement == Resident || d.Placement == ExpertCached) && d.Ctx < prev.Ctx:
				return fmt.Sprintf("input %d: the context shrank within a placement from %d to %d free: %s -> %s", i, was, f, planAnswer(prev), planAnswer(d)), nil
			case d.Placement == prev.Placement && d.Ctx == prev.Ctx && d.Slots < prev.Slots:
				return fmt.Sprintf("input %d: slots fell at the same context from %d to %d free: %s -> %s", i, was, f, planAnswer(prev), planAnswer(d)), nil
			case a.Ctx < prevM.Ctx:
				return fmt.Sprintf("input %d: the Metal context fell from %d to %d free: %s -> %s", i, was, f, metalAnswer(prevM), metalAnswer(a)), nil
			}
			prev, prevM = d, a
		}
		return "", changes
	}
	coarse := make([]int64, steps)
	for j := range coarse {
		coarse[j] = int64(j) * step
	}
	b, changes := walk(coarse)
	if b != "" {
		return b, false
	}
	for _, c := range changes[:min(len(changes), 6)] {
		ladder := make([]int64, fineSteps+1)
		for j := range ladder {
			ladder[j] = c - step + int64(j)*fine
		}
		if b, _ := walk(ladder); b != "" {
			return b, false
		}
	}
	return "", reached
}

// TestSolvePlacement_monotone (G-MA-2): monotoneBreak finds no break over 1,500 loads, at least a third of the Metal draws reach
// the search, and two planted defects are found: a refusal above 32 GiB free, and the planner without the MoE reserve.
func TestSolvePlacement_monotone(t *testing.T) {
	const n = 1500
	brk, searched := monotoneBreak(n, SolvePlacement)
	if brk != "" {
		t.Fatal(brk)
	}
	if searched*3 < n {
		t.Errorf("only %d of %d Metal draws reached a context past the floor: the Metal check is mostly vacuous", searched, n)
	}
	t.Logf("%d of %d Metal draws reached a context past the floor", searched, n)
	planted := func(l DeviceLoad, req PlanRequest, m Machine, p Policy) DevicePlan {
		if m.Available(l.Tier) > 32*genGiB {
			return DevicePlan{Placement: Declined}
		}
		return SolvePlacement(l, req, m, p)
	}
	if brk, _ := monotoneBreak(50, planted); brk == "" {
		t.Fatal("a planted refusal above 32 GiB free went unseen")
	}
	noReserve := func(l DeviceLoad, req PlanRequest, m Machine, p Policy) DevicePlan {
		return solvePlacement(l, req, m, p, false)
	}
	if brk, _ := monotoneBreak(n, noReserve); brk == "" {
		t.Fatal("the planner without the MoE reserve passed: the walk cannot see the fall the reserve removes")
	} else {
		t.Logf("without the reserve: %s", brk)
	}
}

// TestSolvePlacement_unpricedExperts (G-NP2-3): an MoE whose experts could not be priced (under a byte each) is declined on a
// device and paged on the CPU, at any slot count, with a reason naming them, on loads that keep DeviceLoad's invariants (no
// host copy on CUDA; Metal's host copy is its experts').
func TestSolvePlacement_unpricedExperts(t *testing.T) {
	kv := func(c int) int64 { return int64(c) << 10 }
	for _, full := range []int64{0, 7} {
		for _, slots := range []int{0, 2} {
			loads := map[string]DeviceLoad{
				"cuda": {Backend: "cuda", Tier: VRAM, DenseBytes: 1 << 30, CtxStep: 1, KV: kv, NExperts: 8, TopK: 2, ExpertBytesFull: full},
				"metal": {Backend: "metal", Tier: Unified, DenseBytes: 1 << 30, CtxStep: 8, CtxCeiling: 32768, KV: kv, NExperts: 8, TopK: 2,
					ExpertBytesFull: full, HostFixed: 1 << 20, HostAll: func() int64 { return 1<<20 + full }},
				"cpu": {Backend: "cpu", Tier: HostAnon, DenseBytes: 1 << 30, CtxStep: 1, KV: kv, NExperts: 8, TopK: 2, ExpertBytesFull: full},
			}
			for be, l := range loads {
				d := SolvePlacement(l, PlanRequest{Ctx: 4096, Slots: slots}, Machine{Free: map[Tier]int64{l.Tier: 64 << 30}}, DefaultPolicy())
				want := Declined
				if be == "cpu" {
					want = WeightPaged
				}
				if d.Placement != want || !strings.Contains(d.Reason, "could not be priced") {
					t.Errorf("%s, ExpertBytesFull %d over 8 experts, slots %d: %s, want %v naming the unpriced experts", be, full, slots, planAnswer(d), want)
				}
			}
		}
	}
}

// TestSolvePlacement_moeSawtooth (G-MA-3): the two constructed MoE loads whose answers fell with more memory, walked in 64 KiB
// steps. A CUDA load whose experts are under one KV block (it fell from resident with a top-k reserve alone, and to a decline
// with none) never moves down the order; a Metal load (its context fell to the floor 1,535 times before the reserve) never loses
// context. The planner without the reserve is shown to fall on the CUDA load.
func TestSolvePlacement_moeSawtooth(t *testing.T) {
	p := DefaultPolicy()
	perPos := int64(256 << 10)
	cuda := DeviceLoad{Backend: "cuda", Tier: VRAM, DenseBytes: 2 << 30, CtxStep: 1, CtxSearch: true,
		KV: func(c int) int64 { return perPos * 64 * int64((c+63)/64) }, NExperts: 8, TopK: 2, ExpertBytesFull: 8 << 20}
	falls := func(solve func(DeviceLoad, PlanRequest, Machine, Policy) DevicePlan) int {
		n := 0
		var prev DevicePlan
		for f := int64(3 << 30); f < int64(12<<30); f += 64 << 10 {
			d := solve(cuda, PlanRequest{Ctx: 32768}, Machine{Free: map[Tier]int64{VRAM: f}}, p)
			if f > 3<<30 && placementRank(d.Placement) < placementRank(prev.Placement) {
				n++
			}
			prev = d
		}
		return n
	}
	if n := falls(SolvePlacement); n > 0 {
		t.Errorf("the CUDA MoE load's placement fell %d times with more memory", n)
	}
	if n := falls(func(l DeviceLoad, r PlanRequest, m Machine, p Policy) DevicePlan {
		return solvePlacement(l, r, m, p, false)
	}); n == 0 {
		t.Error("the planner without the reserve does not fall on the CUDA load: the case no longer tests the reserve")
	}
	metalPerPos := int64(64 << 10)
	all := int64(3 << 30)
	metal := DeviceLoad{Backend: "metal", Tier: Unified, DenseBytes: 2 << 30, CtxStep: 8, CtxCeiling: 32768,
		KV: func(c int) int64 { return metalPerPos * int64((c+7)/8*8) }, HostFixed: 3 << 30,
		NExperts: 8, TopK: 2, ExpertBytesFull: 8 * (32 << 10), HostAll: func() int64 { return all + 100<<10 }}
	mc := MetalCtxLoad{Load: metal, KVSlot: metal.KV, Floor: 4096, Candidate: 16384, Slots: 1, FreeKnown: true, Pad: 8}
	var prev MetalCtx
	for f := int64(5 << 30); f < int64(9<<30); f += 64 << 10 {
		a := SolveMetalCtx(mc, Machine{Free: map[Tier]int64{Unified: f}}, p)
		if a.Ctx < prev.Ctx {
			t.Fatalf("the Metal MoE context fell from %d to %d at %d KiB free", prev.Ctx, a.Ctx, f>>10)
		}
		prev = a
	}
	if prev.Ctx <= mc.Floor {
		t.Errorf("the Metal MoE load never got past the floor (%d): the walk tests nothing", prev.Ctx)
	}
}

// TestSolvePlacement_declineReasonsQuoteEachTermOnce: a decline that quotes the dense weights quotes them alone (with the experts'
// fixed bytes), and the scratch once in its own note, the paged slot indices included exactly where the plan charged them; a top-k
// decline quotes as free what the experts had once those were taken. Each decline that prints a dense or free figure is reached:
// the context floor on a dense Metal load and an MoE one, and, on the planner without the MoE reserve, no room left for an expert
// cache and too little for its top k, each with and without a paged extra.
func TestSolvePlacement_declineReasonsQuoteEachTermOnce(t *testing.T) {
	const gib, mib = int64(1) << 30, int64(1) << 20
	kv := func(c int) int64 { return int64(c) << 16 }
	dense := DeviceLoad{Backend: "metal", Tier: Unified, DenseBytes: gib, ScratchBytes: 256 * mib, CtxStep: 8, CtxCeiling: 32768, KV: kv}
	moe := dense
	moe.NExperts, moe.TopK, moe.ExpertBytesFull, moe.ExpertBytesFixed, moe.ScratchPagedExtra = 8, 2, 8*gib, 512*mib, 64*mib
	moe.HostAll = func() int64 { return 0 }
	unpaged := moe // a cache that adds no paged extra
	unpaged.ScratchPagedExtra = 0
	quoted := func(re, reason string) string {
		if m := regexp.MustCompile(re).FindStringSubmatch(reason); m != nil {
			return m[1]
		}
		return "none"
	}
	weights := gib + 512*mib // the MoE load's dense and expert-fixed bytes
	for _, c := range []struct {
		name                  string
		l                     DeviceLoad
		free                  int64
		reserve               bool
		dense, scratch, avail string // "" where the reason quotes none
	}{
		{"dense, the context floor", dense, gib, true, "1.00", "256.00", ""},
		{"moe, the context floor", moe, gib, true, "1.50", "320.00", ""},
		{"moe without the reserve, no room for a paged cache", moe, weights + 320*mib + kv(4096), false, "1.50", "320.00", ""},
		{"moe without the reserve, no room for an unpaged cache", unpaged, weights + 256*mib + kv(4096), false, "1.50", "256.00", ""},
		{"moe without the reserve, under the top k, paged", moe, weights + 320*mib + kv(4096) + 3*gib/2, false, "", "", "1.50"},
	} {
		d := solvePlacement(c.l, PlanRequest{Ctx: 4096, CtxPinned: true}, Machine{Free: map[Tier]int64{Unified: c.free}}, DefaultPolicy(), c.reserve)
		if d.Placement != Declined {
			t.Fatalf("%s: %s, want a decline", c.name, planAnswer(d))
		}
		for _, q := range []struct{ what, re, want string }{
			{"dense", `dense ([\d.]+) GiB`, c.dense}, {"scratch", `scratch ([\d.]+) MB`, c.scratch}, {"free", `only ([\d.]+) GiB is free`, c.avail},
		} {
			if q.want == "" {
				continue
			}
			if got := quoted(q.re, d.Reason); got != q.want {
				t.Errorf("%s: the reason quotes %s %s, want %s: %q", c.name, q.what, got, q.want, d.Reason)
			}
		}
	}
}

// TestSolvePlacement_aCacheOfEveryExpertIsTheResident: on a backend whose cache of every expert is the resident load
// (DeviceLoad.CacheBelowExperts, Metal's), a cache that pages holds at most one expert under the count and always prices the paged
// slot indices; the resident load was already tried, with its host copy, and did not fit. Given room for all 8 experts beside the
// fixed terms, the cache holds 7 and pages; an explicit request for 8 is the resident and declines. Without the flag a cache of
// every expert is a cache, which pays no paging: 8, at the resident build's scratch.
func TestSolvePlacement_aCacheOfEveryExpertIsTheResident(t *testing.T) {
	const mib = int64(1) << 20
	kv := func(c int) int64 { return int64(c) << 10 }
	l := DeviceLoad{Backend: "metal", Tier: Unified, DenseBytes: 1 << 30, ScratchBytes: mib, ScratchPagedExtra: 64, CtxStep: 8,
		CtxCeiling: 32768, KV: kv, NExperts: 8, TopK: 2, ExpertBytesFull: 8 * mib, CacheBelowExperts: true,
		HostAll: func() int64 { return 100 * mib }} // the experts' host copy keeps them from a resident placement
	req := PlanRequest{Ctx: 4096, CtxPinned: true}
	room := l.DenseBytes + l.ScratchBytes + kv(4096) + l.ExpertBytesFull
	free := Machine{Free: map[Tier]int64{Unified: room}}
	if d := SolvePlacement(l, req, free, DefaultPolicy()); d.Placement != ExpertCached || d.Slots != 7 || d.ScratchBytes != l.ScratchBytes+64 {
		t.Errorf("room for every expert: %s, scratch %d; want expert-cached at 7 slots, scratch %d", planAnswer(d), d.ScratchBytes, l.ScratchBytes+64)
	}
	if d := SolvePlacement(l, PlanRequest{Ctx: 4096, CtxPinned: true, Slots: 8}, free, DefaultPolicy()); d.Placement != Declined {
		t.Errorf("an explicit request for every expert: %s; want declined, since it is the resident load", planAnswer(d))
	}
	l.CacheBelowExperts = false
	if d := SolvePlacement(l, req, free, DefaultPolicy()); d.Placement != ExpertCached || d.Slots != 8 || d.ScratchBytes != l.ScratchBytes {
		t.Errorf("without the flag: %s, scratch %d; want expert-cached at 8 slots, scratch %d", planAnswer(d), d.ScratchBytes, l.ScratchBytes)
	}
}

// TestSolvePlacement_autoSlotsStopAtTheCachesCap: a plan that chooses the slot count itself stops at the load's own cap
// (DeviceLoad.AutoSlotsMax, which Metal's expert cache sizes itself to), however much room there is, and holds the paged slot
// indices, since a cache under the expert count pages; the reason names the cap. An explicit request past the cap is the count
// taken, and a room under the cap is what decides.
func TestSolvePlacement_autoSlotsStopAtTheCachesCap(t *testing.T) {
	const mib = int64(1) << 20
	kv := func(c int) int64 { return int64(c) << 10 }
	l := DeviceLoad{Backend: "metal", Tier: Unified, DenseBytes: 1 << 30, ScratchBytes: mib, ScratchPagedExtra: 64, CtxStep: 8,
		CtxCeiling: 32768, KV: kv, NExperts: 256, TopK: 8, ExpertBytesFull: 256 * mib, AutoSlotsMax: 64,
		HostAll: func() int64 { return 100 << 30 }} // the experts' host copy keeps them from a resident placement
	fixed := l.DenseBytes + l.ScratchBytes + 64 + kv(4096)
	for _, c := range []struct {
		name  string
		slots int // the request; 0 lets the plan choose
		free  int64
		want  int
	}{
		{"room for 138, chosen", 0, fixed + 138*mib, 64},
		{"room for 138, asked for 100", 100, fixed + 138*mib, 100},
		{"room for 40, chosen", 0, fixed + 40*mib, 40},
	} {
		d := SolvePlacement(l, PlanRequest{Ctx: 4096, CtxPinned: true, Slots: c.slots}, Machine{Free: map[Tier]int64{Unified: c.free}}, DefaultPolicy())
		if d.Placement != ExpertCached || d.Slots != c.want || d.ScratchBytes != l.ScratchBytes+64 {
			t.Errorf("%s: %s, scratch %d; want expert-cached at %d slots, scratch %d", c.name, planAnswer(d), d.ScratchBytes, c.want, l.ScratchBytes+64)
		}
		if capped := strings.Contains(d.Reason, "own cap of 64"); capped != (c.want == 64 && c.slots == 0) {
			t.Errorf("%s: reason %q names the cap %v", c.name, d.Reason, capped)
		}
	}
}
