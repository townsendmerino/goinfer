//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/cost"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/testgate"

	"cmp"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"strconv"
	"strings"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/fit"
)

// kvSlotTurn is one generation of the MC1 identity scenario: its token ids and PrefillReused.
type kvSlotTurn struct {
	ids    []int
	reused int
}

// kvSlotsScenario is MC1's identity gate on CUDA (the Metal twin is
// TestMetalKVSlots_interleavedMatchesAlone): with two resident KV slots, two conversations that share only a lead,
// interleaved turn by turn through the production Generate path, must each emit exactly the token ids they emit
// when served alone, and reuse exactly as much of their own history on every turn. A control — the same interleaving
// on one slot — must thrash, so the scenario can see the failure it guards against. With GOINFER_CUDA_GRAPHS set it
// also requires the 2-slot resident to have kept graphs on, so a graphs run cannot quietly pass on the live path.
func kvSlotsScenario(t *testing.T, dir string, opts decoder.Options, maxTok, base int) {
	t.Helper()
	lead := []int{base + 1, base + 2, base + 3} // the shared "chat template" lead
	first := map[string][]int{
		"A": append(slices.Clone(lead), base+10, base+11, base+12, base+13),
		"B": append(slices.Clone(lead), base+20, base+21, base+22, base+23),
	}
	run := func(m *decoder.Model, order []string) map[string][]kvSlotTurn {
		prompts := map[string][]int{"A": slices.Clone(first["A"]), "B": slices.Clone(first["B"])}
		out := map[string][]kvSlotTurn{}
		for _, c := range order {
			ch, gen := m.Generate(context.Background(), prompts[c], maxTok, decoder.SamplingParams{})
			var ids []int
			for id := range ch {
				ids = append(ids, id)
			}
			if err := gen.Err(); err != nil {
				t.Fatalf("%s turn %d: %v", c, len(out[c])+1, err)
			}
			out[c] = append(out[c], kvSlotTurn{ids, gen.PrefillReused})
			// the next user turn extends the conversation with its reply and two new ids
			prompts[c] = append(append(slices.Clone(prompts[c]), ids...), base+30+len(out[c]), base+40+len(out[c]))
		}
		return out
	}
	load := func(slots int) *decoder.Model {
		o := opts
		o.Backend, o.ResidentKVSlots = "cuda", slots
		m, err := decoder.Load(dir, o)
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		if _, ok := m.ResidentForwardForTest().(*cudaResident); !ok {
			m.Close()
			t.Fatalf("not CUDA-resident: %s", m.ResidentDecline())
		}
		if got := m.ResidentKVSlots(); got != slots {
			m.Close()
			t.Fatalf("ResidentKVSlots() = %d with %d requested — the resident did not allocate them", got, slots)
		}
		return m
	}
	interleaved := []string{"A", "B", "A", "B", "A", "B"}

	mTwo := load(2)
	if os.Getenv("GOINFER_CUDA_GRAPHS") != "" {
		if r := mTwo.ResidentForwardForTest().(*cudaResident); !r.graphs {
			mTwo.Close()
			t.Fatal("GOINFER_CUDA_GRAPHS was set but the resident runs live — this run would not exercise graph replay")
		}
	}
	inter := run(mTwo, interleaved)
	mTwo.Close()
	alone := map[string][]kvSlotTurn{}
	for _, c := range []string{"A", "B"} { // each conversation alone on a fresh one-slot model
		m := load(1)
		alone[c] = run(m, []string{c, c, c})[c]
		m.Close()
	}
	mOne := load(1)
	thrash := run(mOne, interleaved) // the control
	mOne.Close()

	for _, c := range []string{"A", "B"} {
		for i := range alone[c] {
			a, b := alone[c][i], inter[c][i]
			if !slices.Equal(a.ids, b.ids) {
				t.Errorf("%s turn %d: interleaved on 2 slots emitted %v, alone %v — not bit-identical", c, i+1, b.ids, a.ids)
			}
			if a.reused != b.reused {
				t.Errorf("%s turn %d: interleaved on 2 slots reused %d, alone %d", c, i+1, b.reused, a.reused)
			}
			if i > 0 && b.reused <= len(lead) {
				t.Errorf("%s turn %d: reused only %d (the lead is %d) — its own history was not kept", c, i+1, b.reused, len(lead))
			}
			if i > 0 && thrash[c][i].reused > len(lead) {
				t.Errorf("control: %s turn %d reused %d on ONE slot interleaved — the control no longer thrashes, so "+
					"this test cannot see a slot regression", c, i+1, thrash[c][i].reused)
			}
		}
		t.Logf("%s: ids per turn alone %v; reused per turn alone %v, interleaved on 2 slots %v, interleaved on 1 slot %v",
			c, idsOf(alone[c]), reusedOf(alone[c]), reusedOf(inter[c]), reusedOf(thrash[c]))
	}
}

func reusedOf(ts []kvSlotTurn) []int {
	out := make([]int, len(ts))
	for i, t := range ts {
		out[i] = t.reused
	}
	return out
}

func idsOf(ts []kvSlotTurn) [][]int {
	out := make([][]int, len(ts))
	for i, t := range ts {
		out[i] = t.ids
	}
	return out
}

// TestCUDAKVSlots_interleavedMatchesAlone runs kvSlotsScenario on one tiny fixture per KV layout the resident
// allocates: dense (llama-tiny), sliding window (mistral-tiny-window), and MLA (deepseek-tiny: one latent buffer per
// layer and no V). GOINFER_CUDA_KVSLOTS_MODEL=<checkpoint> runs it on a real checkpoint instead (int4, 48 tokens per
// turn, prompts of ids from a fixed range rather than text).
func TestCUDAKVSlots_interleavedMatchesAlone(t *testing.T) {
	if p := os.Getenv("GOINFER_CUDA_KVSLOTS_MODEL"); p != "" {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("GOINFER_CUDA_KVSLOTS_MODEL=%s: %v", p, err)
		}
		requireCUDADevice(t)
		kvSlotsScenario(t, p, decoder.Options{Quant: "int4"}, 48, 1000)
		return
	}
	for _, f := range []string{"llama-tiny", "mistral-tiny-window", "deepseek-tiny"} {
		t.Run(f, func(t *testing.T) {
			dir := filepath.Join("../../testdata", f)
			requireDeviceAndFixture(t, dir)
			kvSlotsScenario(t, dir, decoder.Options{Quant: "int4"}, 8, 0)
		})
	}
}

// TestCUDAKVSlots_graphs is the scenario with CUDA graphs forced on (GOINFER_CUDA_GRAPHS + _UNSAFE: this box runs the
// Default compute mode, where the tenancy gate would otherwise decline them). A captured segment bakes in its buffer
// arguments, so a slot switch is safe under graphs only because segA/B/C touch no KV — rope_kv and attention run
// live and bind the bound slot's buffers when issued. This pins that: a KV buffer captured into a segment would make
// a switched-in slot read or write the previous slot's cache, and the interleaved ids would diverge.
func TestCUDAKVSlots_graphs(t *testing.T) {
	dir := filepath.Join("../../testdata/mistral-tiny-window")
	requireDeviceAndFixture(t, dir)
	t.Setenv("GOINFER_CUDA_GRAPHS", "1")
	t.Setenv("GOINFER_CUDA_GRAPHS_UNSAFE", "1")
	kvSlotsScenario(t, dir, decoder.Options{Quant: "int4"}, 8, 0)
}

// kvSlotsBuild is what one build of TestCUDAKVSlots_pricedAgainstWhatIsLeft showed, in the bytes the device's ledger charges.
// Everything but calls and free is read when the KV pools are done, so it does not depend on when the build reads free VRAM.
type kvSlotsBuild struct {
	preKV   int64    // everything on the device but the KV
	weights int64    // the weights' share of preKV
	kv      [4]int64 // the pools' charged bytes for 0..3 slots at the build's context
	margin  int64    // the build's context margin
	free    int64    // what the stub answered the first read, checkKVFits'
	calls   int      // the reads; one after the KV (the prefill width's) is answered the same way
}

// requireCUDADevice skips without a CUDA device (requireDeviceAndFixture without the fixture).
func requireCUDADevice(t *testing.T) {
	t.Helper()
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
}

// TestCUDAKVSlots_clampedBuild runs a real build whose free VRAM is stubbed to hold exactly 2 slots' KV beside the
// reserve, with 4 requested: the build must allocate 2, report 2, and generate on both. This is the clamping load
// Metal never ran; serve's banner then names the clamp (internal/serveapp's banner test covers the wording).
func TestCUDAKVSlots_clampedBuild(t *testing.T) {
	dir := filepath.Join("../../testdata/llama-tiny")
	requireDeviceAndFixture(t, dir)
	orig := cudaFreeVRAM
	t.Cleanup(func() { cudaFreeVRAM = orig })
	cudaFreeVRAM = func(r *cudaResident) (uint64, error) {
		two, three := kvChargedBytes(r.ctxCap, 2, r.layers), kvChargedBytes(r.ctxCap, 3, r.layers)
		return uint64((two+three)/2 + r.extraBytes + r.ctxMargin()), nil
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentKVSlots: 4})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("not CUDA-resident: %s", m.ResidentDecline())
	}
	if len(r.kvTabs) != 2 || m.ResidentKVSlots() != 2 {
		t.Fatalf("clamped build: %d slot tables, model reports %d slots — want 2 of 4", len(r.kvTabs), m.ResidentKVSlots())
	}
	for l := range r.layers {
		if want := r.kvPoolBlocks(r.kvGroupOf(l), 2) * kvBlock * r.layers[l].kvDim; r.kc[l].Len() != want {
			t.Errorf("layer %d: K pool holds %d floats, want two slots' blocks and the null block = %d", l, r.kc[l].Len(), want)
		}
	}
	if err := r.UseKVSlot(2); err == nil {
		t.Error("UseKVSlot(2) on a 2-slot resident did not fail")
	}
	for _, s := range []int{1, 0, 1} {
		if err := r.UseKVSlot(s); err != nil {
			t.Fatalf("UseKVSlot(%d): %v", s, err)
		}
		if r.kvSlot != s || r.kvTabSlot != s {
			t.Errorf("after UseKVSlot(%d) the bound tables are slot %d's (read: %d)", s, r.kvSlot, r.kvTabSlot)
		}
		if _, err := r.Forward(m.EmbedResidentForTest(5), 0); err != nil {
			t.Fatalf("forward on slot %d: %v", s, err)
		}
	}
}

// TestCUDAKVSlots_pricedAgainstWhatIsLeft pins how the slot count is priced — the CUDA side of the Metal double-count
// bug, where a weights-inclusive base was compared with a live figure the weights had already left. The
// free-VRAM probe is stubbed to a fictional total less what the device's ledger charges at the read, the total
// chosen (from a calibration build) so that precisely `want` slots fit beside everything the build puts on the device
// before its KV. One more slot than that is requested, so the test is two-sided:
//   - pricing that counts the weights twice (a weights-inclusive base against the post-weights probe) grants fewer
//     than `want`;
//   - pricing KV alone against a figure read before the weights are on the device grants `want`+1, which on a real
//     card would not fit.
//
// The stub counts the ledger's bytes, not the card's free VRAM: the driver's pages and pools, and other processes, move
// that by more than a tiny fixture's slot (docs/code-notes/cuda.md#TestCUDAKVSlots_pricedAgainstWhatIsLeft).
// TestLedger_closesAgainstDevice holds the ledger to the device.
//
// Either defect is visible only where the weights exceed half a slot, so the fixture's context is two KV blocks and a model
// where they do not fails; where they exceed one and a half, a double count refuses the load instead of granting one slot.
// The context is always pinned: an unpinned one shrinks until every requested slot fits. GOINFER_CUDA_KVSLOTS_MODEL runs it
// on a real checkpoint at cudaCtxCapDefault.
func TestCUDAKVSlots_pricedAgainstWhatIsLeft(t *testing.T) {
	const want = 2
	opts := decoder.Options{Backend: "cuda", Quant: "int4", ResidentKVSlots: want + 1}
	dir := os.Getenv("GOINFER_CUDA_KVSLOTS_MODEL")
	if dir == "" {
		dir, opts.ResidentContext = filepath.Join("../../testdata/llama-tiny"), 2*kvBlock
		requireDeviceAndFixture(t, dir)
	} else {
		opts.ResidentContext = cudaCtxCapDefault
		requireCUDADevice(t)
	}
	// The process's first load runs the startup self-test, whose own builds would read the stub in this model's place.
	w, err := decoder.Load(dir, opts)
	if err != nil {
		t.Fatalf("warm-up load: %v", err)
	}
	_ = w.Close()

	origFree, origDone := cudaFreeVRAM, kvPoolsDoneForTest
	t.Cleanup(func() { cudaFreeVRAM, kvPoolsDoneForTest = origFree, origDone })

	// build loads on a card of total bytes (0: the real card) that holds nothing but this build.
	build := func(total int64) (granted int, b kvSlotsBuild) {
		var res *cudaResident
		cudaFreeVRAM = func(r *cudaResident) (uint64, error) {
			res = r
			free, err := origFree(r)
			if total > 0 {
				free, err = uint64(max(total-ledgerOf(r.dev).Usage().ByTier[mem.VRAM], 0)), nil
			}
			if b.calls++; b.calls == 1 {
				b.free = int64(free)
			}
			return free, err
		}
		kvPoolsDoneForTest = func() {
			if res == nil {
				return // no read yet: calls is 0 and the build fails below
			}
			u := ledgerOf(res.dev).Usage()
			b.preKV, b.weights = u.ByTier[mem.VRAM]-u.ByLine[mem.LineKV], u.ByLine[mem.LineDense]+u.ByLine[mem.LineSlack]
			b.margin = res.ctxMargin()
			for n := 1; n < len(b.kv); n++ {
				b.kv[n] = kvChargedBytes(res.ctxCap, n, res.layers)
			}
		}
		m, err := decoder.Load(dir, opts)
		if err != nil {
			t.Fatalf("load with %d B in all (0: the real card): %v; a refusal of the fictional figure, which holds %d slots, means "+
				"the price counts the weights again", total, err, want)
		}
		defer m.Close()
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("not CUDA-resident: %s", m.ResidentDecline())
		}
		if b.calls == 0 {
			t.Fatal("the free-VRAM probe never ran before the KV pools; checkKVFits reads it first")
		}
		if res != r {
			t.Fatal("the probe was read by another build than this model's, so its figures are not this model's")
		}
		return r.KVSlots(), b
	}

	_, cal := build(0) // calibration: what the build puts on the device beside its KV, and what the slots cost
	if half := (cal.kv[want+1] - cal.kv[want]) / 2; cal.weights <= half {
		t.Fatalf("the weights charge %d B against %d B for half a slot: neither a double count of them nor a read before "+
			"them could change the slot count, so this model cannot grade the price", cal.weights, half)
	}
	got, b := build(cal.preKV + cal.margin + (cal.kv[want]+cal.kv[want+1])/2) // no companion attaches in this test
	t.Logf("before the KV %d B (weights %d B), one slot %d B, margin %d B, probe answered %d B: %d of %d slots granted",
		b.preKV, b.weights, b.kv[1], b.margin, b.free, got, want+1)
	if b.preKV != cal.preKV || b.margin != cal.margin || b.kv != cal.kv {
		t.Fatalf("the two builds differ, so the calibrated figure does not hold %d slots: calibration %+v, this build %+v", want, cal, b)
	}
	if got != want {
		t.Errorf("granted %d slots where exactly %d fit beside what the build had already allocated: fewer means the "+
			"price counts the weights again; more means it was read before they were on the device", got, want)
	}
}

// TestResolveCtxCapFit_slotsShrinkTheContext pins the owner's decision: an unpinned load that asks for N resident KV slots
// gives up context until all N fit, instead of taking the one-slot context and clamping the slots. The free-VRAM budget is
// forced (ExtraResidentBytes, the way TestResolveCtxCapFit_agreesWithCheckKVFits does it) so that one slot fits the full
// candidate while 4 fit only at about 5000 positions. It checks the planning-time choice against the build-time one: at the
// chosen context checkKVFits must grant all 4 slots and keep the context, and at the one-slot context it must not — the
// thrash the decision removes. A budget where not even the floor holds 4 must return the floor, and an explicit -ctx must be
// untouched by the plan and the build.
//
// The free figures are fixed, so the test needs no device and nothing else on a card moves the budget: the plan reads a card
// with nothing on it, and checkKVFits the same card less the weights, as in a build. That leaves checkKVFits exactly the
// charged KV the budget was made for, so a build that reserves any more than the plan did shows.
func TestResolveCtxCapFit_slotsShrinkTheContext(t *testing.T) {
	dir := filepath.Join("../../testdata/llama-tiny")
	probe, err := decoder.Load(dir, decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatalf("Load (probe): %v", err)
	}
	_, nLayers, _, nKV, hd, _, _ := probe.Dims()
	layers := make([]cudaLayer, nLayers)
	for i := range layers {
		layers[i].kvDim = nKV * hd
	}
	dense := probe.ResidentDenseWeightBytesFor("cuda") + probe.PlanSlack("cuda") // what Plan prices for CUDA: the weights and the driver's charge over them
	probe.Close()
	const free = int64(8 << 30) // what the plan reads
	afterWeights := free - dense
	readFree := func() (int64, bool) { return free, true }
	testgate.SetForTest(t, &cudaFreeVRAM, func(*cudaResident) (uint64, error) { return uint64(afterWeights), nil })
	const slots = 4
	for _, c := range []struct {
		name      string
		target    int // the context at which exactly `slots` slots' KV fits the forced budget
		want      func(got int) bool
		wantSlots int // what checkKVFits grants at the chosen context
	}{
		{"interior: 4 slots fit at ~5000", 5000, func(got int) bool { return got > 4800 && got <= 5064 }, slots},
		{"not even the floor holds 4: the floor, and the build clamps", 2400, func(got int) bool { return got == cudaCtxCapDefault }, 2},
	} {
		t.Run(c.name, func(t *testing.T) {
			// The budget holds exactly `slots` slots at the target as the pools charge them (kvChargedBytes): on this fixture the
			// 2 MiB rounding of each pool buffer is a large share of the KV, so a linear budget would not hold them at all.
			round := kvChargedBytes(c.target, slots, layers) - (int64(slots)*kvBytesForCap(c.target, layers) + kvPoolNullBytes(layers))
			forced := free - testCtxMargin - dense - kvChargedBytes(c.target, slots, layers)
			if forced <= 0 {
				t.Fatalf("test bug: %d B free is too small to force this budget", free)
			}
			m, err := decoder.Load(dir, decoder.Options{Quant: "int4", ExtraResidentBytes: forced, ResidentKVSlots: slots})
			if err != nil {
				t.Fatalf("Load: %v", err)
			}
			defer m.Close()
			// A GENUINE pin: ResidentContext set
			// in Options, not just a bare 8192 handed to resolveCtxCapFit with an otherwise-unpinned m —
			// the latter is now a guard-pin scenario (m.ResidentContextPinned() false) and correctly runs
			// fit-by-default clamped to it, which would shrink for these slots, not the "never shrinks"
			// invariant this case exists to check.
			mPinned, err := decoder.Load(dir, decoder.Options{Quant: "int4", ExtraResidentBytes: forced, ResidentKVSlots: slots, ResidentContext: 8192})
			if err != nil {
				t.Fatalf("Load (pinned): %v", err)
			}
			defer mPinned.Close()
			// Plan prices the KV linearly; it reserves the rounding at the target beside the margin, the exact figure where the build
			// reserves its upper bound (kvRoundingBound), which on this fixture exceeds the whole KV.
			one, _ := resolveCtxCapFitFree(m, 0, 1<<20, 1, fixedMargin(testCtxMargin), round, readFree)
			got, _ := resolveCtxCapFitFree(m, 0, 1<<20, slots, fixedMargin(testCtxMargin), round, readFree)
			pinned, _ := resolveCtxCapFitFree(mPinned, mPinned.ResidentContextRequest(), 1<<20, slots, fixedMargin(testCtxMargin), round, readFree)
			t.Logf("one slot: ctx %d; %d slots: ctx %d (target %d); explicit 8192 with %d slots: %d", one, slots, got, c.target, slots, pinned)
			// One slot gets the smaller of the candidate and what the forced budget holds (slots*target positions of KV beside the weights).
			// With the candidate at 8192 that was always the candidate; at 16384 the 2400-position case holds only ~9600, which is the
			// budget talking, not a shrink the slots rule did.
			room := slots * c.target
			wantOne := min(room, fitDefaultCtx)
			if d := one - wantOne; d < -wantOne/50 || d > wantOne/50 {
				t.Fatalf("one slot chose ctx %d, want ~%d (the candidate %d or the forced budget's %d positions, whichever is less)", one, wantOne, fitDefaultCtx, room)
			}
			if one <= got {
				t.Fatalf("one slot (ctx %d) did not get more context than %d slots (ctx %d) — the slots rule shrank nothing, so this case shows no trade", one, slots, got)
			}
			if !c.want(got) {
				t.Errorf("%d slots chose ctx %d, target %d", slots, got, c.target)
			}
			if pinned != 8192 {
				t.Errorf("an explicit -ctx 8192 became %d with slots requested — a pinned context must never shrink", pinned)
			}
			grant := func(ctx int, pinned bool) (int, int) {
				r := &cudaResident{ctxCap: ctx, ctxExplicit: pinned, layers: layers, kvSlotsReq: slots, extraBytes: m.ExtraResidentBytes(), ctxMarginBytes: testCtxMargin}
				if err := r.checkKVFits(); err != nil {
					t.Fatalf("checkKVFits at ctx %d: %v", ctx, err)
				}
				return r.kvSlotsN, r.ctxCap
			}
			// checkKVFits trims an unpinned context that does not hold every slot, so the slot count alone hides a plan that overshot.
			if g, ctx := grant(got, false); g != c.wantSlots || ctx != got {
				t.Errorf("at the chosen ctx %d checkKVFits grants %d slots at ctx %d, want %d slots at the chosen ctx", got, g, ctx, c.wantSlots)
			}
			// The trade the rule removes: pinned at the one-slot context, fewer slots fit, and the build keeps the context.
			if g, ctx := grant(one, true); g >= slots || ctx != one {
				t.Errorf("pinned at the one-slot ctx %d checkKVFits grants %d slots at ctx %d, want fewer than %d at the pinned ctx", one, g, ctx, slots)
			}
			// Unpinned there, the build trims the context itself (TestCUDAKVSlots_buildTrimsTheContext) to the largest context whose
			// charged pools for every requested slot fit what is free, never below cudaCtxCapDefault, where it clamps the slots instead.
			budget := afterWeights - m.ExtraResidentBytes() - testCtxMargin
			exact, ok := kvChargedCapForBytes(budget, slots, cudaCtxCapDefault, one, layers)
			if !ok {
				exact = cudaCtxCapDefault
			}
			if g, ctx := grant(one, false); g != c.wantSlots || ctx != exact || ctx < got {
				t.Errorf("unpinned at the one-slot ctx %d the build gave %d slots at ctx %d, want %d slots at ctx %d (the charged pools' edge; the plan chose %d)", one, g, ctx, c.wantSlots, exact, got)
			}
		})
	}
}

// planOverPriceToleranceBytes is how far Plan's dense figure plus the allocation slack may exceed what the build put on the
// device before its KV. It was one allocation quantum, and the 1.5B then passed only when it ran alone: the device reading
// includes the kernel modules and context state a FIRST load of this process pays (1054 MB for the 1.5B alone, 1040 MB after
// the suite's earlier tests had loaded them, 14 MB apart), and that cold-start memory hid an over-pricing of about 8 MB (0.8%)
// that the rest of the suite exposes. Over-pricing is the safe direction (it shrinks the planned context; the 384 MiB margin
// is for UNDER-pricing, which the second check below still bounds), and a host-resident table that Plan wrongly counted is
// 100 MB or more (the untied 7B's embedding), so 16 MiB keeps the check sharp against the defect it exists for. Where the
// 8 MB comes from is not established (the slack's rounding rule and Plan's dense figure each could carry it).
const planOverPriceToleranceBytes = 16 << 20

// TestResidentDenseBytes_matchesCUDADevice pins Plan's dense-weight figure for CUDA
// (decoder.Model.ResidentDenseWeightBytesFor("cuda")) against what a real build puts on the device before its KV: the
// growth of this process's device memory (processVRAM) from before the load to checkKVFits' probe. Free VRAM cannot grade
// it: it is device-wide, and other processes move it inside the window; its fall is logged beside. The growth is the weights
// plus the build's scratch and kernel modules, so the estimate must not exceed it by more than an allocation quantum per
// matrix-ish slack, and it must fall short of it by less than the build's context margin (ctxMarginFor), which Plan and
// checkKVFits both reserve. The test holds the primary context for its readings, so the startup self-test's pool, which serve
// releases with the fixtures' context, survives here: a warm-up load pays it before the first reading. An untied model's
// host-side embedding table must not be priced as device weights (docs/measurements/concurrency-mc1-cuda-2026-09-27.md).
// GOINFER_HEAVY_TESTS adds the 7B.
func TestResidentDenseBytes_matchesCUDADevice(t *testing.T) {
	requireCUDADevice(t)
	home, _ := os.UserHomeDir()
	models := []string{
		filepath.Join("../../testdata/llama-tiny"),
		filepath.Join(home, "models", "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"),
		filepath.Join(home, "models", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
	}
	if os.Getenv("GOINFER_HEAVY_TESTS") != "" {
		models = append(models, filepath.Join(home, "models", "qwen2.5-7b-instruct-q4_k_m.gguf"))
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	probe, err := dev.Primary()
	if err != nil {
		t.Skipf("primary ctx: %v", err)
	}
	realFree := func() int64 {
		f, _, e := probe.MemInfo()
		if e != nil {
			t.Fatalf("MemInfo: %v", e)
		}
		return int64(f)
	}
	if _, listed, ok := processVRAM(); !ok || !listed {
		t.Skipf("this process's device memory cannot be read (nvidia-smi ran: %v, listed this process: %v); free VRAM is "+
			"device-wide and moves with other processes, so it cannot grade Plan's figure", ok, listed)
	}
	procNow := func() int64 {
		n, listed, ok := processVRAM()
		if !ok || !listed {
			t.Errorf("this process's device memory could be read at the start and now cannot (nvidia-smi ran: %v, listed this process: %v)", ok, listed)
		}
		return n
	}
	if w, err := decoder.Load(models[0], decoder.Options{Backend: "cuda", Quant: "int4"}); err == nil {
		_ = w.Close() // the warm-up: the self-test's pool, before any reading is taken
	}
	ran := 0
	for _, p := range models {
		t.Run(filepath.Base(p), func(t *testing.T) {
			if _, err := os.Stat(p); err != nil {
				t.Skipf("no model at %s", p)
			}
			// This process's device memory and the card's free VRAM at every probe read in the build: checkKVFits' first, before the KV.
			type reading struct{ proc, free int64 }
			var reads []reading
			var first *cudaResident
			base := reading{procNow(), realFree()}
			testgate.SetForTest(t, &cudaFreeVRAM, func(r *cudaResident) (uint64, error) {
				f, _, err := r.dev.Context().MemInfo()
				if first == nil {
					first = r
				}
				reads = append(reads, reading{procNow(), int64(f)})
				return f, err
			})
			m, err := decoder.Load(p, decoder.Options{Backend: "cuda", Quant: "int4"})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			res, ok := m.ResidentForwardForTest().(*cudaResident)
			if !ok || len(reads) == 0 {
				t.Skipf("not CUDA-resident: %s", m.ResidentDecline())
			}
			if first != res {
				t.Fatal("the probe was first read by another build than this model's, so the reading is not this model's")
			}
			ran++
			onDevice := reads[0].proc - base.proc
			for i, r := range reads[1:] {
				t.Logf("probe read %d: %.0f MB more on the device than at checkKVFits; the KV pools charge %.0f MB (%d slots at context %d)",
					i+2, mb(r.proc-reads[0].proc), mb(kvChargedBytes(res.ctxCap, res.KVSlots(), res.layers)), res.KVSlots(), res.ctxCap)
			}
			est, all := m.ResidentDenseWeightBytesFor("cuda"), m.ResidentDenseWeightBytes()
			// Plan prices the requested bytes; the driver rounds each buffer of a quantum or more up (allocRoundSlack), which the build prices into the plan on its own
			// (res.allocSlackBytes). The margin is for what neither knows, so the bound below is on Plan + that slack, not on Plan alone: the rounding alone can exceed the whole margin on the 7B.
			t.Logf("device before KV %.0f MB in this process (free VRAM fell %.0f MB); Plan's CUDA dense %.0f MB (all dense, host tables included, %.0f MB) + allocation slack %.0f MB; "+
				"under by %.0f MB (margin %.0f MB)", mb(onDevice), mb(base.free-reads[0].free), mb(est), mb(all), mb(res.allocSlackBytes),
				mb(onDevice-est-res.allocSlackBytes), mb(res.ctxMargin()))
			est += res.allocSlackBytes
			if est > onDevice+planOverPriceToleranceBytes {
				t.Errorf("Plan prices %.0f MB of dense weights for CUDA, but the build put only %.0f MB on the device "+
					"before its KV (tolerance %.0f MB): it counts something CUDA keeps on the host", mb(est), mb(onDevice), mb(planOverPriceToleranceBytes))
			}
			if onDevice-est >= res.ctxMargin() {
				t.Errorf("the build put %.0f MB on the device before its KV, %.0f MB more than Plan's %.0f MB: more than "+
					"the %.0f MB margin reserved for scratch", mb(onDevice), mb(onDevice-est), mb(est), mb(res.ctxMargin()))
			}
		})
	}
	if ran == 0 {
		t.Skip("no model built a CUDA resident here")
	}
}

func mb(b int64) float64 { return float64(b) / (1 << 20) }

// TestCUDAKVSlots_buildTrimsTheContext pins checkKVFits' half of the slots-before-context rule: when the planned
// unpinned context (Plan cannot see the build's scratch) leaves room for fewer than the requested slots, the build
// trims the context against the real free figure, never below cudaCtxCapDefault, so all of them fit. The free probe is
// stubbed at the KV site to hold exactly 4 slots at 5000 positions. It needs a model whose own window exceeds 8192 so
// the unpinned context starts above the floor (the tiny fixtures' windows are 64-512), so it uses the 0.5B. An explicit
// -ctx is never trimmed: it keeps the context and clamps the slots.
func TestCUDAKVSlots_buildTrimsTheContext(t *testing.T) {
	requireCUDADevice(t)
	home, _ := os.UserHomeDir()
	p := filepath.Join(home, "models", "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no model at %s", p)
	}
	orig := cudaFreeVRAM
	t.Cleanup(func() { cudaFreeVRAM = orig })
	const slots, target = 4, 5000
	cudaFreeVRAM = func(r *cudaResident) (uint64, error) {
		return uint64(kvChargedBytes(target, slots, r.layers) + r.extraBytes + r.ctxMargin()), nil
	}
	for _, c := range []struct {
		name               string
		ctxReq             int
		wantCtx, wantSlots int
	}{
		{"unpinned: trimmed to fit all 4", 0, kvBlocksFor(target) * kvBlock, slots}, // a slot's cost steps every block, so the trim lands on a block edge
		{"explicit -ctx 8192: kept, slots clamped", 8192, 8192, 2},
	} {
		t.Run(c.name, func(t *testing.T) {
			m, err := decoder.Load(p, decoder.Options{Backend: "cuda", Quant: "int4", ResidentKVSlots: slots, ResidentContext: c.ctxReq})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			r, ok := m.ResidentForwardForTest().(*cudaResident)
			if !ok {
				t.Fatalf("not CUDA-resident: %s", m.ResidentDecline())
			}
			// The plan's per-slot context is each slot's guaranteed share (kvShareCtx); an unpinned load lets one conversation's cap
			// (ctxCap) grow to the pool, up to the model's window (kvCapFor), and an explicit -ctx keeps it.
			t.Logf("share %d, cap %d, %d slots", r.kvShareCtx, r.ctxCap, r.KVSlots())
			if r.kvShareCtx != c.wantCtx || r.KVSlots() != c.wantSlots {
				t.Errorf("built a share of %d with %d slots, want %d with %d", r.kvShareCtx, r.KVSlots(), c.wantCtx, c.wantSlots)
			}
			wantCap := c.wantCtx
			if c.ctxReq == 0 {
				wantCap = min(c.wantSlots*kvBlocksFor(c.wantCtx)*kvBlock, r.modelCtx)
			}
			if r.ctxCap != wantCap {
				t.Errorf("one conversation's cap is %d, want %d", r.ctxCap, wantCap)
			}
			if b, want := r.kc[0].Len(), r.kvPoolBlocks(r.kvGroupOf(0), r.KVSlots())*kvBlock*r.layers[0].kvDim; b != want {
				t.Errorf("layer 0 K pool holds %d floats, want %d: the pools were sized before the trim", b, want)
			}
			if err := r.checkCap(r.ctxCap-1, 1); err != nil {
				t.Errorf("checkCap at the last position: %v", err)
			}
			if err := r.checkCap(r.ctxCap, 1); err == nil {
				t.Error("checkCap past the trimmed cap did not fail")
			}
		})
	}
}

// TestCUDAKVSlots_oomKeepsTheSlotsThatFit is S18's CUDA gate: when the device runs out of memory allocating a later KV slot (checkKVFits sizes the
// count against the free VRAM read before the build's own scratch, with the margin the only slack, so the last slot can miss by the scratch), the resident keeps the slots that fit instead of declining to the CPU.
// Three slots requested, the seam fails slot 2: the model stays CUDA-resident with two, no device buffer leaks (the ledger equals a plain two-slot build's), and both granted slots decode the same tokens as a plain
// two-slot build's. The control, no seam: all three slots. Without the recover the build declines and this goes red.
func TestCUDAKVSlots_oomKeepsTheSlotsThatFit(t *testing.T) {
	dir := filepath.Join("../../testdata/mistral-tiny-window")
	requireDeviceAndFixture(t, dir)
	load := func(slots, failAt int) (*decoder.Model, *cudaResident) {
		kvSlotAllocFailAtForTest = failAt
		defer func() { kvSlotAllocFailAtForTest = 0 }()
		m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", ResidentKVSlots: slots})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			m.Close()
			t.Fatalf("not CUDA-resident with %d slots requested (seam at %d): %s", slots, failAt, m.ResidentDecline())
		}
		return m, r
	}
	gen := func(m *decoder.Model) []int {
		ch, g := m.Generate(context.Background(), []int{1, 2, 3, 4, 5}, 8, decoder.SamplingParams{})
		var ids []int
		for id := range ch {
			ids = append(ids, id)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("generate: %v", err)
		}
		return ids
	}
	m3, r3 := load(3, 0)
	if got := m3.ResidentKVSlots(); got != 3 {
		t.Fatalf("control: ResidentKVSlots() = %d, want 3", got)
	}
	_ = r3
	m3.Close()

	m2, r2 := load(2, 0)
	want := gen(m2)
	a2, _ := r2.dev.LedgerLen()
	m2.Close()

	md, rd := load(3, 2) // three requested, slot 2 fails
	defer md.Close()
	if got := md.ResidentKVSlots(); got != 2 {
		t.Fatalf("degraded: ResidentKVSlots() = %d, want 2 (the slots that fit)", got)
	}
	if n := len(rd.kvTabs); n != 2 {
		t.Fatalf("degraded: %d slot table sets, want 2", n)
	}
	if ad, _ := rd.dev.LedgerLen(); ad != a2 {
		t.Errorf("degraded build holds %d device allocations, a plain two-slot build %d: the partial slot leaked", ad, a2)
	}
	if got := gen(md); !slices.Equal(got, want) {
		t.Errorf("degraded build generated %v, a plain two-slot build %v", got, want)
	}
}

var (
	planSlackUpdate = flag.Bool("planslack.update", false, "rewrite testdata/mm2b_realsize.json.gz from this run")
	planSlackOut    = flag.String("planslack.out", "", "write the real-size before/after lines and the diff summary into this directory")
)

// realSizeModels are the real checkpoints the rounding diff and the device check read, from this box's local disk (CLAUDE.md:
// never the archive).
func realSizeModels(t *testing.T, names ...string) []string {
	t.Helper()
	home, _ := os.UserHomeDir()
	var out []string
	for _, n := range names {
		p := filepath.Join(home, "models", n)
		real, err := filepath.EvalSymlinks(p) // a link into the archive reads the archive
		if err != nil {
			continue
		}
		if strings.HasPrefix(real, "/srv/models") || strings.HasPrefix(real, "/Volumes/") {
			t.Fatalf("%s resolves to %s, the archive, not a bench path", p, real)
		}
		out = append(out, p)
	}
	return out
}

// TestPlanSlack_matchesTheBuild (MM2b gate G-MM2b-2): on real models, the rounding the plan prices equals packedAllocSlack over
// the real build's own buffers to the byte. The dense figure against the device is TestResidentDenseBytes_matchesCUDADevice's.
func TestPlanSlack_matchesTheBuild(t *testing.T) {
	requireCUDADevice(t)
	models := realSizeModels(t, "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	if len(models) < 2 {
		t.Skip("the 0.5B and 1.5B checkpoints are not on this box")
	}
	defer func() { allocSlackSeenForTest = nil }()
	for _, p := range models {
		var planned, built int64 = -1, -1
		allocSlackSeenForTest = func(pl, b int64) { planned, built = pl, b }
		m, err := decoder.Load(p, decoder.Options{Backend: "cuda", Quant: "int4"})
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("%s: not resident: %s", p, m.ResidentDecline())
		}
		plan := m.Plan("cuda", 64<<30, fit.PlanRequest{Ctx: 4096})
		t.Logf("%s: plan slack %d, build packedAllocSlack %d, build's slack %d", filepath.Base(p), planned, built, r.allocSlackBytes)
		if planned != built || planned <= 0 || plan.AllocSlackBytes != built || r.allocSlackBytes != built {
			t.Errorf("%s: the plan prices %d (Plan %d), the build's buffers round by %d", filepath.Base(p), planned, plan.AllocSlackBytes, built)
		}
		_ = m.Close()
	}
}

// TestPlanSlack_realSizeDiff (MM2b gate G-MM2b-1): D3's Plan("cuda") cells on real-size models, with the rounding priced and with
// it forced to 0. It writes both and the diff with -planslack.out, and holds the priced side to its golden.
func TestPlanSlack_realSizeDiff(t *testing.T) {
	requireCUDADevice(t)
	models := realSizeModels(t, "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", "qwen2.5-7b-instruct-q4_k_m.gguf")
	if len(models) < 3 {
		t.Skip("the real-size checkpoints are not on this box: a capture run")
	}
	frees := []int64{7630553088, 7630553088 + 17<<20} // nobara's cuda probe with and without the desktop's context (testdata/machines)
	type cell struct{ group, line string }
	var before, after []cell
	var summary []string
	groups, changed, toDecline := 0, 0, 0
	for _, p := range models {
		m, err := decoder.Load(p, decoder.Options{Backend: "cuda", Quant: "int4"})
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		name := filepath.Base(p)
		summary = append(summary, fmt.Sprintf("%s: rounding %d bytes (%.1f MB)", name, m.PlanSlack("cuda"), float64(m.PlanSlack("cuda"))/(1<<20)))
		for _, ctx := range []int{4096, 16384, 32768} {
			for _, pinned := range []bool{false, true} {
				for _, kv := range []string{"f32", "f16", "i8"} {
					for _, extra := range []int64{0, 256 << 20} {
						if extra > 0 && (pinned || kv != "f32") {
							continue
						}
						req := fit.PlanRequest{Ctx: ctx, CtxPinned: pinned, KVF16: kv == "f16", KVI8: kv == "i8", ExtraBytes: extra}
						g := fmt.Sprintf("D3 %s | cuda ctx=%d pinned=%v kv=%s extra=%d", name, ctx, pinned, kv, extra)
						groups++
						sum := func(pl fit.Plan) string { return fmt.Sprintf("%s %d %d", pl.Placement, pl.Ctx, pl.Slots) }
						edges := map[int64]bool{}
						for _, f := range frees {
							edges[f] = true
						}
						for _, side := range []func(int64) fit.Plan{
							func(f int64) fit.Plan { return m.PlanWithoutSlackForTest("cuda", f, req) },
							func(f int64) fit.Plan { return m.Plan("cuda", f, req) },
						} {
							for _, e := range changePointsOf(0, 1<<36, 8, func(f int64) string { return sum(side(f)) }) {
								edges[e], edges[e-1] = true, true
							}
						}
						var fs []int64
						for f := range edges {
							fs = append(fs, f)
						}
						slices.Sort(fs)
						diff := false
						for _, f := range fs {
							b, a := m.PlanWithoutSlackForTest("cuda", f, req), m.Plan("cuda", f, req)
							bl, al := fmt.Sprintf("free %d: %s", f, planLineOf(b)), fmt.Sprintf("free %d: %s", f, planLineOf(a))
							before, after = append(before, cell{g, bl}), append(after, cell{g, al})
							if bl != al {
								diff = true
							}
							if a.Placement == fit.PlacementDecline && b.Placement != fit.PlacementDecline {
								toDecline++
								summary = append(summary, fmt.Sprintf("TO DECLINE: %s at free %d: was %s ctx %d, now %s", g, f, b.Placement, b.Ctx, a.Reason))
							}
						}
						if diff {
							changed++
						}
					}
				}
			}
		}
		_ = m.Close()
	}
	summary = append([]string{fmt.Sprintf("%d groups, %d changed, %d cells move to a decline (a cell is a group at one free reading; the readings are nobara's two and each side's change points)", groups, changed, toDecline)}, summary...)
	t.Log(strings.Join(summary, "\n"))
	if *planSlackOut != "" {
		write := func(name string, cs []cell) {
			var sb strings.Builder
			for _, c := range cs {
				sb.WriteString(c.group + " || " + c.line + "\n")
			}
			if err := os.WriteFile(filepath.Join(*planSlackOut, name), []byte(sb.String()), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		write("before.txt", before)
		write("after.txt", after)
		if err := os.WriteFile(filepath.Join(*planSlackOut, "summary.txt"), []byte(strings.Join(summary, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	byGroup := map[string][]string{}
	for _, c := range after {
		byGroup[c.group] = append(byGroup[c.group], c.line)
	}
	hashes := map[string]string{}
	for g, ls := range byGroup {
		h := sha256.Sum256([]byte(strings.Join(ls, "\n")))
		hashes[g] = hex.EncodeToString(h[:8])
	}
	golden := filepath.Join("testdata", "mm2b_realsize.json.gz")
	if *planSlackUpdate {
		f, err := os.Create(golden)
		if err != nil {
			t.Fatal(err)
		}
		zw := gzip.NewWriter(f)
		b, _ := json.MarshalIndent(hashes, "", " ")
		_, _ = zw.Write(b)
		_ = zw.Close()
		_ = f.Close()
		return
	}
	f, err := os.Open(golden)
	if err != nil {
		t.Skipf("no golden yet (%v): a capture run", err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var want map[string]string
	if err := json.NewDecoder(zr).Decode(&want); err != nil {
		t.Fatal(err)
	}
	for g, h := range hashes {
		if want[g] != h {
			t.Errorf("real-size group changed: %s", g)
		}
	}
	if len(want) != len(hashes) {
		t.Errorf("the golden has %d groups, this run %d", len(want), len(hashes))
	}
}

func planLineOf(p fit.Plan) string {
	return fmt.Sprintf("%s ctx %d slots %d dense %d slack %d expertUsed %d kv %d extra %d free %d need %d | %s",
		p.Placement, p.Ctx, p.Slots, p.DenseBytes, p.AllocSlackBytes, p.ExpertBytesUsed, p.KVBytes, p.ExtraBytes, p.FreeBytes, p.NeedBytes(), p.Reason)
}

// changePointsOf is the readings in [lo, hi] at which outcome changes, by bisection, at most max of them.
func changePointsOf(lo, hi int64, max int, outcome func(int64) string) []int64 {
	var out []int64
	var walk func(a, b int64, oa, ob string)
	walk = func(a, b int64, oa, ob string) {
		if oa == ob || len(out) >= max {
			return
		}
		if b-a <= 1 {
			out = append(out, b)
			return
		}
		mid := a + (b-a)/2
		om := outcome(mid)
		walk(a, mid, oa, om)
		walk(mid, b, om, ob)
	}
	walk(lo, hi, outcome(lo), outcome(hi))
	return out
}

// TestBuildDemand_registered (G-GF-4): decoder's registry holds this package's report for cuda, not decoder's default copy, so the
// agreement test's comparison is the one the fit guard reads. It first shows the check tells two registered reports apart.
func TestBuildDemand_registered(t *testing.T) {
	ptr := func(f decoder.BuildDemandFunc) uintptr { return reflect.ValueOf(f).Pointer() }
	if o := decoder.RegisteredBuildDemandForTest("metal"); o == nil || ptr(o) == ptr(buildDemand) {
		t.Fatal("the metal report is missing or is this package's: the identity check cannot tell reports apart")
	}
	if f := decoder.RegisteredBuildDemandForTest("cuda"); f == nil || ptr(f) != ptr(buildDemand) {
		t.Fatal("decoder's registry does not hold this package's cuda report")
	}
}

// TestLedger_closesAgainstDevice (G-MM3a-4, I3): for a tiny model and a real 0.5B (where it is on disk), this process's device
// memory after the build and three identical 8-token requests, less its memory just after the resident's device is created, is
// at least the ledger's charged VRAM and at most 64 MiB above it (modules, streams and the driver's shared pages for small
// buffers). It reads the process's own memory (processVRAM), not free VRAM: the device suite runs packages side by side, and
// another process's allocations move free VRAM inside the window. Free VRAM's reading is logged beside it.
// I2: the charged bytes do not grow from one request to the next, and after Close the ledger holds no lease.
// The lower bound holds only in a process where no earlier device is still open, so the test fails at its start when one is.
func TestLedger_closesAgainstDevice(t *testing.T) {
	requireCUDADevice(t)
	if open := openDevices(); len(open) > 0 {
		t.Fatalf("%d device(s) created earlier in this process are still open (by %s): devices share the primary context's "+
			"small-allocation pool, so this test's measured delta can read short of the ledger's charge "+
			"(docs/measurements/sb12-memtests-2026-10-28.md §2)", len(open), strings.Join(open, ", "))
	}
	models := append([]string{filepath.Join("../../testdata/llama-tiny")}, realSizeModels(t, "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")...)
	if len(models) < 2 {
		t.Log("the 0.5B checkpoint is not on this box: llama-tiny only")
	}
	const band = 64 << 20
	real := CreateSystemDefaultDevice
	defer func() { CreateSystemDefaultDevice = real }() // the probe below reads free VRAM as each device is created
	created := map[*Device]uint64{}
	createdProc := map[*Device]int64{}
	var baselineErr error
	CreateSystemDefaultDevice = func() (*Device, error) {
		d, err := real()
		if err == nil {
			free, _, e := d.Context().MemInfo()
			if e != nil {
				return nil, e
			}
			created[d] = free
			proc, listed, ok := processVRAM()
			if !ok || !listed {
				baselineErr = fmt.Errorf("nvidia-smi ran: %v, listed this process: %v", ok, listed)
			}
			createdProc[d] = proc
		}
		return d, err
	}
	for _, p := range models {
		m, err := decoder.Load(p, decoder.Options{Backend: "cuda", Quant: "int4"})
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("%s: not resident: %s", p, m.ResidentDecline())
		}
		// I2 within the model's life: a request leaves nothing behind, so the charged bytes after a second and a third identical
		// request equal those after the first (a buffer leaked per request grows them; the sweep at Close would hide it).
		var after []int64
		for range 3 {
			ch, gen := m.Generate(context.Background(), []int{1, 2, 3, 4, 5}, 8, decoder.SamplingParams{})
			for range ch {
			}
			if err := gen.Err(); err != nil {
				t.Fatalf("%s: generate: %v", p, err)
			}
			after = append(after, ledgerOf(r.dev).Usage().Charged)
		}
		if after[1] != after[0] || after[2] != after[0] {
			t.Errorf("%s: the charged bytes grow across identical requests: %v", filepath.Base(p), after)
		}
		free0, seen := created[r.dev]
		if !seen {
			t.Fatalf("%s: the resident's device was not created through CreateSystemDefaultDevice", p)
		}
		var free1 uint64
		if err := r.do(func() error { f, _, e := r.dev.Context().MemInfo(); free1 = f; return e }); err != nil {
			t.Fatalf("%s: free VRAM: %v", p, err)
		}
		if baselineErr != nil {
			t.Skipf("%s: this process's device memory just after the device was created cannot be read (%v); free VRAM is "+
				"device-wide and moves with other processes, so it cannot grade the ledger", filepath.Base(p), baselineErr)
		}
		proc1, listed, ok := processVRAM()
		if !ok || !listed {
			t.Skipf("%s: this process's device memory cannot be read (nvidia-smi ran: %v, listed this process: %v); free VRAM is "+
				"device-wide and moves with other processes, so it cannot grade the ledger", filepath.Base(p), ok, listed)
		}
		u := ledgerOf(r.dev).Usage()
		measured, charged := proc1-createdProc[r.dev], u.ByTier[mem.VRAM]
		t.Logf("%s: measured %d bytes in this process (free VRAM moved %d), the ledger charges %d (requested %d); gap %d; by line %v",
			filepath.Base(p), measured, int64(free0)-int64(free1), charged, u.Requested, measured-charged, u.ByLine)
		if measured < charged || measured > charged+band {
			t.Errorf("%s: measured %d, charged %d: outside [charged, charged+%d]", filepath.Base(p), measured, charged, band)
		}
		dev := r.dev
		_ = m.Close()
		if u := ledgerOf(dev).Usage(); u.Leases != 0 || u.Charged != 0 {
			t.Errorf("%s: after Close the ledger holds %d leases, %d bytes, by line %v", filepath.Base(p), u.Leases, u.Charged, u.ByLine)
		}
	}
}

// TestLedger_openDeviceIsNamed (SB12-L1's plant): openDevices, the set TestLedger_closesAgainstDevice's start check and the
// suite's release check both read, names a device left open by the test that created it, including one a helper creates
// inside a subtest and one created off a test goroutine, and its release clears it. The two call sites themselves are shown red by a hand plant (the SB12-L1 record).
func TestLedger_openDeviceIsNamed(t *testing.T) {
	requireCUDADevice(t)
	before := len(openDevices())
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skip(err)
	}
	if open := openDevices(); len(open) != before+1 || !slices.Contains(open, "TestLedger_openDeviceIsNamed") {
		t.Errorf("with one device left open the check names %v, %d before it", open, before)
	}
	d.ReleaseObjects()
	if open := openDevices(); len(open) != before || slices.Contains(open, "TestLedger_openDeviceIsNamed") {
		t.Errorf("after its release the check still names %v, %d before it", open, before)
	}
	create := func() *Device {
		d, err := CreateSystemDefaultDevice()
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	t.Run("helper", func(t *testing.T) {
		d := create()
		defer d.ReleaseObjects()
		if open := openDevices(); !slices.Contains(open, "TestLedger_openDeviceIsNamed") {
			t.Errorf("a device a helper creates inside a subtest is named %v", open)
		}
	})
	t.Run("executor", func(t *testing.T) {
		// A resident build creates its device on its executor goroutine, which has no test on its stack.
		got := make(chan *Device)
		go createOnAnotherGoroutine(got)
		d := <-got
		if d == nil {
			t.Fatal("no device")
		}
		defer d.ReleaseObjects()
		if open := openDevices(); !slices.ContainsFunc(open, func(s string) bool {
			return strings.HasPrefix(s, "(off a test goroutine") && strings.Contains(s, "TestLedger_openDeviceIsNamed")
		}) {
			t.Errorf("a device created off a test goroutine is named %v", open)
		}
	})
}

// createOnAnotherGoroutine creates a device on a goroutine with no test function on its stack, as a resident's executor does.
func createOnAnotherGoroutine(got chan<- *Device) {
	d, _ := CreateSystemDefaultDevice()
	got <- d
}

// TestLedger_unplannedIsReported (G-MM3a-2's plant): an allocation on the empty line, and a lease left open, are each what the
// suite's release check (ledgerBreak) reports; a tracked pinned host buffer closes with the device; a clean device reports nothing.
func TestLedger_unplannedIsReported(t *testing.T) {
	requireCUDADevice(t)
	real := gpu.ReleasedForTest
	defer func() { gpu.ReleasedForTest = real }()
	var got *mem.Ledger
	gpu.ReleasedForTest = func(d *Device) { markReleased(d); got = ledgerOf(d) }
	for _, plant := range []string{"unplanned", "open", "clean"} {
		d, err := CreateSystemDefaultDevice()
		if err != nil {
			t.Skip(err)
		}
		if _, err := gpu.NewHostBufferOn[float32](d, mem.LineScratch, 16); err != nil {
			t.Fatal(err)
		}
		_ = d.NewBufferLenOn(mem.LineKV, 1<<20)
		switch plant {
		case "unplanned":
			_ = d.MustBufOn("", 3<<20, 3<<20, "planted")
		case "open":
			ledgerOf(d).Reserve(mem.HostAnon, mem.LinePinnedExperts, 4096, 4096) // never released
		}
		d.ReleaseObjects()
		b := ledgerBreak(got)
		switch {
		case plant == "unplanned" && !strings.Contains(b, "unplanned peak 4194304"):
			t.Errorf("an unplanned 3 MiB (charged 4) gives %q", b)
		case plant == "open" && !strings.Contains(b, "1 leases (4096 bytes) open"):
			t.Errorf("an open lease gives %q", b)
		case plant == "clean" && b != "":
			t.Errorf("a clean device gives %q", b)
		}
	}
	if b := ledgerBreak(nil); b == "" {
		t.Error("a device with no ledger is not reported")
	}
}

var sb11Update = flag.Bool("sb11.update", false, "rewrite testdata/sb11_decode_llama_tiny.json from this card (review the diff)")

// sb11Token is one counted decode token's per-operation launches, syncs and allocations (time is not compared).
type sb11Token map[string][3]int64

func sb11Counts(r cost.Report) sb11Token {
	out := sb11Token{}
	for name, c := range r.Decode.Ops {
		out[name] = [3]int64{c.Launches, c.Syncs, c.Allocs}
	}
	return out
}

// sb11PhaseErrors grades a counted token's phase: its wall time is counted and reaches Timings, and Calls counts kernel calls
// only, so it equals the launches (the device counts sit in their own fields).
func sb11PhaseErrors(r cost.Report) []string {
	var errs []string
	d := r.Decode
	if tm := r.Timings(); d.WallNs <= 0 || tm.DecodeMs == nil {
		errs = append(errs, fmt.Sprintf("the token's wall time is %d ns and decode_ms %v: want it counted", d.WallNs, tm.DecodeMs))
	}
	if d.Totals.Calls != d.Totals.Launches {
		errs = append(errs, fmt.Sprintf("totals: %d calls against %d launches; a device count is in Calls", d.Totals.Calls, d.Totals.Launches))
	}
	return errs
}

// countedDecode runs one decode token at pos on r, counted into a fresh counter.
func countedDecode(t *testing.T, m *decoder.Model, r *cudaResident, id, pos int) (cost.Report, []float32) {
	t.Helper()
	c := cost.New()
	var lg []float32
	if err := r.costToken(c, cost.Decode, func() error {
		var e error
		lg, e = r.Forward(m.EmbedResidentForTest(id), pos)
		return e
	}); err != nil {
		t.Fatal(err)
	}
	return c.Report(), slices.Clone(lg)
}

// TestCost_cudaDecodeLaunchCensus prints one decode token's launches per kernel on a real checkpoint (CENSUS_MODEL, a .gguf, at
// CENSUS_QUANT) after prefilling CENSUS_DEPTH positions (default 128), from the same counters TestCost_cudaDecodeExact grades: each
// kernel's launches for the token, the total, and the total per layer. A measurement tool: it skips unless CENSUS_MODEL is set.
func TestCost_cudaDecodeLaunchCensus(t *testing.T) {
	path := os.Getenv("CENSUS_MODEL")
	if path == "" {
		t.Skip("set CENSUS_MODEL (and CENSUS_QUANT, CENSUS_DEPTH)")
	}
	requireCUDADevice(t)
	depth := 128
	if v, err := strconv.Atoi(os.Getenv("CENSUS_DEPTH")); err == nil {
		depth = v
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: os.Getenv("CENSUS_QUANT"), ResidentContext: depth + 64})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	for pos := range depth {
		if _, err := r.Forward(m.EmbedResidentForTest(1000), pos); err != nil {
			t.Fatal(err)
		}
	}
	rep, _ := countedDecode(t, m, r, 1000, depth)
	got := sb11Counts(rep)
	names := make([]string, 0, len(got))
	var total int64
	for n, c := range got {
		names = append(names, n)
		total += c[0]
	}
	slices.SortFunc(names, func(a, b string) int {
		return cmp.Or(cmp.Compare(got[b][0], got[a][0]), cmp.Compare(a, b))
	})
	for _, n := range names {
		c := got[n]
		t.Logf("census %-20s launches %5d  per layer %6.2f  syncs %d", n, c[0], float64(c[0])/float64(r.nLayers), c[1])
	}
	t.Logf("census total: %d launches a token, %d layers, %.2f a layer (fuseQKV %v, fuseG32 %v, actG32 %v, hidden %d)",
		total, r.nLayers, float64(total)/float64(r.nLayers), r.fuseQKV, r.fuseG32, r.actG32, r.hidden)
}

// TestCost_cudaDecodeExact (G-SB11-8, G-SB11-9, part of G-SB11-11): llama-tiny resident on CUDA. Tokens 2 to 4 each count the
// same per-kernel launches, syncs and allocations, equal to the committed golden; their per-kernel launches sum to the device's
// own count (no launch_other); a steady token allocates nothing; logits match the uncounted token's bit for bit; and the two plants
// (an extra launch, an extra sync) are seen.
func TestCost_cudaDecodeExact(t *testing.T) {
	requireCUDADevice(t)
	m, err := decoder.Load(filepath.Join("../../testdata/llama-tiny"), decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	if _, err := r.Forward(m.EmbedResidentForTest(1), 0); err != nil {
		t.Fatal(err)
	}
	var first sb11Token
	for pos := 1; pos <= 3; pos++ {
		rep, _ := countedDecode(t, m, r, 2+pos, pos)
		for _, e := range sb11PhaseErrors(rep) {
			t.Errorf("token %d: %s", pos, e)
		}
		got := sb11Counts(rep)
		if _, other := got["launch_other"]; other {
			t.Errorf("token %d: %d launches not made through r.launch", pos, got["launch_other"][0])
		}
		if got["alloc"][2] != 0 {
			t.Errorf("token %d allocated %d leases", pos, got["alloc"][2])
		}
		if pos == 1 {
			first = got
			continue
		}
		if !reflect.DeepEqual(got, first) {
			t.Errorf("token %d counts differ from token 1's:\n%v\n%v", pos, got, first)
		}
	}
	golden := filepath.Join("testdata", "sb11_decode_llama_tiny.json")
	if *sb11Update {
		b, _ := json.MarshalIndent(first, "", " ")
		if err := os.WriteFile(golden, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	raw, err := os.ReadFile(golden)
	if err != nil {
		t.Fatalf("%v (write it with -sb11.update)", err)
	}
	var want sb11Token
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(first, want) {
		t.Errorf("a decode token's counts differ from the golden:\n got  %v\n want %v", first, want)
	}
	var launches int64
	for _, v := range first {
		launches += v[0]
	}
	t.Logf("a decode token: %d kernels, %d launches, %d syncs", len(first)-2, launches, first["sync"][1])

	// Counting changes nothing: the same token at the same position, uncounted and counted.
	off, err := r.Forward(m.EmbedResidentForTest(9), 4)
	if err != nil {
		t.Fatal(err)
	}
	off = slices.Clone(off)
	_, on := countedDecode(t, m, r, 9, 4)
	for i := range on {
		if math.Float32bits(on[i]) != math.Float32bits(off[i]) {
			t.Fatalf("logit %d differs with the counter on", i)
		}
	}

	// The plants (G-SB11-9).
	defer func() { r.costPlantForTest = 0 }()
	r.costPlantForTest, r.costNamed = 1, 0
	rep, _ := countedDecode(t, m, r, 10, 5)
	planted := sb11Counts(rep)
	diff := 0
	for name, v := range planted {
		if v[0] == want[name][0]+1 {
			diff++
		} else if v != want[name] {
			t.Errorf("the extra-launch plant moved %s from %v to %v", name, want[name], v)
		}
	}
	if _, other := planted["launch_other"]; diff != 1 || other {
		t.Errorf("the extra-launch plant moved %d kernels by one (want 1), launch_other %v", diff, planted["launch_other"])
	}
	r.costPlantForTest = 2
	rep, _ = countedDecode(t, m, r, 11, 6)
	if got := sb11Counts(rep)["sync"][1]; got != want["sync"][1]+1 {
		t.Errorf("the extra-sync plant gives %d syncs, want %d", got, want["sync"][1]+1)
	}
}

// TestLaunchToken_queuedRowsReadTheirOwnEmbedding: tokens launched back to back with no host wait between them each read their own
// embedding row. launchToken copies the row on the stream without synchronizing, so each copy must land after the previous token's
// launches and before its own, and the row must be consumed before the call returns; the logits must equal the same tokens run one
// forward at a time. Memsets queued ahead of each token keep its copy behind the device, which a tiny model's kernels alone do not:
// without them the host never gets ahead and a misordered or late copy passes. Each row is overwritten after its launch, so a copy
// that read its source late would read the wrong row.
func TestLaunchToken_queuedRowsReadTheirOwnEmbedding(t *testing.T) {
	requireCUDADevice(t)
	m, err := decoder.Load(filepath.Join("../../testdata/llama-tiny"), decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	const n = 6
	rows := make([][]float32, n)
	for i := range rows {
		rows[i] = m.EmbedResidentForTest(3 + 7*i)
	}
	var want []float32
	for pos, e := range rows {
		lg, err := r.Forward(e, pos)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want[:0], lg...)
	}
	got := make([]float32, len(want))
	if err := r.do(func() error {
		if e := r.resetState(); e != nil {
			return e
		}
		const busyBytes = 64 << 20
		busy := r.dev.NewBufferBytes(busyBytes)
		for pos, e := range rows {
			for range 8 {
				if e := r.stream.ZeroAsync(busy, busyBytes); e != nil {
					return e
				}
			}
			row := slices.Clone(e)
			if e := r.launchToken(row, pos, pos, pos == n-1); e != nil {
				return e
			}
			for i := range row {
				row[i] = float32(math.NaN())
			}
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		return gpu.Download(r.logits, got)
	}); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("logit %d: %v queued back to back, %v one forward at a time", i, got[i], want[i])
		}
	}
}

// costOffDevice and costOffLaunch are the off path one launch pays, at the registered bound: two of the device's atomic adds and
// the resident's nil check.
type costOffDevice struct{ launches, waits atomic.Int64 }

//go:noinline
func costOffLaunch(d *costOffDevice, c *cost.Counter) bool {
	d.launches.Add(1)
	d.waits.Add(1)
	return c != nil
}

// TestCost_cudaOffShare (G-SB11-10): the off path a launch pays (costOffLaunch, at its registered bound) × the launches of a
// decode token, as a share of a measured decode token on Qwen2.5-Coder-0.5B on the card, is under 0.5%. Heavy; run it under the
// timing lock and note the card's performance state, power limit and the box's load.
func TestCost_cudaOffShare(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") != "1" {
		t.Skip("heavy: set GOINFER_HEAVY_TESTS=1")
	}
	requireCUDADevice(t)
	models := realSizeModels(t, "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
	if len(models) == 0 {
		t.Skip("no 0.5B on this box")
	}
	m, err := decoder.Load(models[0], decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	r := m.ResidentForwardForTest().(*cudaResident)
	for pos := range 8 {
		if _, err := r.Forward(m.EmbedResidentForTest(100+pos), pos); err != nil {
			t.Fatal(err)
		}
	}
	rep, _ := countedDecode(t, m, r, 300, 8)
	launches := rep.Decode.Totals.Launches
	const tokens = 64
	start := time.Now()
	for i := range tokens {
		if _, err := r.Forward(m.EmbedResidentForTest(400+i), 9+i); err != nil {
			t.Fatal(err)
		}
	}
	perToken := time.Since(start) / tokens
	var dev costOffDevice
	hook := testing.Benchmark(func(b *testing.B) {
		for b.Loop() {
			if costOffLaunch(&dev, nil) {
				b.Fatal("on")
			}
		}
	})
	perLaunch := float64(hook.T.Nanoseconds()) / float64(hook.N) // NsPerOp truncates to whole nanoseconds
	share := perLaunch * float64(launches) / float64(perToken.Nanoseconds())
	load, _ := os.ReadFile("/proc/loadavg")
	t.Logf("decode %v a token, %d launches a token, the off path %.2f ns a launch (%d runs): %.4f%% of a token; load %s",
		perToken, launches, perLaunch, hook.N, 100*share, strings.TrimSpace(string(load)))
	if share >= 0.005 {
		t.Errorf("the off path costs %.3f%% of a decode token, at or over the registered 0.5%%", 100*share)
	}
}

// cudaGenerate runs a greedy Generate on m with c on the context (nil: off) and returns the emitted tokens and how many
// prompt tokens the resident's prefix reuse skipped.
func cudaGenerate(t *testing.T, m *decoder.Model, prompt []int, n int, c *cost.Counter) ([]int, int) {
	t.Helper()
	stream, g := m.Generate(cost.WithCounter(context.Background(), c), prompt, n, decoder.SamplingParams{Temperature: 0})
	var out []int
	for id := range stream {
		out = append(out, id)
	}
	if err := g.Err(); err != nil {
		t.Fatal(err)
	}
	return out, g.PrefillReused
}

// TestCost_cudaGenerateOnTheWire (G-SB11b-4): llama-tiny resident on CUDA, int4, the greedy fast paths off so each decode token
// is G-SB11-8's plain Forward. A counted Generate's prefill is one span covering the prompt; its decode covers one token per
// emitted token, and each kernel's launches are G-SB11-8's per-token golden times the tokens; its tokens equal an uncounted
// Generate's. Under MC3 (a resident shared by generations) nothing is counted: the report is empty.
func TestCost_cudaGenerateOnTheWire(t *testing.T) {
	requireCUDADevice(t)
	m, err := decoder.Load(filepath.Join("../../testdata/llama-tiny"), decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, ok := m.ResidentForwardForTest().(*cudaResident); !ok {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	decoder.SetKnobEnvForTest(t, m, "GOINFER_NO_GREEDY_FASTPATH", "1")
	raw, err := os.ReadFile(filepath.Join("testdata", "sb11_decode_llama_tiny.json"))
	if err != nil {
		t.Fatal(err)
	}
	var perToken sb11Token
	if err := json.Unmarshal(raw, &perToken); err != nil {
		t.Fatal(err)
	}

	// The counted run goes first, on a cold resident: the second run's prompt is then reused, and a prefill computes only what
	// was not (len(prompt) - PrefillReused tokens).
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	c := cost.New()
	on, reused := cudaGenerate(t, m, prompt, 5, c)
	off, _ := cudaGenerate(t, m, prompt, 5, nil)
	if !slices.Equal(on, off) {
		t.Fatalf("tokens %v with the counter on, %v off", on, off)
	}
	r := c.Report()
	if want := int64(len(prompt) - reused); r.Prefill == nil || r.Prefill.Tokens != want || r.Prefill.WallNs <= 0 {
		t.Errorf("prefill phase %+v: want one span of %d tokens (%d reused) with its wall time", r.Prefill, want, reused)
	}
	if reused != 0 {
		t.Errorf("the counted run reused %d prompt tokens on a cold resident", reused)
	}
	// A warm turn's prefill computes only the tokens it did not reuse.
	cw := cost.New()
	if _, rw := cudaGenerate(t, m, prompt, 5, cw); cw.Report().Prefill == nil || cw.Report().Prefill.Tokens != int64(len(prompt)-rw) {
		t.Errorf("a warm turn (%d reused): prefill %+v, want %d tokens", rw, cw.Report().Prefill, len(prompt)-rw)
	}
	if r.Decode == nil {
		t.Fatal("no decode phase")
	}
	n := int64(len(on))
	if r.Decode.Tokens != n || r.Decode.WallNs <= 0 {
		t.Errorf("decode phase: %d tokens over %d ns, want %d tokens (one per emitted token) and its wall time", r.Decode.Tokens, r.Decode.WallNs, n)
	}
	for name, v := range perToken {
		if name == "sync" || name == "alloc" {
			continue
		}
		if got, want := r.Decode.Ops[name].Launches, v[0]*n; got != want {
			t.Errorf("decode %s: %d launches, want the golden's %d per token times %d", name, got, v[0], n)
		}
	}
	if o, ok := r.Decode.Ops["launch_other"]; ok {
		t.Errorf("%d decode launches not made through r.launch", o.Launches)
	}

	// With the fast paths back on (the greedy chain among them), a counted generation still counts only its emitted tokens:
	// launches per token are the same for 3 and 5 tokens. A forward queued ahead of the host and never emitted would add one
	// token's launches to each, which breaks the proportion.
	decoder.SetKnobEnvForTest(t, m, "GOINFER_NO_GREEDY_FASTPATH", "")
	launches := func(n int) (int64, int64) {
		c := cost.New()
		out, _ := cudaGenerate(t, m, prompt, n, c)
		r := c.Report()
		if r.Decode == nil || r.Decode.Tokens != int64(len(out)) {
			t.Fatalf("fast paths, %d tokens: decode phase %+v, want %d tokens", n, r.Decode, len(out))
		}
		return r.Decode.Totals.Launches, int64(len(out))
	}
	l3, n3 := launches(3)
	l5, n5 := launches(5)
	if l3*n5 != l5*n3 {
		t.Errorf("fast paths: %d launches for %d tokens and %d for %d: not one token's launches per emitted token", l3, n3, l5, n5)
	}

	// Nothing decoded, nothing counted: a stop on the first token emits none, and the decode phase is absent, as on the CPU.
	c = cost.New()
	stream, g := m.Generate(cost.WithCounter(context.Background(), c), prompt, 5, decoder.SamplingParams{Temperature: 0, StopIDs: []int{on[0]}})
	for range stream {
		t.Fatal("a stop on the first token emitted a token")
	}
	if err := g.Err(); err != nil {
		t.Fatal(err)
	}
	if r := c.Report(); r.Decode != nil {
		t.Errorf("nothing decoded, but a decode phase %+v", r.Decode)
	}

	// MC3: a resident shared by generations counts nothing for any one of them.
	m2, err := decoder.Load(filepath.Join("../../testdata/llama-tiny"), decoder.Options{Backend: "cuda", Quant: "int4", ResidentKVSlots: 2})
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	if got := m2.EnableResidentConcurrency(2); got != 2 {
		t.Skipf("MC3 did not engage on llama-tiny (EnableResidentConcurrency(2) = %d)", got)
	}
	c2 := cost.New()
	cudaGenerate(t, m2, prompt, 3, c2) // the tokens and reuse are not read: only that nothing was counted
	if r2 := c2.Report(); r2.Prefill != nil || r2.Decode != nil {
		t.Errorf("under MC3 a generation was counted: %+v", r2)
	}
}

// cardWeightMiB is the device's drop across a build's dense-line allocations (the weight arena and the final norm), MiB, from the
// allocation sequence each build made (docs/measurements/memfix-e2-2026-11/seq-after-*.tsv.gz: free VRAM read after every
// allocation). The scratch allocated before the weights is not in it. The plan prices this as the dense weights plus packedAllocSlack.
var cardWeightMiB = map[string]float64{
	"qwen2.5-coder-0.5b-instruct-q4_k_m.gguf":   324,
	"qwen2.5-coder-1.5b-instruct-q4_k_m.gguf":   928,
	"llama-3.2-1b-instruct-q4_k_m.gguf":         774,
	"gemma3-1b-q4_k_m.gguf":                     664,
	"qwen25vl-3b-instruct":                      1788,
	"gemma-3-4b-it":                             2364,
	"qwen2.5-7b-instruct-q4_k_m.gguf":           4024,
	"gemma-4-e2b-gguf/gemma-4-E2B_q4_0-it.gguf": 1386,
}

// TestPlanSlack_pricesThePacking (KV3-S1-residual): on every real checkpoint whose weight upload was read against the card, the
// plan's weight figure (dense bytes plus the planned slack) is within 2 MiB of the card's drop; the readings are in
// docs/measurements/memfix-e2-2026-11/README.md.
func TestPlanSlack_pricesThePacking(t *testing.T) {
	ran := 0
	for rel, want := range cardWeightMiB {
		paths := realSizeModels(t, rel)
		if len(paths) == 0 {
			t.Logf("%s: not on this box", rel)
			continue
		}
		t.Run(filepath.Base(rel), func(t *testing.T) {
			m, err := decoder.Load(paths[0], decoder.Options{Backend: "cpu", Quant: "int4"})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			got := float64(m.ResidentDenseWeightBytesFor("cuda")+m.PlanSlack("cuda")) / (1 << 20)
			t.Logf("plan %.2f MiB against the card's %.2f MiB (%+.2f)", got, want, got-want)
			if got < want-2 || got > want+2 {
				t.Errorf("the plan prices %.2f MiB of weights, the card took %.2f: %+.2f MiB, bar 2", got, want, got-want)
			}
		})
		ran++
	}
	if ran == 0 {
		t.Skip("none of the checkpoints is on this box")
	}
}
