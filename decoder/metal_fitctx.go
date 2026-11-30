package decoder

import (
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// MetalDefaultKVSlots is how many resident KV slots Metal keeps when the count asked is the caller's default, not the operator's.
const MetalDefaultKVSlots = memprice.MetalDefaultKVSlots

// MetalFitMarginBytes is the memory MetalFitCtx leaves under the budget it is given. Metal's load-time guard reads the live budget
// again after the context is chosen, and a context taken at the exact edge would be halved by it on a drift of a few megabytes
// (docs/code-notes/metal.md#metalFitFor).
const MetalFitMarginBytes = mem.MetalFitMargin

// MetalFitInput is what MetalFitCtx decides from. The caller resolves each field, so the Metal load and `goinfer-chat fit` can hand it
// the same facts and get the same context.
type MetalFitInput struct {
	FreeBytes int64 // the Metal memory budget (the registered "metal" probe: the live ceiling), before the margin; read only when FreeKnown
	FreeKnown bool
	KVSlots   int  // resident KV slots the load asks for, 1 or more: each holds a whole KV cache at the chosen context
	Lower     int  // a context the choice may not exceed and that lowers the floor with it: a guard pin, or what a memory decline shrank to; 0 for none
	PagedMoE  bool // the load pages its routed experts, whose pager lives on the memory a larger context would take
}

// MetalFit is MetalFitCtx's answer: the context, the KV it costs across the slots priced, and why, in a few words for a banner.
type MetalFit struct {
	Ctx     int
	KVSlots int
	KVBytes int64
	Why     string
}

// MetalFitCtx is the resident context an unpinned Metal load takes (fit by default, CUDA's resolveCtxCapFit shape): it asks Plan for
// MetalFitDefaultCtx positions, clamped to the model's window, and gives up context until every requested KV slot fits beside the
// weights and MetalFitMarginBytes. The answer is never under MetalCtxDefault, except that in.Lower caps the candidate and the floor alike: it only lowers.
// It is MetalCtxDefault (or in.Lower under it) when the fit is off, the load pages MoE experts, the memory budget is unknown, or
// nothing larger fits. An explicit -ctx is not this function's business: the caller honours it as given.
//
// KV is priced as Metal allocates it for this model (MetalKVBytes), and a companion's bytes (ExtraResidentBytes) as CUDA prices them.
// The load carries the pinned ceiling (MetalCtxCeiling); the candidate, at most MetalFitDefaultCtx, bounds every context asked.
func (m *Model) MetalFitCtx(in MetalFitInput) MetalFit {
	candidate := MetalFitDefaultCtx
	if w := m.Config().MaxPositions; w > 0 && candidate > w {
		candidate = w
	}
	load := m.deviceLoad("metal", PlanRequest{CtxPinned: true})
	kv := load.KV
	load.KV = func(ctx int) int64 { return kv(ctx) + m.MetalKVTableRaiseBytes(in.KVSlots, ctx) } // the tables at the raised cap, once
	a := mem.SolveMetalCtx(mem.MetalCtxLoad{
		Load: load, KVSlot: m.MetalKVSlotBytes, Floor: MetalCtxDefault, Candidate: candidate, Lower: in.Lower, Slots: in.KVSlots,
		FitDisabled: m.FitDisabled(), PagedMoE: in.PagedMoE, FreeKnown: in.FreeKnown, Ineligible: m.planIneligible("metal", PlanRequest{}) != "",
		ExtraBytes: m.ExtraResidentBytes(), ExtraKVPerPosition: m.ExtraResidentKVPerPosition(), Pad: metalKVPad,
	}, mem.Machine{Free: map[mem.Tier]int64{mem.Unified: in.FreeBytes}}, mem.DefaultPolicy())
	return MetalFit{Ctx: a.Ctx, KVSlots: a.Slots, KVBytes: a.KVBytes, Why: a.Why}
}

// MetalFitWhy is MetalFitCtx's reason for a context it grew past the default: the slots it holds and what their KV costs.
func MetalFitWhy(slots int, kvBytes int64) string { return mem.MetalFitWhy(slots, kvBytes) }

// MetalKVSlotsWanted is how many resident KV slots a Metal build asks memory for: the model's request
// (ResidentKVSlotsRequestFor("metal")), or MetalDefaultKVSlots when that request is only the caller's default. The build keeps as many
// of them as fit (MetalLoadPlan's KVSlots).
func (m *Model) MetalKVSlotsWanted() int {
	n := m.ResidentKVSlotsRequestFor("metal")
	if m.opts.ResidentKVSlotsDefault && n > MetalDefaultKVSlots {
		n = MetalDefaultKVSlots
	}
	return max(n, 1)
}

// MetalLoad is MetalLoadPlan's answer.
type MetalLoad struct {
	Plan    Plan     // NeedBytes covers every slot kept
	KVSlots int      // the KV slots the build keeps: as many of MetalKVSlotsWanted as fit beside the first
	Further int64    // what the slots after the first add (KV and recurrent state), with the raised block tables of every slot asked
	Fit     MetalFit // MetalFitCtx's answer for an unpinned context; the zero value for a pinned one
}

// MetalLoadPlan is what a Metal load of m costs on free bytes, planned in the build's order (backend/metal's residentPreBuild and
// metalKVSlots) and priced as its guard prices it. The context is MetalFitCtx's, or a pinned one clamped to the model's window; an
// unpinned one the guard refuses is halved, down to memprice.MetalCtxShrinkFloor, before anything else gives. A routed MoE whose
// experts still do not fit resident pages them, with the same shrink, when the load asks for the cache or leaves
// --moe-cache-experts at its default (MoECacheExpertsDefault), and declines otherwise. All of that is decided beside one KV slot;
// then the build keeps the most slots, up to MetalKVSlotsWanted, whose KV and recurrent state fit beside it with the raised block
// tables of every slot asked, and never revisits the placement, so those bytes are priced beside it (Further) rather than planned.
func (m *Model) MetalLoadPlan(free int64, req PlanRequest) MetalLoad {
	want := m.MetalKVSlotsWanted()
	planAt := func(paged bool) (MetalFit, Plan, bool) {
		r := req
		var f MetalFit
		if !r.CtxPinned {
			f = m.MetalFitCtx(MetalFitInput{FreeBytes: free, FreeKnown: true, KVSlots: want, PagedMoE: paged})
			r.Ctx, r.CtxPinned = f.Ctx, true
		} else if w := m.Config().MaxPositions; w > 0 && r.Ctx > w {
			r.Ctx = w
		}
		fits := func(p Plan) bool {
			return p.Placement == PlacementResident || paged && p.Placement == PlacementExpertCached
		}
		p := m.Plan("metal", free, r)
		for c := r.Ctx; !fits(p) && !req.CtxPinned && c > memprice.MetalCtxShrinkFloor; {
			c = max(c/2, memprice.MetalCtxShrinkFloor)
			s := r
			s.Ctx = c
			if q := m.Plan("metal", free, s); fits(q) {
				p = q
			}
		}
		return f, p, fits(p)
	}
	asked := req.Slots > 0 || m.MoECacheExperts()
	f, p, ok := planAt(asked)
	if _, _, isMoE := m.moeGeometry(); !ok && !asked && isMoE {
		if !m.MoECacheExpertsDefault() {
			p = Plan{Backend: "metal", FreeBytes: free, Placement: PlacementDecline, Reason: "every expert resident does not fit, and " +
				"--moe-cache-experts=false keeps the load from paging them, so it declines to the CPU"}
			return MetalLoad{Plan: p, KVSlots: 1, Fit: f}
		}
		f, p, ok = planAt(true)
	}
	if !ok {
		return MetalLoad{Plan: p, KVSlots: 1, Fit: f}
	}
	raise, perSlot := m.MetalKVTableRaiseBytes(want, p.Ctx), m.MetalKVSlotBytes(p.Ctx)+p.StateBytes
	n := want
	for n > 1 && p.NeedBytes()+raise+int64(n-1)*perSlot > free {
		n--
	}
	further := raise + int64(n-1)*perSlot
	p.ExtraBytes += further
	return MetalLoad{Plan: p, KVSlots: n, Further: further, Fit: f}
}
