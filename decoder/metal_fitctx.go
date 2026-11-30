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

// MetalLoadPlan is what a Metal load of m costs on free bytes, priced as the build's guard prices it (backend/metal's
// resolveMetalCtxCap and metalKVSlots). An unpinned context is MetalFitCtx's; a pinned one past the model's window is the window.
// A routed MoE whose experts do not fit resident is planned as the build takes it: paged, at the context a paged load takes, when
// the load asks for the cache or leaves --moe-cache-experts at its default (MoECacheExpertsDefault), and declined otherwise.
// The guard's fixed need adds the raised block tables of every slot asked, and each slot kept after the first costs its KV at the
// context and its recurrent state; the build keeps the most slots, up to MetalKVSlotsWanted, that fit. Plan prices one slot, so
// the rest are ExtraBytes, as fit.PlanRequest.KVSlots' contract asks of a multi-slot caller. An expert cache the build sizes
// itself is sized beside one KV slot, and the further slots take what is left, so its slot count stands and they are priced
// beside it.
func (m *Model) MetalLoadPlan(free int64, req PlanRequest) MetalLoad {
	want := m.MetalKVSlotsWanted()
	planAt := func(paged bool) (MetalFit, PlanRequest, Plan) {
		r := req
		var f MetalFit
		if !r.CtxPinned {
			f = m.MetalFitCtx(MetalFitInput{FreeBytes: free, FreeKnown: true, KVSlots: want, PagedMoE: paged})
			r.Ctx, r.CtxPinned = f.Ctx, true
		} else if w := m.Config().MaxPositions; w > 0 && r.Ctx > w {
			r.Ctx = w
		}
		return f, r, m.Plan("metal", free, r)
	}
	asked := req.Slots > 0 || m.MoECacheExperts()
	f, at, p := planAt(asked)
	if p.Placement == PlacementExpertCached && !asked {
		if !m.MoECacheExpertsDefault() {
			p = Plan{Backend: "metal", FreeBytes: free, Placement: PlacementDecline, Reason: "every expert resident does not fit, and " +
				"--moe-cache-experts=false keeps the load from paging them, so it declines to the CPU (paged: " + p.Reason + ")"}
			return MetalLoad{Plan: p, KVSlots: 1, Fit: f}
		}
		f, at, p = planAt(true)
	}
	if p.Placement == PlacementDecline {
		return MetalLoad{Plan: p, KVSlots: 1, Fit: f}
	}
	raise, perSlot := m.MetalKVTableRaiseBytes(want, p.Ctx), m.MetalKVSlotBytes(p.Ctx)+p.StateBytes
	n := want
	for n > 1 && p.NeedBytes()+raise+int64(n-1)*perSlot > free {
		n--
	}
	further := raise + int64(n-1)*perSlot
	switch {
	case further <= 0:
	case p.Placement == PlacementExpertCached && req.Slots == 0:
		p.ExtraBytes += further
	default:
		at.ExtraBytes += further
		p = m.Plan("metal", free, at)
	}
	return MetalLoad{Plan: p, KVSlots: n, Further: further, Fit: f}
}
