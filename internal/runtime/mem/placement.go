package mem

import "fmt"

// Placement is where a device plan puts a model's weights.
type Placement int

const (
	Resident            Placement = iota
	ExpertCached                  // the routed experts in a cache of Slots per layer
	HostComputedExperts           // reserved: never chosen
	WeightPaged                   // the CPU pages weights from disk: its fallback for what does not fit
	Declined
)

// DeviceLoad is what a resident build puts on one backend's memory, as the caller priced it from the loaded model.
type DeviceLoad struct {
	Backend string
	Tier    Tier // the Machine tier whose reading is the backend's free memory

	DenseBytes      int64 // the fixed term: every non-expert matrix the backend holds
	ExpertBytesFull int64 // every routed expert, unpaged; 0 for a dense model
	NExperts, TopK  int   // per layer; NExperts 0 for a dense model
	// HostFixed is the host copy a unified-memory backend holds whatever the expert cache does (the dense weights'); HostAll is
	// the host copy with every expert unpaged, asked only when the plan tries it. Both 0 off Metal.
	HostFixed int64
	HostAll   func() int64
	// ExpertBytesFixed is what the experts line holds whatever the slots (gpt-oss's bias tables; the CPU's expert structs). It is priced wherever
	// the dense weights are, and in DevicePlan.ExpertBytesUsed on an MoE placement.
	ExpertBytesFixed int64
	KV               KVCurve // the backend's KV allocation at a context
	// FixedSlack is what the backend's allocator adds over the buffers of the fixed terms (CUDA rounds every buffer of 2 MiB or
	// more up to 2 MiB); it is priced wherever the dense weights are.
	FixedSlack int64
	// StateBytes is one KV slot's recurrent and conv state on this backend (mem.LineState), 0 for a model with none. It does not grow
	// with the context, and is priced wherever the dense weights are.
	StateBytes int64
	// ScratchBytes is what the backend's build holds for its forward passes once a load (Metal's decode scratch), 0 where none is
	// priced. It does not grow with the context, and is priced wherever the dense weights are. ScratchPagedExtra is what the scratch
	// holds beyond it when the routed experts page (Metal's slot indices), priced on an expert cache under the expert count.
	ScratchBytes      int64
	ScratchPagedExtra int64

	// AutoSlotsMax is the most expert slots a layer the backend's cache takes when it sizes itself (Metal's,
	// memprice.MetalAutoMoESlotsMax), so a plan that chooses the count stops there too; 0 for none. PlanRequest.Slots is not capped.
	AutoSlotsMax int
	// CacheBelowExperts says a cache of every expert is the backend's resident load (Metal's: its build stacks every expert when the
	// slots reach the count, host copy and all), so a cache that pages holds at most NExperts-1 and an explicit request for every
	// expert is the resident, which the plan has already found does not fit.
	CacheBelowExperts bool

	CtxCeiling int // a fixed context cap past which the backend allocates nothing more (0 for none)
	// CtxStep is the grid a shrunk context stays on (Metal allocates KV in 8-position steps; 1 elsewhere). CtxSearch makes the
	// context search a bisection instead of arithmetic, for a backend whose KV is a step function plus a constant (CUDA).
	CtxStep   int
	CtxSearch bool
}

// PlanRequest is what the caller asked for, every default already resolved.
type PlanRequest struct {
	Ctx        int
	CtxPinned  bool  // refuse rather than shrink
	Slots      int   // an explicit expert-cache slot count; 0 lets the plan choose
	ExtraBytes int64 // whatever shares the device and the model does not know of (a drafter, a tower)
}

// DevicePlan is SolvePlacement's answer, with every number behind it. A field a path does not reach stays zero, as the
// decoder's Plan reports it.
type DevicePlan struct {
	Placement       Placement
	Ctx, Slots      int
	ExpertBytesUsed int64
	KVBytes         int64
	HostCopyBytes   int64
	StateBytes      int64 // DeviceLoad.StateBytes: the plan's state line
	ScratchBytes    int64 // DeviceLoad.ScratchBytes: the plan's scratch line
	Reason          string
}

// slackNote names the allocator's rounding in a reason when there is any.
func slackNote(b int64) string {
	if b <= 0 {
		return ""
	}
	return fmt.Sprintf(" + allocation rounding %s", GiB(b))
}

// stateNote names the recurrent state in a reason when there is any.
func stateNote(b int64) string {
	if b <= 0 {
		return ""
	}
	return fmt.Sprintf(" + recurrent state %s", GiB(b))
}

// scratchNote names the backend's scratch in a reason when there is any.
func scratchNote(b int64) string {
	if b <= 0 {
		return ""
	}
	return fmt.Sprintf(" + scratch %.2f MB", float64(b)/(1<<20))
}

func hostCopyNote(b int64) string {
	if b <= 0 {
		return ""
	}
	return fmt.Sprintf(" + host copy %s", GiB(b))
}

// SolvePlacement places l on m's free memory for l.Tier: the dense weights always stay, and the context shrinks toward the
// policy's plan floor before anything else gives (it costs no numerics). An MoE is placed resident if every expert fits beside
// the floor's context, else as an expert cache; each placement's experts are reserved before its context grows. The CPU never
// declines: what does not fit pages from disk.
func SolvePlacement(l DeviceLoad, req PlanRequest, m Machine, pol Policy) DevicePlan {
	return solvePlacement(l, req, m, pol, true)
}

// solvePlacement is SolvePlacement; withReserve false is the planner before the MoE reserve, the monotone test's planted defect.
func solvePlacement(l DeviceLoad, req PlanRequest, m Machine, pol Policy, withReserve bool) DevicePlan {
	free := m.Available(l.Tier)
	p := DevicePlan{StateBytes: l.StateBytes, ScratchBytes: l.ScratchBytes}
	weights := l.DenseBytes + l.ExpertBytesFixed // what a reason quotes as dense; the scratch has its own note
	fixed := weights + l.ScratchBytes
	decline := func(format string, args ...any) DevicePlan {
		p.Reason = fmt.Sprintf(format, args...)
		if l.Backend == "cpu" {
			p.Placement = WeightPaged
		} else {
			p.Placement = Declined
		}
		return p
	}
	// An MoE whose experts could not be priced (under a byte each) is not placed on unknown bytes, resident or cached.
	if l.NExperts > 0 && l.ExpertBytesFull < int64(l.NExperts) {
		return decline("the routed experts could not be priced (%d bytes over %d experts): nothing is placed on unknown bytes",
			l.ExpertBytesFull, l.NExperts)
	}
	// reserve is the expert bytes priced before the context grows: an MoE placement's experts are reserved first (owner
	// decision), or one more KV step could leave no room for them
	// and more memory would give a worse placement.
	var reserve int64
	tryCtx := func(ctx int) (kv int64, fits bool) {
		kv = l.KV(ctx)
		fits = fixed+l.StateBytes+l.FixedSlack+l.HostFixed+reserve+kv+req.ExtraBytes <= free
		if l.CtxCeiling > 0 && ctx > l.CtxCeiling {
			fits = false
		}
		return kv, fits
	}
	floor := pol.PlanCtxFloor
	chooseCtx := func() (ctx int, kv int64, ok bool) {
		if kv, fits := tryCtx(req.Ctx); fits {
			return req.Ctx, kv, true
		}
		if req.CtxPinned {
			kv, _ := tryCtx(req.Ctx)
			return req.Ctx, kv, false
		}
		if l.CtxSearch {
			// KV is whole blocks beside a constant here, so a rate read off one position misprices: search for the largest
			// context that fits (tryCtx is monotone in it), never past what was asked.
			if _, fits := tryCtx(floor); !fits {
				return req.Ctx, l.KV(req.Ctx), false
			}
			lo, hi := floor, req.Ctx // fits(lo), !fits(hi)
			for hi-lo > 1 {
				if mid := lo + (hi-lo)/2; func() bool { _, ok := tryCtx(mid); return ok }() {
					lo = mid
				} else {
					hi = mid
				}
			}
			return lo, l.KV(lo), true
		}
		step := max(l.CtxStep, 1)
		perPos := l.KV(step) / int64(step)
		if perPos <= 0 {
			return req.Ctx, 0, false
		}
		budget := free - fixed - l.StateBytes - l.FixedSlack - l.HostFixed - reserve - req.ExtraBytes
		fitCtx := int(budget/perPos) / step * step
		if l.CtxCeiling > 0 && fitCtx > l.CtxCeiling {
			fitCtx = l.CtxCeiling // a fixed cap, not a byte budget: never grow past it either
		}
		if fitCtx < floor {
			return req.Ctx, l.KV(req.Ctx), false
		}
		if fitCtx > req.Ctx {
			fitCtx = req.Ctx // never grow past what was asked
		}
		return fitCtx, l.KV(fitCtx), true
	}

	var hostAll int64 // every expert resident; unpaged experts carry a host copy too on Metal
	if l.HostAll != nil {
		hostAll = l.HostAll()
	}
	if withReserve && l.NExperts > 0 {
		// Resident first, every expert and its host copy reserved; then the expert cache, its top-k reserved. Each picks its own
		// context, so the placement never worsens with more memory, and the context never shrinks within one.
		reserve = l.ExpertBytesFull + max(hostAll-l.HostFixed, 0)
		if ctx, kv, ok := chooseCtx(); ok {
			p.Placement, p.Ctx, p.KVBytes = Resident, ctx, kv
			p.ExpertBytesUsed, p.HostCopyBytes = l.ExpertBytesFull+l.ExpertBytesFixed, hostAll
			p.Reason = fmt.Sprintf("dense %s + experts %s%s + KV@%d %s fits %s free",
				GiB(l.DenseBytes), GiB(p.ExpertBytesUsed), stateNote(l.StateBytes)+scratchNote(l.ScratchBytes)+slackNote(l.FixedSlack)+hostCopyNote(hostAll), ctx, GiB(kv), GiB(free))
			return p
		}
		reserve = 0
		if l.ExpertBytesFull >= int64(l.NExperts) {
			reserve = int64(l.TopK) * (l.ExpertBytesFull / int64(l.NExperts))
		}
	}
	paged := int64(0) // an expert cache's scratch beyond a resident build's, solved for as held
	if l.NExperts > 0 {
		paged = l.ScratchPagedExtra
		fixed += paged
	}
	ctx, kv, ctxOK := chooseCtx()
	p.Ctx, p.KVBytes = ctx, kv
	if !ctxOK {
		if l.CtxCeiling > 0 && req.Ctx > l.CtxCeiling {
			if l.Backend == "metal" {
				return decline("context %d exceeds metal's %d-position ceiling — pass a smaller -ctx", req.Ctx, l.CtxCeiling)
			}
			return decline("context %d exceeds webgpu's fixed %d-position ceiling at this KV precision (M-32) — pass a smaller -ctx or drop --kv-f16/--kv-i8",
				req.Ctx, l.CtxCeiling)
		}
		return decline("context %d does not fit even at the %d-position floor: dense %s%s + KV %s exceeds %s free",
			req.Ctx, floor, GiB(weights), stateNote(l.StateBytes)+scratchNote(l.ScratchBytes+paged)+slackNote(l.FixedSlack)+hostCopyNote(l.HostFixed), GiB(kv), GiB(free))
	}
	if l.NExperts == 0 {
		p.Placement = Resident
		p.HostCopyBytes = l.HostFixed
		p.Reason = fmt.Sprintf("dense %s%s + KV@%d %s fits %s free", GiB(l.DenseBytes), stateNote(l.StateBytes)+scratchNote(l.ScratchBytes)+slackNote(l.FixedSlack)+hostCopyNote(l.HostFixed), ctx, GiB(kv), GiB(free))
		return p
	}
	// Every expert resident, at the context just chosen.
	if fixed-paged+l.StateBytes+l.FixedSlack+l.ExpertBytesFull+hostAll+kv+req.ExtraBytes <= free {
		p.Placement = Resident
		p.ExpertBytesUsed = l.ExpertBytesFull + l.ExpertBytesFixed
		p.HostCopyBytes = hostAll
		p.Reason = fmt.Sprintf("dense %s + experts %s%s + KV@%d %s fits %s free",
			GiB(l.DenseBytes), GiB(p.ExpertBytesUsed), stateNote(l.StateBytes)+scratchNote(l.ScratchBytes)+slackNote(l.FixedSlack)+hostCopyNote(hostAll), ctx, GiB(kv), GiB(free))
		return p
	}
	// The largest slot count whose bytes fit beside the fixed terms. A layer's experts are uniform in shape, so this is arithmetic.
	// A cache under the expert count pages and holds the paged slot indices too, so they are charged, and quoted, exactly where it
	// pages: where the room holds fewer than every expert, or a smaller count was asked for.
	perExpert := l.ExpertBytesFull / int64(l.NExperts) // at least 1: unpriced experts declined above
	room := free - (fixed - paged) - l.StateBytes - l.FixedSlack - l.HostFixed - kv - req.ExtraBytes
	most, capNote := l.NExperts, "" // the slots taken when the room holds more: every expert, an explicit request, or the backend's own cap
	if l.CacheBelowExperts {
		if req.Slots >= l.NExperts {
			return decline("%d expert slots a layer hold all %d experts, which on %s is the resident load, and it does not fit %s free",
				req.Slots, l.NExperts, l.Backend, GiB(free))
		}
		most = l.NExperts - 1
	}
	switch {
	case req.Slots > 0:
		most = min(most, req.Slots) // an explicit, smaller request is honoured even if more would fit
	case l.AutoSlotsMax > 0 && l.AutoSlotsMax < most:
		most, capNote = l.AutoSlotsMax, fmt.Sprintf(" (the cache's own cap of %d a layer)", l.AutoSlotsMax)
	}
	held := int64(0)
	if room < int64(l.NExperts)*perExpert || most < l.NExperts {
		held = paged
	}
	remaining := room - held
	if remaining <= 0 {
		return decline("dense %s%s + KV@%d %s alone exceeds %s free — no room left for any expert cache",
			GiB(weights), stateNote(l.StateBytes)+scratchNote(l.ScratchBytes+held)+slackNote(l.FixedSlack)+hostCopyNote(l.HostFixed), ctx, GiB(kv), GiB(free))
	}
	slots := int(remaining / perExpert)
	if slots >= most {
		slots = most
	} else {
		capNote = ""
	}
	if slots < l.TopK {
		return decline("expert-cached needs at least top-k=%d slots/layer (%s) but only %s is free beside dense+KV",
			l.TopK, GiB(int64(l.TopK)*perExpert), GiB(remaining))
	}
	p.Placement = ExpertCached
	p.Slots = slots
	p.ScratchBytes += held
	p.ExpertBytesUsed = int64(slots)*perExpert + l.ExpertBytesFixed
	p.HostCopyBytes = l.HostFixed
	p.Reason = fmt.Sprintf("dense %s%s + %d/%d experts%s %s + KV@%d %s fits %s free",
		GiB(l.DenseBytes), stateNote(l.StateBytes)+scratchNote(l.ScratchBytes)+slackNote(l.FixedSlack)+hostCopyNote(l.HostFixed), slots, l.NExperts, capNote, GiB(p.ExpertBytesUsed), ctx, GiB(kv), GiB(free))
	return p
}
