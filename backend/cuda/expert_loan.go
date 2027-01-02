//go:build cuda

package cuda

import (
	"fmt"
	"strconv"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/expertloan"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/fitdecide"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
)

// A long prompt on a model whose experts are cached re-uploads the experts each pass routes to, so fewer, wider passes read it
// faster. The full cache leaves no room for a wide pass's scratch, so the cache lends it some slots' memory while the prompt is
// read and has every slot back before the first token (Options.MoEWidePrefill; the plan and its state are package expertloan).

// expertLoan is cudaResident's side of it.
type expertLoan struct {
	on     bool // Options.MoEWidePrefill
	priced bool // the load caches experts and its prefill groups rows by expert, whose scratch expertPassBytes prices
	ledger expertloan.Ledger
	// room is the bytes a pass may take beside the whole cache, and slots the whole cache's slots per layer, both read after the
	// build; slots 0 is unread. Neither changes afterwards, so any goroutine reads them: a resize for another allocation
	// (ResizeExpertCache) hands the slots' memory to that allocation, not to a pass.
	room  int64
	slots int
	force expertloan.Plan // tests only: the loan of every prompt longer than an ordinary pass, when not zero
}

// newExpertLoan is the loan state of a resident built from s. An Inkling 2 pass and gpt-oss's route their experts by paths
// expertPassBytes does not price, so those loads lend nothing.
func newExpertLoan(m residentModel, s *buildState) expertLoan {
	_, _, isGptOss := m.BackendView().GptOssAct()
	return expertLoan{on: m.MoEWidePrefill(), priced: m.MoECacheExperts() && s.inkP == nil && (s.isG4MoE || s.isMoE && !isGptOss)}
}

// expertSlots is the resident's expert cache as the ledger resizes it. Executor goroutine.
type expertSlots struct{ r *cudaResident }

func (c expertSlots) Slots() int { return c.r.cacheSlots }

// Resize sizes the cache to slots, or to the most that fit in free VRAM above the allocation floor.
func (c expertSlots) Resize(slots int) (int, error) {
	r := c.r
	free, err := cudaFreeVRAM(r)
	if err != nil {
		return r.cacheSlots, err
	}
	layers := r.cachedLayers()
	n, strides := r.slotLayerGeom(layers)
	spare := int64(free) - allocFloorBytes
	fit := slots
	for fit > r.cacheSlots && fitdecide.SlotRequirement(fit, int64(n), strides)-fitdecide.SlotRequirement(r.cacheSlots, int64(n), strides) > spare {
		fit--
	}
	if err := r.resizeSlotStacks(layers, fit, spare); err != nil {
		return r.cacheSlots, err
	}
	if fit < slots {
		return fit, fmt.Errorf("cuda: %d of %d expert slots/layer fit in the %s free", fit, slots, mem.GiB(int64(free)))
	}
	return fit, nil
}

// cachedLayers lists the layers that hold an expert cache.
func (r *cudaResident) cachedLayers() []int {
	var ls []int
	for i := range r.layers {
		if r.layers[i].expCache != nil {
			ls = append(ls, i)
		}
	}
	return ls
}

// resizeSlotStacks reallocates the slot stacks of layers at slots per layer, a layer at a time, and copies each layer's most
// recently used experts across on the device. spare is the free VRAM a layer's new stacks may take beside its old ones; a layer
// that needs more restarts empty. Executor goroutine, between forwards.
func (r *cudaResident) resizeSlotStacks(layers []int, slots int, spare int64) error {
	if slots == r.cacheSlots {
		return nil
	}
	if err := r.drainCPUCopies(); err != nil {
		return err
	}
	if err := r.stream.Sync(); err != nil {
		return err
	}
	if r.overlap {
		if err := r.dmaQ.Sync(); err != nil {
			return err
		}
	}
	// A failure part way leaves layers of both depths: r.cacheSlots, which sizes the slot tables, must cover the deeper.
	r.cacheSlots = max(r.cacheSlots, slots)
	for _, i := range layers {
		if err := r.resizeLayerSlots(i, slots, &spare); err != nil {
			return err
		}
	}
	r.cacheSlots = slots
	if r.cpu.ident != (Buffer{}) {
		return r.initCPUSlots()
	}
	return nil
}

// resizeLayerSlots is resizeSlotStacks for layer i; it moves spare by what the layer gave back or took.
func (r *cudaResident) resizeLayerSlots(i, slots int, spare *int64) error {
	defer r.onLine(mem.LineExperts)()
	L := &r.layers[i]
	stacks := []*cudaWQ{&L.expGU, &L.expDown}
	next, moves := L.expCache.Resized(slots)
	strides := r.slotStrides(i)
	was, need := fitdecide.SlotRequirement(L.expCache.Slots(), 1, strides), fitdecide.SlotRequirement(slots, 1, strides)
	release := func(b ...Buffer) {
		for _, b := range b {
			r.dev.ReleaseBuf(b)
		}
	}
	if need > *spare {
		next, moves = moecache.NewSlotCache(r.nE, slots), nil
		next.CopyStatsFrom(L.expCache)
		L.expCache = next // the old slots are gone: nothing may hit in them if an allocation below fails
		for _, w := range stacks {
			release(w.W, w.ws16)
			w.W, w.ws16 = Buffer{}, Buffer{}
		}
	}
	var fresh [2]struct{ W, ws16 Buffer }
	done := false
	defer func() {
		if !done {
			for _, f := range fresh {
				release(f.W, f.ws16)
			}
		}
	}()
	var copies []gpu.DeviceCopy
	for k, w := range stacks {
		f := &fresh[k]
		f.W = r.au32(slots * w.perExpertW)
		if w.perExpertS > 0 { // a native stack has no group scales
			f.ws16 = gpu.NewBufferLenOfOn[uint16](r.dev, r.line, slots*w.perExpertS)
		}
		for _, m := range moves {
			copies = append(copies, gpu.DeviceCopy{Dst: f.W.At(m.To * w.perExpertW * 4), Src: w.W.At(m.From * w.perExpertW * 4), Bytes: w.perExpertW * 4})
		}
		if w.perExpertS > 0 {
			for _, m := range moves {
				copies = append(copies, gpu.DeviceCopy{Dst: f.ws16.At(m.To * w.perExpertS * 2), Src: w.ws16.At(m.From * w.perExpertS * 2), Bytes: w.perExpertS * 2})
			}
		}
	}
	if err := gpu.CopyDeviceBatch(copies); err != nil {
		return err
	}
	for k, w := range stacks {
		release(w.W, w.ws16)
		w.W, w.ws16 = fresh[k].W, fresh[k].ws16
	}
	L.expCache, done = next, true
	*spare += was - need
	return nil
}

// expertPassBytes is the most the expert-major MoE step of one prefill pass of rows rows allocates on the device beyond
// PrefillScratchBytes: prefillMoEExpertMajorRun's buffers, or prefillGemma4ExpertMajorRun's, each as the allocator rounds it. An
// expert's pair buffers are priced at every row. TestExpertLoan_passIsPriced holds it to the passes.
func (r *cudaResident) expertPassBytes(rows int) int64 {
	if !r.loan.priced || rows <= 0 || !r.prefillExpertMajorEnabled() {
		return 0
	}
	sum := func(ns ...int) (b int64) {
		for _, n := range ns {
			b += scratchBufBytes(n)
		}
		return b
	}
	M, H, K, I := rows, r.hidden, r.topK, r.moeInter
	route := sum(M*K, M*K, r.nE)
	ranks := sum(K * M * H)
	pairs := sum(M*K, M*K, M*2*I, M*I/4, M, M*I)
	if r.gemma4Moe {
		// The dense branch's output and the MoE input, at the price of a pass that reuses none of its own buffers for them.
		held := sum(M*H, M*H/4, M)
		return held + route + max(sum(M*H, M*r.nE), ranks+max(pairs, sum(M*H)))
	}
	held := sum(M*H/4, M)
	routed := route + ranks + max(sum(M*r.nE), pairs)
	var shared int64
	if S := r.sharedInter; S > 0 {
		shared = sum(M*2*S, M*S/4, M, M*S, M*H, M)
	}
	return held + max(routed, shared)
}

// passPrice is the device scratch of a prefill pass of rows rows of any prompt up to the context.
func (r *cudaResident) passPrice(rows int) int64 {
	return r.PrefillScratchBytes(rows) + r.PrefillSpanScratchBytes(rows, r.ctxCap) + r.expertPassBytes(rows)
}

// fitPassRows is the widest pass of at most rows rows that fits beside the whole expert cache, halved from rows as a pass that
// runs out of memory is; rows itself on a load without one. The default width is never narrowed.
func (r *cudaResident) fitPassRows(rows int) int {
	for r.loan.slots > 0 && rows > prefillDefaultChunk && r.passPrice(rows) > r.loan.room {
		rows = max(expertloan.Narrower(rows), prefillDefaultChunk)
	}
	return rows
}

// loanPlan is the loan a prefill of rows rows takes from a whole cache of slots slots when its ordinary passes are base rows; the
// zero Plan for none.
func (r *cudaResident) loanPlan(rows, base, slots int) expertloan.Plan {
	if r.loan.force.Rows > 0 && rows > base {
		return r.loan.force
	}
	if r.loan.slots == 0 || !r.loan.on || r.kvWin || r.graphs || rows <= base || !r.prefillExpertMajorEnabled() {
		return expertloan.Plan{}
	}
	limit := expertloan.MaxRows
	if n, err := strconv.Atoi(r.knobValue("GOINFER_PREFILL_CHUNK")); err == nil && n > 0 {
		limit = n
	}
	if learned := int(r.prefillChunkCap.Load()); learned > 0 {
		limit = min(limit, learned)
	}
	n, strides := r.expertSlotGeom()
	if n == 0 {
		return expertloan.Plan{}
	}
	return expertloan.Terms{Room: r.loan.room, Slots: slots, MinSlots: max(r.topK, slots/2), Layers: int64(n), Strides: strides,
		Base: base, Pass: r.passPrice}.For(rows, limit)
}

// loanLine is the build's line for the loans a long prompt takes when the chosen width is width, or "" when it takes none.
func (r *cudaResident) loanLine(width int) string {
	base := r.prefillPassRowsAt(width)
	p := r.loanPlan(r.ctxCap, base, r.loan.slots)
	if p == (expertloan.Plan{}) {
		return ""
	}
	return fmt.Sprintf("cuda: a prompt of more than %d rows is read in passes of up to %d rows (%.0f MiB of scratch): the expert cache keeps %d of its %d slots/layer until the prompt is read\n",
		base, p.Rows, float64(r.passPrice(p.Rows))/(1<<20), p.Slots, r.loan.slots)
}

// loanNote is loanLine's clause in the prefill path report.
func (r *cudaResident) loanNote() string {
	if p := r.loanPlan(r.ctxCap, r.prefillPassRows(), r.loan.slots); p.Rows > 0 {
		return fmt.Sprintf(", up to %d for a long prompt on memory the expert cache lends", p.Rows)
	}
	return ""
}

// lendForPrompt starts the loan of a prefill of rows rows whose ordinary passes are base rows. It returns the widest pass to run
// and the function that ends the loan, which the caller calls once, after its last pass.
func (r *cudaResident) lendForPrompt(rows, base int) (width int, giveBack func()) {
	if !r.loan.on || !r.loan.priced || rows <= base {
		return base, func() {}
	}
	width = base
	if err := r.do(func() error {
		c := expertSlots{r}
		width = max(base, r.loan.ledger.Lend(c, r.loanPlan(rows, base, r.loan.ledger.Full(c))))
		return nil
	}); err != nil {
		return base, func() {}
	}
	return width, func() {
		if err := r.do(func() error {
			if cap(r.xhostBuf) > base*r.hidden {
				r.xhostBuf = nil // a wide pass's staging is not kept
			}
			if err := r.loan.ledger.Return(expertSlots{r}); err != nil {
				return fmt.Errorf("the expert cache has %d slots/layer: %w", r.cacheSlots, err)
			}
			return nil
		}); err != nil {
			logs.Warnf("cuda: after a long prompt: %v", err)
		}
	}
}
