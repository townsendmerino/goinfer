//go:build cuda

package cuda

import (
	"errors"
	"fmt"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/fitdecide"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// residentExpertBytes is the device bytes of the routed expert stacks the build uploads whole (upExperts without the cache):
// every stack when cache is false, otherwise the stacks the cache does not take (neither int4 nor native). cacheable reports
// whether the cache takes every routed stack. The bytes are the planned buffers' own; their allocation rounding is in PlanSlack.
func residentExpertBytes(hls []hlayer, cache bool) (bytes int64, cacheable bool) {
	cacheable = true
	add := func(h hostW) {
		if h.N == 0 && h.nWpk == 0 && len(h.wpk) == 0 {
			return // no stack on this layer (a dense layer, or a later visit of a shared physical layer)
		}
		takes := h.native || h.kind == "int4"
		cacheable = cacheable && takes
		if cache && takes {
			return
		}
		walkWeightBuffers(h, func(n int64, _ bool) { bytes += n })
	}
	for l := range hls {
		add(hls[l].expGU)
		add(hls[l].expDown)
	}
	return bytes, cacheable
}

// priceResidentExperts sets r's resident experts from the planned layers (residentExpertBytes) for the weights check, and records
// them in a memory plan's record (with the plan's test pad).
func (r *cudaResident) priceResidentExperts(hls []hlayer, mp *memPlanRun) {
	r.residentExperts, r.expertsCacheable = residentExpertBytes(hls, r.cacheExperts)
	if mp != nil {
		if r.residentExperts > 0 {
			r.residentExperts += mp.expertsPad
		}
		mp.out.ResidentExperts, mp.out.ExpertsCacheable = r.residentExperts, r.expertsCacheable
	}
}

// residentWeightsDecision is the weights check at a free reading: the dense weights first (fitdecide.WeightsFitDecision), then
// with the routed experts the build uploads whole (experts, residentExpertBytes), whose refusal names how to cache them.
func residentWeightsDecision(m residentModel, experts, free int64, ok bool, margin int64, cacheable bool) error {
	dense, extra := m.ResidentDenseWeightBytesFor("cuda"), m.ExtraResidentBytes()
	if e := fitdecide.WeightsFitDecision(dense, extra, free, ok, margin); e != nil || experts <= 0 {
		return e
	}
	if fitdecide.WeightsFitDecision(dense+experts, extra, free, ok, margin) == nil {
		return nil
	}
	return &expertsWontFitError{dense: dense, experts: experts, free: free, margin: margin, hint: expertsHint(m, cacheable)}
}

// expertsWontFitError is the weights refusal of a build whose routed experts, uploaded whole, do not fit beside the dense weights.
type expertsWontFitError struct {
	dense, experts, free, margin int64
	hint                         string
}

func (e *expertsWontFitError) Error() string {
	return fmt.Sprintf("cuda: the routed experts need %s beside the dense weights' %s, but only %s is free on the device (plus %.0f MB "+
		"reserved for driver and decode scratch); %s", mem.GiB(e.experts), mem.GiB(e.dense), mem.GiB(e.free), float64(e.margin)/(1<<20), e.hint)
}

// expertsHint is what a load whose routed experts do not all fit resident can do, by what kept them resident.
func expertsHint(m residentModel, cacheable bool) string {
	switch {
	case !cacheable:
		return "the expert cache takes int4 experts only: load with -quant int4 to cache them, or run on the CPU on purpose with -backend cpu"
	case m.MoECacheExperts():
		return "lower -ctx, or run on the CPU on purpose with -backend cpu"
	case m.MoECacheExpertsDefault():
		return "the expert cache does not fit either: lower -ctx, or run on the CPU on purpose with -backend cpu"
	}
	return "-moe-cache-experts=false keeps every expert on the GPU: leave the flag out (or pass -moe-cache-experts) to cache them, " +
		"or run on the CPU on purpose with -backend cpu"
}

// cacheOnModel is a model with the expert cache on, as --moe-cache-experts would set it: the build autoExpertCache chooses for a
// MoE whose experts do not all fit resident. Every reader of MoECacheExperts in the build and its plan sees the cache.
type cacheOnModel struct{ residentModel }

func (cacheOnModel) MoECacheExperts() bool { return true }

// autoCacheAsked reports whether the expert cache is left to the build: the model routes experts and nothing asked for the
// cache or against it (--moe-cache-experts at its default, decoder.Model.MoECacheExpertsDefault; no --moe-cache-slots).
func autoCacheAsked(m residentModel) bool {
	return m.MoECacheExpertsDefault() && !m.MoECacheExperts() && m.MoECacheSlotsRequest() == 0 && routesExperts(m)
}

// routesExperts reports whether m has routed experts the build uploads with upExperts.
func routesExperts(m residentModel) bool {
	if m.BackendView().HasGemma4MoE() {
		return true
	}
	_, ok := m.BackendView().MoE()
	return ok
}

// autoCacheWhy is why a build turned the expert cache on itself, as the load's line and fit's CUDA row say it.
const autoCacheWhy = "every expert resident does not fit; --moe-cache-experts=false declines to the CPU instead"

// expertCacheChoice is the model a build over free VRAM plans and builds, with its memory plan (deriveMemory): m, or m with the
// expert cache on (cacheOnModel, auto true) when autoCacheAsked holds, every routed stack is one the cache takes, and the plan with
// every expert resident refuses while the plan with the cache does not, or refuses the experts themselves. err is a decline the
// build makes before any memory decision.
func (b *cudaBackend) expertCacheChoice(m residentModel, free int64, ok bool) (chosen residentModel, auto bool, plan memPlan, err error) {
	if !ok {
		return m, false, memPlan{}, nil
	}
	plan, _, err = b.deriveMemory(m, free, 0)
	if err != nil || plan.Decline == "" || !autoCacheAsked(m) || !plan.ExpertsCacheable || plan.ResidentExperts == 0 {
		return m, false, plan, err
	}
	c := cacheOnModel{m}
	cp, _, cerr := b.deriveMemory(c, free, 0)
	if cerr != nil || (cp.Decline != "" && !errors.As(plan.declineErr, new(*expertsWontFitError))) {
		return m, false, plan, nil // the cache does not help: the dense weights or the KV refuse either way
	}
	return c, true, cp, nil
}

// residentModelFor is the model BuildResident builds, chosen over the free VRAM read now (expertCacheChoice), and the line it
// prints for a cache it turned on. A plan that refuses the routed experts declines here, before the build packs or uploads one.
func (b *cudaBackend) residentModelFor(m residentModel) (residentModel, string, error) {
	if !routesExperts(m) {
		return m, "", nil
	}
	free, ok := decoder.FreeBytesFor("cuda")
	chosen, auto, plan, err := b.expertCacheChoice(m, free, ok)
	if err != nil {
		return m, "", nil // a static decline: the build makes it itself
	}
	if d := (*expertsWontFitError)(nil); errors.As(plan.declineErr, &d) {
		return chosen, "", decoder.DeclineResident("%s", d.Error())
	}
	if auto {
		return chosen, "cuda: expert cache on: " + autoCacheWhy + "\n", nil
	}
	return chosen, "", nil
}
