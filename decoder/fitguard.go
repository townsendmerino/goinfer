package decoder

import (
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"

	"github.com/townsendmerino/goinfer/decoder/fit"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// The load-time fit guard: refuse a model that cannot fit in RAM BEFORE allocating it, naming the numbers and the flag that fixes it (an
// unpinned context that does not fit is pinned smaller instead: see guardFit). It prices and refuses; choosing a placement is Plan's job
// (fitplan.go) and whether to retry with -stream-weights is the caller's (FitDeclineError.DenseStreamable). The failure it prevents, a
// 35B-A3B on a 16 GB Mac paging into swap in seconds with no message, is docs/measurements/cold-user-2026-09-06.md scenario D.
//
// EVERY UNKNOWN PROCEEDS. An unreadable RAM figure, an unsupported source format, a zero-byte estimate: each returns "don't know" and the
// load continues. The guard's failure mode must be letting a doomed load through, never refusing one that would have run.

// fitMemFraction is the share of the fit check's base memory figure (currently available memory) the WEIGHTS alone may occupy. The rest is
// not slack: KV, scratch, the tokenizer and the operating system live there too. Same figure as metal/backend.go's metalStaticCeiling,
// from one measured thrash failure, so a threshold rather than a swept curve.
const fitMemFraction = WeightsMemFraction

// fitWarnRatio is how close to the budget the load has to come before the banner prints the
// arithmetic unasked. At 0.75 the message appears within 25% of the refusal, so the user sees the
// cliff on the run BEFORE the one that steps off it.
const fitWarnRatio = mem.WarnRatio

// hostRAM is indirected so a test can inject a machine's worth of RAM instead of needing one.
var hostRAM = HostRAMBytes

// buildWorkers and reclaimsReleasedPages are the machine facts the source term reads (ggufInFlightSourceBytes), indirected like
// hostRAM so the census and the tests price one machine rather than this one.
var buildWorkers, reclaimsReleasedPages = probe.BuildWorkers, probe.ReclaimsReleasedPages

// hostRAMAvailable is the same indirection for CURRENTLY AVAILABLE memory (prefill_budget.go): a live figure, never cached, unlike
// hostRAM's total-RAM snapshot.
var hostRAMAvailable = HostRAMAvailableBytes

// ctxFloor is the smallest context this guard will auto-pin down to when the caller did not pin one and the model's own maximum does not
// fit; below it a context is not useful enough to hand a user silently, so refuse instead. A product choice, not a measured floor, and
// separate from Plan's ctxPlanFloor.
const ctxFloor = mem.CtxFloor

// fitCheck is the arithmetic, separated from every source of it so it can be driven with the
// numbers from a measurement rather than a 21 GB checkpoint.
type fitCheck struct {
	noGuard     bool   // GOINFER_NO_FIT_GUARD (or Options.Knobs) at Load: skip the guard entirely
	name        string // what to call the model in the message
	quant       string // the requested quant, named because it moves the weight term the most
	weightBytes int64  // estimated resident weight bytes AT THAT QUANT
	kvBytes     int64  // KV at effCtx (see below) — always priced now, not only when pinned
	availBytes  int64  // CURRENTLY AVAILABLE memory at check time, 0 when unknown

	// srcFileBytes is the on-disk size of a plain (non-streamed) .gguf SOURCE file, priced as an additional transient term beside
	// weightBytes+kvBytes: the mapping (gguf.OpenGGUFMmap) stays open for the whole build and the per-row dequantizer touches essentially
	// every page, so for most of the load the whole source file is resident at the same time as the resident weight set built from it. That is
	// source and destination coexisting, not double-buffering: nothing releases the source pages as each tensor is consumed (that would need
	// per-tensor madvise inside aikit/embed).
	//
	// Only meaningful for a plain resident .gguf load (isGGUF && !streamWeights). A .giw load mmaps its weight blob directly and never reaches
	// fitCheckFor (model.go's .giw branch: its pages are file-backed and droppable under pressure, so there is no allocation peak to price),
	// and a safetensors directory's loader has its own accounting. Zero when not applicable, so a fitCheck literal built elsewhere is
	// unaffected. The measurement: docs/code-notes/decoder.md#fitCheck.srcFileBytes.
	//
	// Where released pages are reclaimed (reclaimsReleasedPages: Linux), the build releases each tensor's pages once it is
	// converted (wbuild's releaseTensor, held for every builder by TestWbuild_everyTensorReadReleases), so the mapping holds one
	// tensor per layer worker at once: srcFileBytes is the smaller of the file and that bound (ggufInFlightSourceBytes).
	// Elsewhere, or with the worker count unknown, the whole file is priced.
	srcFileBytes int64

	// cudaBuildBytes is the HOST peak of building a CUDA C' expert cache (--backend cuda --moe-cache-experts) from a plain .gguf: the
	// backend's BuildDemand.HostBuildPeak, the weights, the experts' pinned copy and the packing (one packed layer once the config is
	// read, and the staging). Zero when that path is not in play. It REPLACES the weights+KV+srcFileBytes total when it is larger rather
	// than adding to it, because the phases do not overlap: decoder.Load unmaps the source file before cuda.BuildResident starts, and on
	// the resident path KV lives in VRAM. The measurement: docs/measurements/memfix-e6-2026-11/README.md.
	cudaBuildBytes int64
	expertBytes    int64

	// deviceKV is true for a load that will be CUDA-resident (the backend's BuildDemand report): its KV is allocated in VRAM, which the VRAM plan sizes, so kvBytes stays 0
	// here; the host pays only for the weights and the build. packBytes is the host the build adds beside the canonical weights on that path: one packed
	// layer and the staging blocks cuda/pack_stream.go streams it through (BuildResident no longer holds a packed copy of the model). On the direct .gguf path weightBytes+srcFileBytes is the larger term (the
	// load, with the source mapped, peaks above the build), so packBytes binds only where there is no source term. The measurement:
	// docs/measurements/cuda-build-heap-2026-10-18/README.md.
	deviceKV  bool
	packBytes int64

	// deviceCopyBytes is what a Metal build of a direct q4k .gguf copies into Metal buffers beside weightBytes (metalDirectQ4K). Where the whole
	// source is priced, srcFileBytes leaves out the Q4_K blocks such a load slices from the file, which weightBytes counts.
	deviceCopyBytes int64
	// promptBytes prices the prompt scratch of that build at a context (MetalDirectBytes.Prompt); nil for any other load.
	promptBytes func(ctx int) int64

	// snapshotBytes is the prefix-snapshot store's budget (Options.KVHostBytes) where the load will keep one: host memory the server holds once it is
	// serving, beside what stays on the host (snapshotStoreBytes). 0 for a load with no store.
	snapshotBytes int64

	// cfg, effCtx, pinned, kvF16, kvI8 carry what re-pricing needs to recompute KV at a SMALLER context when the load does not fit and the
	// caller never pinned one (see smallerFittingContext). cfg is nil when the GGUF's config could not be read: kvBytes stays 0 and unknown
	// proceeds.
	cfg    *Config
	effCtx int  // the context KV was priced at: opts.ResidentContext if pinned, else cfg.MaxPositions
	pinned bool // true when the caller explicitly requested effCtx (an explicit request that
	// cannot be honoured is refused, never silently downgraded)
	kvF16   bool
	kvI8    bool
	metalKV string // kvPrice.metalKV

	// denseStreamable is true when a -stream-weights retry after this refusal would engage
	// decoder/layerpaging.go's windowed dense pager — see denseStreamable(cfg)'s own doc comment.
	// Carried into declineErr()'s *FitDeclineError so a caller can decide whether an automatic
	// retry is sound without re-deriving this from the arch registry itself.
	denseStreamable bool
	// cpuMoE is true for a mixture-of-experts model that decodes on the CPU: the refusal does not offer it -stream-weights.
	cpuMoE bool

	// isGGUF is true when the source that was priced is a .gguf FILE, false for a safetensors DIRECTORY; remedy() needs it because
	// -stream-weights only has anything to do for a .gguf source.
	isGGUF bool

	// needCanonical is wantsCanonicalInt4 for this load, as far as the backend's name says (statesCPU): whether an int4 weight is priced with its canonical copy beside the repack.
	needCanonical bool
}

func (f *fitCheck) need() int64   { return f.check().Need() }
func (f *fitCheck) budget() int64 { return f.check().Budget() }

// known reports whether both sides of the comparison are real numbers. Anything else proceeds.
func (f *fitCheck) known() bool { return f.check().Known() }

func (f *fitCheck) fits() bool { return f.check().Fits() }

// ratio is need/budget — 1.0 is exactly at the refusal.
func (f *fitCheck) ratio() float64 { return f.check().Ratio() }

// check is f as internal/mem's resident guard reads it: the priced terms, the machine's available memory and the policy.
// The int4-against-int8 comparison a refusal's last line reads is measured only for a load not already at int4. A device-KV
// load gets no KV curve: its host need does not depend on the context, so the guard refuses it rather than pin a context.
func (f *fitCheck) check() mem.HostCheck {
	l := mem.HostLoad{Name: f.name, Quant: f.quant, WeightBytes: f.weightBytes, KVBytes: f.kvBytes, SourceBytes: f.srcFileBytes,
		CUDABuildBytes: f.cudaBuildBytes, ExpertBytes: f.expertBytes, PackBytes: f.packBytes, DeviceKV: f.deviceKV, DeviceCopyBytes: f.deviceCopyBytes, SnapshotBytes: f.snapshotBytes,
		Ctx: f.effCtx, Pinned: f.pinned, NoGuard: f.noGuard, GGUF: f.isGGUF, DenseStreamable: f.denseStreamable, CPUMoE: f.cpuMoE}
	if f.quant != "int4" && f.quant != "int4mix" {
		l.Int4Smaller = quantBytesPerElemFor(quantInt4, f.needCanonical) < quantBytesPerElem(quantInt8)
	}
	if f.promptBytes != nil {
		l.PromptBytes, l.Prompt = f.promptBytes(f.effCtx), f.promptBytes
	}
	if f.cfg != nil {
		l.MaxCtx = f.cfg.MaxPositions
		if !f.deviceKV {
			l.KV = f.kvAt
		}
	}
	return mem.NewHostCheck(l, mem.HostMachine(f.availBytes), mem.DefaultPolicy())
}

// atCtx is f priced at ctx positions instead of effCtx: what the guard prices for a load it pins to ctx. A device-KV load's host KV
// stays 0 at every context.
func (f *fitCheck) atCtx(ctx int) *fitCheck {
	at := *f
	at.effCtx = ctx
	if !f.deviceKV {
		at.kvBytes = f.kvAt(ctx)
	}
	return &at
}

// kvAt is the KV f prices at ctx positions, the one function its own figure and every re-pricing at another context read.
func (f *fitCheck) kvAt(ctx int) int64 {
	return kvPrice{kvF16: f.kvF16, kvI8: f.kvI8, metalKV: f.metalKV}.bytes(f.cfg, ctx)
}

const fitGB = 1 << 30

// arithmetic is the one line both the warning and the refusal share (mem.HostCheck.Arithmetic).
func (f *fitCheck) arithmetic() string { return f.check().Arithmetic() }

// warning is what the banner prints when the load fits but only just.
func (f *fitCheck) warning() string { return f.check().Warning() }

// denseStreamable mirrors newLayerPager's own exclusions (decoder/layerpaging.go) exactly, so the fit guard's retry decision and the
// pager's decision to build one cannot disagree: an MoE model uses expertPager instead (see FitDeclineError.DenseStreamable), and a
// family whose layers are not all generic operations (Architecture.genericKindsOnly) gets no layerPager. cfg == nil (header unreadable) answers false: don't know must not attempt a retry the guard cannot
// vouch for.
func denseStreamable(cfg *Config) bool {
	if cfg == nil {
		return false
	}
	arch, _, err := resolveArchitecture(cfg)
	if err != nil || arch == nil || arch.MoE != nil {
		return false
	}
	return arch.GenericKindsOnly()
}

// isMoE reports whether cfg resolves to a mixture-of-experts architecture; false when it does not resolve.
func isMoE(cfg *Config) bool {
	arch, _, err := resolveArchitecture(cfg)
	return err == nil && arch != nil && arch.MoE != nil
}

// declineErr is the refusal. It is an error, not a warning, because the measured alternative is a
// machine that stops responding: the user cannot read a warning on a box that is thrashing.
func (f *fitCheck) declineErr() *FitDeclineError { return fitDecline(f.check().Decline()) }

// fitDecline is mem's refusal as the error Load returns.
func fitDecline(d *mem.Decline) *FitDeclineError {
	if d == nil {
		return nil
	}
	return fit.NewDeclineError(d.Msg, d.DenseStreamable)
}

// guardFit runs the check. It returns the context to PIN (0 meaning leave the caller's request alone, nonzero meaning the guard chose this
// smaller one, apply it) and the refusal, or (0, nil) to proceed unchanged. With report, it prints the arithmetic when the load is within
// fitWarnRatio of refusing, or when it auto-pins; a load that only prices residency (planResidency) does not, as its caller reports its own plan.
//
// Three outcomes, in order: an explicit pin that does not fit is refused (an explicit request that cannot be honoured is refused, not
// silently downgraded); an unpinned load that does not fit at the model's maximum but does fit at some smaller context >= ctxFloor is
// auto-pinned to it, reported, and proceeds; an unpinned load that does not fit even at ctxFloor is refused. KV is always priced, at the
// model's own maximum when nothing is pinned, because nothing else bounds the CPU cache's growth.
func guardFit(f *fitCheck, report bool) (int, error) {
	c := f.check()
	fit := mem.SolveHost(c.HostLoad, mem.HostMachine(c.Available), c.Policy)
	if fit.Decline != nil {
		return 0, fitDecline(fit.Decline)
	}
	if report && fit.Line != "" {
		logs.Infof("%s", fit.Line)
	}
	return fit.PinCtx, nil
}

// decide is guardFit's decision without its stderr lines, for a caller that reports it instead (FitQuery): the context to
// pin (0 = leave the request alone), or the refusal.
func (f *fitCheck) decide() (pinCtx int, decline *FitDeclineError) {
	pin, d := f.check().Decide()
	return pin, fitDecline(d)
}

// giwMemMargin is the flat margin guardGIWFit leaves against the live availability probe.
// A .giw load's weights are file-backed (zero-copy aliases, evictable under memory pressure), so it deliberately does not reuse
// fitMemFraction's 70% conservatism, which is sized for a load that commits anonymous memory for its weights; only KV and scratch are real
// anonymous cost here.
const giwMemMargin = mem.GIWMargin // 1 GB

// guardGIWFit is the load-time check for a .giw load: refuse, or auto-pin to a smaller context, when KV + scratch would exceed CURRENTLY
// AVAILABLE memory minus giwMemMargin. Same return shape as guardFit (0 = no pin needed). Every unknown proceeds, as in guardFit: no
// cfg, no live probe reading, or no usable context all mean cannot price, so do not refuse.
//
// Scratch is priced at cpuengine.PrefillAttnScratchBudget alone, the fixed attention-scratch cap every prefill enforces; prefillScratchBytes' other
// term (gate/up MLP activations) scales with a prompt's length, which load time does not know.
//
// The one weight term priced is the CUDA expert cache's pinned host copy (giwPinnedExpertBytes); every other build reads its weights from
// the mapping. A Metal build binds them in place, and what it still copies where it cannot (aliasing off, or a file written for another
// target) is not priced.
func guardGIWFit(cfg *Config, opts Options) (pinnedCtx int, err error) {
	d := decideGIWFit(cfg, opts)
	if d.note != "" {
		logs.InfoText(d.note)
	}
	return d.pinCtx, d.err
}

// giwFit is guardGIWFit's decision and the numbers behind it. known is false when it could not price (every unknown
// proceeds).
type giwFit struct {
	known               bool
	avail, budget, need int64 // need is KV + scratch + pinnedExperts at ctx
	kv                  int64 // the host KV at ctx: 0 when it is device memory or the guard could not price
	pinnedExperts       int64 // the page-locked host copy of the routed experts a C' expert cache builds (0 when none); the same at every ctx
	ctx                 int   // the context priced: the pin, the model's window, or the capped one
	pinned              bool
	pinCtx              int // the smaller context the guard pins an unpinned load to, 0 for none
	err                 error
	note                string // what guardGIWFit prints when it caps
}

// decideGIWFit is guardGIWFit without its stderr line, for a caller that reports it instead (FitQuery).
func decideGIWFit(cfg *Config, opts Options) giwFit {
	return decideGIWFitAt(cfg, opts, hostRAMAvailable)
}

// decideGIWFitAt is decideGIWFit with the available-memory reading passed in: read is called once, after the knob and config
// checks, as decideGIWFit reads the probe.
func decideGIWFitAt(cfg *Config, opts Options, read func() int64) giwFit {
	var d giwFit
	if loadKnob(opts, knobNoFitGuard) != "" || cfg == nil {
		return d
	}
	avail := read()
	if avail <= 0 {
		return d
	}
	p, ok := kvPricingFor(cfg, opts) // what the load will allocate: Metal's pools at its default context, or the CPU's ceiling
	if !ok {
		return d // no pin and the model's own max is unknown ⇒ can't price KV; proceed
	}
	r := mem.SolveGIW(mem.GIWLoad{Ctx: p.ctx, Pinned: p.pinned, DeviceKV: p.deviceKV, Scratch: cpuengine.PrefillAttnScratchBudget,
		PinnedExperts: giwPinnedExpertBytes(cfg, opts), SnapshotBytes: snapshotStoreBytes(cfg, opts),
		KV: func(ctx int) int64 { return p.bytes(cfg, ctx) }},
		mem.HostMachine(avail), mem.DefaultPolicy())
	d = giwFit{known: r.Known, avail: r.Avail, budget: r.Budget, need: r.Need, pinnedExperts: r.PinnedExperts, ctx: r.Ctx,
		pinned: r.Pinned, pinCtx: r.PinCtx, err: r.Err, note: r.Note}
	if d.known && !p.deviceKV {
		d.kv = p.bytes(cfg, d.ctx)
	}
	return d
}

// snapshotStoreBytes is the prefix-snapshot store's budget the host guards price: Options.KVHostBytes for a load whose backend goes resident (the
// stores of a CPU load, or one that streams its weights, are not built), 0 when snapshots are off (-kv-host-bytes 0, or -kv-share off). It is the
// budget, not what is held: the store fills as requests arrive, and a server that outgrows the machine's memory pages to swap.
func snapshotStoreBytes(cfg *Config, opts Options) int64 {
	if opts.KVHostBytes <= 0 || opts.KVShareOff || cfg == nil {
		return 0
	}
	if d := buildDemandFor(cfg, opts, 0, 0, false); !d.Resident && !d.KVOnDevice {
		return 0
	}
	return opts.KVHostBytes
}

// giwPinnedExpertBytes is the host memory a CUDA C' expert cache (--moe-cache-experts) holds for a .giw load that will be resident: every
// routed expert, packed into one page-locked copy that is not file-backed and cannot be reclaimed. 0 when no cache is requested, the load
// will not be resident, or the model is not MoE. The backend's report prices it (BuildDemand.PinnedExpertBytes).
func giwPinnedExpertBytes(cfg *Config, opts Options) int64 {
	if cfg == nil {
		return 0
	}
	return buildDemandFor(cfg, opts, 0, 0, false).PinnedExpertBytes
}

// resolveWeightCacheBudget resolves WeightCacheBytes's 0 "auto" default from this platform's live probe (hostRAMAvailable: internal/mem/probe on
// darwin and linux): half of available memory, the same math aikit's mmap.AutoBudget() uses, but AutoBudget is Linux-only and
// falls back to a fixed 8 GB elsewhere, a number with no relation to what the machine has free. An explicit request (> 0) passes through
// unchanged. When this platform's probe is unavailable too it returns 0 (aikit's own AutoBudget) and logs that, so the fallback is visible.
func resolveWeightCacheBudget(requested int64) int64 {
	if requested > 0 {
		return requested
	}
	if b := mem.WeightCacheBudget(0, mem.HostMachine(hostRAMAvailable())); b > 0 {
		return b
	}
	logs.Warnf("decoder: no live memory probe on this platform — falling back to aikit's default weight-cache budget (Linux /proc probe, or a fixed 8 GB elsewhere)")
	return 0
}

// quantBytesPerElem is quantBytesPerElemFor for a load that keeps canonical int4 bytes: every backend but a stated "cpu".
func quantBytesPerElem(q quantMode) float64 { return quantBytesPerElemFor(q, true) }

// quantBytesPerElemFor is the resident cost of one weight ELEMENT of a 2-D matmul matrix under each quant mode, MEASURED by running a probe
// matrix through the loader's own quantization, not derived from the nominal bit width. needCanonical is the load's own answer
// (wantsCanonicalInt4): on arm64 an int4 weight is held as canonical nibbles beside a row4 repack, about twice its encoding, when the load
// keeps canonical bytes, and as the one row4 copy when it does not; wmBytes counts what is there. A constant tuned on one box is wrong
// exactly where the guard matters (Apple Silicon); measuring through the real path tracks the arch, the CPU features and any repack added
// later. TestFitEstimate_agreesWithResidentWeightBytes pins the estimate against the loader's own accounting.
//
// The residual, stated rather than hidden: the probe is 256x256, which the repacks accept (rows a multiple of 4, cols a multiple of
// int4GroupSize). A model built entirely from matrices the repack rejects would be over-priced where both copies are kept, the direction
// that can refuse a model that would have fit. Real transformer matrices are multiples of 4 and 32, the 70% budget has slack of its own,
// and GOINFER_NO_FIT_GUARD is named in the refusal: taken deliberately, because the alternative under-reports by ~2x on the platform the
// guard was written for. Where one copy is kept a rejected matrix costs the same: its canonical bytes alone.
func quantBytesPerElemFor(q quantMode, needCanonical bool) float64 {
	bpeMu.Lock()
	defer bpeMu.Unlock()
	k := bpeKey{q, needCanonical}
	if v, ok := bpeCache[k]; ok {
		return v
	}
	v := measureBytesPerElem(wbuildHooks(nil), q, needCanonical)
	bpeCache[k] = v
	return v
}

// bpeKey is what a measured cost depends on within one process.
type bpeKey struct {
	q             quantMode
	needCanonical bool
}

var (
	bpeMu    sync.Mutex
	bpeCache = map[bpeKey]float64{}
)

// measureBytesPerElem quantizes a probe matrix through h.QuantizeLayerWM — the loader's own path,
// repacks included — and asks wmBytes what it costs. Sub-millisecond, and cached per mode.
func measureBytesPerElem(h wbuild.Hooks, q quantMode, needCanonical bool) float64 {
	const n = 256 // rows and cols: a multiple of 4 and of int4GroupSize, so the repacks apply
	f32 := make([]float32, n*n)
	for i := range f32 {
		// Non-degenerate values: byte counts do not depend on them, but a matrix of zeros is the
		// kind of probe that quietly stops exercising a scale path if one is ever added.
		f32[i] = float32(i%251) - 125
	}
	// quantInt4Mix is a LOAD-TIME POLICY, not a resident precision — quantizeWM does not handle it
	// and would hand back the untouched f32, pricing the model at 4 bytes/element and refusing
	// models that fit six times over. Measure its dominant class instead: the FFN bulk it puts at
	// int4. Attention stays int8, so this stays a lower bound, which is the safe direction.
	probe := q
	if probe == quantInt4Mix || probe == quantQ4K {
		// q4k: Q4_K tensors are 4.5 bpw like int4, the rest int8 — int4 is its lower bound too.
		probe = quantInt4
	}
	wm := h.QuantizeLayerWM(linalg.WrapF32(f32, n, n), probe, needCanonical, false)
	if b := wbuild.WMBytes(&wm); b > 0 {
		return float64(b) / float64(n*n)
	}
	// quantizeWM is a no-op for quantNone and anything it does not handle; f32 is the answer then.
	return 4
}

// estimateGGUFWeightBytes sums every tensor's element count from the GGUF's metadata and prices
// it at the target quant. Metadata only: no tensor data is touched, so this costs a header parse
// on a model that is about to be read in full anyway.
//
// 1-D tensors (norms, biases) stay f32 whatever the quant, so they are priced as f32, as ResidentWeightBytes prices them.
func estimateGGUFWeightBytes(path string, q quantMode) int64 {
	total, _ := estimateGGUFWeightBreakdown(path, q)
	return total
}

// estimateGGUFWeightBreakdown is estimateGGUFWeightBytes plus the share of it that is routed-expert
// weight (GGUF names carry "_exps"; the small per-expert bias tables are left out).
func estimateGGUFWeightBreakdown(path string, q quantMode) (total, experts int64) {
	total, experts, _ = estimateGGUFWeightBreakdownWith(path, q, ggufPricing{needCanonical: true}, nil)
	return total, experts
}

// ggufPricing is how a load keeps a GGUF's matrices, where that changes their price.
type ggufPricing struct {
	needCanonical bool // quantBytesPerElemFor's
	q4kAsInt4     bool // price every layer matrix of a q4k load at int4
	embedInt4     bool // EmbedInt4For's: the embedding and head at int4 under int4, not int8
	metalHead     bool // metalInt8Head's
	// native (Options.NativeExperts) prices an expert tensor kept as stored at its stored bytes. A CUDA expert cache fills its slots
	// from the mapping and pins no copy of it.
	native bool
	// nativeDense (Options.NativeDense) prices a dense projection kept as stored at its stored bytes.
	nativeDense bool
	// keepQ8_0 prices a q4k load's dense Q8_0 projections at their stored bytes: a CPU load from the file keeps them where linalg has a kernel.
	keepQ8_0 bool
}

// estimateGGUFWeightBreakdownWith is estimateGGUFWeightBreakdown under p and a load's seams; native is the share of experts kept as stored.
func estimateGGUFWeightBreakdownWith(path string, q quantMode, p ggufPricing, seams *loadSeams) (total, experts, native int64) {
	g, err := OpenGGUFMmap(path)
	if err != nil {
		return 0, 0, 0 // unknown ⇒ proceed
	}
	defer g.Close()
	// q4k prices each tensor at what its load keeps: a dense projection stored as Q4_K, or as Q8_0 under p.keepQ8_0, at its own
	// blocks (wbuild.Q4KKeptBytes), every other matrix at int8 W8A8, which q4k makes of them (streamQuantizedRow4).
	r := fitRates(q, seams)
	price := q
	if q == quantQ4K && !p.q4kAsInt4 {
		price = quantInt8I8
		r.Kept = func(name string, dims []int) (float64, bool) {
			return wbuild.Q4KKeptBytes(g, name, dims, p.keepQ8_0 && linalg.Q8_0Native())
		}
	}
	r.Matrix = quantBytesPerElemFor(price, p.needCanonical)
	// Never below Matrix: where int4 is priced at two copies (arm64, canonical bytes kept), int8 is the lower rate.
	r.Embedding = max(r.Matrix, quantBytesPerElemFor(q.EmbeddingWith(p.embedInt4), p.needCanonical))
	if p.metalHead {
		r.Embedding = quantBytesPerElem(q.Embedding())
		r.Head = 2 * r.Embedding
	}
	if q == quantInt4Mix {
		int4, int8 := r.Matrix, max(r.Matrix, quantBytesPerElemFor(quantInt8, p.needCanonical))
		r.Layer = func(name string) float64 {
			if wbuild.MatmulQuant(q, name) == quantInt4 {
				return int4
			}
			return int8
		}
	}
	ggufArch, _ := g.Str("general.architecture")
	if p.native {
		r.Kept = wbuild.NativeExpertPricer(g, &native)
	}
	if p.nativeDense {
		r.Kept = wbuild.NativeDensePricer(g, r.Kept)
	}
	total, experts = fit.GGUFWeightBytes(g.Names(), g.Dims, ggufArch, r)
	return total, experts, native
}

// metalInt8Head reports whether a load of path will be an int4 Metal resident, which uploads the int8 LM head (the embedding, when
// tied) to a buffer of its own while the loader's table stays on the heap: the same memory, held twice.
func metalInt8Head(path string, q quantMode, opts Options) bool {
	if opts.Backend != "metal" || q != quantInt4 || EmbedInt4For(path, opts) {
		return false
	}
	g, err := OpenGGUFMmap(path)
	if err != nil {
		return false
	}
	defer g.Close()
	cfg, err := ggufConfig(g)
	return err == nil && buildDemandFor(cfg, opts, 0, 0, false).Resident
}

// fitRates are the per-element prices of q's load under seams (nil in production), measured through the loader's quantizer.
// Matrix is left for the caller to set.
func fitRates(q quantMode, seams *loadSeams) fit.Rates {
	h := wbuildHooks(seams)
	r := fit.Rates{MambaProjInt8: h.MambaProjInt8(q), MLAProjInt8: h.MLAProjInt8(q)}
	if r.MambaProjInt8 || r.MLAProjInt8 {
		r.Int8 = quantBytesPerElem(quantInt8I8)
	}
	return r
}

// estimateSafetensorsWeightBytes is estimateGGUFWeightBytes's safetensors twin: shape-only, quant-independent accounting (sum every
// tensor's element count, price 2-D+ tensors at the target quant, 1-D norms/biases at f32), reusing openCheckpointMmap so single-file and
// sharded (model.safetensors.index.json) checkpoints are handled as a real load handles them.
//
// WHY SHAPE-ONLY, NOT ON-DISK FILE SIZE: a safetensors checkpoint is usually f32 or bf16 on disk and shrinks several-fold once quantized on
// load, so pricing the on-disk bytes would refuse loads that fit comfortably. That is wrong in the refusing direction, which this guard's
// design treats as worse than not pricing at all. Element counts do not depend on the on-disk dtype, and are priced at the REQUESTED load
// quant, as estimateGGUFWeightBytes does.
func estimateSafetensorsWeightBytes(dir string, q quantMode) int64 {
	return estimateSafetensorsWeightBytesWith(dir, q, true, nil)
}

// estimateSafetensorsWeightBytesWith is estimateSafetensorsWeightBytes priced under a load's seams.
func estimateSafetensorsWeightBytesWith(dir string, q quantMode, needCanonical bool, seams *loadSeams) int64 {
	st, err := openCheckpointMmap(dir)
	if err != nil {
		return 0 // unknown ⇒ proceed
	}
	defer st.Close()
	r := fitRates(q, seams)
	r.Matrix = quantBytesPerElemFor(q, needCanonical)
	// The token embedding and LM head are held at q.Embedding() (int8 under int4), not at q.
	r.Embedding = quantBytesPerElemFor(q.Embedding(), needCanonical)
	if cfg, cerr := loadConfig(os.DirFS(dir), "config.json"); cerr == nil {
		r.Kept = wbuild.Qwen4NgramKept(cfg)
		if qc, qerr := wbuild.ParseCheckpointQuantConfig(cfg); qerr == nil && qc != nil {
			switch qc.Method {
			case "mlx":
				r.MLXBits = qc.Bits
			case "bitnet":
				r.Kept = wbuild.BitNetKept(quantBytesPerElem(quantInt8I8))
			}
		}
	}
	return fit.SafetensorsWeightBytes(st.Names(), wbuild.TensorShapes(st), r)
}

// kvBytesPerPosition is the KV cost of ONE position, so estimateKVBytes and smallerFittingContext share the identical per-position rate.
func kvBytesPerPosition(cfg *Config, kvF16, kvI8 bool) int64 {
	if cfg == nil {
		return 0
	}
	return fit.KVBytesPerPosition(cfg.NumLayers, cfg.NumKVHeads, cfg.EffectiveHeadDim(), kvF16, kvI8)
}

// estimateKVBytes is the KV cache at ctx positions. ctx is the caller's job to choose (fitCheckFor picks opts.ResidentContext when pinned,
// else cfg.MaxPositions): "no context pinned" does not mean no KV is ever allocated, it means the ceiling is the model's own maximum,
// because nothing else bounds the CPU/Metal-staged KV cache's growth, and a real agent request (system prompt plus tool schema, tens of
// thousands of tokens) reaches it. This function just prices what it is given.
func estimateKVBytes(cfg *Config, ctx int, kvF16, kvI8 bool) int64 {
	if ctx <= 0 {
		return 0
	}
	// Resolve the real per-layer geometry when possible (kvBytesForCtx, decoder/arch.go): the flat kvBytesPerPosition formula overprices
	// hybrid (DeltaNet/conv/Mamba), sliding-window and MLA models. Fall back to the flat formula only when the architecture cannot be
	// resolved at all: not a real load, but a synthetic Config with no registered model_type, which several unit tests construct.
	if arch, _, err := resolveArchitecture(cfg); err == nil && arch != nil {
		return memprice.CPUKVBytesForCtx(arch, ctx, kvF16, kvI8)
	}
	return kvBytesPerPosition(cfg, kvF16, kvI8) * int64(ctx)
}

// fitCheckFor assembles the check for a load that has not happened yet. It prices a .gguf and a safetensors directory the same way:
// shape-only, quant-priced element counts (estimateGGUFWeightBytes / estimateSafetensorsWeightBytes), never on-disk file size, because a
// safetensors checkpoint shrinks several-fold on quantization and an estimate that is wrong in the refusing direction is worse than none.
// Anything neither format resolves (a bare .giw path, an unreadable config, a directory in flux) is unknown, so proceed.
//
// PRICED AGAINST CURRENTLY-AVAILABLE MEMORY, NOT TOTAL RAM: a fixed fraction of total RAM assumes nothing else on a shared machine ever
// needs more than the rest. Weights are still subtracted here (unlike prefill_budget.go's request-time check) because guardFit runs before
// loadWeights (decoder/model.go): the weights this call is about to allocate are not yet resident, so the availability figure does not yet
// reflect their cost.
func fitCheckFor(path, quantName string, quant quantMode, opts Options) *fitCheck {
	return fitCheckForAt(path, quantName, quant, opts, hostRAMAvailable)
}

// fitCheckForAt is fitCheckFor with the available-memory reading passed in (read is called once, first).
func fitCheckForAt(path, quantName string, quant quantMode, opts Options, read func() int64) *fitCheck {
	if quantName == "" {
		quantName = "f32"
	}
	f := &fitCheck{
		name:          filepath.Base(path),
		quant:         quantName,
		availBytes:    read(),
		noGuard:       loadKnob(opts, knobNoFitGuard) != "",
		needCanonical: !statesCPU(opts.Backend),
	}
	f.kvF16 = opts.KVPrecision == "f16"
	f.kvI8 = opts.KVQuant == "i8"
	if strings.HasSuffix(path, ".gguf") {
		f.isGGUF = true
		opts.NativeExperts, opts.NativeExpertsDefault = NativeExpertsFor(path, opts), false
		var expertBytes, native int64
		f.weightBytes, expertBytes, native = estimateGGUFWeightBreakdownWith(path, quant, ggufPricing{needCanonical: f.needCanonical,
			embedInt4: EmbedInt4For(path, opts), metalHead: metalInt8Head(path, quant, opts), native: opts.NativeExperts, nativeDense: opts.NativeDense,
			keepQ8_0: opts.SidecarFor == "" && !f.needCanonical}, opts.seams)
		expertBytes -= native // the cache pins a copy of the re-packed experts only
		if peak := buildDemandFor(nil, opts, f.weightBytes, expertBytes, true).HostBuildPeak; peak > 0 {
			f.expertBytes = expertBytes
			f.cudaBuildBytes = peak
		}
		// srcFileBytes prices the TRANSIENT peak (see its doc comment), a term separate from the final resident estimate above; it does not
		// contradict the never-from-on-disk-size rule for weightBytes, which is about the final size shrinking on quantize. Only priced for a plain
		// resident load: StreamWeights means this path is transcoded to a .giw and re-loaded by a different Load call that never reaches
		// fitCheckFor.
		g, err := OpenGGUFMmap(path)
		wholeFile := false
		if !opts.StreamWeights {
			if n, ok := GGUFFileBytes(path); ok { // a split set's whole size, not its first shard's
				f.srcFileBytes, wholeFile = n, true
				if w := buildWorkers(); err == nil && w > 0 && reclaimsReleasedPages() {
					f.srcFileBytes, wholeFile = min(n, ggufInFlightSourceBytes(g, w)), false
				}
			}
		}
		if err != nil {
			return f // unknown ⇒ proceed, same as always
		}
		defer g.Close()
		cfg, cerr := ggufConfig(g)
		if cerr != nil {
			return f
		}
		direct := metalDirectQ4K(path, g, cfg, quant, opts)
		f.deviceCopyBytes, f.promptBytes = direct.Copied, direct.Prompt
		if wholeFile {
			f.srcFileBytes -= direct.InPlace
		}
		return f.priceCtxAndKV(cfg, opts)
	}
	// A safetensors directory (or any other non-.gguf path — .giw streamed-weights included):
	// openCheckpointMmap/loadConfig fail cleanly on anything that is not a plain safetensors
	// checkpoint, which is "unknown ⇒ proceed", same as every other unreadable source here.
	f.weightBytes = estimateSafetensorsWeightBytesWith(path, quant, f.needCanonical, opts.seams)
	cfg, cerr := loadConfig(os.DirFS(path), "config.json")
	if cerr != nil {
		return f
	}
	return f.priceCtxAndKV(cfg, opts)
}

// FitDescribe returns the same priced-terms sentence the fit guard's own refusal and warning messages use (fitCheck.arithmetic()), for a
// caller that wants to name resident-weight and mapped-source bytes in its own message without re-deriving decoder's pricing. It is the
// source of the "reason/pricing detail" Options.LoadAbort's doc promises a caller once ErrLoadAborted comes back.
func FitDescribe(path string, opts Options) (string, error) {
	opts = opts.withAutoBackend()
	quant, err := parseQuant(opts.Quant)
	if err != nil {
		return "", err
	}
	return fitCheckFor(path, opts.Quant, quant, opts).arithmetic(), nil
}

// priceCtxAndKV fills in effCtx/pinned/kvBytes from a resolved Config: the ctx-pricing logic fitCheckFor's .gguf and safetensors branches
// share. Price at opts.ResidentContext when pinned, else the model's own MaxPositions, the worst case a real request can reach.
func (f *fitCheck) priceCtxAndKV(cfg *Config, opts Options) *fitCheck {
	out := *f
	out.cfg = cfg
	out.snapshotBytes = snapshotStoreBytes(cfg, opts)
	out.denseStreamable = denseStreamable(cfg) && mem.QuantPages(out.quant) // TestStreamedGIW_pagesOnlyTheQuantsTheFitGuardOffers
	out.cpuMoE = isMoE(cfg) && decodesOnCPUBeforeLoad(cfg, opts)
	p, ok := kvPricingFor(cfg, opts)
	out.pinned = p.pinned
	if !ok {
		return &out // no pin and the model's own max is unknown ⇒ can't price KV; proceed as before
	}
	out.effCtx, out.kvF16, out.kvI8, out.metalKV = p.ctx, p.kvF16, p.kvI8, p.metalKV
	if out.cudaBuildBytes > 0 { // the config gives the layer count: the build peak now prices its packed layer
		if peak := buildDemandFor(cfg, opts, out.weightBytes, out.expertBytes, out.isGGUF).HostBuildPeak; peak > 0 {
			out.cudaBuildBytes = peak
		}
	}
	if p.deviceKV {
		out.deviceKV = true
		if out.cudaBuildBytes == 0 {
			out.packBytes = buildDemandFor(cfg, opts, out.weightBytes, 0, out.isGGUF).HostPackBytes
		}
		return &out
	}
	out.kvBytes = out.kvAt(out.effCtx)
	return &out
}

// kvPrice is the KV a host fit guard prices: the context, whether the caller pinned it, and the precision.
type kvPrice struct {
	ctx         int
	pinned      bool
	kvF16, kvI8 bool
	metalSizing bool   // priced as the Metal resident will allocate, not at the CPU's per-request ceiling
	metalKV     string // the precision a Metal resident's pools hold (ResolveKV), set with metalSizing when the architecture resolves
	deviceKV    bool   // the load will be CUDA-resident: its KV is in VRAM, so a host guard prices none of it (ctx is still the context in play)
}

// bytes is the KV p prices at ctx positions of cfg: one slot of Metal's pools where p.metalKV names their precision, else the CPU
// cache (estimateKVBytes).
func (p kvPrice) bytes(cfg *Config, ctx int) int64 {
	if p.metalKV != "" {
		if arch, _, err := resolveArchitecture(cfg); err == nil && arch != nil {
			return memprice.MetalKVBytesFor(arch, ctx, p.metalKV)
		}
	}
	return estimateKVBytes(cfg, ctx, p.kvF16, p.kvI8)
}

// kvPricingFor is what both host guards (priceCtxAndKV for .gguf/safetensors, guardGIWFit for .giw) price KV at: what the load will
// actually allocate.
//
//   - A load that will be Metal-resident (Metal compiled in, the resolved backend, and the architecture inside Metal's feature gate) is
//     priced as one slot of Metal's pools (metalKVBytesFor): the precision ResolveKV delivers there and the full padded context on
//     every attention layer, sliding ones included, for MetalCtxDefault positions unless the caller pinned a context, clamped to the
//     model's window. Pricing it at Options.KVPrecision over the whole window would refuse or pin down a load that fits.
//   - A load that will be CUDA-resident holds its KV on the device (deviceKV), which the host guards do not price.
//   - Every other load allocates KV per request, up to the window, and that ceiling is what a long request reaches. A CPU load, and a
//     Metal or CUDA load that backend does not take (not compiled, streamed, or outside its gate), and a WebGPU load in a binary
//     without WebGPU, hold it in the CPU cache at the precision ResolveKV("cpu") delivers (Options.KVQuant's, where the family allows it).
//
// A Metal resident that then declines for memory falls back to the CPU, whose per-request KV this no longer prices at load. The weights
// term is unchanged by that fallback, and serve's -require-backend refuses rather than fall back.
//
// ok is false when nothing is pinned and the model's own maximum is unknown: nothing to price.
func kvPricingFor(cfg *Config, opts Options) (p kvPrice, ok bool) {
	p.pinned = opts.ResidentContext > 0
	p.kvF16, p.kvI8 = opts.KVPrecision == "f16", opts.KVQuant == "i8"
	if _, ok := kvPolicies[opts.Backend]; ok {
		// A backend with a KV policy is f16 only where ResolveKV says so (the default included), else f32 whatever was requested.
		p.kvF16 = false
		if arch, _, err := resolveArchitecture(cfg); err == nil {
			got, _ := ResolveKV(opts.Backend, arch, opts)
			p.kvF16 = got == kvPrecF16
		}
	}
	d := buildDemandFor(cfg, opts, 0, 0, false)
	if opts.Backend == "metal" && d.Resident {
		p.metalSizing, p.kvF16, p.kvI8 = true, true, false
		if arch, _, err := resolveArchitecture(cfg); err == nil {
			if got, _ := ResolveKV("metal", arch, opts); got != "" {
				p.metalKV, p.kvF16, p.kvI8 = got, got == kvPrecF16, got == kvPrecI8
			}
		}
		p.ctx = MetalCtxDefault
		if p.pinned {
			p.ctx = opts.ResidentContext
		}
		if cfg.MaxPositions > 0 && p.ctx > cfg.MaxPositions {
			p.ctx = cfg.MaxPositions
		}
		return p, true
	}
	p.deviceKV = d.KVOnDevice
	switch opts.Backend {
	case "", "cpu", "metal", "cuda", "webgpu":
		if p.deviceKV || opts.Backend == "webgpu" && slices.Contains(CompiledBackends(), "webgpu") {
			break // a linked WebGPU keeps its own pricing
		}
		// No resident runner holds this KV, so the CPU cache does, at KVQuant's precision where the family allows it (ResolveKV).
		p.kvF16 = false
		if arch, _, err := resolveArchitecture(cfg); err == nil {
			got, _ := ResolveKV("cpu", arch, opts)
			p.kvF16 = got == kvPrecF16
		}
	}
	switch {
	case p.pinned:
		p.ctx = opts.ResidentContext
		if cfg.MaxPositions > 0 && p.ctx > cfg.MaxPositions {
			p.ctx = cfg.MaxPositions // a pin past the model's own window prices no higher than the window
		}
	case cfg.MaxPositions > 0:
		p.ctx = cfg.MaxPositions // the worst case a real request can reach, unpinned
	default:
		return p, false
	}
	return p, true
}

// smallerFittingContext is the largest context <= f.effCtx whose weights+KV fit the budget, floored at ctxFloor; false for a pin, an
// unread config, or a load that does not fit even at the floor (mem.HostCheck.SmallerFittingContext).
func (f *fitCheck) smallerFittingContext() (int, bool) { return f.check().SmallerFittingContext() }

// capNote is the banner line printed when the guard auto-pins a smaller context: a working server and a visible limit, rather than
// a refusal on the model the README told the user to pull.
func (f *fitCheck) capNote(ctx int) string { return f.check().CapNote(ctx) }

// weightAllocs counts entries into loadWeights — the call that turns a checkpoint into resident
// heap. It exists so "the guard refused BEFORE allocating" is an assertion rather than a
// deduction from the error text; a guard placed one line too late produces the same error and the
// same swap storm.
var weightAllocs atomic.Int64

// loadCalls counts entries into Load, of any source: a .giw load maps and walks its weights without entering loadWeights,
// so "nothing was loaded" is this count, not weightAllocs alone.
var loadCalls atomic.Int64

// ggufInFlightSourceBytes is what a direct build of g holds of its source at once: the build's layer workers convert one
// tensor each and release it before the next (wbuild's release), so at most workers of the largest tensors. A tensor whose
// stored size is unknown makes it unbounded (math.MaxInt64), which leaves the whole file priced.
func ggufInFlightSourceBytes(g *gguf.GGUFFile, workers int) int64 {
	arch, _ := g.Str("general.architecture")
	return fit.GGUFInFlightSourceBytes(g.Names(), g.Dims, g.TensorBytes, arch, workers)
}
