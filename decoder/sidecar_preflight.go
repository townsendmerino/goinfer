package decoder

import (
	"context"
	"path/filepath"
	"strings"

	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/paging"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
)

// SidecarPreflight is what the load of a .gguf through a sidecar .giw that is not built yet decides before it writes the
// file: the checks the .giw load makes once the bundle is mapped, asked of the source's header (PreflightSidecarLoad). The
// load still makes them on the bundle; these only move a refusal ahead of the write. The zero value, for a source whose
// header does not read or that is not a .gguf, refuses nothing: every unknown proceeds.
type SidecarPreflight struct {
	// SidecarBytes is the projected size of the sidecar, the file the load writes and then maps its weights from; 0 when
	// the header does not price.
	SidecarBytes int64
	// Fit is the .giw guard's answer (KV and scratch against available memory, the context cap), as FitQuery gives it for a
	// built bundle. Its Decline is empty when Refusal is the working-set one.
	Fit FitAnswer
	// MoETokPerSec is the working-set rate of a MoE that will decode on the CPU from its mapping or its pager, 0 where none
	// applies or it cannot be priced. It is an upper bound of the rate the load computes on the bundle (paging.ExpertBounds).
	MoETokPerSec float64
	// Refusal is the load's refusal, nil when it goes on to build the sidecar.
	Refusal error
	// Warning is the line a CPU load that goes on prints first when its mapped weights are larger than available memory, ""
	// otherwise.
	Warning string
}

// PreflightSidecarLoad is SidecarPreflight for a load of src under opts, against the memory available now.
func PreflightSidecarLoad(src string, opts Options) SidecarPreflight {
	return preflightSidecarAt(src, opts, hostRAMAvailable)
}

// preflightSidecarAt is PreflightSidecarLoad with the available-memory reading passed in (read is called once).
func preflightSidecarAt(src string, opts Options, read func() int64) SidecarPreflight {
	var p SidecarPreflight
	if !strings.HasSuffix(src, ".gguf") {
		return p
	}
	opts = opts.withAutoBackend()
	g, err := OpenGGUFMmap(src)
	if err != nil {
		return p
	}
	defer g.Close()
	cfg, err := ggufConfig(g)
	if err != nil {
		return p
	}
	arch, _, err := resolveArchitecture(cfg)
	if err != nil || arch == nil {
		return p
	}
	p.SidecarBytes, _ = sidecar.ProjectedGGUFSidecarBytes(g, opts.Quant)
	avail := read()
	d := decideGIWFitAt(cfg, opts, func() int64 { return avail })
	p.Fit = giwFitAnswer(cfg, opts, d, avail)
	if d.err != nil {
		p.Refusal = d.err
		return p
	}
	onCPU := decodesOnCPUBeforeLoad(cfg, opts)
	if arch.MoE != nil && mem.QuantPages(opts.Quant) && (opts.StreamWeights || onCPU) {
		e := paging.GGUFExpertBounds(g, cfg.NumLayers, arch.MoE.NumExperts)
		budget := paging.PagerBudget(mem.WeightCacheBudget(opts.WeightCacheBytes, mem.HostMachine(avail)), e.Total, e.MaxExpert)
		if rate, ok := mem.PredictMoEWorkingSet(e.Total, e.Experts, e.Layers, arch.MoE.TopK, e.Dense, budget); ok {
			p.MoETokPerSec = rate
			if p.Refusal = moeWorkingSetRefusal(filepath.Base(src), rate, opts); p.Refusal != nil {
				return p
			}
		}
	}
	if !opts.StreamWeights && onCPU {
		p.Warning = mem.MappedOverMemoryWarning(filepath.Base(src), p.SidecarBytes, avail)
	}
	return p
}

// giwFitAnswer is the .giw guard's decision d, made for cfg under opts with avail bytes available, as a FitAnswer.
func giwFitAnswer(cfg *Config, opts Options, d giwFit, avail int64) FitAnswer {
	a := FitAnswer{Guard: "giw", Fits: d.err == nil, Ctx: d.ctx, CtxPinned: d.pinned, CtxCapped: d.pinCtx > 0,
		MaxCtx: cfg.MaxPositions, NeedBytes: d.need, BudgetBytes: d.budget, KVBytes: d.kv, PinnedExpertBytes: d.pinnedExperts, AvailBytes: d.avail}
	if !d.known {
		a.AvailBytes, a.Unpriced = avail, unpricedReason(opts, cfg != nil, avail)
	}
	if d.err != nil {
		a.Decline = d.err.Error()
	}
	return a
}

// SidecarRefusal is EnsureSidecarForLoad's error when the load was refused before its sidecar was built: Err is the load's
// own refusal, and nothing was written.
type SidecarRefusal = sidecar.Refusal

// EnsureSidecarForLoad is EnsureCachedGIW for the load of src under opts, whose sidecar is built for backend. Where the
// sidecar has to be built, the load's own checks run first on the source's header (PreflightSidecarLoad): a load that will
// be refused is refused before the file is written (a *SidecarRefusal), and one whose mapped weights exceed available
// memory says so before the build's first line. onBuild, when non-nil, is then called once, before the build starts: where
// a caller arms what watches it. A safetensors directory is not checked: its failed build falls back to the direct load,
// so a refusal there would change which load runs.
func EnsureSidecarForLoad(ctx context.Context, src, backend string, opts Options, onBuild func()) (string, error) {
	ops := sidecarOps()
	ops.BeforeBuild = func() error {
		p := PreflightSidecarLoad(src, opts)
		if p.Refusal != nil {
			return p.Refusal
		}
		if p.Warning != "" {
			logs.Warnf("%s", p.Warning)
		}
		if onBuild != nil {
			onBuild()
		}
		return nil
	}
	return sidecar.EnsureCached(ops, ctx, src, opts.Quant, backend, opts.EmbedInt4)
}
