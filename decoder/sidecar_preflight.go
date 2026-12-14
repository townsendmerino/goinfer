package decoder

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/ggufconfig"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/paging"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
)

// SidecarPreflight is what the load of a .gguf or a safetensors directory through a sidecar .giw that is not built yet
// decides before it writes the file: the checks the .giw load makes once the bundle is mapped, asked of the source's header
// or config.json (PreflightSidecarLoad). The load still makes them on the bundle, against the memory available then; these
// only move a refusal ahead of the write.
type SidecarPreflight struct {
	// HeaderErr is why nothing was priced: src is neither a .gguf nor a directory, a .gguf's header does not open, parse,
	// validate or resolve, or names a tensor the reader cannot take whole from the file (a file cut short), or a directory's
	// config.json does not read or resolve. Every other field is then zero. A load goes on to its build, which reports the
	// file (every unknown proceeds); a caller that only reports, as fit does, must not read the zero Fit as an answer.
	HeaderErr error
	// SidecarBytes is the projected size of the sidecar, the file the load writes and then maps its weights from; 0 when
	// the source does not price. A directory's is sidecar.ProjectedDirSidecarBytes, which can over-count.
	SidecarBytes int64
	// Fit is the .giw guard's answer (KV and scratch against available memory, the context cap), as FitQuery gives it for a
	// built bundle. Its Decline is empty when Refusal is the working-set one.
	Fit FitAnswer
	// MoETokPerSec is the working-set rate of a MoE that will decode on the CPU from its mapping or its pager, 0 where none
	// applies or it cannot be priced, which includes every safetensors directory (its expert bytes are read only by the
	// build). It is an upper bound of the rate the load computes on the bundle (paging.ExpertBounds).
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

// PreflightSidecarLoadAvailable is PreflightSidecarLoad against a recorded machine, as FitQueryAvailable is FitQuery's: the
// available host memory is availableBytes (0 for unknown) rather than the probe's reading.
func PreflightSidecarLoadAvailable(src string, opts Options, availableBytes int64) SidecarPreflight {
	return preflightSidecarAt(src, opts, func() int64 { return availableBytes })
}

// preflightSidecarAt is PreflightSidecarLoad with the available-memory reading passed in (read is called once).
func preflightSidecarAt(src string, opts Options, read func() int64) SidecarPreflight {
	unpriced := func(err error) SidecarPreflight { return SidecarPreflight{HeaderErr: err} }
	opts = opts.withAutoBackend()
	var p SidecarPreflight
	var cfg *Config
	// experts is the MoE working set's bounds read from the source, nil where the source's form does not give them.
	var experts func(arch *darch.Architecture) paging.ExpertBounds
	switch {
	case sidecar.IsDir(src):
		c, err := loadConfig(os.DirFS(src), "config.json")
		if err != nil {
			return unpriced(fmt.Errorf("decoder: %s: %w", filepath.Base(src), err))
		}
		cfg = c
		p.SidecarBytes, _ = sidecar.ProjectedDirSidecarBytes(src, opts.Quant)
	case strings.HasSuffix(src, ".gguf"):
		g, err := OpenGGUFMmap(src)
		if err != nil {
			return unpriced(err)
		}
		defer g.Close()
		for _, name := range g.Names() { // resolves each tensor's extent in the file; reads no tensor data
			if _, _, err := g.RowDequantizer(name); err != nil {
				return unpriced(fmt.Errorf("decoder: %s: %w", filepath.Base(src), err))
			}
		}
		// The transcode's own order: the config, its dimension bounds, then the architecture.
		if cfg, err = ggufConfig(g); err != nil {
			return unpriced(err)
		}
		if err := ggufconfig.ValidateDims(cfg); err != nil {
			return unpriced(err)
		}
		p.SidecarBytes, _ = sidecar.ProjectedGGUFSidecarBytes(g, opts.Quant)
		experts = func(arch *darch.Architecture) paging.ExpertBounds {
			return paging.GGUFExpertBounds(g, arch.NumLayers, arch.MoE.NumExperts, opts.Quant)
		}
	default:
		return unpriced(fmt.Errorf("decoder: %s is neither a .gguf nor a safetensors directory", filepath.Base(src)))
	}
	arch, _, err := resolveArchitecture(cfg)
	if err != nil {
		return unpriced(err)
	}
	if arch == nil {
		return unpriced(fmt.Errorf("decoder: %s resolves to no architecture", filepath.Base(src)))
	}
	avail := read()
	d := decideGIWFitAt(cfg, opts, func() int64 { return avail })
	p.Fit = giwFitAnswer(cfg, opts, d, avail)
	if d.err != nil {
		p.Refusal = d.err
		return p
	}
	onCPU := decodesOnCPUBeforeLoad(cfg, opts)
	if arch.MoE != nil && experts != nil && mem.QuantPages(opts.Quant) && (opts.StreamWeights || onCPU) {
		e := experts(arch)
		budget := paging.PagerBudget(mem.WeightCacheBudget(opts.WeightCacheBytes, mem.HostMachine(avail)), e.Total, e.MaxExpert)
		if opts.StreamWeights { // a pager's pool never holds fewer than the experts one token routes to
			budget = max(budget, int64(arch.MoE.TopK)*e.MaxExpert)
		}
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
// sidecar has to be built, the load's own checks run first on the source's header (PreflightSidecarLoad): a load they
// refuse is refused before the file is written (a *SidecarRefusal), and one whose mapped weights exceed available
// memory says so before the build's first line. onBuild, when non-nil, is then called once, before the build starts: where
// a caller arms what watches it. A safetensors directory is checked the same way, from its config.json.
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
