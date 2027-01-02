// Package fitcmd is the `fit` subcommand shared by the goinfer binaries — task-fit-to-
// hardware.md §3's dry run: "prints the plan without loading[, wait — this phase DOES load;
// see below]: bytes by class, the chosen placement per available backend, the ctx cap, and what
// was pinned."
//
// PHASE 1 SCOPE NOTE (task-fit-to-hardware.md has the full reasoning): the
// doc wants this header-only ("two seconds, no model in memory") so `pull` and the web UI can
// check fit before a multi-GB download. Nothing in the repo separates dense from routed-expert
// bytes at the checkpoint-header level today, so this phase loads the model like any other
// command does — real numbers, real quantization, but not the zero-load speed the doc's `pull`/
// web-UI integration eventually wants. That header-only work is still open.
package fitcmd

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/fit"
	"github.com/townsendmerino/goinfer/internal/config"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/pull"
)

const fitUsage = `%[1]s fit <path> — show how this checkpoint would be placed on this machine, per backend

  fit <file.gguf|dir>            report at the default quant/context
  fit <name>                     the same, for a model name pull and models take (gemma-4-26b-a4b),
  fit hf:owner/repo:<quant>      a reference serve --model accepts, or demo:<tier>: each resolves to
                                 the copy pull left in the cache. fit never downloads: a model that
                                 is not on disk yet is refused with the pull command that fetches it
  fit <file.gguf|dir> -ctx 32768 report at a specific context (refused if it doesn't fit, not
                                  silently shrunk — pass a smaller -ctx to see what DOES fit)
  fit <file.gguf|dir> -json      write one live report as a single JSON line (incompatible with -measure).
                                 checkpoint.path is the resolved path and checkpoint.model_type is the
                                 model family (empty if unknown). host.available_bytes is available RAM
                                 before loading (0 if unknown). backends contains one object per compiled
                                 backend, with backend, placement, ctx (planned positions, 0 if none),
                                 and reason. placement is resident, expert-cached, weight-paged, decline,
                                 skipped (no memory probe), or error (load failed).
  fit <file.gguf|dir> -quant int8int8
  fit <file.gguf> -direct-load   price the cpu line as the load -direct-load makes (the weights built in
                                 the heap) instead of the default load through a sidecar .giw
  fit <file.gguf|dir> -profile testdata/machines/<box>.json [-backend B] [-direct-load] [-json]
                                 price it against a recorded machine as Load's own check would,
                                 without loading it; exit 0 when it proceeds, 4 when refused. On
                                 the cpu backend it prices the load the cpu line prices
  fit <file.gguf|dir> -measure   also self-measure decode rate on the best admitted backend — a
                                  REAL load + a short decode, not free like the report above; off
                                  by default

This loads the checkpoint (unlike a future header-only version): real bytes, real quantization,
same load time %[1]s itself would pay. The one line that loads nothing is the cpu line of a .gguf
whose sidecar .giw is not built yet: it is that load's own checks, read from the file's header, as the
load makes them before it writes the sidecar. It reports EVERY backend compiled into this binary —
a CPU-only build only ever reports "cpu"; the metal/cuda release assets report their own GPU
backend too. WebGPU is planned, and where no live free-memory probe is available — WebGPU exposes no
portable query for it — it reports "no memory probe available... skipped" until one exists.
`

// defaultCtx is `fit`'s -ctx default: the GPU planners' candidate context (cuda/resident.go's fitDefaultCtx, decoder.MetalFitDefaultCtx), so the dry
// run prices what the real load picks. TestDefaultCtx_agreesWithTheCudaPlannerAndHoldsAnAgentTurn keeps it equal to CUDA's.
const defaultCtx = decoder.MetalFitDefaultCtx

type fitOptions struct {
	path                 string
	ctx                  int
	ctxPinned            bool
	quant, explicitQuant string
	kvF16, kvI8, kvF32   bool
	slots                int
	profile, backend     string
	moeCache, stream     bool
	asJSON, directLoad   bool
	measure              bool
}

func parseFitOptions(args []string) (fitOptions, int, bool) {
	fs := flag.NewFlagSet("fit", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), fitUsage, self())
		fmt.Fprintln(fs.Output(), "\nflags:")
		fs.PrintDefaults()
	}
	ctx := fs.Int("ctx", defaultCtx, "context to plan for. Unset, a line plans 16384 positions, a coding agent's turn "+
		"(opencode v2.5.1's first request was 7,169 tokens), not the model's window, and may plan fewer where that does not fit; "+
		"the exception is the cpu line of a .gguf whose sidecar is not built yet, which prices the model's own window, capped where "+
		"it does not fit, as a load without -ctx does. Set, it is a pin, as -ctx is for a load: refused rather than shrunk where it "+
		"does not fit")
	quant := fs.String("quant", "int4", "weight quant to plan at: int4 | int4mix | int8int8 | int8 | \"\" (f32)")
	kv := fs.String("kv", "auto", "KV cache precision to plan at: auto (default) | f32 | f16 | i8")
	kvF16 := fs.Bool("kv-f16", false, "plan KV at f16 instead of f32 (halves KV bytes; a lossy precision choice, never chosen silently)")
	kvI8 := fs.Bool("kv-i8", false, "plan KV at int8 instead of f32 (further shrinks KV bytes; lossy)")
	slots := fs.Int("moe-cache-slots", 0, "an explicit expert-cache slot count to plan against instead of letting Plan choose the largest that fits")
	profile := fs.String("profile", "", "price the load against a recorded machine (a testdata/machines/*.json entry) as Load's own memory check would, without loading it; exit 4 when it would be refused")
	backend := fs.String("backend", "", "with -profile: the backend the load will use (cpu, cuda, metal, webgpu); what Load prices depends on it and on the backends linked into this binary")
	moeCache := fs.Bool("moe-cache-experts", false, "with -profile: the load builds a CUDA expert cache")
	stream := fs.Bool("stream-weights", false, "with -profile: the load streams its weights")
	asJSON := fs.Bool("json", false, "print the live report or recorded profile verdict as one line of JSON")
	directLoad := fs.Bool("direct-load", false, "price the cpu line (and -profile on the cpu backend) as the load -direct-load makes, the weights built in the heap, instead of the default load through a sidecar .giw")
	measure := fs.Bool("measure", false, "self-measure decode rate on the best admitted backend — a real load + short decode, not free")

	operands, help, err := ParseInterspersed(fs, args)
	if help {
		return fitOptions{}, 0, true
	}
	if err != nil {
		return fitOptions{}, 2, true
	}
	if len(operands) == 0 {
		fmt.Fprintf(os.Stderr, "%s: fit needs a checkpoint path\n\n", self())
		fs.Usage()
		return fitOptions{}, 2, true
	}
	if len(operands) > 1 {
		fmt.Fprintf(os.Stderr, "%s: fit: unexpected argument %q (want one checkpoint path)\n", self(), operands[1])
		return fitOptions{}, 2, true
	}
	fo := fitOptions{
		path: operands[0], ctx: *ctx, quant: *quant, slots: *slots,
		profile: *profile, backend: *backend, moeCache: *moeCache, stream: *stream,
		asJSON: *asJSON, directLoad: *directLoad, measure: *measure,
	}
	if fo.profile == "" && fo.measure && fo.asJSON {
		fmt.Fprintf(os.Stderr, "%s: live fit cannot combine -measure and -json\n", self())
		return fitOptions{}, 2, true
	}
	kvSet := false
	fs.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "kv":
			kvSet = true
		case "quant":
			fo.explicitQuant = *quant
		case "ctx":
			fo.ctxPinned = true
		}
	})
	switch *kv {
	case "auto", "f32", "f16", "i8":
	default:
		fmt.Fprintf(os.Stderr, "%s: -kv %q: want auto, f32, f16 or i8\n", self(), *kv)
		return fitOptions{}, 2, true
	}
	if *kvF16 && *kvI8 {
		fmt.Fprintf(os.Stderr, "%s: -kv-f16 and -kv-i8 cannot be combined\n", self())
		return fitOptions{}, 2, true
	}
	if kvSet && (*kvF16 || *kvI8) {
		fmt.Fprintf(os.Stderr, "%s: -kv cannot be combined with -kv-f16 or -kv-i8\n", self())
		return fitOptions{}, 2, true
	}
	fo.kvF16 = *kvF16 || *kv == "f16"
	fo.kvI8 = *kvI8 || *kv == "i8"
	fo.kvF32 = *kv == "f32"

	resolved, rerr := pull.Local(context.Background(), fo.path)
	if rerr != nil {
		fmt.Fprintf(os.Stderr, "%s: %v\n", self(), strings.Replace(rerr.Error(), "`pull ", "`"+self()+" pull ", 1))
		return fitOptions{}, 1, true
	}
	fo.path = resolved
	if _, statErr := os.Stat(fo.path); statErr != nil && (fo.profile == "" || (!strings.HasPrefix(fo.path, "hf:") && !strings.HasPrefix(fo.path, "demo:"))) {
		if errors.Is(statErr, os.ErrNotExist) && pull.LooksLikeBareRef(fo.path) {
			fmt.Fprintf(os.Stderr, "%s: %v (did you mean hf:%s?)\n", self(), statErr, fo.path)
			return fitOptions{}, 1, true
		}
		fmt.Fprintf(os.Stderr, "%s: %v\n", self(), statErr)
		return fitOptions{}, 1, true
	}
	return fo, 0, false
}

// Run implements `fit`. args excludes the program name and the "fit" word. Returns an exit code.
func Run(args []string) int {
	fo, code, done := parseFitOptions(args)
	if done {
		return code
	}
	if fo.profile != "" {
		opts := decoder.Options{Quant: fo.quant, Backend: fo.backend, MoECacheExperts: fo.moeCache, StreamWeights: fo.stream, ResidentWindowedKV: true}
		if fo.ctxPinned {
			opts.ResidentContext = fo.ctx
		}
		if fo.kvF32 {
			opts.KVPrecision, opts.KVQuant = "f32", "f32"
		}
		if fo.kvF16 {
			opts.KVPrecision = "f16"
		}
		if fo.kvI8 {
			opts.KVQuant = "i8"
		}
		return runProfile(os.Stdout, fo.path, fo.profile, opts, profileRoute{explicitQuant: fo.explicitQuant, directLoad: fo.directLoad}, fo.asJSON)
	}

	// The CPU free-RAM probe must be read BEFORE decoder.Load,
	// or the budget it reports has already been depleted by the very model being planned for —
	// a guard that inverts under the condition it exists for (CLAUDE.md's own name for this
	// class of bug). GPU probes read DEVICE memory, which a CPU-resident load never touches, so
	// only "cpu" needs its free bytes captured early; freeBytesFor still queries the rest live.
	hostFreeBeforeLoad := decoder.HostRAMAvailableBytes()

	residentCtx := 0
	if fo.ctxPinned {
		residentCtx = fo.ctx // an explicit -ctx is a pin, as it is for Load
	}

	// Each backend is planned on what a load on it opens (sourceFor). Every probe is read before any load, which on unified
	// memory takes from what the GPU probe reports too.
	var lines []fitLine
	for _, backend := range decoder.CompiledBackends() {
		l := fitLine{backend: backend}
		if l.free, l.known = freeBytesFor(backend, hostFreeBeforeLoad); l.known {
			src, err := sourceFor(fo.path, fo.quant, fo.explicitQuant, backend, residentCtx, fo.directLoad)
			if err != nil {
				fmt.Fprintf(os.Stderr, "%s: %v\n", self(), err)
				return 1
			}
			l.src = src
		}
		lines = append(lines, l)
	}
	// One load per distinct source, closed before the next: two quantized copies at once could trip the guard being priced.
	req := fit.PlanRequest{Ctx: fo.ctx, CtxPinned: fo.ctxPinned, KVF16: fo.kvF16, KVI8: fo.kvI8, Slots: fo.slots}
	fa := Args{Ctx: fo.ctx, CtxPinned: fo.ctxPinned, Quant: fo.quant, ExplicitQuant: fo.explicitQuant, KVF16: fo.kvF16, KVI8: fo.kvI8, KVF32: fo.kvF32}
	planned := make([]bool, len(lines))
	for i := range lines {
		if !lines[i].known || planned[i] {
			continue
		}
		if lines[i].backend == "cuda" {
			c, err := planCUDA(lines[i].src, fa)
			lines[i].plan, lines[i].loadErr, planned[i] = c.Plan, err, true
			continue
		}
		if lines[i].backend == "cpu" && lines[i].src.sidecarFor == "cpu" {
			lines[i].plan, lines[i].loadErr = planSidecarLoad(lines[i].src, fa)
			planned[i] = true
			continue
		}
		src := lines[i].src
		m, err := decoder.Load(src.path, fitLoadOptions(src, residentCtx))
		for j := i; j < len(lines); j++ {
			if lines[j].known && !planned[j] && lines[j].backend != "cuda" && sameSource(lines[j].src, src) {
				if planned[j], lines[j].loadErr = true, err; err == nil {
					lines[j].plan = planFor(m, lines[j].backend, lines[j].free, req)
				}
			}
		}
		if err == nil {
			_ = m.Close()
		}
	}

	if fo.asJSON {
		return writeLiveJSON(fo.path, hostFreeBeforeLoad, lines)
	}
	fmt.Printf("%s, ctx=%d%s\n\n", fo.path, fo.ctx, ctxNote(fo.ctxPinned))
	printed := map[string]bool{}
	failed := false
	var admitted []string // in CompiledBackends() order; "cpu" always eligible, sorted last
	srcOf := map[string]fitSource{}
	planOf := map[string]fit.Plan{}
	for _, l := range lines {
		if !l.known {
			fmt.Printf("%-6s  no memory probe available (driver/device not found) — skipped\n", l.backend)
			continue
		}
		for _, n := range l.src.notes {
			if !printed[n] {
				fmt.Printf("%s\n", n)
				printed[n] = true
			}
		}
		via := ""
		switch {
		case l.src.path != fo.path:
			via = ", read through its sidecar " + filepath.Base(l.src.path)
		case l.src.sidecarFor != "":
			via = ", priced as the " + l.src.sidecarFor + " sidecar its load builds first"
		}
		if l.loadErr != nil { // this backend's source did not load; the others are still planned
			fmt.Printf("%-6s  NOT PLANNED @ %s%s\n        load %s: %v\n", l.backend, quantLabel(l.src.quant), via, l.src.path, l.loadErr)
			failed = true
			continue
		}
		fmt.Printf("%-6s  %s @ %s%s\n        %s\n", l.backend, strings.ToUpper(l.plan.Placement.String()), quantLabel(l.src.quant), via, l.plan.Reason)
		if l.plan.Placement != fit.PlacementDecline {
			admitted = append(admitted, l.backend)
		}
		srcOf[l.backend] = l.src
		planOf[l.backend] = l.plan
	}
	if fo.measure {
		selfMeasure(admitted, srcOf, planOf, residentCtx, fo.kvF16, fo.kvI8)
	}
	if failed {
		return 1
	}
	return 0
}

type fitLine struct {
	backend string
	free    int64
	known   bool
	src     fitSource
	plan    fit.Plan
	loadErr error
}

// fitSource is what `fit` opens to plan one backend, and at which quant.
type fitSource struct {
	path        string // the checkpoint, or the sidecar .giw read through
	quant       string
	group       int    // the activation group (decoder.Options.ActQuantGroup)
	loadBackend string // the backend the source is opened with: a cpu-target sidecar can be row4-only, which only "cpu" reads
	sidecarFor  string // the backend whose sidecar the load builds from path first, which path stands in for (decoder.Options.SidecarFor)
	notes       []string
}

// sourceFor is what a load on backend opens, as the load chooses both: the quant modelload.Plan resolves (the per-family default when
// -quant was not given, with the note the load prints), and the sidecar of that quant for backend's own target, never another
// backend's. On Metal it is modelload.Plan's route, a .gguf's or a safetensors directory's: a current sidecar is opened, and a source
// whose sidecar the load would build first stands in for it (sidecarFor), priced as that bundle holds it. Elsewhere a fresh .gguf
// sidecar is opened, a cpu-target one on "cpu" (it can be row4-only, which only that backend reads), a canonical GPU one with no
// backend. Without one it is path: on "cpu", standing in for the sidecar the load builds first (sidecarFor); elsewhere
// opened directly. ctx is the pinned context, 0 for none: a .gguf that loads directly by default takes its sidecar where the
// direct load does not fit at it. directLoad (-direct-load) is the cpu line of the direct build: path, opened directly, sidecar or none.
func sourceFor(path, quant, explicitQuant, backend string, ctx int, directLoad bool) (fitSource, error) {
	pl, err := modelload.Plan(modelload.Request{Spec: path, Opts: decoder.Options{Quant: quant, Backend: backend, ResidentContext: ctx}, ExplicitQuant: explicitQuant,
		DirectLoad: directLoad && backend == "cpu"})
	if err != nil {
		return fitSource{}, err
	}
	s := fitSource{path: path, quant: pl.Opts.Quant, group: pl.Opts.ActQuantGroup, notes: pl.Notes}
	if backend == "metal" {
		switch {
		case pl.LoadPath != pl.Source:
			s.path = pl.LoadPath
		case pl.Build != "":
			s.sidecarFor = "metal"
		}
		return s, nil
	}
	if !strings.HasSuffix(path, ".gguf") {
		return s, nil
	}
	if backend == "cpu" && directLoad {
		return s, nil // the load -direct-load makes builds from path, whatever sidecar exists
	}
	if cached, ok := sidecarIfFresh(path, s.quant, backend); ok {
		s.path = cached
		if backend == "cpu" {
			s.loadBackend = "cpu"
		}
	} else if backend == "cpu" && pl.Build != "" {
		s.sidecarFor = "cpu"
	}
	return s, nil
}

// planSidecarLoad is fit's cpu line for a .gguf whose load builds its sidecar .giw first and maps the weights from it: that
// load's own checks, made on the file's header as the load makes them before it writes the sidecar
// (decoder.PreflightSidecarLoad), so the line and the load agree. The error is the load's refusal, or why the header could
// not be priced.
func planSidecarLoad(src fitSource, a Args) (fit.Plan, error) {
	opts := decoder.Options{Quant: src.quant, ActQuantGroup: src.group, Backend: "cpu"}
	if a.CtxPinned {
		opts.ResidentContext = a.Ctx
	}
	if a.KVF32 {
		opts.KVPrecision, opts.KVQuant = "f32", "f32"
	}
	if a.KVF16 {
		opts.KVPrecision = "f16"
	}
	if a.KVI8 {
		opts.KVQuant = "i8"
	}
	pre := decoder.PreflightSidecarLoad(src.path, opts)
	p := fit.Plan{Backend: "cpu", Placement: fit.PlacementResident, Ctx: pre.Fit.Ctx, KVBytes: pre.Fit.KVBytes, FreeBytes: pre.Fit.AvailBytes}
	switch {
	case pre.HeaderErr != nil: // nothing was priced: the load's build fails on the same file
		return p, pre.HeaderErr
	case pre.Refusal != nil:
		return p, pre.Refusal
	}
	weights := "weights mapped from a sidecar .giw the load writes beside the file first"
	if pre.SidecarBytes > 0 {
		weights = fmt.Sprintf("weights %s, mapped from a sidecar .giw of that size the load writes beside the file first", mem.GiB(pre.SidecarBytes))
	}
	f := pre.Fit
	room := fmt.Sprintf("the %s the load's guard leaves of %s available", mem.GiB(f.BudgetBytes), mem.GiB(f.AvailBytes))
	switch {
	case f.Unpriced != "":
		p.Reason = fmt.Sprintf("%s; its KV and scratch are not priced: %s", weights, f.Unpriced)
	case f.CtxCapped:
		p.Reason = fmt.Sprintf("%s; KV + scratch %s fits %s at %d positions, where the load caps its context (the model allows %d; -ctx pins one)",
			weights, mem.GiB(f.NeedBytes), room, f.Ctx, f.MaxCtx)
	case f.CtxPinned:
		p.Reason = fmt.Sprintf("%s; KV + scratch %s at %d positions fits %s", weights, mem.GiB(f.NeedBytes), f.Ctx, room)
	default:
		p.Reason = fmt.Sprintf("%s; KV + scratch %s at the model's own %d positions, which a load without -ctx prices, fits %s",
			weights, mem.GiB(f.NeedBytes), f.Ctx, room)
	}
	if pre.Warning != "" {
		p.Placement = fit.PlacementWeightPaged
		p.Reason += "; the weights are larger than the memory available, so they cannot all stay in memory: decoding re-reads them from disk and can be slow"
	}
	return p, nil
}

// sameSource reports whether two backends are planned on one load.
func sameSource(a, b fitSource) bool {
	return a.path == b.path && a.quant == b.quant && a.group == b.group && a.loadBackend == b.loadBackend && a.sidecarFor == b.sidecarFor
}

// fitLoadOptions is what `fit` opens src with: its quant and activation group, the backend it is read on, the sidecar it stands in
// for, a pinned -ctx as the load's own pin (residentCtx, 0 for none), and the defaults of a serve load without --kv-sessions or
// --moe-cache-experts (the KV slot request Metal keeps to decoder.MetalDefaultKVSlots, and an expert cache for a MoE that does not
// fit resident), which planFor's Metal line prices.
func fitLoadOptions(src fitSource, residentCtx int) decoder.Options {
	return decoder.Options{Quant: src.quant, ActQuantGroup: src.group, Backend: src.loadBackend, SidecarFor: src.sidecarFor, DirectLoad: true,
		ResidentContext: residentCtx, ResidentKVSlots: decoder.MetalDefaultKVSlots, ResidentKVSlotsDefault: true, ResidentWindowedKV: true,
		MoECacheExpertsDefault: true, NativeExperts: true, NativeExpertsDefault: true}
}

// planFor is the plan `fit` prints for one backend. On Metal it is decoder.Model.MetalLoadPlan's, the load a serve without
// --kv-sessions makes: the context an unpinned load takes and the KV of every slot the build keeps, and the reason says both.
func planFor(m *decoder.Model, backend string, free int64, req fit.PlanRequest) fit.Plan {
	if backend != "metal" {
		return m.Plan(backend, free, req)
	}
	l := m.MetalLoadPlan(free, req)
	p := l.Plan
	want := m.MetalKVSlotsWanted()
	if want > 1 && p.Placement != fit.PlacementDecline {
		p.Reason += fmt.Sprintf(" — a default load keeps %d of the %d KV slots it asks for (KV %s in all)", l.KVSlots, want,
			mem.GiB(p.KVBytes+l.Further))
	}
	switch {
	case req.CtxPinned:
	case p.Placement != fit.PlacementDecline && p.Ctx < l.Fit.Ctx: // the build halved the context before anything else gave
		p.Reason += fmt.Sprintf(" — an unpinned load takes %d positions (reduced to fit this machine's memory)", p.Ctx)
	case l.KVSlots < want: // the context is the floor, and MetalFitCtx's reason speaks of every slot asked
		p.Reason += fmt.Sprintf(" — an unpinned load takes %d positions (the default)", l.Fit.Ctx)
	default:
		p.Reason += fmt.Sprintf(" — an unpinned load takes %d positions (%s)", l.Fit.Ctx, l.Fit.Why)
	}
	return p
}

// selfMeasure is tasks/task-fit-to-hardware.md §5's "self-measure" option: after load, decode a fixed
// probe and print the rate as "measured on this machine" — the SAME model this Model was already
// planned against, loaded again on the backend actually chosen so the probe runs through the
// real decode path (not the plan's hypothetical byte arithmetic above). Prefers any admitted
// non-cpu backend over cpu (cpu is always eligible and always last in admitted, so it is only
// picked when nothing else was) — a user asking "how fast will it go" almost always means the
// GPU they compiled in, not the CPU fallback every build has.
// selfMeasureOptions builds the decoder.Options selfMeasure loads with so that the probe executes under the same placement,
// context, windowed-KV default, and KV precision that Plan just admitted (in particular MoECacheExperts when Plan chose
// PlacementExpertCached, so a large MoE checkpoint does not attempt an all-resident upload and OOM during -measure). On "cpu"
// the context is residentCtx, the -ctx pin (0 for none), as the load fit prices takes it: an unpinned cpu plan's Ctx can be the
// model's whole window, which pinned on this direct build is refused where the load would cap it.
func selfMeasureOptions(backend string, src fitSource, plan fit.Plan, residentCtx int, kvF16, kvI8 bool) decoder.Options {
	ctx := plan.Ctx
	if backend == "cpu" {
		ctx = residentCtx
	}
	opts := decoder.Options{
		Backend:              backend,
		Quant:                src.quant,
		ActQuantGroup:        src.group,
		DirectLoad:           true,
		ResidentWindowedKV:   true,
		ResidentContext:      ctx,
		MoECacheExperts:      plan.Placement == fit.PlacementExpertCached,
		NativeExperts:        true,
		NativeExpertsDefault: true,
	}
	if kvF16 {
		opts.KVPrecision = "f16"
	}
	if kvI8 {
		opts.KVQuant = "i8"
	}
	return opts
}

func selfMeasure(admitted []string, srcOf map[string]fitSource, planOf map[string]fit.Plan, residentCtx int, kvF16, kvI8 bool) {
	if len(admitted) == 0 {
		fmt.Println("\n(measure) no backend admitted this checkpoint — nothing to probe")
		return
	}
	backend := admitted[0]
	for _, b := range admitted {
		if b != "cpu" {
			backend = b
			break
		}
	}

	src := srcOf[backend] // what fit planned this backend on: the load's quant, and its sidecar when one is fresh
	pm, err := decoder.Load(src.path, selfMeasureOptions(backend, src, planOf[backend], residentCtx, kvF16, kvI8))
	if err != nil {
		fmt.Printf("\n(measure) %s: load failed, skipping probe: %v\n", backend, err)
		return
	}
	defer pm.Close()

	const probePrompt, probeDecode = 64, 32
	vocab := pm.Shape().Vocab
	prompt := make([]int, probePrompt)
	for i := range prompt {
		prompt[i] = (i*2654435761 + 1) % vocab // deterministic, in-range — a throughput probe, not a real prompt
	}

	// Time from the FIRST generated token, not from before Generate is called — the first
	// token's own latency includes the fixed one-time prompt prefill (probePrompt tokens), so
	// folding it into the rate would understate decode throughput. Every step after the first is
	// pure decode, so that's what the rate reports.
	t0 := time.Now()
	out, gen := pm.Generate(context.Background(), prompt, probeDecode, decoder.SamplingParams{Temperature: 0})
	n := 0
	var firstTokAt time.Time
	for range out {
		n++
		if n == 1 {
			firstTokAt = time.Now()
		}
	}
	now := time.Now()
	totalElapsed := now.Sub(t0)
	if gen.Err() != nil {
		fmt.Printf("\n(measure) %s: probe failed: %v\n", backend, gen.Err())
		return
	}
	if n < 2 {
		fmt.Printf("\n(measure) %-6s only %d/%d decode step(s) produced — not enough after the "+
			"first token to report a decode-only rate\n", backend, n, probeDecode)
		return
	}
	decodeSteps := n - 1
	decodeElapsed := now.Sub(firstTokAt)
	rate := float64(decodeSteps) / decodeElapsed.Seconds()
	fmt.Printf("\n(measure) %-6s %.1f tok/s over %d decode steps after the first token (excludes "+
		"the %d-token prompt prefill and the first decode step; total wall time for all %d steps "+
		"including that prefill: %s; measured on this machine, not projected)\n",
		backend, rate, decodeSteps, probePrompt, n, totalElapsed.Round(time.Millisecond))
}

// freeBytesFor is CompiledBackends' "cpu" special case (HostRAMAvailableBytes, which predates
// the RegisterMemoryProbe registry and lives directly on decoder) plus everything else via the
// registry backends register their own probe into (metal/backend.go, cuda/backend.go).
// hostFreeBeforeLoad is the CPU free-RAM probe captured BEFORE decoder.Load — see the
// comment at the call site. GPU backends are unaffected by a CPU-resident load, so they still
// query live.
func freeBytesFor(backend string, hostFreeBeforeLoad int64) (int64, bool) {
	if backend == "cpu" {
		if hostFreeBeforeLoad > 0 {
			return hostFreeBeforeLoad, true
		}
		return 0, false
	}
	return decoder.FreeBytesFor(backend)
}

func quantLabel(q string) string {
	if q == "" {
		return "f32"
	}
	return q
}

// ctxNote says where the header's context came from: the caller's -ctx, a pin, or fit's own default.
func ctxNote(pinned bool) string {
	if pinned {
		return " (pinned — refused rather than shrunk if it doesn't fit)"
	}
	return " (fit's default, not the model's window; -ctx N plans another)"
}

func self() string {
	if len(os.Args) > 0 && os.Args[0] != "" {
		return filepath.Base(os.Args[0])
	}
	return "goinfer-chat"
}

// sidecarIfFresh is the sidecar a load of path at quant on backend built, whichever head precision it used. fit has no
// --embed-int4 and cannot know the caller's, and the default differs by backend: since 2026-09-28 an int4 load keeps the
// embedding/LM-head table at int4 (its sidecar is <base>.int4.e4h.<target>.giw), except on Metal (loadflags). Looking
// only for the plain-head sidecar, as fit did, missed the one every default CPU, CUDA and WebGPU load writes, and fell
// back to a full direct load. The backend's default is tried first, then the other.
func sidecarIfFresh(path, quant, backend string) (string, bool) {
	def := quant == "int4" && backend != "metal"
	for _, e4 := range []bool{def, !def} {
		if p, ok := prequant.SidecarPathIfFresh(path, quant, backend, e4); ok {
			return p, true
		}
	}
	return "", false
}

// Args are the flags that choose what a fit line plans: -ctx (CtxPinned when given), -quant (ExplicitQuant when given), -kv-f16
// and -kv-i8.
type Args struct {
	Ctx                  int
	CtxPinned            bool
	Quant, ExplicitQuant string
	KVF16, KVI8, KVF32   bool
}

// CUDALine is fit's CUDA line: the plan it prints, and the KV slots the build keeps.
type CUDALine struct {
	Plan    fit.Plan
	KVSlots int
}

// pinnedCtx is the context a pins, 0 for none.
func pinnedCtx(a Args) int {
	if a.CtxPinned {
		return a.Ctx
	}
	return 0
}

// PlanCUDA is fit's CUDA line for path under a, as Run prints it (planCUDA on sourceFor's source).
func PlanCUDA(path string, a Args) (CUDALine, error) {
	src, err := sourceFor(path, a.Quant, a.ExplicitQuant, "cuda", pinnedCtx(a), false)
	if err != nil {
		return CUDALine{}, err
	}
	return planCUDA(src, a)
}

// serveKVSlots is the KV slot count a serve load asks a GPU resident for when --kv-sessions is not given.
func serveKVSlots() int {
	n, err := strconv.Atoi(config.Lookup("kv-sessions").DefaultFor(runtime.GOOS))
	if err != nil || n < 1 {
		return 1
	}
	return n
}

// planCUDA is the CUDA build's own plan of the load serve makes from src: the model opened on "cuda" so its KV precision resolves
// as that load's does (-kv-f16 and -kv-i8 are the load's --kv), serve's default KV slots, and the build's memory decisions over the
// free VRAM read now (decoder.PlanResidentLoad): the context, the slots kept, the KV pools as the device charges them and the
// margin. A build that would not go resident is a decline with its reason; the error is the load's.
func planCUDA(src fitSource, a Args) (CUDALine, error) {
	residentCtx := 0
	if a.CtxPinned {
		residentCtx = a.Ctx
	}
	opts := fitLoadOptions(src, residentCtx)
	opts.Backend, opts.ResidentKVSlots = "cuda", serveKVSlots()
	switch {
	case a.KVI8:
		opts.KVPrecision = "i8"
	case a.KVF16:
		opts.KVPrecision = "f16"
	case a.KVF32:
		opts.KVPrecision = "f32"
	}
	price, why, err := decoder.PlanResidentLoad(src.path, opts)
	if err != nil {
		return CUDALine{}, err
	}
	p := fit.Plan{Backend: "cuda"}
	rm := price.Memory
	switch {
	case why != "":
		p.Placement, p.Reason = fit.PlacementDecline, why
		return CUDALine{Plan: p}, nil
	case rm == nil:
		p.Placement, p.Ctx, p.Reason = fit.PlacementResident, price.Ctx, "goes resident; "+price.Unknown
		return CUDALine{Plan: p}, nil
	}
	p.Placement, p.Ctx, p.DenseBytes, p.AllocSlackBytes, p.KVBytes, p.ExtraBytes, p.FreeBytes =
		fit.PlacementResident, price.Ctx, rm.DenseBytes, rm.SlackBytes, rm.KVBytes, rm.ExtraBytes, rm.FreeBytes
	extra := ""
	if rm.ResidentExpertBytes > 0 {
		extra += fmt.Sprintf(" + routed experts %s", mem.GiB(rm.ResidentExpertBytes))
	}
	if rm.ExtraBytes > 0 {
		extra += fmt.Sprintf(" + companion %s", mem.GiB(rm.ExtraBytes))
	}
	p.Reason = fmt.Sprintf("dense %s + allocation rounding %s + KV %s (%d slot(s) x %d positions, %s, as the device "+
		"charges it)%s + margin %s fits %s free — the CUDA build's own plan", mem.GiB(rm.DenseBytes), mem.GiB(rm.SlackBytes),
		mem.GiB(rm.KVBytes), rm.KVSlots, price.Ctx, rm.KVPrecision, extra, mem.GiB(rm.MarginBytes), mem.GiB(rm.FreeBytes))
	if rm.ExpertCacheSlots > 0 {
		p.Placement = fit.PlacementExpertCached
		p.Reason += fmt.Sprintf("; the routed experts stay in host memory, %d a layer cached on the GPU", rm.ExpertCacheSlots)
		if rm.ExpertCacheWhy != "" {
			p.Reason += " (" + rm.ExpertCacheWhy + ")"
		}
	}
	if rm.KVSlots < rm.KVSlotsAsked {
		p.Reason += fmt.Sprintf("; keeps %d of the %d KV slots a serve load asks for (--kv-sessions)", rm.KVSlots, rm.KVSlotsAsked)
	}
	if rm.ConversationCtx > price.Ctx {
		p.Reason += fmt.Sprintf("; one conversation can use up to %d positions of the shared pool", rm.ConversationCtx)
	}
	if rm.Note != "" {
		p.Reason += "; " + rm.Note
	}
	return CUDALine{Plan: p, KVSlots: rm.KVSlots}, nil
}
