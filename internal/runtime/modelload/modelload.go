// Package modelload is the one path serve, chat and fit take from a --model value to a loaded
// decoder.Model and its tokenizer, so the apps cannot drift apart on it. The steps, in order:
// resolve a reference, pick the path to load (sidecar .giw or streaming transcode for a .gguf),
// load the tokenizer, load the model under the swap guard, retry once with streaming on a dense
// fit decline, and refuse an explicit --quant a prequant .giw cannot honour. A sidecar that has to be
// built is built only once the load's own checks have passed on the source's header, and under the
// swap guard too.
package modelload

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/fit"
	"github.com/townsendmerino/goinfer/internal/guard/swapguard"
	"github.com/townsendmerino/goinfer/internal/runtime/giw"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
	"github.com/townsendmerino/goinfer/pull"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// WithAmbientHFToken returns ctx carrying pull.HFToken("", "") when spec resolves through pull (an hf:/demo:
// reference or curated short name not present as a local path on disk), leaving local-path loads untouched.
func WithAmbientHFToken(ctx context.Context, spec string) (context.Context, error) {
	if spec == "" {
		return ctx, nil
	}
	if !pull.IsRef(spec) {
		if _, err := os.Stat(spec); err == nil {
			return ctx, nil
		}
		if _, isRec := pull.Recommended(spec); !isRec {
			return ctx, nil
		}
	}
	tok, err := pull.HFToken("", "")
	if err != nil {
		return nil, err
	}
	return pull.WithHFToken(ctx, tok), nil
}

// Resolve turns a --model value into a local path: an existing local file or directory is returned untouched first;
// otherwise an hf:/demo: reference or curated registry short name is fetched (or found in the cache) with progress on
// stderr, and anything else is returned untouched.
func Resolve(ctx context.Context, spec string) (string, error) {
	if !pull.IsRef(spec) {
		if spec != "" {
			if _, err := os.Stat(spec); err == nil {
				return spec, nil
			}
		}
		if _, isRec := pull.Recommended(spec); !isRec {
			return spec, nil
		}
	}
	path, err := pull.ResolveVerbose(ctx, spec)
	if err != nil {
		return "", fmt.Errorf("resolving %s: %w", spec, err)
	}
	return path, nil
}

// Tokenizer loads the tokenizer for a model path, by extension: a .giw carries it in its tok half, a.
// gguf in its own metadata, and anything else is an HF / SentencePiece directory.
func Tokenizer(path string) (*tokenizer.Tokenizer, error) {
	switch {
	case strings.HasSuffix(path, ".giw"):
		raw, err := giw.ReadTokFile(path)
		if err != nil {
			return nil, err
		}
		return TokenizerFromTok(raw)
	case strings.HasSuffix(path, ".gguf"):
		return tokenizer.LoadGGUF(path)
	default:
		return tokenizer.Load(path)
	}
}

// TokenizerFromTok parses a .giw bundle's tok half, which is GGUF metadata for a GGUF-sourced bundle
// and the raw tokenizer.json for a safetensors-sourced one. When neither parses, BOTH errors are
// reported: with only the JSON one, a corrupt GGUF-sourced bundle reads as "invalid JSON" and
// sends the reader to the wrong half of the file.
func TokenizerFromTok(raw []byte) (*tokenizer.Tokenizer, error) {
	tk, gerr := tokenizer.LoadGGUFBytes(raw)
	if gerr == nil {
		return tk, nil
	}
	tk, jerr := tokenizer.LoadJSONBytes(raw)
	if jerr != nil {
		return nil, fmt.Errorf("not a GGUF (%w) and not tokenizer.json (%w)", gerr, jerr)
	}
	return tk, nil
}

// Request is one model load. Opts is final except for StreamWeights, which Load may turn on (see
// Result.Opts).
type Request struct {
	Spec string          // the --model value: a path, or an hf:/demo: reference
	Opts decoder.Options // backend, quant, knobs, … as the app resolved them
	// DirectLoad is -direct-load / GOINFER_GGUF_DIRECT: load a .gguf straight into the heap instead of
	// through its sidecar .giw (prequant.DefaultToSidecar).
	DirectLoad bool
	// ExplicitQuant is the --quant the user actually typed ("" when it is the default): a prequant .giw
	// carries its own quant, so an explicit different one is refused rather than silently ignored (T1-7).
	ExplicitQuant string
	// GuardAdvice is appended to the swap guard's abort message: what the user can do instead.
	GuardAdvice string
	// startBuildGuard, when set, replaces swapguard.StartBuild: a test's own watch of the sidecar build.
	startBuildGuard func(src string, cancel func()) (wrapErr func(error) error, stop func())
}

// Result is a loaded model.
type Result struct {
	Source    string // the resolved source path (a reference already fetched); name and fingerprint derive from this
	LoadPath  string // what was actually loaded: Source, or its sidecar / streaming .giw
	Tokenizer *tokenizer.Tokenizer
	Model     *decoder.Model
	Opts      decoder.Options // as loaded — StreamWeights is true after the automatic streaming retry
	LoadTime  time.Duration   // the decoder.Load call that succeeded (not resolve, transcode or tokenizer)
}

// startLoadGuard is swapguard.StartLoad, as a variable so a test can hand Load an already-tripped guard
// and check the abort really reaches decoder.Load (a guard armed but never passed through would be
// silent in every other test).
var startLoadGuard = swapguard.StartLoad

// loadNoticeOut is where loadGuarded says a load is not covered by the tripwire; a variable so a test can read it.
var loadNoticeOut io.Writer = os.Stderr

// tokenizerFor and firstLoad are Load's first tokenizer read and its first load, variables so a test can reach its retry
// decision with a refusal of its own, without a checkpoint that carries a tokenizer.
var (
	tokenizerFor = Tokenizer
	firstLoad    = loadGuarded
	// giwWeightsQuant reads a bundle's weight quant, a variable so a test can name one no committed fixture holds.
	giwWeightsQuant = decoder.GIWWeightsQuant
)

// Load runs the whole path from a --model value to a loaded model. The caller owns Result.Model.
func Load(ctx context.Context, req Request) (*Result, error) {
	src, err := Resolve(ctx, req.Spec)
	if err != nil {
		return nil, err
	}
	if _, statErr := os.Stat(src); errors.Is(statErr, os.ErrNotExist) && pull.LooksLikeBareRef(req.Spec) {
		return nil, fmt.Errorf("load model (%s): %w (did you mean hf:%s?)", req.Spec, statErr, req.Spec)
	}
	opts := req.Opts
	// A merged LoRA needs a safetensors base (PEFT targets HF module names). A .gguf used to reach
	// decoder.Load's own refusal, but with the sidecar default it becomes a .giw first, and a .giw has
	// no base to merge into — the adapter was dropped without a word. Refuse before any transcode.
	if opts.LoRA != "" && (strings.HasSuffix(src, ".gguf") || strings.HasSuffix(src, ".giw")) {
		return nil, fmt.Errorf("--lora %s: a LoRA adapter is merged into a safetensors base at load, and %q is not one (a .gguf or .giw is already quantized) — pass the base model's safetensors directory, or use serve's --adapter", opts.LoRA, src)
	}
	// Before a sidecar is chosen: a .giw bakes its quant, so this cannot be fixed after the transcode.
	var msg string
	if opts.Quant, opts.ActQuantGroup, msg = activationSafeQuant(src, opts.Quant, opts.ActQuantGroup, req.ExplicitQuant, opts.Backend); msg != "" {
		logs.Warnf("%s", msg)
	}
	directLoad := req.DirectLoad
	if opts.Quant, directLoad, msg = nativeGGUFDefault(src, opts, req.ExplicitQuant, directLoad); msg != "" {
		logs.Infof("%s", msg)
	}
	opts.EmbedInt4, opts.EmbedInt4Default = decoder.EmbedInt4For(src, opts), false // the sidecar's cache key carries the head
	opts.NativeExperts, opts.NativeExpertsDefault = decoder.NativeExpertsFor(src, opts), false
	// ensureGIW is the sidecar .giw of src, built first where it is missing or stale: the load's checks run on the source's
	// header before the build writes anything, and the build runs under the swap tripwire, armed once the checks pass.
	ensureGIW := func() (string, error) {
		buildCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		startGuard := swapguard.StartBuild
		if req.startBuildGuard != nil {
			startGuard = req.startBuildGuard
		}
		wrapErr, stop := func(err error) error { return err }, func() {}
		built := false
		p, err := decoder.EnsureSidecarForLoad(buildCtx, src, opts.Backend, opts, func() {
			built = true
			wrapErr, stop = startGuard(src, cancel)
		})
		stop()
		if built && err == nil {
			if n := staleNotice(p); n != "" {
				logs.Infof("%s", n)
			}
		}
		return p, wrapErr(err)
	}

	// Weight streaming needs the read-only mmap only a .giw provides, so a .gguf is transcoded to a
	// sidecar once. Without streaming, a .gguf still resolves to its sidecar by default
	// (task-never-swap-2026-09.md) so resident weights are zero-copy mmap aliases rather than heap
	// copies. -embed-int4 bakes its int4 head into the sidecar too (streamCachePath's "e4h" cache
	// key keeps it distinct from a plain-head sidecar of the same source and quant) — it no longer
	// forces a direct load.
	loadPath := src
	route, err := routeFor(src, opts, directLoad)
	if err != nil {
		return nil, err
	}
	switch route {
	case routeStreamSidecar, routeSidecar:
		if loadPath, err = ensureGIW(); err != nil {
			if refused, ok := errors.AsType[*sidecar.Refusal](err); ok {
				return nil, fmt.Errorf("load model (%s): %w", src, refused.Err)
			}
			if errors.Is(err, decoder.ErrLoadAborted) {
				return nil, err
			}
			return nil, sidecarBuildError(route, src, err)
		}
	case routeDirSidecar:
		p, gerr := ensureGIW()
		refused, isRefusal := errors.AsType[*sidecar.Refusal](gerr)
		switch {
		case gerr == nil:
			loadPath = p
		case isRefusal:
			return nil, fmt.Errorf("load model (%s): %w", src, refused.Err) // the load's own refusal: the direct load would hold more
		case errors.Is(gerr, decoder.ErrLoadAborted):
			return nil, gerr // the direct load holds more than the build did
		case ctx.Err() != nil:
			return nil, gerr // the load was interrupted, not the build refused
		default:
			logs.Warnf("note: loading %s directly: its sidecar .giw could not be built (%v)", src, gerr)
		}
	default:
		if opts.StreamWeights && isDir(src) {
			logs.Warnf("note: -stream-weights requires a .giw sidecar; loading %q directly without weight paging", src)
		}
	}

	// A directory's tokenizer stays the directory's: a sidecar's tok half is its tokenizer.json alone, and
	// tokenizer_config.json (the chat template, the BOS/EOS flags) is beside it, not in it.
	tokPath := loadPath
	if src != loadPath && isDir(src) {
		tokPath = src
	}
	tk, err := tokenizerFor(tokPath)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer (%s): %w", loadPath, err)
	}
	t0 := time.Now()
	model, err := firstLoad(loadPath, opts, req.GuardAdvice)
	if err != nil {
		// One automatic retry with weight streaming for a plain .gguf that does not fit resident RAM
		// (tasks/task-fit-to-hardware.md's CPU placement piece) — unless the model is MoE or an
		// own-forward family (FitDeclineError.DenseStreamable: CPU expert paging is a measured
		// failure), streaming was already on, or --fit=off asked for today's refusal instead.
		if opts.StreamWeights || opts.DisableFit || !strings.HasSuffix(src, ".gguf") {
			return nil, fmt.Errorf("load model (%s): %w", loadPath, err)
		}
		if fde, ok := errors.AsType[*fit.FitDeclineError](err); !ok || !fde.DenseStreamable {
			return nil, fmt.Errorf("load model (%s): %w", loadPath, err)
		}
		logs.Warnf("note: %q does not fit resident RAM; automatically retrying with weight streaming (pass --fit=off to keep today's refusal instead)", src)
		declineErr := err
		opts.StreamWeights = true
		if loadPath, err = ensureGIW(); err != nil {
			return nil, fmt.Errorf("load model (%s): %w (auto weight-streaming retry also failed: %w)", src, declineErr, err)
		}
		if tk, err = Tokenizer(loadPath); err != nil {
			return nil, fmt.Errorf("load tokenizer (%s): %w", loadPath, err)
		}
		t0 = time.Now()
		if model, err = decoder.Load(loadPath, opts); err != nil { // loadPath is a .giw: no route to choose
			return nil, fmt.Errorf("load model (%s): %w (auto weight-streaming retry also failed after transcode: %v)", src, declineErr, err)
		}
	}
	loadTime := time.Since(t0)
	if err := ctx.Err(); err != nil { // decoder.Load takes no context: an interrupt during it ends the load here
		model.Close()
		return nil, fmt.Errorf("load model (%s): %w", src, err)
	}
	if err := model.CheckGiwQuantMatch(req.ExplicitQuant); err != nil {
		model.Close()
		return nil, fmt.Errorf("--model %q: %w", req.Spec, err)
	}
	return &Result{Source: src, LoadPath: loadPath, Tokenizer: tk, Model: model, Opts: opts, LoadTime: loadTime}, nil
}

// sourceRoute is how Load opens a source: directly, or through its sidecar .giw.
type sourceRoute int

const (
	routeDirect        sourceRoute = iota
	routeStreamSidecar             // -stream-weights on a .gguf: the sidecar is required
	routeSidecar                   // a .gguf's default sidecar: a failed build is the load's error
	routeDirSidecar                // a safetensors directory's sidecar: a failed build falls back to the direct load, a refused one does not
)

// sidecarBuildError is Load's error when the sidecar .giw a route needs cannot be built, with the way out that works on
// that route: -direct-load skips the default sidecar, but -stream-weights pages from the sidecar and ignores -direct-load,
// so there the way out is to drop -stream-weights as well.
func sidecarBuildError(route sourceRoute, src string, err error) error {
	if route == routeStreamSidecar {
		return fmt.Errorf("stream-weights cache (%s): %w — -stream-weights always reads weights from this sidecar, so -direct-load does not help here; "+
			"to load the .gguf with no sidecar, drop -stream-weights and pass -direct-load (the whole model is then read into memory, so it must fit)", src, err)
	}
	return fmt.Errorf("sidecar cache (%s): %w — pass -direct-load (or GOINFER_GGUF_DIRECT=1) to load this .gguf straight into the heap instead", src, err)
}

// routeFor is the one place Load and Plan choose how a source is opened. A q4k .gguf takes its sidecar like any other
// (its Q4_K tensors are the .giw's kind 8). -stream-weights is refused at a quant weight paging cannot read (mem.QuantPages),
// where it would bound nothing. A directory's sidecar keeps its
// weights as mmap aliases rather than a heap copy, which on Metal's unified memory is the difference between the weights
// counted once and counted twice.
func routeFor(src string, opts decoder.Options, directLoad bool) (sourceRoute, error) {
	gguf := strings.HasSuffix(src, ".gguf")
	if opts.StreamWeights && strings.HasSuffix(src, ".giw") {
		if q, err := giwWeightsQuant(src); err == nil && !mem.QuantPages(q) { // an unreadable bundle: the load names that
			return routeDirect, fmt.Errorf("%s holds %s weights, and weight paging reads only int8 and int4 weights; drop -stream-weights", src, q)
		}
	}
	switch {
	case opts.NativeDense: // Load refuses a source or an option it cannot go with, weight streaming included
		return routeDirect, nil
	case (gguf || isDir(src)) && opts.StreamWeights && !mem.QuantPages(cmp.Or(opts.Quant, "f32")):
		return routeDirect, fmt.Errorf("--quant %s cannot stream weights (weight paging reads only int8 and int4 weights); drop -stream-weights", cmp.Or(opts.Quant, "f32"))
	case opts.StreamWeights:
		if gguf {
			return routeStreamSidecar, nil
		}
		if dirCanSidecar(src, opts) {
			return routeDirSidecar, nil
		}
		return routeDirect, nil
	case opts.NativeExperts:
		return routeDirect, nil
	case gguf && ggufNeedsDirectLoad(src):
		return routeDirect, nil
	case gguf && prequant.DefaultToSidecar(directLoad):
		return routeSidecar, nil
	case decoder.DirSidecarApplies(src, opts) && prequant.DefaultToSidecar(directLoad):
		return routeDirSidecar, nil
	}
	return routeDirect, nil
}

func ggufNeedsDirectLoad(src string) bool {
	g, err := decoder.OpenGGUFMmap(src)
	if err != nil {
		return false
	}
	defer g.Close()
	arch, _ := g.Str("general.architecture")
	dims, ok := g.Dims("per_layer_token_embd.weight")
	return ok && fit.Qwen4GGUFNgramPaged(arch, "per_layer_token_embd.weight", dims)
}

// nativeGGUFDefault is the default load of a .gguf whose layers hold Q4_K tensors on CUDA: the file itself at --quant q4k,
// with no sidecar .giw, instead of an int4 sidecar built first (docs/measurements/gap-cuda-gguf-vs-giw-2026-12-18). Metal
// does the same only where the default quant already is q4k (activationSafeQuant); at int4 it keeps the sidecar, because q4k
// decodes and reads prompts slower there (docs/measurements/gap-metal-gguf-vs-giw-2026-12-17). An explicit --quant, weight
// streaming, --native-dense, --native-experts and the CPU keep their own route. So does a model CUDA cannot run resident at q4k
// (q4kSourceDecline: MoE, Gemma 4 and others), which would decode on the CPU. Where the fit guard would refuse the
// direct load and not the sidecar's, the load keeps its sidecar (sidecarFitsInstead). It returns the quant and -direct-load the
// load should use, and a note saying which of the two it chose.
func nativeGGUFDefault(src string, opts decoder.Options, explicitQuant string, directLoad bool) (string, bool, string) {
	switch {
	case directLoad, explicitQuant != "", !strings.HasSuffix(src, ".gguf"),
		opts.Backend != "metal" && opts.Backend != "cuda",
		opts.Quant != "int4" && opts.Quant != "q4k",
		opts.Backend == "metal" && opts.Quant != "q4k",
		opts.StreamWeights, opts.NativeDense:
		return opts.Quant, directLoad, ""
	}
	if decoder.NativeExpertsFor(src, opts) || !ggufHasQ4K(src) { // NativeExperts is still the flag's default here
		return opts.Quant, directLoad, ""
	}
	if opts.Quant != "q4k" { // where q4k already is the default, int4 would break the family (activationSafeQuant)
		if why := q4kSourceDecline(src, opts.Backend); why != "" {
			return opts.Quant, directLoad, fmt.Sprintf("note: loading %s at --quant %s: %s cannot run this model on the GPU at --quant q4k (%s)",
				filepath.Base(src), opts.Quant, opts.Backend, why)
		}
	}
	if sidecarFitsInstead(src, opts) {
		return opts.Quant, directLoad, fmt.Sprintf("note: loading %s through its --quant %s sidecar .giw: loading the file directly at --quant q4k needs more memory than is available now, and the sidecar's weights are mapped from disk",
			filepath.Base(src), opts.Quant)
	}
	return "q4k", true, fmt.Sprintf("note: loading %s directly at --quant q4k (its Q4_K tensors as stored, no sidecar .giw); --quant int4 builds and loads the int4 sidecar instead", filepath.Base(src))
}

// sidecarFitsInstead reports whether the direct q4k load of the .gguf at src would be refused for memory now while the
// sidecar load under opts passes the checks it makes before the sidecar is written (decoder.PreflightSidecarLoad, which a
// build repeats). A direct load holds int8 copies of the tensors that are not Q4_K, beside the file they are read from; a
// sidecar's weights are evictable file pages. Anything that cannot be priced leaves the direct load.
func sidecarFitsInstead(src string, opts decoder.Options) bool {
	// Resolved as Load resolves them for the route it then takes; unresolved, NativeExperts alone makes the route direct.
	opts.EmbedInt4, opts.EmbedInt4Default = decoder.EmbedInt4For(src, opts), false
	opts.NativeExperts, opts.NativeExpertsDefault = decoder.NativeExpertsFor(src, opts), false
	if route, err := routeFor(src, opts, false); err != nil || route != routeSidecar {
		return false
	}
	direct := opts
	direct.Quant, direct.DirectLoad = "q4k", true
	if a, err := decoder.FitQuery(src, direct); err != nil || a.Fits {
		return false
	}
	pre := decoder.PreflightSidecarLoad(src, opts)
	return pre.HeaderErr == nil && pre.Refusal == nil
}

// ggufHasQ4K reports whether a layer tensor of the .gguf at src is stored as Q4_K.
func ggufHasQ4K(src string) bool {
	g, err := decoder.OpenGGUFMmap(src)
	if err != nil {
		return false
	}
	defer g.Close()
	for _, name := range g.Names() {
		if !strings.HasPrefix(name, "blk.") {
			continue
		}
		if _, _, ok, err := g.Q4KRaw(name); err == nil && ok {
			return true
		}
	}
	return false
}

// Planned is the file a Load of a Request would open and the options it would open it with, resolved without fetching a
// reference or building a .giw (Plan).
type Planned struct {
	Source   string          // the resolved source path
	LoadPath string          // what Load would open: Source, or its sidecar .giw
	Opts     decoder.Options // as Load would pass them to decoder.Load (the quant after activationSafeQuant)
	// Unknown is set when only a step Plan does not take could tell what Load opens: a reference to fetch, or a sidecar .giw
	// that Load builds first. Build names that sidecar.
	Unknown string
	Build   string
	Notes   []string // what Load would print about the choice (activationSafeQuant's note)
	// RetryStreams is whether Load, refused by the fit guard with a dense-streamable decline, retries with weight
	// streaming (a .giw build) instead of returning the refusal.
	RetryStreams bool
}

// Plan resolves req as Load does, step for step, but takes neither the network nor a transcode: a reference that is not
// a path, or a sidecar that does not exist yet, is reported in Unknown. An error is one Load returns before it opens
// anything.
func Plan(req Request) (Planned, error) {
	p := Planned{Source: req.Spec, LoadPath: req.Spec, Opts: req.Opts}
	if pull.IsRef(req.Spec) {
		p.Unknown = "the model is a reference (hf:/demo:), which the load resolves over the network: ask with its local path"
		return p, nil
	}
	if req.Spec != "" {
		if _, err := os.Stat(req.Spec); errors.Is(err, os.ErrNotExist) {
			if _, ok := pull.Recommended(req.Spec); ok {
				if local, lerr := pull.Local(context.Background(), req.Spec); lerr == nil {
					p.Source, p.LoadPath = local, local
				} else {
					p.Unknown = "the model is a registry short name not yet in the cache, which the load resolves over the network: ask with its local path"
					return p, nil
				}
			} else if pull.LooksLikeBareRef(req.Spec) {
				return p, fmt.Errorf("--model %q does not exist on disk (did you mean hf:%s?)", req.Spec, req.Spec)
			}
		}
	}
	src, opts := p.Source, req.Opts
	if opts.LoRA != "" && (strings.HasSuffix(src, ".gguf") || strings.HasSuffix(src, ".giw")) {
		return p, fmt.Errorf("--lora %s: a LoRA adapter is merged into a safetensors base at load, and %q is not one", opts.LoRA, src)
	}
	var msg string
	if opts.Quant, opts.ActQuantGroup, msg = activationSafeQuant(src, opts.Quant, opts.ActQuantGroup, req.ExplicitQuant, opts.Backend); msg != "" {
		p.Notes = append(p.Notes, msg)
	}
	directLoad := req.DirectLoad
	if opts.Quant, directLoad, msg = nativeGGUFDefault(src, opts, req.ExplicitQuant, directLoad); msg != "" {
		p.Notes = append(p.Notes, msg)
	}
	opts.EmbedInt4, opts.EmbedInt4Default = decoder.EmbedInt4For(src, opts), false
	opts.NativeExperts, opts.NativeExpertsDefault = decoder.NativeExpertsFor(src, opts), false
	p.Opts = opts
	route, err := routeFor(src, opts, directLoad)
	if err != nil {
		return p, err
	}
	if route != routeDirect {
		// Not SidecarPathIfFresh: its freshness check loads the bundle. A sidecar whose header is current but which does
		// not load is the load's to find; it then rebuilds it.
		switch path, state := prequant.SidecarPathIfCurrent(src, opts.Quant, opts.Backend, opts.EmbedInt4); state {
		case prequant.SidecarCurrent:
			p.LoadPath = path
		case prequant.SidecarLegacy:
			p.Unknown = "only a legacy-named sidecar exists: the load adopts it as " + path + " if it loads, or builds that"
		default:
			p.Build = path
			p.Unknown = ".giw not built: the load first builds " + path + " (a one-time transcode, minutes); its fit is the .giw's"
		}
	}
	p.RetryStreams = p.LoadPath == src && strings.HasSuffix(src, ".gguf") && !opts.StreamWeights && !opts.DisableFit
	return p, nil
}

func isDir(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.IsDir()
}

// dirCanSidecar reports whether src is a safetensors directory whose weights can be written to a .giw sidecar under
// opts, ignoring opts.StreamWeights so Load can build or open the directory's .giw sidecar and page weights from it.
func dirCanSidecar(src string, opts decoder.Options) bool {
	noStream := opts
	noStream.StreamWeights = false
	return decoder.DirSidecarApplies(src, noStream)
}

// activationSafeQuant is the precision and activation group a load should use for src. For a family
// that per-vector int8 activations break (decoder.ActivationQuantHazard: Phi-3, and Phi-4, which shares its type), the default becomes:
//   - q4k for a .gguf on the CPU, CUDA or Metal backend: the file's Q4_K tensors exact, the rest int8,
//     per-32, which decodes faster than the int8int8 default on CPU and CUDA, and on CUDA fits the
//     default context resident where int8int8 does not. On Metal it runs resident on the q4k lane, which quantizes no
//     activation (the Metal q4k default: docs/measurements/peer-vetted-2026-10-07-macbook.md, "M1 on main after #775: read");
//   - int8int8 with per-32 activation scales anywhere else (WebGPU: no Q4_K kernel), which WebGPU's
//     decode runner implements.
//
// A family whose weights have one precision (fixedWeightPrecision: BitNet) loads at it in place of any default; an
// explicit quant is left for the loader to refuse.
//
// An explicit int8int8 gets per-32 too. An explicit int4/int4mix is honoured with a warning, because
// per-32 does not clear int4's weight error. msg is "" when nothing applies.
func activationSafeQuant(src, quant string, group int, explicitQuant, backend string) (string, int, string) {
	modelType := decoder.PeekModelType(src)
	if why := fixedWeightPrecision(modelType); why != "" && explicitQuant == "" && quant != "" && quant != "f32" {
		return "", group, fmt.Sprintf("note: loading at the checkpoint's own precision instead of the default %s: %s.", quant, why)
	}
	why := decoder.ActivationQuantHazard(modelType)
	if why == "" || !decoder.QuantizesActivations(quant) || group == 32 && quant == "int8int8" || quant == "q4k" {
		// q4k is per-32 throughout by construction (decoder.modelFromOptions stamps it).
		return quant, group, ""
	}
	switch {
	case explicitQuant == "" && strings.HasSuffix(src, ".gguf") && (backend == "" || backend == "cpu" || backend == "cuda" || backend == "metal"):
		acts := "per-32 activations"
		if backend == "metal" {
			acts = "no activation quantized on Metal"
		}
		return "q4k", 0, fmt.Sprintf("note: loading at --quant q4k (the file's Q4_K tensors kept exact, the rest int8, %s) instead of the default %s: %s.", acts, quant, why)
	case explicitQuant == "":
		return "int8int8", 32, fmt.Sprintf("note: loading at --quant int8int8 with per-32 activation scales instead of the default %s: %s.", quant, why)
	case quant == "int8int8":
		return quant, 32, fmt.Sprintf("note: using per-32 activation scales for --quant int8int8: %s.", why)
	}
	return quant, group, fmt.Sprintf("warning: --quant %s quantizes activations to int8, and %s; expect degraded output (--quant int8int8 runs it with per-32 activation scales).", quant, why)
}

// fixedWeightPrecision names why a family's checkpoint loads at its own precision only, or "". The loader refuses any weight
// quant for it, so a caller whose quant is a default rather than a request passes none.
func fixedWeightPrecision(modelType string) string {
	if modelType == "bitnet" {
		return "BitNet's weights are ternary with int8 inputs and have no other precision"
	}
	return ""
}

// loadGuarded is decoder.Load under the load-time swap tripwire (internal/guard/swapguard).
// A .giw load, streamed or not, and a .gguf direct build observe Options.LoadAbort (the .giw loader's CRC pass and layer walk, the
// GGUF build's layer loop, and the resident build through Model.LoadAbort), so they arm the watch; an HF directory or a streamed
// .gguf arms nothing, and says so, so an operator can tell a guarded, quiet load from an unguarded one.
func loadGuarded(path string, opts decoder.Options, advice string) (*decoder.Model, error) {
	loadOpts := opts
	loadOpts.DirectLoad = true // the route is chosen (routeFor): path is what it opens
	wrapLoadErr := func(err error) error { return err }
	stopLoadGuard := func() {}
	if strings.HasSuffix(path, ".giw") || (!opts.StreamWeights && strings.HasSuffix(path, ".gguf")) {
		loadOpts.LoadAbort, wrapLoadErr, stopLoadGuard = startLoadGuard(path, opts, advice)
	} else {
		fmt.Fprintf(loadNoticeOut, "swap guard (load): not armed for %s — the tripwire watches a .giw load and a direct .gguf build, "+
			"and this load is neither, so a swap-growing load is not stopped here\n", path)
	}
	model, err := decoder.Load(path, loadOpts)
	stopLoadGuard() // done with this attempt either way — never left running through a retry
	return model, wrapLoadErr(err)
}
