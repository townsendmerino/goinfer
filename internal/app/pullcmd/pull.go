// Package pullcmd is the `pull` subcommand shared by the goinfer binaries.
//
// It lives outside both chatapp and serveapp so `goinfer-chat pull` and `goinfer-serve pull`
// are one implementation with two dispatchers, rather than the same flags and error messages
// maintained twice. the pull package stays the library underneath; this is only the CLI.
package pullcmd

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/pull"
)

// pullUsage is printed for `pull -h` and on a malformed reference.
const pullUsage = `%[1]s pull — fetch a checkpoint from HuggingFace (a GGUF file, or a safetensors checkpoint)

  pull <owner/repo>              list the .gguf files in a repo (or, with none, its safetensors checkpoint)
  pull <owner/repo>:<quant>      fetch that quant       (e.g. :q4_k_m — case-insensitive)
  pull <owner/repo>:<file.gguf>  fetch that exact file
  pull <owner/repo>:safetensors  fetch the repo's safetensors checkpoint: config, tokenizer and every weight shard,
                                 as a directory --model loads (nothing lands until the whole set has verified)
  pull <ref> -embed [os/arch...] fetch, then bake the model INTO a single static binary
  pull demo:<tier>               fetch a model goinfer itself vets and pins (see below)

Examples:
  %[1]s pull Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF
  %[1]s pull Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m
  %[1]s pull Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m -embed darwin/arm64 linux/amd64
  %[1]s pull demo:1.5b

demo: refs are shorthand for an exact repo and filename that this build PINS a digest for —
the same models the goinfer-chat-0.5b/-1.5b releases ship — so an upstream re-upload is
refused rather than silently substituted. Everything else is an explicit owner/repo, which
is the real interface; this is not a name registry.

The download is verified against the sha256 HuggingFace declares for the file before the
transfer starts, and lands in the user cache dir unless -o says otherwise:
%[2]s
Point --model at
the result; a plain .gguf is transcoded to a sidecar .giw cache automatically on first use,
so there is no separate conversion step to run. Before the transfer, pull reads the file's header
and says how large that sidecar will be, and warns when the disk will not hold it beside the download.

Anonymous only. A gated repo is detected up front and named, rather than failing after a
multi-gigabyte transfer — a community GGUF re-upload of the same model is usually ungated.
`

// resolveRunRef turns the CLI's positional ref argument into a pull.Ref, exactly as far as
// pull.Resolve (the --model path) goes before it needs a cache directory — pulled out as its
// own function so both paths take every ref form through one parser, and so this table is
// unit-testable without the network calls the rest of Run makes.
//
// A SHORT NAME RESOLVES FIRST. `pull qwen2.5-coder-0.5b` works without the user knowing that a
// GGUF conversion exists, who published it, or which quantization to ask for — the three things
// `owner/repo:quant` requires you to already know, and exactly what a first-time user does not.
// The registry derives from docs/capability-matrix.json, so a name here is backed by a family
// with a parity row (pull/registry.go). Lookup, not a second download route: it rewrites the
// name into the same repo:file reference ParseRef already takes, so verification and resume
// are unchanged.
//
// --model also accepts "hf:owner/repo[:quant|:file.gguf]" (pull.Resolve strips the prefix
// before ParseRef); pull didn't, so a ref copied from --model failed here with a validRepo
// error naming "hf" as the owner. TrimPrefix is a no-op on a ref that never had the prefix, so
// this is safe for every other form (a bare owner/repo, or a demo: tier, which ParseRef parses
// itself).
func resolveRunRef(refArg string) (ref pull.Ref, resolvedArg string, note string, err error) {
	if c, ok := pull.Recommended(refArg); ok {
		// pull.RecommendedRef builds the Ref from the checkpoint, not by round-tripping through ParseRef(c.Ref()), so the
		// registry's SHA256 and size ride along as Pin and Bytes: an upstream re-upload is refused, not verified against
		// whatever HF's API reports that day. A directory entry takes the same plan-and-verify path as
		// owner/repo:safetensors, refused before any weight byte moves if the repo no longer matches its tree digest.
		ref, _ := pull.RecommendedRef(refArg)
		download := ""
		if c.IsDirectory() {
			download = " download"
		}
		note = fmt.Sprintf("%s → %s (%s, %.2f GB%s) — %s\n", refArg, c.Ref(), c.Quant, float64(c.Bytes)/1e9, download, c.GoodFor)
		return ref, c.Ref(), note, nil
	}
	refArg = strings.TrimPrefix(refArg, "hf:")
	ref, err = pull.ParseRef(refArg)
	return ref, refArg, note, err
}

// Run executes `pull`. args excludes the program name and the "pull" word. Returns an exit code.
func Run(args []string) int { return runWithContext(context.Background(), args) }

func runWithContext(baseCtx context.Context, args []string) int {
	fs := flag.NewFlagSet("pull", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintf(os.Stderr, pullUsage, self(), pull.CacheHelp()); fs.PrintDefaults() }
	outDir := fs.String("o", "", "directory to download into (default: <user cache>/goinfer/models/<owner>/<repo>)")
	embed := fs.Bool("embed", false, "after fetching, bake the model into a single static binary per target (default: the host). Requires a goinfer source checkout and a Go toolchain — it drives demo/chat/build-embed.sh, the same pipeline the released goinfer-chat-0.5b/1.5b binaries are built with")
	embedGGUF := fs.Bool("embed-gguf", false, "with -embed: bake the raw GGUF and quantize at launch (smaller binary, slower start, full-size weight heap) instead of the default prequant bundle (~5x faster cold start, ~10x less heap)")
	hfTokenFlag := fs.String("hf-token", "", "HuggingFace access token for a gated or private repo, sent only to https://huggingface.co (never to the download CDN). Default: $HF_TOKEN, $HUGGING_FACE_HUB_TOKEN, then the token file huggingface-cli login writes (~/.cache/huggingface/token)")
	hfTokenFile := fs.String("hf-token-file", "", "read the HuggingFace access token from this file instead of --hf-token (keeps it out of the shell history and the process list)")
	embedName := fs.String("name", "", "with -embed: output basename, producing <name>-<os>-<arch> (default: derived from the repo name)")
	// Go's flag package stops parsing at the first non-flag argument, so a bare
	// fs.Parse(args) silently treats `pull <ref> -embed` — the form the usage text above
	// documents, and the one anyone would type — as a ref plus a positional "-embed",
	// then prints usage. Lift a leading ref out first so BOTH orders work.
	var refArg string
	rest := args
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		refArg, rest = args[0], args[1:]
	}
	if err := fs.Parse(rest); err != nil {
		return 2
	}
	targets := fs.Args()
	if refArg == "" {
		if fs.NArg() < 1 {
			fs.Usage()
			return 2
		}
		refArg, targets = fs.Arg(0), fs.Args()[1:]
	}
	// Trailing args are os/arch targets, and only -embed consumes them.
	if len(targets) > 0 && !*embed {
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: unexpected argument %q (os/arch targets are only meaningful with -embed)\n", targets[0])
		return 2
	}

	ref, refArg, note, err := resolveRunRef(refArg)
	if note != "" {
		fmt.Fprint(os.Stderr, note)
	}
	if err != nil {
		// A name that is nearly a registry entry is far likelier to be a typo than a repo path, so
		// say what is on offer rather than only what was wrong.
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		if !strings.Contains(refArg, "/") {
			fmt.Fprintf(os.Stderr, "\nknown model names (goinfer-chat models for details):\n  %s\n",
				strings.Join(pull.RecommendedNames(), "\n  "))
		}
		return 2
	}

	// Ctrl-C cancels the transfer via ctx. Download deliberately KEEPS the partial .part file
	// on this path — pull/pull.go
	// only removes it on a digest mismatch (known-bad bytes); an interrupted-but-otherwise-good
	// partial is exactly what a re-run resumes from.
	ctx, stop := signal.NotifyContext(baseCtx, os.Interrupt)
	defer stop()
	token, err := pull.HFToken(*hfTokenFlag, *hfTokenFile)
	if err != nil {
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		return 2
	}
	ctx = pull.WithHFToken(ctx, token)

	if err := pull.CheckAccess(ctx, ref.Repo); err != nil {
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		return 1
	}
	if ref.Checkpoint {
		if *embed {
			fmt.Fprintln(os.Stderr, "goinfer-chat pull: -embed bakes one GGUF file; a safetensors checkpoint is a directory (pull a :<quant> of a GGUF repo to embed)")
			return 2
		}
		return pullCheckpoint(ctx, ref, *outDir)
	}
	files, err := pull.List(ctx, ref.Repo)
	if err != nil {
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		return 1
	}

	// No selector ⇒ this is a listing request, not a failed fetch. Printing to stdout and
	// exiting 0 makes `pull <repo>` a usable discovery step rather than an error to decode.
	if ref.File == "" && ref.Quant == "" && len(files) == 0 {
		// No GGUF at all: the repo may be a safetensors checkpoint, so list that plan instead of "0 GGUF files".
		p, perr := pull.PlanCheckpointFor(ctx, ref.Repo, pull.AnyLoads)
		if perr != nil {
			fmt.Printf("%s has no .gguf files, and no safetensors checkpoint this build can load: %v\n", ref.Repo, perr)
			return 0
		}
		printPlan(p)
		fmt.Printf("\nfetch it with:  %s pull %s:%s\n", self(), ref.Repo, pull.CheckpointSelector)
		return 0
	}
	if ref.File == "" && ref.Quant == "" {
		rows := pull.Collapse(files)
		fmt.Printf("%s — %d GGUF file(s):\n", ref.Repo, len(rows))
		for _, r := range rows {
			fmt.Print(listingLine(r))
		}
		fmt.Printf("\nfetch one with:  %s pull %s:<quant>\n", self(), ref.Repo)
		return 0
	}

	set, err := pull.SelectSet(files, ref)
	if err != nil {
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		return 1
	}
	if len(set) > 1 && *embed {
		fmt.Fprintln(os.Stderr, "goinfer-chat pull: -embed takes a single-file GGUF; this quant is a split set")
		return 1
	}
	f := set[0]

	dir := *outDir
	if dir == "" {
		if dir, err = pull.CacheDir(ref.Repo); err != nil {
			fmt.Fprintf(os.Stderr, "goinfer-chat pull: locating cache dir: %v\n", err)
			return 1
		}
	}

	if len(set) > 1 {
		fmt.Printf("%s\n  %s  (split: %d shards, %s)\n  -> %s\n", ref.Repo, f.Path, len(set), pull.HumanBytes(pull.SetBytes(set)), dir)
	} else {
		fmt.Printf("%s\n  %s  (%s)\n  sha256 %s\n  -> %s\n",
			ref.Repo, f.Path, pull.HumanBytes(f.Size), shortSHA(f.SHA256), dir)
	}
	if n := pull.MMProjNote(f.Path); n != "" {
		fmt.Fprintln(os.Stderr, n)
	}
	if !*embed {
		fmt.Fprint(os.Stderr, sidecarNote(ctx, ref.Repo, set, dir))
	}

	start := time.Now()
	// A terminal gets a single carriage-return-updated line; a pipe or log file gets
	// newline-terminated lines at a slower cadence. Emitting \r into a non-TTY smears the
	// whole transfer onto one unreadable line, which is exactly the case where someone is
	// reading the output later to work out whether it stalled.
	tty := isTerminal(os.Stderr)
	interval := 5 * time.Second
	if tty {
		interval = time.Second
	}
	var lastPrint time.Time
	path, err := pull.DownloadSet(ctx, ref.Repo, set, dir, func(done, total int64) {
		el := time.Since(start).Seconds()
		if el <= 0 || (!tty && time.Since(lastPrint) < interval) {
			return
		}
		lastPrint = time.Now()
		rate := float64(done) / el
		line := fmt.Sprintf("  %s / %s  %s/s", pull.HumanBytes(done), pull.HumanBytes(total), pull.HumanBytes(int64(rate)))
		// ETA only once there is enough of a sample to mean anything, and only when the
		// total is known — a confidently wrong estimate is worse than none, because it
		// gets planned around.
		if total > 0 && done > 0 && el > 3 {
			eta := time.Duration(float64(total-done)/rate) * time.Second
			line += fmt.Sprintf("  eta %s", eta.Round(time.Second))
		}
		if tty {
			fmt.Fprintf(os.Stderr, "\r%-72s", line)
		} else {
			fmt.Fprintln(os.Stderr, line)
		}
	})
	if tty {
		fmt.Fprintln(os.Stderr)
	}
	if err != nil {
		if ctx.Err() != nil {
			fmt.Fprintln(os.Stderr, "goinfer-chat pull: cancelled (the files already verified are kept; re-run to resume)")
			return 130
		}
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		return 1
	}

	verified := "sha256 verified"
	if len(set) > 1 {
		verified = fmt.Sprintf("sha256 verified, all %d shards", len(set))
		for _, s := range set {
			if s.SHA256 == "" {
				verified = "a shard has no sha256 published by HuggingFace — NOT all verified"
			}
		}
	} else if f.SHA256 == "" {
		// Small non-LFS files carry no oid. Say so rather than implying a check happened.
		verified = "no sha256 published by HuggingFace for this file — NOT verified"
	}
	fmt.Printf("done in %s — %s\n%s\n", time.Since(start).Round(time.Second), verified, path)
	if !*embed {
		fmt.Print(modelHint(path))
		return 0
	}
	return runEmbed(path, ref, *embedName, *embedGGUF, targets)
}

// printPlan prints a safetensors checkpoint plan: the family it loads as, every file, and the size note (before any
// transfer, the doc's rule 4).
func printPlan(p pull.Plan) {
	fmt.Printf("%s — safetensors checkpoint, model_type %s (loads as %s):\n", p.Repo, p.ModelType, p.Family)
	for _, f := range p.Files {
		fmt.Print(listingLine(pull.Listed{File: f}))
	}
	fmt.Printf("  %s\n", p.SizeNote())
	fmt.Printf("  tree digest %s\n", p.TreeDigest())
}

// pullCheckpoint fetches a repo's safetensors checkpoint (pull <owner/repo>:safetensors) as one verified set.
func pullCheckpoint(ctx context.Context, ref pull.Ref, outDir string) int {
	// AnyLoads, not PlanCheckpoint's generative check: the CLI fetches an embedding encoder too (serve --embed-model).
	p, err := pull.PlanCheckpointFor(ctx, ref.Repo, pull.AnyLoads)
	if err != nil {
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		return 1
	}
	if err := p.VerifyPin(ref.Pin); err != nil {
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		return 1
	}
	dir := outDir
	if dir == "" {
		if dir, err = pull.CacheDir(ref.Repo); err != nil {
			fmt.Fprintf(os.Stderr, "goinfer-chat pull: locating cache dir: %v\n", err)
			return 1
		}
	}
	printPlan(p)
	fmt.Printf("  -> %s\n", dir)
	start := time.Now()
	tty := isTerminal(os.Stderr)
	interval := 5 * time.Second
	if tty {
		interval = time.Second
	}
	var lastPrint time.Time
	path, err := pull.DownloadCheckpoint(ctx, p, dir, func(done, total int64, file string) {
		el := time.Since(start).Seconds()
		if el <= 0 || time.Since(lastPrint) < interval {
			return
		}
		lastPrint = time.Now()
		line := fmt.Sprintf("  %s / %s  %s/s  %s", pull.HumanBytes(done), pull.HumanBytes(total), pull.HumanBytes(int64(float64(done)/el)), file)
		if tty {
			fmt.Fprintf(os.Stderr, "\r%-96s", line)
		} else {
			fmt.Fprintln(os.Stderr, line)
		}
	})
	if tty {
		fmt.Fprintln(os.Stderr)
	}
	if err != nil {
		if ctx.Err() != nil {
			fmt.Fprintln(os.Stderr, "goinfer-chat pull: cancelled (the files already verified are kept; re-run to resume)")
			return 130
		}
		fmt.Fprintf(os.Stderr, "goinfer-chat pull: %v\n", err)
		return 1
	}
	fmt.Printf("done in %s — every weight file sha256 verified; nothing was published until the whole set was\n%s\n", time.Since(start).Round(time.Second), path)
	fmt.Print(runHint(p, path))
	return 0
}

// runEmbed bakes the freshly-pulled model into a standalone binary by driving
// demo/chat/build-embed.sh — the SAME script that builds the released goinfer-chat-0.5b and
// -1.5b assets.
//
// Calling it rather than reimplementing it is deliberate. The staging rules (the asset must
// sit next to the //go:embed directive and symlinks are not followed), the prequant-vs-raw
// build tag, and the CGO_ENABLED=0 -trimpath cross-compile line are all decisions that already
// have one owner. A Go reimplementation here would be a second copy of them, and the copy is
// what goes stale — the failure this repo keeps re-encountering with duplicated facts.
//
// -embed therefore needs a source checkout and a Go toolchain, which is the right constraint:
// the person BUILDING a distributable is a developer, and the person RECEIVING it needs
// nothing at all. That asymmetry is the whole point of the feature.
func runEmbed(model string, ref pull.Ref, name string, raw bool, targets []string) int {
	root, err := repoRoot()
	if err != nil {
		fmt.Fprintf(os.Stderr, "\ngoinfer-chat pull -embed: %v\n", err)
		return 1
	}
	script := filepath.Join(root, "demo", "chat", "build-embed.sh")
	if _, err := exec.LookPath("go"); err != nil {
		fmt.Fprintln(os.Stderr, "\ngoinfer-chat pull -embed: no `go` toolchain on PATH — -embed cross-compiles, so it needs one")
		return 1
	}
	if name == "" {
		name = embedName(ref)
	}

	argv := []string{}
	if raw {
		argv = append(argv, "--gguf")
	}
	argv = append(argv, "--name", name, model)
	argv = append(argv, targets...)

	fmt.Printf("\nbaking %s into a standalone binary (%s)\n", filepath.Base(model), name)
	cmd := exec.Command(script, argv...)
	cmd.Dir = root
	cmd.Stdout, cmd.Stderr, cmd.Stdin = os.Stdout, os.Stderr, nil
	if err := cmd.Run(); err != nil {
		// The script is `set -euo pipefail`, so a non-zero exit already printed its own cause;
		// do not bury it under a wrapper message.
		fmt.Fprintf(os.Stderr, "%s pull -embed: build-embed.sh failed: %v\n", self(), err)
		return 1
	}
	fmt.Printf("\nbinaries are in %s\n", filepath.Join(root, "demo", "chat", "dist"))
	return 0
}

// repoRoot walks up from the working directory looking for the checkout, identified by the
// build script itself rather than by go.mod — go.mod matches ANY module, including one that
// merely depends on goinfer, and building the wrong tree would fail confusingly late.
func repoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if st, err := os.Stat(filepath.Join(dir, "demo", "chat", "build-embed.sh")); err == nil && !st.IsDir() {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("-embed needs a goinfer source checkout (it drives demo/chat/build-embed.sh) and none was found above %q.\n"+
				"  Run it from a clone: go run ./demo/chat pull <ref> -embed\n"+
				"  The model itself downloaded fine — only the bake step needs the tree", mustGetwd())
		}
		dir = parent
	}
}

func mustGetwd() string {
	d, err := os.Getwd()
	if err != nil {
		return "."
	}
	return d
}

// embedName derives the output basename from the repo, so `pull …-1.5B-Instruct-GGUF -embed`
// yields goinfer-chat-qwen2.5-coder-1.5b-instruct rather than clobbering a previous build.
// Sanitised to a conservative charset because it becomes a filename.
func embedName(ref pull.Ref) string {
	_, repo, _ := strings.Cut(ref.Repo, "/")
	repo = strings.ToLower(repo)
	repo = strings.TrimSuffix(repo, "-gguf")
	var b strings.Builder
	for _, r := range repo {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '.', r == '-', r == '_':
			b.WriteRune(r)
		default:
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-")
	if out == "" {
		return "goinfer-chat"
	}
	return "goinfer-chat-" + out
}

// self is the invoked binary's name, so the printed next-step command is one the user can
// actually paste (they may have renamed it, or be running `go run ./demo/chat`).
func self() string {
	if len(os.Args) > 0 && os.Args[0] != "" {
		return filepath.Base(os.Args[0])
	}
	return "goinfer-chat"
}

// isTerminal reports whether f is a character device. Uses only os.Stat's mode bits so the
// pure-Go / no-new-dependency property holds (golang.org/x/term would be a module addition
// for one bit of information).
func isTerminal(f *os.File) bool {
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}

func shortSHA(s string) string {
	if s == "" {
		return "(none published)"
	}
	if len(s) > 16 {
		return s[:16] + "…"
	}
	return s
}

// listingLine is one row of `pull <repo>`'s file listing; a vision projector is marked, since it sits among the quants and is not one.
func listingLine(f pull.Listed) string {
	line := fmt.Sprintf("  %-52s %10s", f.Path, pull.HumanBytes(f.Size))
	if f.Shards > 1 {
		line += fmt.Sprintf("  (split, %d shards)", f.Shards)
	}
	if pull.IsMMProj(f.Path) {
		line += "  (vision projector; goinfer cannot load it yet)"
	}
	return line + "\n"
}

// runHint is what pull prints after fetching a checkpoint: how to open it. An embedding encoder opens as serve's
// embedding model, not as a --model. A vision family opens in goinfer-serve, which takes images as image_url parts:
// goinfer-chat's --image is GLM-OCR's alone, so GLM-OCR keeps the --model hint.
func runHint(p pull.Plan, path string) string {
	if p.Family == pull.EncoderFamily {
		return fmt.Sprintf("\nserve it as the embedding model:\n  serve --embed-model %s\n", path)
	}
	if p.Family != "glm_ocr" && pull.FamilyReadsImages(p.Family) {
		return fmt.Sprintf("\nserve it (it reads images):\n  goinfer-serve -model %s\n"+
			"  then send an image as an image_url content part (a data: URI) to /v1/chat/completions; docs/multimodal.md\n", path)
	}
	return modelHint(path)
}

// modelHint is what pull prints after fetching a model: the command that runs it, or, where that command's load is refused
// on this machine before it writes anything (defaultLoadRefusal), the refusal and the fit command that shows what does fit.
func modelHint(path string) string {
	if refusal := defaultLoadRefusal(path); refusal != nil {
		first, _, _ := strings.Cut(refusal.Error(), "\n")
		return fmt.Sprintf("\n%s --model %s would be refused on this machine, before it writes anything:\n  %s\n"+
			"see what fits, and with which flags:\n  %s fit %s\n", self(), path, strings.TrimSpace(first), self(), path)
	}
	return fmt.Sprintf("\nrun it:\n  %s --model %s\n", self(), path)
}

// defaultLoadRefusal is the refusal of the load --model path makes with every loading flag at its default, as that load
// makes it before it writes the sidecar it opens (decoder.PreflightSidecarLoad on the options modelload.Plan resolves). It is
// nil when the load goes on, when its sidecar is already built, and when the load opens path directly, which is priced only
// as it loads.
func defaultLoadRefusal(path string) error {
	app := loadflags.Chat
	if strings.Contains(self(), "serve") {
		app = loadflags.Serve
	}
	f := loadflags.Register(flag.NewFlagSet("pull", flag.ContinueOnError), app)
	if err := f.Validate(); err != nil {
		return nil
	}
	pl, err := modelload.Plan(modelload.Request{Spec: path, Opts: f.Options(), DirectLoad: f.DirectLoad})
	if err != nil || pl.Build == "" {
		return nil
	}
	return decoder.PreflightSidecarLoad(path, pl.Opts).Refusal
}
