package pullcmd

import (
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
	"github.com/townsendmerino/goinfer/pull"
)

const cacheUsage = `usage: %[1]s cache   (lists the pull cache; takes no arguments)
       %[1]s cache rm <name|repo|path>...   (remove cached models, shards, .sha256 and sidecars)
       %[1]s cache prune-sidecars [-apply] [-dir <models dir>]   (stale .giw sidecar versions and the files beside them)
`

// RunCache is `goinfer-chat cache`: what the pull cache holds on disk, one line per model with its size, its sidecars
// and whether its pull finished, then the path to pass to --model. It reads sizes only, so it is fast on a large cache.
// giwVersion is the .giw format the caller's build reads (decoder.GIWFormatVersion); prune-sidecars keeps it and anything newer.
func RunCache(args []string, giwVersion int) int {
	if len(args) > 0 {
		switch args[0] {
		case "-h", "--help", "help":
			fmt.Printf(cacheUsage, self())
			return 0
		case "rm":
			return runCacheRm(args[1:])
		case "prune-sidecars":
			return runPruneSidecars(args[1:], giwVersion, pull.RemoveStaleSidecar)
		default:
			fmt.Fprintf(os.Stderr, cacheUsage, self())
			return 2
		}
	}
	root, err := pull.CacheRoot()
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s cache: %v\n", self(), err)
		return 1
	}
	entries, err := pull.CacheEntries()
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s cache: %v\n", self(), err)
		return 1
	}
	if len(entries) == 0 {
		fmt.Printf("The pull cache (%s) holds no models. Fetch one with `%s pull <owner/repo>:<quant>`.\n", root, self())
		return 0
	}
	fmt.Printf("%s\n", root)
	var total int64
	for _, e := range entries {
		fmt.Print(cacheLine(e))
		total += e.Bytes + e.Sidecars
	}
	fmt.Printf("\n%d model(s), %s on disk with their sidecars. Load one with --model <path>; re-run a pull to finish an incomplete one.\n", len(entries), pull.HumanBytes(total))
	return 0
}

// cacheLine is one model's line: repo, what it is, size, sidecars, completeness, and the --model path.
func cacheLine(e pull.CacheEntry) string {
	what := e.Kind
	if e.Kind == "split" {
		what = fmt.Sprintf("split, %d shards", e.Shards)
	}
	state := ""
	if !e.Complete {
		state = "  INCOMPLETE (re-run the pull to resume)"
	}
	side := ""
	if e.Sidecars > 0 {
		side = fmt.Sprintf(" + %s sidecar", pull.HumanBytes(e.Sidecars))
	}
	return fmt.Sprintf("  %-44s %-18s %10s%s%s\n    %s\n", e.Repo, what, pull.HumanBytes(e.Bytes), side, state, e.Path)
}

const pruneUsage = `%[1]s cache prune-sidecars — reclaim .giw sidecars in a format this build no longer reads

  %[1]s cache prune-sidecars [-apply] [-dir <models dir>]

A load transcodes a model once into a .giw sidecar beside it, named with the format version (".v%[2]d.giw" for this
build). A sidecar in an older format is never opened again, and stays on disk until removed. This lists them (a dry run)
and, with -apply, deletes them. Each goes with the files a build writes beside it under its name (.verified,
.lora.json, .lora.json.tmp, .wscales, and a copy a publish moved aside, .replaced-*), and those files are listed and
deleted too where their old-format sidecar is already gone. It never touches this build's version or a newer one, a
legacy unversioned name, a transcode in progress, or the files beside any of them. It also lists, and does not remove,
the temporary file of a build whose process has exited (an interrupted load), with its size. By default it looks in the
pull cache; -dir looks under another directory instead (sidecars sit beside their source model).
`

const cacheRmUsage = `%[1]s cache rm <name|repo|path>... — remove cached models from the pull cache

Deletes each named model's weights, shards, .part files, .sha256 digest cache, and .giw sidecars
(with their companion files), strictly inside the pull cache. Paths outside the pull cache are
refused.
`

func runCacheRm(args []string) int {
	fs := flag.NewFlagSet("cache rm", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintf(fs.Output(), cacheRmUsage, self()) }
	operands, help, err := parseInterspersed(fs, args)
	if help {
		return 0
	}
	if err != nil {
		return 2
	}
	if len(operands) == 0 {
		fs.SetOutput(os.Stderr)
		fs.Usage()
		return 2
	}
	code := 0
	for _, target := range operands {
		removed, freed, err := pull.RemoveCache(target)
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s cache rm: %v\n", self(), err)
			code = 1
			continue
		}
		for _, e := range removed {
			fmt.Printf("removed %s (%s)\n", e.Path, e.Repo)
		}
		fmt.Printf("freed %s\n", pull.HumanBytes(freed))
	}
	return code
}

// runPruneSidecars is `cache prune-sidecars`: a dry run by default, -apply to delete each listed entry with remove
// (pull.RemoveStaleSidecar outside tests).
func runPruneSidecars(args []string, giwVersion int, remove func(string, pull.StaleSidecar, int) ([]string, error)) int {
	fs := flag.NewFlagSet("prune-sidecars", flag.ContinueOnError)
	fs.Usage = func() { fmt.Fprintf(fs.Output(), pruneUsage, self(), giwVersion); fs.PrintDefaults() }
	apply := fs.Bool("apply", false, "delete the stale sidecars listed (default: list them only)")
	dir := fs.String("dir", "", "look under this directory instead of the pull cache")
	operands, help, err := parseInterspersed(fs, args)
	if help {
		return 0
	}
	if err != nil {
		return 2
	}
	if len(operands) > 0 {
		fs.SetOutput(os.Stderr)
		fs.Usage()
		return 2
	}
	root := *dir
	if root == "" {
		r, err := pull.CacheRoot()
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s cache prune-sidecars: %v\n", self(), err)
			return 1
		}
		root = r
	}
	listing, err := pull.StaleSidecars(root, giwVersion)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s cache prune-sidecars: %v\n", self(), err)
		return 1
	}
	root, stale := listing.Root, listing.Stale
	fmt.Print(orphanedTempLines(root))
	// An unreadable directory may hold stale sidecars this run cannot see, so the listing is incomplete and the exit is 1.
	for _, e := range listing.Unreadable {
		fmt.Fprintf(os.Stderr, "%s cache prune-sidecars: could not read %v\n", self(), e)
	}
	incomplete := ""
	if n := len(listing.Unreadable); n > 0 {
		incomplete = fmt.Sprintf(" The listing is incomplete: %d path(s) under it could not be read (above).", n)
	}
	if len(stale) == 0 {
		fmt.Printf("No stale .giw sidecars under %s (this build reads v%d).%s\n", root, giwVersion, incomplete)
		return exitIncomplete(incomplete)
	}
	var removed []pull.StaleSidecar
	var tally pruneTally
	sidecars, files := 0, 0
	for _, s := range stale {
		files += len(s.Companions)
		if !s.Absent {
			sidecars++
			files++
		}
		if !*apply {
			fmt.Print(staleLines(s, ""))
			continue
		}
		paths, err := remove(root, s, giwVersion)
		if len(paths) > 0 {
			did := s
			did.Companions = slices.DeleteFunc(slices.Clone(s.Companions), func(c pull.Companion) bool { return !slices.Contains(paths, c.Path) })
			did.Absent = !slices.Contains(paths, s.Path)
			removed = append(removed, did)
			fmt.Print(staleLines(did, "removed "))
		}
		for _, e := range tally.add(s, paths, err) {
			fmt.Printf("  FAILED  %v\n", e)
		}
	}
	reclaimed := pull.HumanBytes(pull.Reclaimed(stale, removed))
	switch {
	case !*apply:
		fmt.Printf("\n%s, %s to reclaim (this build reads v%d). Re-run with -apply to delete them.%s\n",
			fileUnit(sidecars, files-sidecars), pull.HumanBytes(pull.Reclaimed(stale, stale)), giwVersion, incomplete)
		return exitIncomplete(incomplete)
	case tally.failed > 0:
		rest := ""
		if tally.untried > 0 {
			rest += fmt.Sprintf(", %d not tried", tally.untried)
		}
		if tally.vanished > 0 {
			rest += fmt.Sprintf(", %d already gone", tally.vanished)
		}
		fmt.Printf("\n%d of %d file(s) removed, %s reclaimed; %d failed%s.%s\n",
			tally.sidecars+tally.companions, files, reclaimed, tally.failed, rest, incomplete)
		return 1
	default:
		rest := ""
		if tally.vanished > 0 {
			rest = fmt.Sprintf("; %d listed file(s) already gone", tally.vanished)
		}
		fmt.Printf("\n%s removed, %s reclaimed%s.%s\n", fileUnit(tally.sidecars, tally.companions), reclaimed, rest, incomplete)
		return exitIncomplete(incomplete)
	}
}

// orphanedTempLines lists, under root, each sidecar build's temporary file whose process has exited (sidecar.OrphanedTemp: an
// interrupted load) with its size, or is "" when there is none. They are listed, never removed: the same load run again
// sweeps its own, and a build in another container on the same disk looks exited from here. A path the walk cannot read is
// passed over; the stale listing reports it.
func orphanedTempLines(root string) string {
	type temp struct {
		path  string
		bytes int64
	}
	var temps []temp
	var total int64
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() || !sidecar.OrphanedTemp(d.Name()) {
			return nil
		}
		if info, err := d.Info(); err == nil {
			temps = append(temps, temp{p, info.Size()})
			total += info.Size()
		}
		return nil
	})
	if len(temps) == 0 {
		return ""
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Temporary sidecars of builds that are no longer running (an interrupted load), %s; not removed here: "+
		"loading the same model again removes its own, or delete them by hand:\n", pull.HumanBytes(total))
	for _, t := range temps {
		fmt.Fprintf(&b, "  tmp  %10s  %s\n", pull.HumanBytes(t.bytes), t.path)
	}
	b.WriteString("\n")
	return b.String()
}

// fileUnit is "N stale sidecar(s)", with " and M companion file(s)" when there are any.
func fileUnit(sidecars, companions int) string {
	unit := fmt.Sprintf("%d stale sidecar(s)", sidecars)
	if companions > 0 {
		unit += fmt.Sprintf(" and %d companion file(s)", companions)
	}
	return unit
}

// pruneTally is what -apply did to the files listed: every one is removed (a sidecar or a companion), failed, not tried
// (its entry stopped), or vanished (gone before its turn came). An entry stops on one error: when that error names its
// sidecar, the sidecar is the file that failed; otherwise (a refusal of the entry, or an Absent one) the failure is the
// entry's own, counted in failed beside its files, all not tried.
type pruneTally struct {
	sidecars, companions, failed, untried, vanished int
}

// add counts one entry's RemoveStaleSidecar result and returns its errors, one per failed path. A join (Unwrap() []error)
// means the removal went through every companion; any other error is a stop, and what it did not remove was not tried.
func (t *pruneTally) add(s pull.StaleSidecar, paths []string, err error) []error {
	var errs []error
	j, joined := err.(interface{ Unwrap() []error })
	switch {
	case joined:
		errs = j.Unwrap()
	case err != nil:
		errs = []error{err}
	}
	listed := len(s.Companions)
	if !s.Absent {
		listed++
	}
	for _, p := range paths {
		if p == s.Path {
			t.sidecars++
		} else {
			t.companions++
		}
	}
	t.failed += len(errs)
	if err == nil || joined {
		t.vanished += listed - len(paths) - len(errs)
		return errs
	}
	t.untried += listed
	if pe, ok := errors.AsType[*os.PathError](err); ok && pe.Path == s.Path && !s.Absent {
		t.untried-- // the sidecar is the file that failed
	}
	return errs
}

// staleLines is s's lines in the listing: the sidecar (or, when Absent, the name its companions are under) and then each
// companion, with verb ("removed ") before the version when they were removed.
func staleLines(s pull.StaleSidecar, verb string) string {
	var b strings.Builder
	switch {
	case s.Absent:
		fmt.Fprintf(&b, "  %sv%d  %10s  %s  (already gone: its companion files only)\n", verb, s.Version, "-", s.Path)
	default:
		note := ""
		if s.SharedWith != "" {
			note = fmt.Sprintf("  (the same file as %s: frees nothing)", s.SharedWith)
		}
		fmt.Fprintf(&b, "  %sv%d  %10s  %s%s\n", verb, s.Version, pull.HumanBytes(s.Bytes), s.Path, note)
	}
	pad := strings.Repeat(" ", len(verb))
	for _, c := range s.Companions {
		fmt.Fprintf(&b, "  %s  +  %10s  %s\n", pad, pull.HumanBytes(c.Bytes), c.Path)
	}
	return b.String()
}

// exitIncomplete is 1 when the listing was incomplete (a non-empty note), else 0.
func exitIncomplete(note string) int {
	if note != "" {
		return 1
	}
	return 0
}
