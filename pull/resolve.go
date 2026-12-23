package pull

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"time"
)

// IsRef reports whether spec is an explicit model reference ("hf:" or "demo:") rather than a filesystem path.
func IsRef(spec string) bool {
	return strings.HasPrefix(spec, "hf:") || strings.HasPrefix(spec, "demo:")
}

// LooksLikeBareRef reports whether spec is not an hf:/demo: reference and not a registry short name, yet parses as an
// explicit owner/repo:<selector> HuggingFace reference (with a colon selector, so two-segment relative paths such as
// "models/llama" and Windows drive paths such as "C:\m.gguf" never match). Callers use it to append a "did you mean
// hf:<spec>?" hint when spec does not exist on disk.
func LooksLikeBareRef(spec string) bool {
	if IsRef(spec) {
		return false
	}
	if _, ok := Recommended(spec); ok {
		return false
	}
	_, sel, hasColon := strings.Cut(spec, ":")
	if !hasColon || sel == "" {
		return false
	}
	_, err := ParseRef(spec)
	return err == nil
}

// resolveSpec classifies spec for Resolve, ResolveVerbose and ResolveCheckpointFor. Explicit hf:/demo: references are
// parsed before touching the filesystem (on Windows, os.Stat("hf:../..") canonicalizes across the colon to ".."); for
// everything else, an existing local path on disk wins untouched, then curated registry short names (Recommended), and
// any other string is returned untouched (isRef=false, err=nil).
func resolveSpec(spec string) (ref Ref, isRef bool, err error) {
	if IsRef(spec) {
		r, err := ParseRef(strings.TrimPrefix(spec, "hf:"))
		return r, true, err
	}
	if spec != "" {
		if _, statErr := os.Stat(spec); statErr == nil {
			return Ref{}, false, nil
		}
	}
	if r, ok := RecommendedRef(spec); ok {
		return r, true, nil
	}
	return Ref{}, false, nil
}

// resolveOffline reports an already-cached, verified hit for ref without network access — possible whenever the exact
// file, its size, and its digest are all pinned statically (demo: tiers and curated registry GGUF short names).
func resolveOffline(ref Ref) (string, bool) {
	if ref.File == "" || ref.Pin == "" || ref.Bytes <= 0 {
		return "", false
	}
	dir, err := CacheDir(ref.Repo)
	if err != nil {
		return "", false
	}
	return cachedIntact(dir, File{Path: ref.File, Size: ref.Bytes, SHA256: ref.Pin})
}

// Resolve turns a model spec into a local path, downloading it if necessary. An existing local path on disk is returned
// untouched before any reference or short-name check; when absent on disk, curated registry short names (Recommended),
// hf: references, and demo: tiers resolve from the local cache or fetch from HuggingFace. progress may be nil.
func Resolve(ctx context.Context, spec string, progress func(done, total int64)) (string, error) {
	ref, isRef, err := resolveSpec(spec)
	if err != nil {
		return "", err
	}
	if !isRef {
		return spec, nil
	}
	if ref.Checkpoint {
		return resolveCheckpoint(ctx, ref, generativeLoads, progress)
	}
	if ref.File == "" && ref.Quant == "" {
		return "", fmt.Errorf("%s: name a quant or a file, e.g. hf:%s:q4_k_m (or hf:%s:%s for a safetensors checkpoint)", spec, ref.Repo, ref.Repo, CheckpointSelector)
	}
	// Checked before any network call; see resolveOffline.
	if path, ok := resolveOffline(ref); ok {
		return path, nil
	}
	if err := CheckAccess(ctx, ref.Repo); err != nil {
		return "", err
	}
	files, err := List(ctx, ref.Repo)
	if err != nil {
		return "", err
	}
	set, err := SelectSet(files, ref)
	if err != nil {
		return "", err
	}
	dir, err := CacheDir(ref.Repo)
	if err != nil {
		return "", err
	}
	return DownloadSet(ctx, ref.Repo, set, dir, progress)
}

// resolveCheckpoint is Resolve for a safetensors checkpoint directory: the cached directory when a complete, verified
// checkpoint is already present (offline, from its marker), else CheckAccess, PlanCheckpointFor, VerifyPin and
// DownloadCheckpoint into CacheDir(repo). Returns the directory decoder.Load opens.
func resolveCheckpoint(ctx context.Context, ref Ref, loads func(string) (string, error), progress func(done, total int64)) (string, error) {
	dir, err := CacheDir(ref.Repo)
	if err != nil {
		return "", err
	}
	if path, ok := CachedCheckpoint(dir); ok {
		return path, nil
	}
	if err := CheckAccess(ctx, ref.Repo); err != nil {
		return "", err
	}
	p, err := PlanCheckpointFor(ctx, ref.Repo, loads)
	if err != nil {
		return "", err
	}
	if err := p.VerifyPin(ref.Pin); err != nil {
		return "", err
	}
	var prog func(done, total int64, file string)
	if progress != nil {
		prog = func(done, total int64, _ string) { progress(done, total) }
	}
	return DownloadCheckpoint(ctx, p, dir, prog)
}

// isFileTerminal reports whether f is a character-device terminal.
func isFileTerminal(f *os.File) bool {
	st, err := f.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}

// stderrProgress builds a progress callback for w. On a terminal it updates one line in place with '\r' and finishes
// with a newline when at least one update was printed; on a pipe or log file it emits newline-terminated lines
// throttled to interval so non-interactive logs are not smeared with carriage returns.
func stderrProgress(w io.Writer, tty bool, interval time.Duration) (progress func(done, total int64), finish func()) {
	var last time.Time
	wroteCR := false
	progress = func(done, total int64) {
		if total <= 0 {
			return
		}
		if tty {
			fmt.Fprintf(w, "\r  %s / %s (%d%%)   ", HumanBytes(done), HumanBytes(total), 100*done/total)
			wroteCR = true
			return
		}
		if !last.IsZero() && done < total && time.Since(last) < interval {
			return
		}
		last = time.Now()
		fmt.Fprintf(w, "  %s / %s (%d%%)\n", HumanBytes(done), HumanBytes(total), 100*done/total)
	}
	finish = func() {
		if wroteCR {
			fmt.Fprintln(w)
		}
	}
	return progress, finish
}

// ResolveCheckpointFor resolves an `hf:<owner>/<repo>:safetensors` spec or curated directory short name with the
// caller's model_type check (PlanCheckpointFor), reporting progress on stderr as ResolveVerbose does. An existing local
// path on disk is returned untouched, and a GGUF spec or short name goes through ResolveVerbose. A complete cached
// checkpoint resolves offline from its marker.
func ResolveCheckpointFor(ctx context.Context, spec string, loads func(modelType string) (family string, err error)) (string, error) {
	ref, isRef, err := resolveSpec(spec)
	if err != nil {
		return "", err
	}
	if !isRef {
		return spec, nil
	}
	if !ref.Checkpoint {
		return ResolveVerbose(ctx, spec)
	}
	fmt.Fprintf(os.Stderr, "resolving %s\n", spec)
	prog, finish := stderrProgress(os.Stderr, isFileTerminal(os.Stderr), 5*time.Second)
	path, err := resolveCheckpoint(ctx, ref, loads, prog)
	finish()
	if err != nil {
		return "", err
	}
	fmt.Fprintf(os.Stderr, "  %s\n", path)
	return path, nil
}

// ResolveVerbose is Resolve with a progress line on stderr, for the command-line front ends. It is split from Resolve
// so a library caller gets no surprise output on a stream it does not own.
func ResolveVerbose(ctx context.Context, spec string) (string, error) {
	_, isRef, err := resolveSpec(spec)
	if err != nil {
		return "", err
	}
	if !isRef {
		return spec, nil
	}
	fmt.Fprintf(os.Stderr, "resolving %s\n", spec)
	prog, finish := stderrProgress(os.Stderr, isFileTerminal(os.Stderr), 5*time.Second)
	path, err := Resolve(ctx, spec, prog)
	finish()
	if err != nil {
		return "", err
	}
	fmt.Fprintf(os.Stderr, "  %s\n", path)
	return path, nil
}

// IsMMProj reports whether a repo file is a llama.cpp-style multimodal projector (`mmproj-*.gguf`): the
// vision half of a GGUF model, shipped as a second file. A model repo lists it beside the quants, so
// `pull` says what it is: goinfer loads a Qwen3.5+ one with `--vision`
// (docs/multimodal.md); other families' are not supported yet.
func IsMMProj(name string) bool {
	base := strings.ToLower(name)
	if i := strings.LastIndex(base, "/"); i >= 0 {
		base = base[i+1:]
	}
	return strings.HasSuffix(base, ".gguf") && strings.Contains(base, "mmproj")
}

// MMProjNote is the one-line explanation printed where an mmproj file is listed or fetched; "" for any other file.
func MMProjNote(name string) string {
	if !IsMMProj(name) {
		return ""
	}
	return "note: " + name + " is a vision projector (mmproj), not a model: `--vision " + name + "` loads it beside a Qwen3.5+ " +
		"GGUF model; other families' mmproj files are not supported yet (their --vision takes a directory with config.json and " +
		"safetensors). See docs/multimodal.md."
}
