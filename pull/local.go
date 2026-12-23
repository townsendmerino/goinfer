package pull

import (
	"context"
	"fmt"
	"os"
	"strings"
)

// RecommendedRef is the Ref a registry short name stands for, carrying the digest and size this build pins for it (a
// directory entry pins its tree digest); ok is false for a name the registry does not have.
func RecommendedRef(name string) (Ref, bool) {
	c, ok := Recommended(name)
	if !ok {
		return Ref{}, false
	}
	if c.IsDirectory() {
		return Ref{Repo: c.Repo, Checkpoint: true, Pin: c.SHA256, Bytes: c.Bytes}, true
	}
	return Ref{Repo: c.Repo, File: c.File, Pin: c.SHA256, Bytes: c.Bytes}, true
}

// NotDownloadedError is Local's answer for a reference with no verified copy on disk.
type NotDownloadedError struct {
	Spec  string // as given
	Bytes int64  // the download's size when this build pins it, else 0
}

func (e *NotDownloadedError) Error() string {
	size := ""
	if e.Bytes > 0 {
		size = fmt.Sprintf(" (%s)", humanBytes(e.Bytes))
	}
	return fmt.Sprintf("%s is not downloaded%s: fetch it first with `pull %s`", e.Spec, size, e.Spec)
}

// Local resolves spec to a checkpoint already on disk and never downloads one. A path that exists is returned as it is;
// otherwise a registry short name, a demo: reference or an hf: reference resolves to its verified copy in the cache, as
// pull would have left it, and one with no such copy is a *NotDownloadedError. Anything else is returned untouched, for
// the caller's own open to report. A short name or demo: reference with a pinned digest is checked without the network; an
// hf: quant or file asks HuggingFace which file and digest it names (metadata only).
func Local(ctx context.Context, spec string) (string, error) {
	if !IsRef(spec) && spec != "" {
		if _, err := os.Stat(spec); err == nil {
			return spec, nil
		}
	}
	ref, ok := RecommendedRef(spec)
	if !ok {
		if !IsRef(spec) {
			return spec, nil
		}
		var err error
		if ref, err = ParseRef(strings.TrimPrefix(spec, "hf:")); err != nil {
			return "", err
		}
	}
	missing := &NotDownloadedError{Spec: spec, Bytes: ref.Bytes}
	dir, err := CacheDir(ref.Repo)
	if err != nil {
		return "", err
	}
	if ref.Checkpoint {
		if path, ok := CachedCheckpoint(dir); ok {
			return path, nil
		}
		return "", missing
	}
	if ref.File == "" && ref.Quant == "" {
		return "", fmt.Errorf("%s: name a quant or a file, e.g. hf:%s:q4_k_m", spec, ref.Repo)
	}
	if path, ok := resolveOffline(ref); ok {
		return path, nil
	}
	if ref.Pin != "" {
		return "", missing
	}
	files, err := List(ctx, ref.Repo)
	if err != nil {
		return "", fmt.Errorf("%s: listing the repo to find its cached file: %w", spec, err)
	}
	set, err := SelectSet(files, ref)
	if err != nil {
		return "", err
	}
	for _, f := range set {
		if _, ok := cachedIntact(dir, f); !ok {
			missing.Bytes = SetBytes(set)
			return "", missing
		}
	}
	path, _ := cachedIntact(dir, set[0])
	return path, nil
}
