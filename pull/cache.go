package pull

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// CacheEntry is one model the pull cache holds: what is on disk, which is distinct from what a server has loaded.
type CacheEntry struct {
	Repo string // owner/repo, from the cache layout (<root>/<owner>/<repo>)
	// Path is what --model, or the web UI's load, takes: the .gguf, a split set's first shard, or the checkpoint
	// directory. For an incomplete entry it is where that file or directory will be once the pull finishes.
	Path     string
	Kind     string // "gguf", "split" or "checkpoint"
	Bytes    int64  // on disk now: the file, every shard present, or the whole directory (its staging copy while incomplete)
	Shards   int    // a split set's shard count; 0 otherwise
	Complete bool   // false for an interrupted pull: a .part file, a split set missing a shard, a checkpoint still in staging
	// Sidecars is the bytes of the .giw sidecars built from this model, beside it: the transcoded copy a load runs from,
	// which costs disk on top of the download.
	Sidecars int64
}

// CacheEntries lists what the pull cache holds, sorted by repo then path. It reads the cache layout and file sizes
// only: a checkpoint counts as complete when its marker is there and every file it names has its recorded size, and no
// digest is computed, so listing a cache of large models stays fast. Loading still verifies in full. A missing cache is
// an empty list, not an error.
func CacheEntries() ([]CacheEntry, error) {
	root, err := CacheRoot()
	if err != nil {
		return nil, err
	}
	owners, err := os.ReadDir(root)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []CacheEntry
	for _, o := range owners {
		if !o.IsDir() {
			continue
		}
		ownerDir := filepath.Join(root, o.Name())
		repos, err := os.ReadDir(ownerDir)
		if err != nil {
			continue
		}
		// Safetensors directory sidecars are written beside the repo directory at <root>/<owner>/<repo>.*.giw.
		ownerGIWs := map[string]int64{}
		for _, e := range repos {
			if !e.IsDir() && strings.HasSuffix(e.Name(), ".giw") {
				if info, err := e.Info(); err == nil {
					ownerGIWs[e.Name()] = info.Size()
				}
			}
		}
		siblingSidecars := func(repoName string) int64 {
			stem := repoName + "."
			var n int64
			for name, sz := range ownerGIWs {
				if strings.HasPrefix(name, stem) {
					n += sz
				}
			}
			return n
		}
		for _, r := range repos {
			if !r.IsDir() {
				continue
			}
			dir := filepath.Join(ownerDir, r.Name())
			if name, ok := strings.CutSuffix(r.Name(), ".partial"); ok {
				// A checkpoint still being assembled (DownloadCheckpoint's staging directory).
				out = append(out, CacheEntry{
					Repo:     o.Name() + "/" + name,
					Path:     filepath.Join(ownerDir, name),
					Kind:     "checkpoint",
					Bytes:    dirBytes(dir),
					Sidecars: siblingSidecars(name),
				})
				continue
			}
			out = append(out, repoEntries(o.Name()+"/"+r.Name(), dir, siblingSidecars(r.Name()))...)
		}
	}
	slices.SortFunc(out, func(a, b CacheEntry) int {
		return cmp.Or(cmp.Compare(a.Repo, b.Repo), cmp.Compare(a.Path, b.Path))
	})
	return out, nil
}

// repoEntries is one repo directory's models: a checkpoint (the directory itself, when it carries the marker), and the
// GGUF files in it, a split set folded into one entry, with each model's .giw sidecars counted against it.
func repoEntries(repo, dir string, ckptSidecars int64) []CacheEntry {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []CacheEntry
	inMarker := map[string]bool{}
	if b, err := os.ReadFile(filepath.Join(dir, checkpointMarker)); err == nil {
		var m markerDoc
		if json.Unmarshal(b, &m) == nil && len(m.Files) > 0 {
			complete := true
			for _, f := range m.Files {
				inMarker[filepath.Base(f.Path)] = true
				if st, err := os.Stat(filepath.Join(dir, filepath.FromSlash(f.Path))); err != nil || st.Size() != f.Size {
					complete = false
				}
			}
			out = append(out, CacheEntry{Repo: repo, Path: dir, Kind: "checkpoint", Bytes: dirBytes(dir), Complete: complete, Sidecars: ckptSidecars})
		}
	}
	sizes := map[string]int64{}
	var giws []string
	for _, e := range ents {
		if e.IsDir() {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		name := e.Name()
		sizes[name] = info.Size()
		if strings.HasSuffix(name, ".giw") {
			giws = append(giws, name)
		}
	}
	sidecarsFor := func(gguf string) int64 {
		stem := strings.TrimSuffix(gguf, filepath.Ext(gguf)) + "."
		var n int64
		for _, g := range giws {
			if strings.HasPrefix(g, stem) {
				n += sizes[g]
			}
		}
		return n
	}
	sets := map[string][]string{} // a split set's "<prefix>-of-<NNNNN>" -> the shard names present
	for name, size := range sizes {
		if inMarker[name] {
			continue // part of the checkpoint entry above
		}
		lower := strings.ToLower(name)
		switch {
		case strings.HasSuffix(lower, ".gguf.part"):
			final := strings.TrimSuffix(name, ".part")
			if _, done := sizes[final]; !done {
				out = append(out, CacheEntry{Repo: repo, Path: filepath.Join(dir, final), Kind: "gguf", Bytes: size})
			}
		case strings.HasSuffix(lower, ".gguf"):
			if m := shardSuffixFold.FindStringSubmatch(name); m != nil {
				key := m[1] + "-of-" + m[3]
				sets[key] = append(sets[key], name)
				continue
			}
			out = append(out, CacheEntry{Repo: repo, Path: filepath.Join(dir, name), Kind: "gguf", Bytes: size, Complete: true, Sidecars: sidecarsFor(name)})
		}
	}
	for _, shards := range sets {
		slices.Sort(shards)
		m := shardSuffixFold.FindStringSubmatch(shards[0])
		n, _ := strconv.Atoi(m[3]) // five digits, matched by shardSuffixFold
		var bytes int64
		for _, s := range shards {
			bytes += sizes[s]
		}
		first := m[1] + "-00001-of-" + m[3] + filepath.Ext(shards[0])
		e := CacheEntry{Repo: repo, Path: filepath.Join(dir, first), Kind: "split", Bytes: bytes, Shards: n, Complete: len(shards) == n && shards[0] == first}
		if e.Complete {
			e.Sidecars = sidecarsFor(first)
		}
		out = append(out, e)
	}
	return out
}

// shardSuffixFold is shardSuffix matched case-insensitively on the name as written. Its submatches are substrings of
// that name, so they can be spliced back into it; lowercasing first does not allow that, because strings.ToLower can
// change a name's byte length.
var shardSuffixFold = regexp.MustCompile(`(?i)` + shardSuffix.String())

// dirBytes is the size of every regular file under dir.
func dirBytes(dir string) int64 {
	var n int64
	_ = filepath.WalkDir(dir, func(_ string, d os.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			if info, err := d.Info(); err == nil {
				n += info.Size()
			}
		}
		return nil
	})
	return n
}

// RemoveCache removes cached models matching target (a curated short name, a demo:/hf:/owner/repo reference, or a path
// inside CacheRoot), including their weights, shards, .part files, .sha256 digest sidecars, and .giw sidecars with
// companion files. Every deletion is confined strictly inside CacheRoot. It returns the matched entries and total bytes
// freed.
func RemoveCache(target string) ([]CacheEntry, int64, error) {
	target = strings.TrimSpace(target)
	if target == "" {
		return nil, 0, fmt.Errorf("empty cache target")
	}
	root, err := CacheRoot()
	if err != nil {
		return nil, 0, err
	}
	realRoot, err := filepath.EvalSymlinks(root)
	if os.IsNotExist(err) {
		return nil, 0, fmt.Errorf("%q is not in the pull cache (%s)", target, root)
	}
	if err != nil {
		return nil, 0, err
	}

	// If target is given explicitly as a filesystem path, refuse anything outside CacheRoot up front.
	isExplicitPath := filepath.IsAbs(target) || strings.HasPrefix(target, "./") || strings.HasPrefix(target, "../") ||
		(filepath.Separator != '/' && (strings.HasPrefix(target, `.\`) || strings.HasPrefix(target, `..\`)))
	if isExplicitPath && !insideRoot(realRoot, filepath.Clean(target)) {
		return nil, 0, fmt.Errorf("refusing to remove %s: outside the pull cache (%s)", target, realRoot)
	}

	entries, err := CacheEntries()
	if err != nil {
		return nil, 0, err
	}
	matched := matchCacheEntries(realRoot, entries, target)
	if len(matched) == 0 {
		// If target looked like an existing path outside CacheRoot (even relative without ./), refuse clearly.
		if _, statErr := os.Lstat(target); statErr == nil && !insideRoot(realRoot, filepath.Clean(target)) {
			return nil, 0, fmt.Errorf("refusing to remove %s: outside the pull cache (%s)", target, realRoot)
		}
		return nil, 0, fmt.Errorf("%q is not in the pull cache (%s)", target, root)
	}

	matchedKey := map[string]bool{}
	for _, e := range matched {
		matchedKey[e.Kind+"\x00"+e.Path] = true
	}
	var freed int64
	for _, e := range matched {
		n, err := removeCacheEntry(realRoot, e, entries, matchedKey)
		freed += n
		if err != nil {
			return matched, freed, err
		}
	}
	return matched, freed, nil
}

func matchCacheEntries(realRoot string, entries []CacheEntry, target string) []CacheEntry {
	var out []CacheEntry
	add := func(pred func(CacheEntry) bool) {
		for _, e := range entries {
			if pred(e) {
				out = append(out, e)
			}
		}
	}

	// 1. Curated registry short name.
	if c, ok := Recommended(target); ok {
		if c.IsDirectory() {
			add(func(e CacheEntry) bool { return e.Repo == c.Repo && e.Kind == "checkpoint" })
		} else {
			add(func(e CacheEntry) bool {
				return e.Repo == c.Repo && strings.EqualFold(filepath.Base(e.Path), filepath.Base(c.File))
			})
		}
		if len(out) > 0 {
			return out
		}
	}

	// 2. Path inside CacheRoot (an entry's --model path or a repo directory).
	cleanTarget := filepath.Clean(target)
	if abs, err := filepath.Abs(cleanTarget); err == nil && insideRoot(realRoot, abs) {
		realTarget := resolveKeepingBase(abs)
		add(func(e CacheEntry) bool {
			ep := resolveKeepingBase(e.Path)
			return ep == realTarget || filepath.Dir(ep) == realTarget
		})
		if len(out) > 0 {
			return out
		}
	}

	// 3. demo:, hf:, or owner/repo[:selector] reference.
	if ref, err := ParseRef(strings.TrimPrefix(target, "hf:")); err == nil {
		switch {
		case ref.Checkpoint:
			add(func(e CacheEntry) bool { return e.Repo == ref.Repo && e.Kind == "checkpoint" })
		case ref.File != "":
			add(func(e CacheEntry) bool {
				return e.Repo == ref.Repo && strings.EqualFold(filepath.Base(e.Path), filepath.Base(ref.File))
			})
		case ref.Quant != "":
			suf := "-" + strings.ToLower(ref.Quant)
			add(func(e CacheEntry) bool {
				return e.Repo == ref.Repo && (e.Kind == "gguf" || e.Kind == "split") &&
					strings.HasSuffix(quantMatchKey(filepath.Base(e.Path)), suf)
			})
		default:
			add(func(e CacheEntry) bool { return e.Repo == ref.Repo })
		}
	}
	return out
}

func resolveKeepingBase(p string) string {
	if resolved, err := filepath.EvalSymlinks(p); err == nil {
		return resolved
	}
	if dir, err := filepath.EvalSymlinks(filepath.Dir(p)); err == nil {
		return filepath.Join(dir, filepath.Base(p))
	}
	return filepath.Clean(p)
}

func isSidecarOrCompanionForStem(fname, stem string) bool {
	prefix := stem + "."
	if strings.HasPrefix(fname, prefix) && strings.HasSuffix(fname, ".giw") {
		return true
	}
	base := companionSidecar(fname)
	return base != "" && strings.HasPrefix(base, prefix) && strings.HasSuffix(base, ".giw")
}

func removeCacheEntry(realRoot string, e CacheEntry, all []CacheEntry, removing map[string]bool) (int64, error) {
	var freed int64
	removeFile := func(p string) error {
		if !insideRoot(realRoot, p) {
			return fmt.Errorf("refusing to remove %s: outside %s", p, realRoot)
		}
		fi, err := os.Lstat(p)
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		if err != nil {
			return err
		}
		if !fi.Mode().IsRegular() {
			return fmt.Errorf("refusing to remove non-regular file %s", p)
		}
		if err := os.Remove(p); err != nil {
			return err
		}
		freed += fi.Size()
		return nil
	}

	switch e.Kind {
	case "gguf":
		dir := filepath.Dir(e.Path)
		base := filepath.Base(e.Path)
		stem := strings.TrimSuffix(base, filepath.Ext(base))
		for _, p := range []string{e.Path, e.Path + ".part", sidecarPath(e.Path)} {
			if err := removeFile(p); err != nil {
				return freed, err
			}
		}
		ents, _ := os.ReadDir(dir)
		for _, ent := range ents {
			if !ent.IsDir() && isSidecarOrCompanionForStem(ent.Name(), stem) {
				if err := removeFile(filepath.Join(dir, ent.Name())); err != nil {
					return freed, err
				}
			}
		}
		pruneEmptyCacheDirs(realRoot, dir)

	case "split":
		dir := filepath.Dir(e.Path)
		base := filepath.Base(e.Path)
		stem := strings.TrimSuffix(base, filepath.Ext(base))
		m := shardSuffixFold.FindStringSubmatch(base)
		var shardKey string
		if m != nil {
			shardKey = strings.ToLower(m[1] + "-of-" + m[3])
		}
		ents, _ := os.ReadDir(dir)
		for _, ent := range ents {
			if ent.IsDir() {
				continue
			}
			name := ent.Name()
			if isSidecarOrCompanionForStem(name, stem) {
				if err := removeFile(filepath.Join(dir, name)); err != nil {
					return freed, err
				}
				continue
			}
			cand := strings.TrimSuffix(name, ".part")
			if after, ok := strings.CutPrefix(cand, "."); ok && strings.HasSuffix(after, ".sha256") {
				cand = strings.TrimSuffix(after, ".sha256")
			}
			if sm := shardSuffixFold.FindStringSubmatch(cand); sm != nil && strings.ToLower(sm[1]+"-of-"+sm[3]) == shardKey {
				if err := removeFile(filepath.Join(dir, name)); err != nil {
					return freed, err
				}
			}
		}
		pruneEmptyCacheDirs(realRoot, dir)

	case "checkpoint":
		// Remove staging directory <repo>.partial if present.
		partial := e.Path + ".partial"
		if _, err := os.Lstat(partial); err == nil {
			n, err := removeRegularTree(realRoot, partial)
			freed += n
			if err != nil {
				return freed, err
			}
		}
		// Check whether an unremoved GGUF/split entry shares e.Path.
		shared := false
		for _, other := range all {
			if !removing[other.Kind+"\x00"+other.Path] && filepath.Dir(other.Path) == e.Path {
				shared = true
				break
			}
		}
		if _, err := os.Lstat(e.Path); err == nil {
			if !shared {
				n, err := removeRegularTree(realRoot, e.Path)
				freed += n
				if err != nil {
					return freed, err
				}
			} else {
				markerPath := filepath.Join(e.Path, checkpointMarker)
				if b, err := os.ReadFile(markerPath); err == nil {
					var m markerDoc
					if json.Unmarshal(b, &m) == nil {
						for _, f := range m.Files {
							fp := filepath.Join(e.Path, filepath.FromSlash(f.Path))
							for _, p := range []string{fp, fp + ".part", sidecarPath(fp)} {
								if err := removeFile(p); err != nil {
									return freed, err
								}
							}
						}
					}
				}
				if err := removeFile(markerPath); err != nil {
					return freed, err
				}
			}
		}
		// Remove sibling <repo>.*.giw sidecars and their companions in <root>/<owner>/.
		ownerDir := filepath.Dir(e.Path)
		repoBase := filepath.Base(e.Path)
		ents, _ := os.ReadDir(ownerDir)
		for _, ent := range ents {
			if !ent.IsDir() && isSidecarOrCompanionForStem(ent.Name(), repoBase) {
				if err := removeFile(filepath.Join(ownerDir, ent.Name())); err != nil {
					return freed, err
				}
			}
		}
		pruneEmptyCacheDirs(realRoot, e.Path)
	}
	return freed, nil
}

func removeRegularTree(realRoot, dir string) (int64, error) {
	if !insideRoot(realRoot, dir) {
		return 0, fmt.Errorf("refusing to remove %s: outside %s", dir, realRoot)
	}
	var freed int64
	var dirs []string
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			dirs = append(dirs, p)
			return nil
		}
		if !d.Type().IsRegular() {
			return fmt.Errorf("refusing to remove non-regular entry %s", p)
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		if err := os.Remove(p); err != nil {
			return err
		}
		freed += info.Size()
		return nil
	})
	if err != nil {
		return freed, err
	}
	for _, d := range slices.Backward(dirs) {
		_ = os.Remove(d)
	}
	return freed, nil
}

func pruneEmptyCacheDirs(realRoot, dir string) {
	for cur := resolveKeepingBase(dir); cur != realRoot && strings.HasPrefix(cur, realRoot+string(filepath.Separator)); cur = filepath.Dir(cur) {
		if os.Remove(cur) != nil {
			break
		}
	}
}
