package pull

import (
	"cmp"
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

// StaleSidecar is a versioned .giw sidecar in a format older than the one this build reads, which no load of this build
// opens again: the build that wrote it either reads only its own version, or rebuilt the sidecar under the newer name.
// It is listed with its companions, the files a build writes beside a sidecar under its name, and is removed with them.
type StaleSidecar struct {
	Path    string
	Version int   // the vN in its name
	Bytes   int64 // its size; 0 when Absent
	// Absent is set when the sidecar itself is already gone (an earlier prune, or a manual delete) and only companions
	// named for it remain: they are listed and removed under its name.
	Absent bool
	// SharedWith names another file in the same directory that the prune keeps (not a stale sidecar or a listed
	// companion) and that is the same file (a hard link, made when a build adopts a legacy-named sidecar): removing this
	// name frees nothing while that one stays.
	SharedWith string
	Companions []Companion // sorted by path

	info os.FileInfo // from the listing, for Reclaimed's same-file test (device and inode on Unix)
}

// Companion is a file beside a sidecar named for it: see companionSidecar for the kinds.
type Companion struct {
	Path  string
	Bytes int64

	info os.FileInfo // as StaleSidecar.info; nil when it is not a regular file
	kept bool        // a name beside it that the prune keeps is the same file, as StaleSidecar.SharedWith
}

// Freed is the disk a removal of s alone returns: the size of each file among it and its companions, once however many
// of those names it has, and none for a file a kept name still holds. Two stale sidecars that are one file each report
// its size here; Reclaimed counts it once.
func (s StaleSidecar) Freed() int64 {
	fs := s.files()
	gone := map[string]bool{}
	for _, f := range fs {
		gone[f.path] = true
	}
	return bytesOnce(fs, gone)
}

// listedFile is one listed name, sidecar or companion, as Freed and Reclaimed count it.
type listedFile struct {
	path  string
	bytes int64
	info  os.FileInfo
	kept  bool
}

// files is s's sidecar (unless Absent) and then its companions.
func (s StaleSidecar) files() []listedFile {
	var fs []listedFile
	if !s.Absent {
		fs = append(fs, listedFile{s.Path, s.Bytes, s.info, s.SharedWith != ""})
	}
	for _, c := range s.Companions {
		fs = append(fs, listedFile{c.Path, c.Bytes, c.info, c.kept})
	}
	return fs
}

// bytesOnce is the size of each file among fs (os.SameFile on the listing's FileInfo), counted once, and only when
// every name of it in fs is in gone and none is held by a kept name.
func bytesOnce(fs []listedFile, gone map[string]bool) int64 {
	var total int64
	counted := make([]bool, len(fs))
	for i, f := range fs {
		if counted[i] {
			continue
		}
		all, kept := gone[f.path], f.kept
		for j := i + 1; j < len(fs); j++ {
			if !counted[j] && f.info != nil && fs[j].info != nil && os.SameFile(f.info, fs[j].info) {
				counted[j] = true
				all = all && gone[fs[j].path]
				kept = kept || fs[j].kept
			}
		}
		if all && !kept {
			total += f.bytes
		}
	}
	return total
}

// Listing is what StaleSidecars found under Root (the root it was given, symlinks resolved).
type Listing struct {
	Root  string
	Stale []StaleSidecar // sorted by path
	// Unreadable holds one error per directory or entry below Root that could not be read. The walk went on past each,
	// so Stale may be missing sidecars inside them: a caller reports these rather than calling the listing complete.
	Unreadable []error
}

// versionedSidecar matches a sidecar's versioned name, "<base>.<quant>[.e4h][.ple4].<target>.v<N>.giw" (decoder's
// streamCachePath). A transcode's temp file ends ".tmp.giw", so it does not match: a transcode in progress is never touched.
var versionedSidecar = regexp.MustCompile(`\.v(\d+)\.giw$`)

// staleVersion is the version in name when name is a versioned sidecar's older than current; ok is false otherwise.
func staleVersion(name string, current int) (v int, ok bool) {
	m := versionedSidecar.FindStringSubmatch(name)
	if m == nil {
		return 0, false
	}
	v, err := strconv.Atoi(m[1])
	if err != nil || v >= current {
		return 0, false
	}
	return v, true
}

// companionSuffixes are the files internal/runtime/sidecar and decoder write beside a sidecar at <sidecar><suffix>: the
// verified marker (decoder.GIWVerifiedMarkerPath), the LoRA record (sidecar.LoraSidecar) and its write temp, and the
// weight-scales marker (sidecar.ScalesMarkerPath). TestCompanionSuffixes_matchTheWriters holds them to those writers.
var companionSuffixes = []string{".verified", ".lora.json", ".lora.json.tmp", ".wscales"}

// replacedInfix is sidecar.ReplacedInfix: a bundle a publish moved aside is "<sidecar>.replaced-<pid>-<unix nanos>".
const replacedInfix = ".replaced-"

// companionSidecar is the sidecar name a companion file is named for ("" when name is not a companion's): name with a
// companion suffix, or a moved-aside tail (the last ".replaced-"), cut off. Whether that sidecar is stale is
// staleVersion's call, as for a sidecar.
func companionSidecar(name string) string {
	for _, suf := range companionSuffixes {
		if base, ok := strings.CutSuffix(name, suf); ok {
			return base
		}
	}
	i := strings.LastIndex(name, replacedInfix) // the sidecar's own name may hold the infix too
	if i < 0 {
		return ""
	}
	base, tail := name[:i], name[i+len(replacedInfix):]
	pid, nanos, ok := strings.Cut(tail, "-")
	if !ok || !allDigits(pid) || !allDigits(nanos) {
		return ""
	}
	return base
}

func allDigits(s string) bool {
	return s != "" && strings.Trim(s, "0123456789") == ""
}

// StaleSidecars lists the versioned .giw sidecars under root older than current (decoder.GIWFormatVersion), each with its
// companions, and as Absent entries the companions of a stale sidecar that is already gone. A sidecar at current or newer
// (a newer build's, on the same box) is never listed, nor is a legacy unversioned name, which an older build still reads
// and rewrites, nor any companion of one. It reads names and sizes only. The root is resolved through symlinks first and
// every path listed is under the resolved one. A missing root is an empty listing; a root that is not a directory, or
// cannot be read, is an error. Anything unreadable below the root is in Listing.Unreadable.
func StaleSidecars(root string, current int) (Listing, error) {
	resolved, err := filepath.EvalSymlinks(root)
	if os.IsNotExist(err) {
		return Listing{Root: root}, nil
	}
	if err != nil {
		return Listing{}, err
	}
	fi, err := os.Stat(resolved)
	if err != nil {
		return Listing{}, err
	}
	if !fi.IsDir() {
		return Listing{}, fmt.Errorf("%s is not a directory", root)
	}
	l := Listing{Root: resolved}
	byPath := map[string]*StaleSidecar{}
	unreadable := map[string]bool{} // a sidecar name already in l.Unreadable, so it is reported once
	var companions []Companion
	err = filepath.WalkDir(resolved, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			if p == resolved {
				return err
			}
			l.Unreadable = append(l.Unreadable, err)
			return nil
		}
		if p == resolved {
			return nil
		}
		if _, ok := staleVersion(companionSidecar(d.Name()), current); ok {
			// Listed whatever it is, so that one removal refuses (a directory, a symlink) is reported, not passed over.
			c := Companion{Path: p}
			if d.Type().IsRegular() {
				info, err := d.Info()
				if err != nil {
					l.Unreadable = append(l.Unreadable, err)
					return nil
				}
				c.Bytes, c.info = info.Size(), withIdentity(info)
			}
			companions = append(companions, c)
			if d.IsDir() {
				return fs.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}
		v, ok := staleVersion(d.Name(), current)
		if !ok {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			unreadable[p] = true
			l.Unreadable = append(l.Unreadable, err)
			return nil
		}
		byPath[p] = &StaleSidecar{Path: p, Version: v, Bytes: info.Size(), info: withIdentity(info)}
		return nil
	})
	if err != nil {
		return Listing{}, err
	}
	for _, c := range companions {
		side := filepath.Join(filepath.Dir(c.Path), companionSidecar(filepath.Base(c.Path)))
		s := byPath[side]
		if s == nil {
			// The sidecar is not a regular file here: either it is gone, and the companion is an orphan, or it is
			// something else (a symlink, a directory), and the companion is left with it.
			if _, err := os.Lstat(side); !errors.Is(err, fs.ErrNotExist) {
				if err != nil && !unreadable[side] {
					unreadable[side] = true
					l.Unreadable = append(l.Unreadable, err)
				}
				continue
			}
			v, _ := staleVersion(filepath.Base(side), current)
			s = &StaleSidecar{Path: side, Version: v, Absent: true}
			byPath[side] = s
		}
		s.Companions = append(s.Companions, c)
	}
	going := map[string]bool{} // every name the prune removes: a hard link among them is not a kept name
	for p, s := range byPath {
		if !s.Absent {
			going[p] = true
		}
		for _, c := range s.Companions {
			going[c.Path] = true
		}
	}
	for p, s := range byPath {
		if !s.Absent {
			s.SharedWith = sameFileIn(p, going)
		}
		for i, c := range s.Companions {
			s.Companions[i].kept = c.info != nil && sameFileIn(c.Path, going) != ""
		}
		slices.SortFunc(s.Companions, func(a, b Companion) int { return cmp.Compare(a.Path, b.Path) })
		l.Stale = append(l.Stale, *s)
	}
	slices.SortFunc(l.Stale, func(a, b StaleSidecar) int { return cmp.Compare(a.Path, b.Path) })
	return l, nil
}

// withIdentity is info with its file identity loaded now, while the file is there. On Windows a FileInfo from a directory
// read of a volume without file ids (FILE_FULL_DIR_INFO) loads it on first os.SameFile by opening the path, which fails
// once the file is removed, and Reclaimed compares identities after the removal.
func withIdentity(info os.FileInfo) os.FileInfo {
	_ = os.SameFile(info, info)
	return info
}

// Reclaimed is the disk that removing removed (from listed, the listing it came from, each entry's Companions cut to the
// ones actually removed, Absent set when its sidecar was not) returns: the size of each listed file, sidecar or
// companion, once however many listed names it has, and only when every listed name of it is in removed and no kept
// name holds it. Same file means os.SameFile on the listing's FileInfo: device and inode on Unix.
func Reclaimed(listed, removed []StaleSidecar) int64 {
	gone := map[string]bool{}
	for _, s := range removed {
		for _, f := range s.files() {
			gone[f.path] = true
		}
	}
	var all []listedFile
	for _, s := range listed {
		all = append(all, s.files()...)
	}
	return bytesOnce(all, gone)
}

// sameFileIn is the name of a file beside p, not in going, that is the same file as p ("" for none).
func sameFileIn(p string, going map[string]bool) string {
	pi, err := os.Stat(p)
	if err != nil {
		return ""
	}
	dir := filepath.Dir(p)
	ents, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	for _, e := range ents {
		q := filepath.Join(dir, e.Name())
		if q == p || going[q] || !e.Type().IsRegular() {
			continue
		}
		if qi, err := os.Stat(q); err == nil && os.SameFile(pi, qi) {
			return e.Name()
		}
	}
	return ""
}

// RemoveStaleSidecar deletes s (unless Absent) and then its companions, and returns the paths it removed, in order, even
// when it also returns an error. A sidecar that cannot be removed stops it with nothing removed; a companion that cannot be
// removed is in the returned error (errors.Join, one per path) and the rest are still tried; a refusal or a stop is one
// error that is not a join. It refuses (removing nothing) unless s.Path is a clean path (filepath.Clean leaves it as it is)
// to a stale versioned sidecar name inside root (both resolved through symlinks), and every companion's path is s.Path
// followed by a name tail with no separator that makes a companion's name for it. A path that differs only once ".." is
// cleaned lexically can resolve through a symlink to another directory, so neither is compared after cleaning. Just before each removal it re-reads the name with Lstat and refuses one that is no longer
// a regular file (replaced by a symlink or a directory since the listing). That narrows the window between listing and
// removal; it does not close it, since a rename between the Lstat and the remove is still possible. Run it only on a
// cache no load is writing.
func RemoveStaleSidecar(root string, s StaleSidecar, current int) ([]string, error) {
	refuse := func(p string) error { return &os.PathError{Op: "prune", Path: p, Err: os.ErrInvalid} }
	side := filepath.Base(s.Path)
	if _, ok := staleVersion(side, current); !ok || filepath.Clean(s.Path) != s.Path {
		return nil, refuse(s.Path)
	}
	for _, c := range s.Companions {
		tail, ok := strings.CutPrefix(c.Path, s.Path)
		if !ok || strings.ContainsAny(tail, "/"+string(filepath.Separator)) || companionSidecar(side+tail) != side {
			return nil, refuse(c.Path)
		}
	}
	if !insideRoot(root, s.Path) {
		return nil, refuse(s.Path)
	}
	var removed []string
	if !s.Absent {
		if err := removeRegular(s.Path); err != nil {
			return nil, err
		}
		removed = append(removed, s.Path)
	}
	var errs []error
	for _, c := range s.Companions {
		if err := removeRegular(c.Path); err != nil {
			if !errors.Is(err, fs.ErrNotExist) {
				errs = append(errs, err)
			}
			continue
		}
		removed = append(removed, c.Path)
	}
	return removed, errors.Join(errs...)
}

// insideRoot reports whether p's directory, resolved through symlinks, is root or below it.
func insideRoot(root, p string) bool {
	r, err := filepath.EvalSymlinks(root)
	if err != nil {
		return false
	}
	d, err := filepath.EvalSymlinks(filepath.Dir(p))
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(r, d)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

// removeRegular removes p when it is a regular file now, and refuses anything else.
func removeRegular(p string) error {
	fi, err := os.Lstat(p)
	if err != nil {
		return err
	}
	if !fi.Mode().IsRegular() {
		return &os.PathError{Op: "prune", Path: p, Err: os.ErrInvalid}
	}
	return os.Remove(p)
}
