package pull

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
)

// resolved is p with every symlink resolved (on macOS t.TempDir is under /var, a symlink to /private/var; on Windows
// it may carry an 8.3 short name), the form StaleSidecars reports paths in.
func resolved(t *testing.T, p string) string {
	t.Helper()
	r, err := filepath.EvalSymlinks(p)
	if err != nil {
		t.Fatalf("EvalSymlinks(%s): %v", p, err)
	}
	return r
}

// resolvedAll is resolved over ps.
func resolvedAll(t *testing.T, ps []string) []string {
	t.Helper()
	out := make([]string, len(ps))
	for i, p := range ps {
		out[i] = resolved(t, p)
	}
	return out
}

// listStale is StaleSidecars that fails the test on an error or an unreadable directory.
func listStale(t *testing.T, root string, current int) []StaleSidecar {
	t.Helper()
	l, err := StaleSidecars(root, current)
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Unreadable) != 0 {
		t.Fatalf("StaleSidecars(%s): unreadable %v", root, l.Unreadable)
	}
	return l.Stale
}

// pruneFixture lays out a cache holding every name prune-sidecars must tell apart, at current version 17, and returns the
// stale sidecars' paths, the paths that stay, and the stale sidecars' companions.
func pruneFixture(t *testing.T, root string) (stale, kept, companions []string) {
	t.Helper()
	write := func(rel string, n int) string {
		t.Helper()
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	kept = []string{
		write("o/r/m-Q4_K_M.gguf", 100),
		write("o/r/m-Q4_K_M.int4.cpu.v17.giw", 40),             // the current version
		write("o/r/m-Q4_K_M.int4.cpu.v17.giw.verified", 1),     // its marker
		write("o/r/m-Q4_K_M.int4.cpu.v18.giw", 41),             // a newer build's
		write("o/r/m-Q4_K_M.int4.cpu.giw", 39),                 // a legacy unversioned name, which an older build still reads
		write("o/r/m-Q4_K_M.int4.cpu.v16.tmp.giw", 5),          // a transcode in progress
		write("o/r/m-Q4_K_M.int4.cpu.v16.4242-c0f.tmp.giw", 5), // a transcode in progress, by its unique name
		write("o/r/m-Q4_K_M.int4.cpu.v17.giw.replaced-1-2", 5), // moved aside by a publish of the current version
		write("o/r/m-Q4_K_M.int4.cpu.v17.giw.lora.json", 2),    // the current version's companions
		write("o/r/m-Q4_K_M.int4.cpu.v17.giw.wscales", 2),
		write("o/r/m-Q4_K_M.int4.cpu.v18.giw.wscales", 2), // a newer build's
		write("o/r/m-Q4_K_M.int4.cpu.giw.lora.json", 2),   // the legacy name's
		write("o/r/hand-built.giw.lora.json", 2),          // a hand-named bundle's
		write("o/r/adapter.lora.json", 2),                 // look-alikes: no versioned sidecar name in front
		write("o/r/m-Q4_K_M.int4.cpu.v16.lora.json", 2),
		write("o/r/m-Q4_K_M.int4.cpu.v16.giw.wscales.bak", 2),
		write("o/r/m-Q4_K_M.int4.cpu.v16.giw.replaced-a-b", 2),
		write("o/ckpt.int8.canonical.v17.giw", 30), // a checkpoint directory's sidecar, current
	}
	stale = []string{
		write("o/r/m-Q4_K_M.int4.cpu.v16.giw", 38),
		write("o/r/m-Q4_K_M.int4.e4h.metal.v9.giw", 37),
		write("o/ckpt.int8.canonical.v14.giw", 29),
	}
	companions = []string{ // removed with their sidecar, or as orphans of one already gone
		write("o/r/m-Q4_K_M.int4.cpu.v16.giw.verified", 1),
		write("o/r/m-Q4_K_M.int4.cpu.v16.giw.lora.json", 3),
		write("o/r/m-Q4_K_M.int4.cpu.v16.giw.lora.json.tmp", 3),
		write("o/r/m-Q4_K_M.int4.cpu.v16.giw.wscales", 3),
		write("o/r/m-Q4_K_M.int4.cpu.v16.giw.replaced-1-2", 5),
		write("o/r/m-Q4_K_M.int4.cpu.v15.giw.replaced-1-2", 5), // orphans: no v15 sidecar
		write("o/r/m-Q4_K_M.int4.cpu.v15.giw.wscales", 3),
	}
	return stale, kept, companions
}

// TestStaleSidecars lists exactly the versioned sidecars older than the current version, with their sizes and companions,
// the orphaned companions of one already gone under its name, and none of the names a prune must never touch.
func TestStaleSidecars(t *testing.T) {
	root := t.TempDir()
	stale, _, companions := pruneFixture(t, root)
	got := listStale(t, root, 17)
	orphanOf := resolved(t, filepath.Join(root, "o", "r")) + string(filepath.Separator) + "m-Q4_K_M.int4.cpu.v15.giw"
	var paths, comps []string
	for _, s := range got {
		paths = append(paths, s.Path)
		for _, c := range s.Companions {
			comps = append(comps, c.Path)
		}
	}
	want := append(resolvedAll(t, stale), orphanOf)
	slices.Sort(want)
	if !slices.Equal(paths, want) {
		t.Fatalf("StaleSidecars = %v, want %v", paths, want)
	}
	wantComps := resolvedAll(t, companions)
	slices.Sort(wantComps)
	slices.Sort(comps)
	if !slices.Equal(comps, wantComps) {
		t.Fatalf("companions = %v, want %v", comps, wantComps)
	}
	for _, s := range got {
		switch s.Path {
		case resolved(t, stale[0]):
			if s.Version != 16 || s.Bytes != 38 || s.Absent || len(s.Companions) != 5 || s.Freed() != 38+1+3+3+3+5 {
				t.Errorf("v16 sidecar: %+v, want version 16, 38 bytes, 5 companions, 53 freed", s)
			}
		case orphanOf:
			if s.Version != 15 || !s.Absent || s.Bytes != 0 || len(s.Companions) != 2 || s.Freed() != 8 {
				t.Errorf("v15 orphans: %+v, want version 15, absent, 2 companions, 8 freed", s)
			}
		}
	}
	if n := Reclaimed(got, got); n != 38+37+29+15+8 {
		t.Errorf("Reclaimed(all) = %d, want %d", n, 38+37+29+15+8)
	}
}

// TestRemoveStaleSidecar_keepsEverythingElse is the -apply gate: removing every listed sidecar deletes those and their
// companions (orphans included), and leaves the companions of every name that stays, look-alikes, the current version, a newer one, the legacy name, a temp transcode and the source as they were.
func TestRemoveStaleSidecar_keepsEverythingElse(t *testing.T) {
	root := t.TempDir()
	stale, kept, companions := pruneFixture(t, root)
	got := listStale(t, root, 17)
	for _, s := range got {
		if _, err := RemoveStaleSidecar(root, s, 17); err != nil {
			t.Fatalf("RemoveStaleSidecar(%s): %v", s.Path, err)
		}
	}
	for _, p := range append(slices.Clone(stale), companions...) {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Errorf("%s survived the prune (stat err %v)", p, err)
		}
	}
	for _, p := range kept {
		if _, err := os.Stat(p); err != nil {
			t.Errorf("%s was touched by the prune: %v", p, err)
		}
	}
	if again := listStale(t, root, 17); len(again) != 0 {
		t.Errorf("after the prune, still stale: %+v", again)
	}
}

// TestRemoveStaleSidecar_refusesTheCurrentVersion: a StaleSidecar naming a current or newer file (a caller's mistake, or a
// listing older than the build) is refused, and the file stays.
func TestRemoveStaleSidecar_refusesTheCurrentVersion(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"m.int4.cpu.v17.giw", "m.int4.cpu.v18.giw", "m.int4.cpu.giw"} {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := RemoveStaleSidecar(dir, StaleSidecar{Path: p, Version: 1}, 17); err == nil {
			t.Errorf("RemoveStaleSidecar(%s) at current 17 succeeded, want a refusal", name)
		}
		if _, err := os.Stat(p); err != nil {
			t.Errorf("%s removed: %v", name, err)
		}
	}
}

// TestStaleSidecars_hardLinkFreesNothing: a stale sidecar that is the same file as a name that stays (a legacy name a
// build adopted by hard link) is listed, and its Freed is 0.
func TestStaleSidecars_hardLinkFreesNothing(t *testing.T) {
	dir := t.TempDir()
	legacy := filepath.Join(dir, "m.int4.cpu.giw")
	old := filepath.Join(dir, "m.int4.cpu.v16.giw")
	if err := os.WriteFile(legacy, make([]byte, 50), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(legacy, old); err != nil {
		t.Skipf("no hard links here: %v", err)
	}
	got := listStale(t, dir, 17)
	if len(got) != 1 || got[0].SharedWith != "m.int4.cpu.giw" || got[0].Freed() != 0 || Reclaimed(got, got) != 0 {
		t.Fatalf("StaleSidecars = %+v, want the v16 name, shared with the legacy one, freeing 0", got)
	}
}

// TestStaleSidecars_noRoot: a cache that does not exist yet is an empty list.
func TestStaleSidecars_noRoot(t *testing.T) {
	got, err := StaleSidecars(filepath.Join(t.TempDir(), "absent"), 17)
	if err != nil || len(got.Stale) != 0 || len(got.Unreadable) != 0 {
		t.Fatalf("StaleSidecars(absent) = %+v, %v; want empty, nil", got, err)
	}
}

// TestStaleSidecars_rootIsAFile: a root that is a regular file (a -dir naming a model file, say) is an error, not an
// empty listing that reads as "nothing to prune".
func TestStaleSidecars_rootIsAFile(t *testing.T) {
	f := filepath.Join(t.TempDir(), "m.int4.cpu.v16.giw")
	if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := StaleSidecars(f, 17); err == nil || !strings.Contains(err.Error(), "not a directory") {
		t.Fatalf("StaleSidecars(<file>) = %+v, %v; want a not-a-directory error", got, err)
	}
}

// TestStaleSidecars_rootUnreadable: a root directory that cannot be read is an error.
func TestStaleSidecars_rootUnreadable(t *testing.T) {
	skipWithoutPermissions(t)
	root := t.TempDir()
	if err := os.Chmod(root, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(root, 0o755) })
	if got, err := StaleSidecars(root, 17); err == nil {
		t.Fatalf("StaleSidecars(<unreadable>) = %+v, nil; want an error", got)
	}
}

// TestStaleSidecars_unreadableSubdirReported: a directory below the root that cannot be read is named in Unreadable, and
// what the rest of the walk found is still listed.
func TestStaleSidecars_unreadableSubdirReported(t *testing.T) {
	skipWithoutPermissions(t)
	root := t.TempDir()
	stale, _, _ := pruneFixture(t, root)
	locked := filepath.Join(root, "locked")
	if err := os.MkdirAll(locked, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(locked, "m.int4.cpu.v16.giw"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(locked, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })
	l, err := StaleSidecars(root, 17)
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Stale) != len(stale)+1 { // +1: the v15 orphans' entry
		t.Errorf("listed %d stale, want %d (the readable ones)", len(l.Stale), len(stale)+1)
	}
	if len(l.Unreadable) != 1 || !strings.Contains(l.Unreadable[0].Error(), "locked") {
		t.Errorf("Unreadable = %v, want the one locked directory", l.Unreadable)
	}
}

// skipWithoutPermissions skips where a mode-0 directory stays readable: Windows ignores the mode, and root reads anything.
func skipWithoutPermissions(t *testing.T) {
	t.Helper()
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("directory permissions do not deny reads here")
	}
}

// TestStaleSidecars_symlinkedRoot: a root that is a symlink to the cache is walked as the cache, not skipped as one entry.
func TestStaleSidecars_symlinkedRoot(t *testing.T) {
	base := t.TempDir()
	real := filepath.Join(base, "real")
	stale, _, _ := pruneFixture(t, real)
	link := filepath.Join(base, "link")
	if err := os.Symlink(real, link); err != nil {
		t.Skipf("no symlinks here: %v", err)
	}
	got := listStale(t, link, 17)
	if len(got) != len(stale)+1 { // +1: the v15 orphans' entry
		t.Fatalf("StaleSidecars(symlink) listed %d, want %d: %+v", len(got), len(stale)+1, got)
	}
	for _, s := range got {
		if _, err := RemoveStaleSidecar(link, s, 17); err != nil {
			t.Errorf("RemoveStaleSidecar(%s) through the symlinked root: %v", s.Path, err)
		}
	}
}

// TestRemoveStaleSidecar_refusesABadCompanion: a companion that is not a file beside the sidecar named for it (another
// file, one outside the root, a look-alike, a current sidecar's) is refused before anything is removed.
func TestRemoveStaleSidecar_refusesABadCompanion(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "cache")
	if err := os.MkdirAll(filepath.Join(root, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(root, "m.int4.cpu.v16.giw")
	bad := []string{
		filepath.Join(root, "m.gguf"),
		filepath.Join(base, "precious"),
		p + ".verified.bak",
		filepath.Join(root, "m.int4.cpu.v17.giw.lora.json"),
		filepath.Join(root, "m.int4.cpu.v15.giw.wscales"),
		filepath.Join(root, "sub", "m.int4.cpu.v16.giw.wscales"),
	}
	for _, f := range append([]string{p}, bad...) {
		if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, c := range bad {
		s := StaleSidecar{Path: p, Version: 16, Companions: []Companion{{Path: c}}}
		if _, err := RemoveStaleSidecar(root, s, 17); err == nil {
			t.Errorf("RemoveStaleSidecar with companion %s succeeded, want a refusal", c)
		}
	}
	for _, f := range append([]string{p}, bad...) {
		if _, err := os.Stat(f); err != nil {
			t.Errorf("%s removed: %v", f, err)
		}
	}
}

// TestRemoveStaleSidecar_refusesOutsideTheRoot: a stale-named sidecar outside the root it is given is refused.
func TestRemoveStaleSidecar_refusesOutsideTheRoot(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "cache")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(base, "m.int4.cpu.v16.giw")
	if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := RemoveStaleSidecar(root, StaleSidecar{Path: p, Version: 16}, 17); err == nil {
		t.Error("RemoveStaleSidecar outside its root succeeded, want a refusal")
	}
	if _, err := os.Stat(p); err != nil {
		t.Errorf("%s removed: %v", p, err)
	}
}

// TestRemoveStaleSidecar_refusesAReplacedPath: a listed path that is no longer a regular file when removal comes (here a
// symlink put in its place since the listing) is refused, and the symlink's target stays.
func TestRemoveStaleSidecar_refusesAReplacedPath(t *testing.T) {
	root := t.TempDir()
	p := filepath.Join(root, "m.int4.cpu.v16.giw")
	if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	got := listStale(t, root, 17)
	if len(got) != 1 {
		t.Fatalf("StaleSidecars = %+v", got)
	}
	target := filepath.Join(root, "m.gguf")
	if err := os.WriteFile(target, []byte("model"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(p); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, p); err != nil {
		t.Skipf("no symlinks here: %v", err)
	}
	if _, err := RemoveStaleSidecar(root, got[0], 17); err == nil {
		t.Error("RemoveStaleSidecar of a path now a symlink succeeded, want a refusal")
	}
	if _, err := os.Lstat(p); err != nil {
		t.Errorf("the symlink was removed: %v", err)
	}
}

// TestReclaimed_staleHardLinksCountOnce: two stale names that are one file (hard-linked to each other, no kept name
// sharing it) reclaim its bytes once, and only when both are removed.
func TestReclaimed_staleHardLinksCountOnce(t *testing.T) {
	dir := t.TempDir()
	a := filepath.Join(dir, "m.int4.cpu.v15.giw")
	b := filepath.Join(dir, "m.int4.cpu.v16.giw")
	if err := os.WriteFile(a, make([]byte, 50), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(a, b); err != nil {
		t.Skipf("no hard links here: %v", err)
	}
	got := listStale(t, dir, 17)
	if len(got) != 2 {
		t.Fatalf("StaleSidecars = %+v, want both names", got)
	}
	if n := Reclaimed(got, got); n != 50 {
		t.Errorf("Reclaimed(both removed) = %d, want 50 (one file)", n)
	}
	if n := Reclaimed(got, got[:1]); n != 0 {
		t.Errorf("Reclaimed(one name removed) = %d, want 0 (the other name keeps the file)", n)
	}
}

// TestRemoveStaleSidecar_reportsWhatWasRemoved: when a companion's removal fails after the sidecar is gone, the result
// names the sidecar and every other companion as removed and returns that companion's error.
func TestRemoveStaleSidecar_reportsWhatWasRemoved(t *testing.T) {
	root := t.TempDir()
	p := filepath.Join(root, "m.int4.cpu.v16.giw")
	for _, f := range []string{p, p + ".lora.json", p + ".wscales"} {
		if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// A marker that is a directory: listed (it is named for the sidecar), and refused at removal.
	if err := os.MkdirAll(filepath.Join(p+".verified", "x"), 0o755); err != nil {
		t.Fatal(err)
	}
	got := listStale(t, root, 17)
	if len(got) != 1 || len(got[0].Companions) != 3 {
		t.Fatalf("StaleSidecars = %+v, want the sidecar with its three companions", got)
	}
	s := got[0]
	removed, err := RemoveStaleSidecar(root, s, 17)
	if err == nil || !strings.Contains(err.Error(), ".verified") {
		t.Fatalf("RemoveStaleSidecar with an unremovable marker returned %v, want the marker's error", err)
	}
	if want := []string{s.Path, s.Path + ".lora.json", s.Path + ".wscales"}; !slices.Equal(removed, want) {
		t.Errorf("removed = %v, want %v", removed, want)
	}
	for _, f := range []string{p, p + ".lora.json", p + ".wscales"} {
		if _, err := os.Lstat(f); !os.IsNotExist(err) {
			t.Errorf("%s is still there (lstat err %v)", f, err)
		}
	}
}

// TestStaleSidecars_companionOfAnOddSidecarStays: a stale name that is not a regular file (a directory here) is not a
// sidecar to prune, and the companions named for it are not orphans: all stay unlisted.
func TestStaleSidecars_companionOfAnOddSidecarStays(t *testing.T) {
	root := t.TempDir()
	p := filepath.Join(root, "m.int4.cpu.v16.giw")
	if err := os.MkdirAll(p, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p+".wscales", []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := listStale(t, root, 17); len(got) != 0 {
		t.Fatalf("StaleSidecars = %+v, want nothing", got)
	}
}

// TestCompanionSuffixes_matchTheWriters holds the companion names to their writers where a writer exports its name: the
// verified marker, the LoRA record and the weight-scales marker come from their path functions, so renaming one of those
// fails here. The LoRA record's write temp and a moved-aside copy are named inside sidecar's writeLoraRecord and
// PublishGIW, which export no name function: those two entries spell the names as those functions build them, and only
// the infix is held to sidecar.ReplacedInfix. A change to how either composes its name, or a new companion writer, is not
// caught here.
func TestCompanionSuffixes_matchTheWriters(t *testing.T) {
	const side = "m.int4.cpu.v16.giw"
	writers := map[string]string{
		"decoder.GIWVerifiedMarkerPath": decoder.GIWVerifiedMarkerPath(side),
		"sidecar.LoraSidecar":           sidecar.LoraSidecar(side),
		"sidecar.LoraSidecar temp":      sidecar.LoraSidecar(side) + ".tmp",
		"sidecar.ScalesMarkerPath":      sidecar.ScalesMarkerPath(side),
		"sidecar.ReplacedInfix":         side + sidecar.ReplacedInfix + "4242-1700000000000000000",
	}
	for who, name := range writers {
		if got := companionSidecar(name); got != side {
			t.Errorf("%s writes %s; companionSidecar gives %q, want %q", who, name, got, side)
		}
	}
	if replacedInfix != sidecar.ReplacedInfix {
		t.Errorf("replacedInfix %q, sidecar.ReplacedInfix %q", replacedInfix, sidecar.ReplacedInfix)
	}
}

// TestRemoveStaleSidecar_refusesADotDotPathThroughASymlink: a path that names the sidecar's directory only once ".." is
// cleaned lexically, but that the OS resolves through a symlink to a directory outside the root, is refused before
// anything is removed, as a companion and as the sidecar itself, and the file outside the root stays.
func TestRemoveStaleSidecar_refusesADotDotPathThroughASymlink(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "cache")
	const name = "m.int4.cpu.v16.giw"
	for _, d := range []string{filepath.Join(root, "d"), filepath.Join(base, "outside", "inner"), filepath.Join(base, "outside", "d")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(filepath.Join(base, "outside", "inner"), filepath.Join(root, "link")); err != nil {
		t.Skipf("no symlinks here: %v", err)
	}
	side := filepath.Join(root, "d", name)
	victims := []string{filepath.Join(base, "outside", "d", name), filepath.Join(base, "outside", "d", name+".wscales")}
	for _, f := range append([]string{side}, victims...) {
		if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// root/link/../d/<name> is root/d/<name> to filepath.Dir, and outside/d/<name> to the OS.
	dotdot := root + string(filepath.Separator) + "link" + string(filepath.Separator) + ".." + string(filepath.Separator) +
		"d" + string(filepath.Separator) + name
	cases := map[string]StaleSidecar{
		"companion": {Path: side, Version: 16, Companions: []Companion{{Path: dotdot + ".wscales"}}},
		"sidecar":   {Path: dotdot, Version: 16},
	}
	for what, s := range cases {
		if removed, err := RemoveStaleSidecar(root, s, 17); !errors.Is(err, os.ErrInvalid) || len(removed) != 0 {
			t.Errorf("%s through a symlink and ..: removed %v, err %v; want a refusal (ErrInvalid) that removes nothing", what, removed, err)
		}
	}
	for _, f := range append([]string{side}, victims...) {
		if _, err := os.Stat(f); err != nil {
			t.Errorf("%s removed: %v", f, err)
		}
	}
}

// TestCompanionSidecar_nameHoldingTheInfix: a sidecar whose own name contains ".replaced-" still owns the copy a publish
// moved aside, which is cut at its last ".replaced-".
func TestCompanionSidecar_nameHoldingTheInfix(t *testing.T) {
	const side = "x.replaced-1-2.int4.cpu.v16.giw"
	if got := companionSidecar(side + ".replaced-41-1700000000"); got != side {
		t.Errorf("companionSidecar(%s.replaced-41-1700000000) = %q, want %q", side, got, side)
	}
	if got := companionSidecar("x.replaced-1-2.int4.cpu.v16.giw"); got != "" {
		t.Errorf("companionSidecar(the sidecar itself) = %q, want \"\"", got)
	}
}

// TestStaleSidecars_unreadableSidecarNameReported: when the name a listed companion is for cannot be looked up (its
// directory lists but denies search), the listing reports that name once in Unreadable instead of dropping the companions.
func TestStaleSidecars_unreadableSidecarNameReported(t *testing.T) {
	skipWithoutPermissions(t)
	root := t.TempDir()
	dir := filepath.Join(root, "d")
	// Companions that are directories are listed without a stat of their own; their sidecar is not there.
	for _, c := range []string{"m.int4.cpu.v16.giw.verified", "m.int4.cpu.v16.giw.wscales"} {
		if err := os.MkdirAll(filepath.Join(dir, c), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Chmod(dir, 0o444); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
	l, err := StaleSidecars(root, 17)
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Stale) != 0 || len(l.Unreadable) != 1 || !strings.Contains(l.Unreadable[0].Error(), "m.int4.cpu.v16.giw") {
		t.Errorf("StaleSidecars = stale %+v, unreadable %v; want the sidecar name reported unreadable", l.Stale, l.Unreadable)
	}
}

// TestStaleSidecars_companionHardLinkedToAKeptFile: a moved-aside copy that is the same file as a name that stays frees
// nothing, so neither Freed nor Reclaimed counts its bytes.
func TestStaleSidecars_companionHardLinkedToAKeptFile(t *testing.T) {
	dir := t.TempDir()
	cur := filepath.Join(dir, "m.int4.cpu.v17.giw")
	old := filepath.Join(dir, "m.int4.cpu.v16.giw")
	if err := os.WriteFile(cur, make([]byte, 50), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(old, make([]byte, 30), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(cur, old+".replaced-1-2"); err != nil {
		t.Skipf("no hard links here: %v", err)
	}
	got := listStale(t, dir, 17)
	if len(got) != 1 || len(got[0].Companions) != 1 {
		t.Fatalf("StaleSidecars = %+v, want the v16 sidecar with its moved-aside copy", got)
	}
	if f, r := got[0].Freed(), Reclaimed(got, got); f != 30 || r != 30 {
		t.Errorf("Freed %d, Reclaimed %d; want 30 each (the copy is the kept v17 file)", f, r)
	}
}

// TestStaleSidecars_sidecarHardLinkedToItsCompanion: a stale sidecar that is the same file as its own companion is not
// shared with a name that stays (both go), and its bytes are counted once.
func TestStaleSidecars_sidecarHardLinkedToItsCompanion(t *testing.T) {
	dir := t.TempDir()
	old := filepath.Join(dir, "m.int4.cpu.v16.giw")
	if err := os.WriteFile(old, make([]byte, 30), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(old, old+".replaced-1-2"); err != nil {
		t.Skipf("no hard links here: %v", err)
	}
	got := listStale(t, dir, 17)
	if len(got) != 1 || len(got[0].Companions) != 1 {
		t.Fatalf("StaleSidecars = %+v, want the v16 sidecar with its moved-aside copy", got)
	}
	if s := got[0]; s.SharedWith != "" || s.Freed() != 30 || Reclaimed(got, got) != 30 {
		t.Errorf("SharedWith %q, Freed %d, Reclaimed %d; want \"\", 30, 30 (one file, both names removed)",
			s.SharedWith, s.Freed(), Reclaimed(got, got))
	}
	onlySidecar, onlyCopy := got[0], got[0]
	onlySidecar.Companions = nil
	onlyCopy.Absent = true
	for what, removed := range map[string]StaleSidecar{"the sidecar": onlySidecar, "the copy": onlyCopy} {
		if n := Reclaimed(got, []StaleSidecar{removed}); n != 0 {
			t.Errorf("Reclaimed(only %s removed) = %d, want 0 (the other name keeps the file)", what, n)
		}
	}
}

// TestReclaimed_afterTheFilesAreGone: Reclaimed runs after the removal, so the same-file test must not need the files.
// Two stale names of one file, and a sidecar and its own companion that are one file, each reclaim the size once.
func TestReclaimed_afterTheFilesAreGone(t *testing.T) {
	dir := t.TempDir()
	a := filepath.Join(dir, "m.int4.cpu.v15.giw")
	b := filepath.Join(dir, "m.int4.cpu.v16.giw")
	other := filepath.Join(dir, "n.int4.cpu.v16.giw")
	for _, p := range []string{a, other} {
		if err := os.WriteFile(p, make([]byte, 50), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, l := range [][2]string{{a, b}, {other, other + ".replaced-1-2"}} {
		if err := os.Link(l[0], l[1]); err != nil {
			t.Skipf("no hard links here: %v", err)
		}
	}
	got := listStale(t, dir, 17)
	if len(got) != 3 {
		t.Fatalf("StaleSidecars = %+v, want three entries", got)
	}
	for _, s := range got {
		if _, err := RemoveStaleSidecar(dir, s, 17); err != nil {
			t.Fatalf("RemoveStaleSidecar(%s): %v", s.Path, err)
		}
	}
	if n := Reclaimed(got, got); n != 100 {
		t.Errorf("Reclaimed after removal = %d, want 100 (two files of 50, each under two names)", n)
	}
}

// TestStaleSidecars_unreadableSidecarReportedOnce: a sidecar the walk could not stat, whose name its companion's lookup
// cannot read either, is in Unreadable once.
func TestStaleSidecars_unreadableSidecarReportedOnce(t *testing.T) {
	skipWithoutPermissions(t)
	root := t.TempDir()
	dir := filepath.Join(root, "d")
	if err := os.MkdirAll(filepath.Join(dir, "m.int4.cpu.v16.giw.verified"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "m.int4.cpu.v16.giw"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0o444); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
	l, err := StaleSidecars(root, 17)
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Stale) != 0 || len(l.Unreadable) != 1 {
		t.Errorf("StaleSidecars = stale %+v, unreadable %v; want nothing stale and the sidecar unreadable once", l.Stale, l.Unreadable)
	}
}
