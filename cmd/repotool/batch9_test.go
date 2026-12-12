package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"
)

const clGoFixture = `package svc

import (
	"fmt"
)

// Server serves.
type Server struct {
	addr string
	Port int
}

type Stack[T any] struct{ items []T }

type Pair[K comparable, V any] struct {
	k K
	v V
}

type Alias = Server

type (
	Reader interface{ Read() int }
	Writer interface {
		Write(p []byte) int
	}
)

const Version = "1"

const (
	ModeA = iota
	ModeB
	// ModeC has a doc comment inside the block.
	ModeC
	First, Second = 1, 2
)

var global = 1

var Left, Right = 3, 4

var (
	tableA = []int{
		1, 2,
	}
	tableB = func() int {
		return 2
	}
	_ = fmt.Sprint
)

// NewServer builds one.
func NewServer(addr string) *Server { return &Server{addr: addr} }

func (s *Server) Handle(n int) int {
	var local = 5
	const localConst = 6
	type localType int
	return n + local + localConst
}

func (s Server) Addr() string { return s.addr }

func (*Server) NoName() {}

func (Server) NoNameValue() {}

func (s *Stack[T]) Push(v T) { s.items = append(s.items, v) }

func (p *Pair[K, V]) Swap() (V, K) { return p.v, p.k }

func Map[T, U any](in []T, f func(T) U) []U { return nil }

func init() {}

const raw = ` + "`" + `
func FakeInRaw() {}
const FakeConstInRaw = 1
type FakeTypeInRaw int
` + "`" + `

/*
func FakeInBlockComment() {}
*/

// func FakeInLineComment() {}

func Last() {}
`

const clPyFixture = `class Tool:
    def run(self):
        return 1

    async def arun(self):
        return 2


def helper():
    return 3


async def ahelper():
    return 4
`

func clTestGit(t *testing.T, repo string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = repo
	cmd.Env = clRepoEnv()
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v in %s: %v\n%s", args, repo, err, string(out))
	}
	return strings.TrimSpace(string(out))
}

func clTestCommitAll(t *testing.T, repo, msg string) string {
	t.Helper()
	clTestGit(t, repo, "add", "-A")
	clTestGit(t, repo, "commit", "-q", "-m", msg, "--allow-empty")
	return clTestGit(t, repo, "rev-parse", "HEAD")
}

type clTestHarness struct {
	t    *testing.T
	repo string
	base string
	ctx  *clCtx
}

func newCLTestHarness(t *testing.T, closeTheDoor bool) *clTestHarness {
	t.Helper()
	repo := t.TempDir()
	clTestGit(t, repo, "init", "-q")
	clTestGit(t, repo, "config", "user.email", "test@example.com")
	clTestGit(t, repo, "config", "user.name", "Test")
	h := &clTestHarness{t: t, repo: repo}
	h.write("pkg/svc.go", clGoFixture)
	h.write("pkg/tool.py", clPyFixture)
	h.base = clTestCommitAll(t, repo, "init")
	h.write("docs/QUEUE.md", "# QUEUE\n\ncommit "+h.base+" — init\n")
	clTestGit(t, repo, "add", "docs/QUEUE.md")
	clTestGit(t, repo, "commit", "-q", "-m", "queue")

	h.ctx = newCLCtx(repo, "")
	h.ctx.closeTheDoor = closeTheDoor
	h.ctx.modcacheSet = true
	h.ctx.modcacheOverride = filepath.Join(repo, "no-module-cache-here")
	rc, out := h.run(true, false)
	if rc != 0 {
		t.Fatalf("bootstrap --update failed (%d): %s", rc, out)
	}
	clTestGit(t, repo, "add", "docs/QUEUE.md", "docs/citation-index.md")
	clTestGit(t, repo, "commit", "-q", "-m", "index")
	h.ctx.resetCaches()
	return h
}

func (h *clTestHarness) write(rel, text string) {
	h.t.Helper()
	p := filepath.Join(h.repo, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		h.t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
		h.t.Fatal(err)
	}
}

func (h *clTestHarness) read(rel string) string {
	h.t.Helper()
	b, err := os.ReadFile(filepath.Join(h.repo, filepath.FromSlash(rel)))
	if err != nil {
		h.t.Fatal(err)
	}
	return string(b)
}

func (h *clTestHarness) doc(text, name string, track bool) {
	h.t.Helper()
	if name == "" {
		name = "task-x.md"
	}
	h.write("docs/"+name, text)
	if track {
		clTestGit(h.t, h.repo, "add", "docs/"+name)
	}
	h.ctx.trackedLoaded = false
}

func (h *clTestHarness) run(update, pinnedMods bool) (int, string) {
	h.t.Helper()
	var buf bytes.Buffer
	h.ctx.out = &buf
	h.ctx.errOut = &buf
	rc := h.ctx.run(update, pinnedMods)
	return rc, buf.String()
}

func (h *clTestHarness) assertGreen(update bool) string {
	h.t.Helper()
	rc, out := h.run(update, false)
	if rc != 0 {
		h.t.Fatalf("expected green, got rc=%d:\n%s", rc, out)
	}
	return out
}

func (h *clTestHarness) assertRed(update bool, needles ...string) string {
	h.t.Helper()
	rc, out := h.run(update, false)
	if rc == 0 {
		h.t.Fatalf("expected red, got green:\n%s", out)
	}
	for _, n := range needles {
		if !strings.Contains(out, n) {
			h.t.Fatalf("missing %q in:\n%s", n, out)
		}
	}
	return out
}

func TestCitationLint_GoDeclarations(t *testing.T) {
	names := clGoDeclarations(clGoFixture)
	want := []string{
		"Server", "Stack", "Pair", "Alias", "Reader", "Writer",
		"Version", "ModeA", "ModeB", "ModeC", "First", "Second",
		"global", "Left", "Right", "tableA", "tableB", "raw",
		"NewServer", "Map", "init", "Last",
		"Server.Handle", "Server.Addr", "Server.NoName", "Server.NoNameValue", "Stack.Push", "Pair.Swap",
	}
	for _, w := range want {
		if !names[w] {
			t.Errorf("missing declaration %q", w)
		}
	}
	for _, fake := range []string{
		"FakeInRaw", "FakeConstInRaw", "FakeTypeInRaw", "FakeInBlockComment", "FakeInLineComment",
		"local", "localConst", "localType", "addr", "Port", "Read", "Write", "_", "Handle", "Push",
	} {
		if names[fake] {
			t.Errorf("look-alike %q must not count as a declaration", fake)
		}
	}

	pyNames := clPyDeclarations(clPyFixture)
	for _, w := range []string{"Tool", "Tool.run", "Tool.arun", "helper", "ahelper"} {
		if !pyNames[w] {
			t.Errorf("missing python declaration %q", w)
		}
	}
	if pyNames["run"] {
		t.Errorf("python method 'run' must be Tool.run")
	}

	sample := "see `decoder/x.go:42` and `decoder/x.go:Model.run` and `decoder/x.go` and `a/b.py:helper`"
	if pm := clFindPaths(sample); len(pm) != 1 || pm[0].line != 42 {
		t.Fatalf("paths = %+v", pm)
	}
	if sm := clFindSymbols(sample); len(sm) != 2 || sm[0] != (clSymbolMatch{"decoder/x.go", "Model.run"}) || sm[1] != (clSymbolMatch{"a/b.py", "helper"}) {
		t.Fatalf("symbols = %+v", sm)
	}
	if bm := clFindBares(sample); !reflect.DeepEqual(bm, []string{"decoder/x.go"}) {
		t.Fatalf("bares = %v", bm)
	}

	lines := strings.Split(clGoFixture, "\n")
	lineOf := func(needle string) int {
		for i, l := range lines {
			if strings.Contains(l, needle) {
				return i + 1
			}
		}
		t.Fatalf("needle %q not found", needle)
		return 0
	}
	enc := func(line int) string {
		if d := clEnclosingDeclaration(lines, line); d != nil {
			return d.name
		}
		return ""
	}
	checks := [][2]string{
		{"return n + local", "Server.Handle"},
		{"func (s *Stack[T]) Push", "Stack.Push"},
		{"ModeB", "ModeB"},
		{"tableB = func", "tableB"},
		{"return 2", "tableB"},
		{"// ModeC has a doc comment", "ModeC"},
		{"// NewServer builds one.", "NewServer"},
		{`"fmt"`, ""},
	}
	for _, tc := range checks {
		if got := enc(lineOf(tc[0])); got != tc[1] {
			t.Errorf("enclosing(%q) = %q, want %q", tc[0], got, tc[1])
		}
	}
	if got := enc(1); got != "" {
		t.Errorf("package line enclosing = %q, want empty", got)
	}
}

func TestCitationLint_UntrackedAndLegacyIndex(t *testing.T) {
	t.Run("untracked_doc_skipped_then_reds_once_tracked", func(t *testing.T) {
		h := newCLTestHarness(t, false)
		h.write("pkg.py", "x = 1\ny = 2\n")
		clTestGit(t, h.repo, "add", "pkg.py")
		clTestGit(t, h.repo, "commit", "-q", "-m", "add pkg.py")

		h.doc("see `nonexistent_module_xyz.py:1` for details\n", "task-scratch.md", false)
		out := h.assertGreen(false)
		if !strings.Contains(out, "task-scratch.md") || !strings.Contains(out, "note:") {
			t.Fatalf("expected untracked note:\n%s", out)
		}
		h.assertGreen(true)
		if strings.Contains(h.read("docs/citation-index.md"), "task-scratch.md") {
			t.Fatal("untracked doc must not be indexed")
		}
		clTestGit(t, h.repo, "add", "docs/task-scratch.md")
		h.ctx.trackedLoaded = false
		out = h.assertRed(false, "nonexistent_module_xyz.py")
		if strings.Contains(out, "note:") {
			t.Fatalf("unexpected note when nothing untracked:\n%s", out)
		}
		h.write("docs/task-scratch.md", "see `pkg.py:1` for details\n")
		h.ctx.trackedLoaded = false
		h.assertGreen(true)
		if !strings.Contains(h.read("docs/citation-index.md"), "task-scratch.md") {
			t.Fatal("tracked doc should be indexed")
		}
	})

	t.Run("no_git_degrades_to_lint_everything", func(t *testing.T) {
		h := newCLTestHarness(t, false)
		h.ctx.trackedFilesOverride = func() (map[string]bool, bool) { return nil, false }
		h.doc("see `nonexistent_module_xyz.py:1` for details\n", "task-scratch.md", false)
		h.assertRed(false, "git ls-files unavailable")
	})

	t.Run("content_gone_moved_and_ambiguous", func(t *testing.T) {
		h := newCLTestHarness(t, false)
		h.write("pkg.py", "x = 1\ndef a_real_distinctive_function_name():\n    pass\n")
		h.doc("see `pkg.py:2` for details, and `pkg.py:2-3` for the body\n", "task-scratch.md", true)
		clTestCommitAll(t, h.repo, "pkg+scratch")
		h.ctx.trackedLoaded = false
		h.assertGreen(true)
		if !strings.Contains(h.read("docs/citation-index.md"), "a_real_distinctive_function_name") {
			t.Fatal("missing indexed content")
		}

		// Content gone: --update must refuse and keep old key.
		h.write("pkg.py", "x = 1\ndef a_totally_different_unrelated_name():\n    pass\n")
		h.assertRed(true, "CONTENT GONE", "pkg.py:2", "a_real_distinctive_function_name")
		if strings.Contains(h.read("docs/citation-index.md"), "a_totally_different_unrelated_name") {
			t.Fatal("--update laundered gone content")
		}

		// Moved unchanged: accepted in check mode, repointed by --update.
		h.write("pkg.py", "x = 1\ndef an_inserted_helper_function_one():\ndef an_inserted_helper_function_two():\ndef a_real_distinctive_function_name():\n    pass\n")
		out := h.assertGreen(false)
		if !strings.Contains(out, "MOVED but are unchanged") || !strings.Contains(out, "-> :4") {
			t.Fatalf("expected moved report:\n%s", out)
		}
		h.assertGreen(true)
		docText := h.read("docs/task-scratch.md")
		if !strings.Contains(docText, "`pkg.py:4`") || !strings.Contains(docText, "`pkg.py:4-5`") || strings.Contains(docText, "pkg.py:2") {
			t.Fatalf("prose not repointed:\n%s", docText)
		}
		if out := h.assertGreen(false); strings.Contains(out, "MOVED but are unchanged") {
			t.Fatalf("still reporting moved after --update:\n%s", out)
		}

		// Ambiguous duplicate: red in check and --update (doc now cites line 4, so put duplicates at lines 2 and 3).
		h.write("pkg.py", "x = 1\ndef a_real_distinctive_function_name():\ndef a_real_distinctive_function_name():\ndef something_else_at_line_four():\n    pass\n")
		h.assertRed(false, "AMBIGUOUS")
		h.assertRed(true, "AMBIGUOUS")
	})
}

func TestCitationLint_HookGitDirDoesNotRedirectSiblingLookups(t *testing.T) {
	td := t.TempDir()
	a, b := filepath.Join(td, "a"), filepath.Join(td, "b")
	for _, r := range []string{a, b} {
		if err := os.MkdirAll(r, 0o755); err != nil {
			t.Fatal(err)
		}
		clTestGit(t, r, "init", "-q")
		clTestGit(t, r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "in "+filepath.Base(r))
	}
	sha := clTestGit(t, b, "rev-parse", "HEAD")
	t.Setenv("GIT_DIR", filepath.Join(a, ".git"))
	ctx := newCLCtx(a, "")
	ctx.siblingReposOverride = func() ([]string, error) { return []string{b}, nil }
	subj, status, err := ctx.subjectOf(sha)
	if err != nil || status != clSubjFound || !strings.HasSuffix(subj, "in b") {
		t.Fatalf("subjectOf = (%q, %d, %v), want suffix 'in b'", subj, status, err)
	}
}

func TestCitationLint_SymbolCitationsAndDoor(t *testing.T) {
	t.Run("declared_names_and_mutations", func(t *testing.T) {
		h := newCLTestHarness(t, true)
		h.doc("cites `pkg/svc.go:Server.Handle`, `pkg/svc.go:Stack.Push`, `pkg/svc.go:Pair.Swap`, "+
			"`pkg/svc.go:ModeB`, `pkg/svc.go:Right`, `pkg/svc.go:Reader`, `pkg/svc.go:Map`, "+
			"`pkg/tool.py:Tool.run`, and `pkg/tool.py:helper`.\n", "task-x.md", true)
		h.assertGreen(false)

		h.doc("see `pkg/svc.go:NewServer`\n", "task-x.md", true)
		h.assertGreen(false)
		h.write("pkg/svc.go", strings.Replace(clGoFixture, "func NewServer(", "func BuildServer(", 1))
		h.assertRed(false, "pkg/svc.go:NewServer", "task-x.md")

		h.write("pkg/svc.go", strings.Replace(clGoFixture, "func (s *Server) Handle(", "func (s *Server) Serve(", 1))
		h.doc("see `pkg/svc.go:Server.Handle`\n", "task-x.md", true)
		h.assertRed(false, "Server.Handle")

		h.write("pkg/svc.go", clGoFixture)
		h.doc("see `pkg/svc.go:FakeInRaw`\n", "task-x.md", true)
		h.assertRed(false, "pkg/svc.go:FakeInRaw")

		h.doc("see `pkg/gone.go:Anything`\n", "task-x.md", true)
		h.assertRed(false, "pkg/gone.go")

		// Moving a func within its file stays green.
		h.doc("see `pkg/svc.go:Last` and `pkg/svc.go:NewServer`\n", "task-x.md", true)
		moved := strings.Replace(clGoFixture, "func Last() {}\n", "", 1)
		moved = strings.Replace(moved, "// NewServer builds one.", "func Last() {}\n\n// NewServer builds one.", 1)
		h.write("pkg/svc.go", "// header\n// lines\n"+moved)
		h.assertGreen(false)

		// Python removed method is red.
		h.doc("see `pkg/tool.py:Tool.arun`\n", "task-x.md", true)
		h.assertGreen(false)
		h.write("pkg/tool.py", strings.Replace(clPyFixture, "    async def arun(self):\n        return 2\n", "", 1))
		h.assertRed(false, "pkg/tool.py:Tool.arun")
	})

	t.Run("door_and_verdict_line", func(t *testing.T) {
		h := newCLTestHarness(t, true)
		h.doc("see `pkg/svc.go:60`\n", "live-a.md", true)
		h.doc("see `pkg/svc.go:61` and `pkg/tool.py:2`\n", "live-b.md", true)
		out := h.assertRed(false, "pin this doc (`citations-at`) or name the declaration", "live-a.md", "live-b.md", "pkg/tool.py:2")
		lines := strings.Split(strings.TrimRight(out, "\n"), "\n")
		if !strings.HasPrefix(lines[len(lines)-1], "VERDICT: FAIL — citation lint") {
			t.Fatalf("last line = %q", lines[len(lines)-1])
		}

		h.doc("see `pkg/svc.go:NewServer`\n", "live-a.md", true)
		h.doc("# R\n\n<!-- citations-at: "+h.base+" -->\n\nsee `pkg/svc.go:60`\n", "live-b.md", true)
		out = h.assertGreen(false)
		lines = strings.Split(strings.TrimRight(out, "\n"), "\n")
		if !strings.HasPrefix(lines[len(lines)-1], "VERDICT: PASS — citation lint") {
			t.Fatalf("last line = %q", lines[len(lines)-1])
		}
		_, pout := h.run(false, true)
		if strings.Contains(pout, "VERDICT") {
			t.Fatalf("--pinned-modules must not print VERDICT: %q", pout)
		}
	})
}

func TestCitationLint_PinnedDocs(t *testing.T) {
	pinned := func(base, body string) string {
		return "# A record\n\n<!-- citations-at: " + base + " -->\n\n" + body
	}

	t.Run("pinned_survives_head_changes_and_checks_bounds", func(t *testing.T) {
		h := newCLTestHarness(t, true)
		n := len(strings.Split(strings.TrimRight(clGoFixture, "\n"), "\n"))
		h.doc(pinned(h.base, "the guard is at `pkg/svc.go:60` and `pkg/svc.go:61-62` and `pkg/svc.go:3–10` and `pkg/svc.go:3,10,20`\n"), "rec.md", true)
		h.assertGreen(false)

		// Rewrite HEAD file to 1 line: pinned record stays green.
		h.write("pkg/svc.go", "package svc\n")
		clTestCommitAll(t, h.repo, "rewrite")
		h.assertGreen(false)
		h.assertGreen(true)

		// Past EOF and misplaced marker.
		h.doc(pinned(h.base, "see `pkg/svc.go:9999`\n"), "rec.md", true)
		h.assertRed(false, "past the end")
		h.doc(pinned(h.base, "see `pkg/svc.go:3–9999`\n"), "rec.md", true)
		h.assertRed(false, "past the end")
		h.doc(pinned("deadbeefdeadbeef", "see `pkg/svc.go:3`\n"), "rec.md", true)
		h.assertRed(false, "deadbeef")
		h.doc("# A record\n"+strings.Repeat("\n", 60)+"<!-- citations-at: "+h.base+" -->\nsee `pkg/svc.go:3`\n", "rec.md", true)
		h.assertRed(false, "near the top")

		// Quoted marker in code span / fence is notation, not a pin.
		h.doc("# Scheme\n\n"+strings.Repeat("\n", 60)+"A record carries `<!-- citations-at: <commit> -->` near its top, e.g.\n\n```\n<!-- citations-at: abcdef1 -->\n```\n", "rec.md", true)
		h.assertGreen(false)
		if c, e := clPinnedMarker(h.read("docs/rec.md")); c != "" || e != "" || n < 50 {
			t.Fatalf("quoted marker parsed as (%q, %q)", c, e)
		}
	})

	t.Run("aikit_modcache_sibling_and_pinned_modules", func(t *testing.T) {
		h := newCLTestHarness(t, true)
		h.write("go.mod", "module example.com/goinfer\n\ngo 1.22\n\nrequire github.com/townsendmerino/aikit v9.9.9\n")
		c1 := clTestCommitAll(t, h.repo, "go.mod v9.9.9")
		h.write("go.mod", "module example.com/goinfer\n\ngo 1.22\n\nrequire github.com/townsendmerino/aikit v9.9.10\n")
		c2 := clTestCommitAll(t, h.repo, "go.mod v9.9.10")

		h.doc(pinned(c1, "see `linalg/quant.go:3` and `linalg/quant.go:Quant`\n"), "rec-a.md", true)
		h.doc(pinned(c2, "see `mmap/mmap_unix.go:46`\n"), "rec-b.md", true)
		h.doc(pinned(c2, "see `pkg/svc.go:3`\n"), "rec-c.md", true)

		// Missing module is CANNOT SEARCH.
		h.assertRed(false, "CANNOT SEARCH", "go mod download")

		// --pinned-modules lists exact required versions.
		rc, pout := h.run(false, true)
		if rc != 0 || !reflect.DeepEqual(strings.Fields(pout), []string{"github.com/townsendmerino/aikit@v9.9.10", "github.com/townsendmerino/aikit@v9.9.9"}) {
			t.Fatalf("--pinned-modules: rc=%d out=%q", rc, pout)
		}

		// Populate module cache -> green.
		cache := filepath.Join(h.repo, "mc")
		for _, item := range [][3]string{
			{"v9.9.9", "linalg/quant.go", "package linalg\n\nfunc Quant() {}\n"},
			{"v9.9.10", "mmap/mmap_unix.go", "package mmap\n" + strings.Repeat("// line\n", 60)},
		} {
			f := filepath.Join(cache, "github.com", "townsendmerino", "aikit@"+item[0], filepath.FromSlash(item[1]))
			if err := os.MkdirAll(filepath.Dir(f), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(f, []byte(item[2]), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		h.ctx.modcacheOverride = cache
		h.ctx.pinnedFileCache = map[string]clPinnedHit{}
		h.assertGreen(false)

		// Sibling git repo fallback when modcache is cold.
		sib := filepath.Join(t.TempDir(), "aikit")
		if err := os.MkdirAll(filepath.Join(sib, "linalg"), 0o755); err != nil {
			t.Fatal(err)
		}
		clTestGit(t, sib, "init", "-q")
		clTestGit(t, sib, "config", "user.email", "test@example.com")
		clTestGit(t, sib, "config", "user.name", "Test")
		if err := os.WriteFile(filepath.Join(sib, "linalg", "quant.go"), []byte("package linalg\n\nfunc Quant() {}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		clTestGit(t, sib, "add", "linalg/quant.go")
		clTestGit(t, sib, "commit", "-q", "-m", "add quant")
		clTestGit(t, sib, "tag", "v9.9.9")

		h.ctx.modcacheOverride = filepath.Join(h.repo, "cold-cache")
		h.ctx.siblingReposOverride = func() ([]string, error) { return []string{h.repo, sib}, nil }
		h.ctx.pinnedFileCache = map[string]clPinnedHit{}
		clTestGit(t, h.repo, "rm", "-q", "-f", "docs/rec-b.md")
		h.ctx.trackedLoaded = false
		h.assertGreen(false)
	})
}

func TestCitationLint_NotesCheckout(t *testing.T) {
	h := newCLTestHarness(t, true)
	notes := t.TempDir()
	clTestGit(t, notes, "init", "-q")
	clTestGit(t, notes, "config", "user.email", "test@example.com")
	clTestGit(t, notes, "config", "user.name", "Test")

	nwrite := func(rel, text string, commit bool) {
		p := filepath.Join(notes, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		if commit {
			clTestGit(t, notes, "add", rel)
			clTestGit(t, notes, "commit", "-q", "-m", "add "+rel)
		}
		h.ctx.notesTrackedLoaded = map[string]bool{}
		h.ctx.notesTrackedCache = map[string]map[string]bool{}
	}

	// Without notes: states skip.
	out := h.assertGreen(false)
	if !strings.Contains(out, "no notes checkout") || !strings.Contains(out, "NOT examined here") {
		t.Fatalf("missing no-notes message:\n%s", out)
	}

	// Notes doc with bad symbol reds with notes: prefix; without notes still green.
	nwrite("tasks/task-a.md", "see `pkg/svc.go:NoSuchName`\n", true)
	h.ctx.notesArg = notes
	h.assertRed(false, "notes:tasks/task-a.md|pkg/svc.go:NoSuchName", "SYMBOL GONE")
	h.ctx.notesArg = ""
	h.assertGreen(false)

	// Good symbol, archive excluded, untracked noted.
	nwrite("tasks/task-a.md", "see `pkg/svc.go:NewServer`\n", true)
	nwrite("completed/old.md", "see `pkg/svc.go:NoSuchName` and pkg/svc.go:12\n", true)
	nwrite("tasks/untracked.md", "see `pkg/svc.go:NoSuchName`\n", false)
	h.ctx.notesArg = notes
	out = h.assertGreen(false)
	if !strings.Contains(out, "untracked doc(s) not linted") || !strings.Contains(out, "notes:tasks/untracked.md") {
		t.Fatalf("missing untracked notes notice:\n%s", out)
	}

	// Move queue to notes.
	clTestGit(t, h.repo, "rm", "-q", "docs/QUEUE.md", "docs/citation-index.md")
	clTestGit(t, h.repo, "commit", "-q", "-m", "queue leaves")
	h.ctx.trackedLoaded = false
	nwrite("queues/QUEUE.md", "# QUEUE\n\ncommit "+h.base+" — init\n", true)
	h.assertGreen(true)
	if !clExists(filepath.Join(notes, "queues", "citation-index.md")) || clExists(filepath.Join(h.repo, "docs", "citation-index.md")) {
		t.Fatal("citation-index.md should live in notes/queues/")
	}
	clTestGit(t, notes, "add", "queues/citation-index.md")
	clTestGit(t, notes, "commit", "-q", "-m", "index")
	h.assertGreen(false)

	// Without notes after move: PRIVATE ROWS SKIPPED, update writes nothing.
	h.ctx.notesArg = ""
	out = h.assertGreen(false)
	if !strings.Contains(out, "PRIVATE ROWS SKIPPED") {
		t.Fatalf("missing PRIVATE ROWS SKIPPED:\n%s", out)
	}
	out = h.assertGreen(true)
	if !strings.Contains(out, "no queue, so no index to write") {
		t.Fatalf("missing no-queue update message:\n%s", out)
	}
}

// A name that ends in a decimal model size is not read as a path with a file extension, so the
// gitignored-destination rule passes it; every name that carries an extension is still reported.
func TestCitationLint_GitignoredDestinationModelSize(t *testing.T) {
	h := newCLTestHarness(t, true)
	h.write(".gitignore", "/bin/\n/scratch/\n")
	clTestGit(t, h.repo, "add", ".gitignore")
	clTestGit(t, h.repo, "commit", "-q", "-m", "ignore bin and scratch")

	const doc = "docs/task-sizes.md"
	list := func(paths []string) string {
		var b strings.Builder
		b.WriteString("# Binaries\n\n")
		for _, p := range paths {
			b.WriteString("- `" + p + "`\n")
		}
		return b.String()
	}
	sizes := []string{
		"bin/goinfer-chat-0.5b",
		"bin/goinfer-chat-0.8b",
		"bin/goinfer-chat-1.5b",
		"bin/Qwen2.5-0.5B",
		"bin/goinfer-chat-20b",
	}
	extensions := []string{
		"bin/goinfer-chat-0.5b.gguf",
		"bin/goinfer-chat-0.5bb",
		"bin/goinfer-chat-0.5m",
		"bin/model.5B",
		"bin/notes.7z",
		"bin/run.log",
		"bin/x.h5",
		"scratch/qwen-0.5b/out.json",
	}

	h.doc(list(sizes), "task-sizes.md", true)
	if hits := h.ctx.gitignoredDestinations(); len(hits) != 0 {
		t.Errorf("a name ending in a model size was reported as a gitignored destination: %v", hits)
	}
	if out := h.assertGreen(false); !strings.Contains(out, "GITIGNORED DESTINATIONS: none.") {
		t.Errorf("the run did not state that no gitignored destination is cited:\n%s", out)
	}

	h.doc(list(append(slices.Clone(sizes), extensions...)), "task-sizes.md", true)
	var got []string
	for _, hit := range h.ctx.gitignoredDestinations() {
		if hit[0] != doc {
			t.Errorf("hit %v names doc %q, want %q", hit, hit[0], doc)
		}
		got = append(got, hit[1])
	}
	if !slices.Equal(got, extensions) {
		t.Errorf("gitignored destinations reported:\n  got  %v\n  want %v", got, extensions)
	}
	h.assertRed(false, "FORBIDDEN DESTINATION", doc+"  ->  bin/run.log", doc+"  ->  bin/model.5B")
}

func TestMigrateCitations_ConvertAndLocate(t *testing.T) {
	fakeClassify := func(rel string, line int, doc string, first bool, prose string) migClassifyResult {
		if strings.HasSuffix(rel, ".sh") {
			return migClassifyResult{status: "hand", name: "no symbol form exists for this file type"}
		}
		if line >= 1 && line <= 9 {
			return migClassifyResult{status: "ok", name: "Alpha", declLen: 10, citedText: "alpha body", how: "cited", naiveName: "Alpha"}
		}
		if line >= 10 && line <= 19 {
			return migClassifyResult{status: "ok", name: "Beta.run", declLen: 10, citedText: "beta body", how: "cited", naiveName: "Beta.run"}
		}
		if line >= 100 && line <= 299 {
			return migClassifyResult{status: "ok", name: "Long", declLen: 200, citedText: "inside the long one", how: "cited", naiveName: "Long"}
		}
		return migClassifyResult{status: "hand", name: "outside any declaration", citedText: "free comment"}
	}
	conv := func(text string, allow map[string]bool) (string, []migEvent) {
		return migConvertText(text, "docs/x.md", fakeClassify, allow)
	}

	out, ev := conv("see `pkg/a.go:5` here", nil)
	if out != "see `pkg/a.go:Alpha` here" || len(ev) != 1 || ev[0].kind != "ok" {
		t.Fatalf("single: out=%q ev=%+v", out, ev)
	}
	out, _ = conv("`pkg/a.go:12-15` and `pkg/a.go:12–15` and `pkg/a.go:150–299`", nil)
	if out != "`pkg/a.go:Beta.run` and `pkg/a.go:Beta.run` and `pkg/a.go:Long`" {
		t.Fatalf("ranges: out=%q", out)
	}
	if out, ev = conv("`pkg/a.go:313–299`", nil); out != "`pkg/a.go:313–299`" || ev[0].kind != "hand" {
		t.Fatalf("descending range: out=%q", out)
	}
	if out, _ = conv("(`pkg/a.go:1,5,8`)", nil); out != "(`pkg/a.go:Alpha`)" {
		t.Fatalf("collapse: out=%q", out)
	}
	if out, _ = conv("(`pkg/a.go:11,3,12,150`)", nil); out != "(`pkg/a.go:Beta.run, pkg/a.go:Alpha, pkg/a.go:Long`)" {
		t.Fatalf("multi: out=%q", out)
	}
	digitRe := regexp.MustCompile(`\d`)
	for _, src := range []string{"pkg/a.go:1,5,8", "pkg/a.go:11-15", "pkg/a.go:11–15", "pkg/a.go:1,11-15,150"} {
		if out, _ = conv("x `"+src+"` y", nil); digitRe.MatchString(out) {
			t.Fatalf("leftover digit: %s -> %s", src, out)
		}
	}
	if out, ev = conv("see `pkg/a.go:1,50,11`", nil); out != "see `pkg/a.go:1,50,11`" || ev[0].kind != "hand" {
		t.Fatalf("partial list should be hand: out=%q", out)
	}
	if out, ev = conv("the placeholder `file.go:123`", map[string]bool{"file.go": true}); out != "the placeholder `file.go:123`" || len(ev) != 0 {
		t.Fatalf("allowlist: out=%q ev=%+v", out, ev)
	}
	if out, ev = conv("the script at `run.sh:12`", nil); out != "the script at `run.sh:12`" || ev[0].kind != "hand" {
		t.Fatalf("sh: out=%q", out)
	}
	once, _ := conv("`pkg/a.go:5` `pkg/a.go:11-15` `pkg/a.go:1,11` `pkg/a.go:120`", nil)
	if twice, ev2 := conv(once, nil); twice != once || len(ev2) != 0 {
		t.Fatalf("not idempotent: %q vs %q", once, twice)
	}
	_, ev = conv("`pkg/a.go:120,5`", nil)
	if ev[0].review == nil || !strings.Contains(ev[0].review[5], "list") || !strings.Contains(ev[0].review[5], "2 declarations") {
		t.Fatalf("review row = %+v", ev[0].review)
	}

	// Py enclosing
	pySrc := []string{"import os", "", "class Tool:", "    def run(self):", "        x = 1", "        return x", "", "    async def arun(self):", "        return 2", "", "def helper():", "    return 3", "", "VALUE = 4"}
	if nm, _, _, ok := clPyEnclosing(pySrc, 5); !ok || nm != "Tool.run" {
		t.Fatalf("py line 5 = (%q, %v)", nm, ok)
	}
	if nm, _, _, ok := clPyEnclosing(pySrc, 9); !ok || nm != "Tool.arun" {
		t.Fatalf("py line 9 = (%q, %v)", nm, ok)
	}
	if nm, _, _, ok := clPyEnclosing(pySrc, 12); !ok || nm != "helper" {
		t.Fatalf("py line 12 = (%q, %v)", nm, ok)
	}
	if _, _, _, ok := clPyEnclosing(pySrc, 1); ok {
		t.Fatal("line 1 should be outside")
	}

	// Locate by recorded content
	lines := []string{"package p", "", "func First() {", "\tstep := 1", "\t_ = step", "}", "", "func Second() {", "\tneedle := 2", "\t_ = needle", "}"}
	if ln, how, ok := migLocate(map[string]string{"docs/x.md|pkg/a.go:9": "needle := 2"}, "docs/x.md", "pkg/a.go", 9, true, lines); !ok || ln != 9 || how != "cited" {
		t.Fatalf("cited: %d %q %v", ln, how, ok)
	}
	if ln, how, ok := migLocate(map[string]string{"docs/x.md|pkg/a.go:4": "needle := 2"}, "docs/x.md", "pkg/a.go", 4, true, lines); !ok || ln != 9 || how != "moved" {
		t.Fatalf("moved: %d %q %v", ln, how, ok)
	}
	if _, why, ok := migLocate(map[string]string{"docs/x.md|pkg/a.go:4": "this text is nowhere"}, "docs/x.md", "pkg/a.go", 4, true, lines); ok || !strings.Contains(why, "gone") {
		t.Fatalf("gone: %q %v", why, ok)
	}
	if ln, how, ok := migLocate(map[string]string{"docs/x.md|pkg/a.go:4": "anchor: func Second() {"}, "docs/x.md", "pkg/a.go", 4, true, lines); !ok || ln != 8 || how != "anchor" {
		t.Fatalf("anchor: %d %q %v", ln, how, ok)
	}
	if !migProseNames("Model.generateInto", "the loop in `generateInto` stops on cancel") ||
		migProseNames("Model.generateInto", "the loop in `generate` stops on cancel") ||
		migProseNames("normalize", "the loop stops on cancel") {
		t.Fatal("migProseNames mismatch")
	}
}
