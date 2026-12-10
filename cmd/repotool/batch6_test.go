package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

const (
	tdTestHeader    = "> **ARCHIVED — a record, not instructions.**"
	tdTestLedgerDoc = "# Alpha\n\n<!-- ledger -->\n| id | state | next | evidence |\n|---|---|---|---|\n| A1 | done | | |\n| A2 | open | | |\n"
)

func tdInitGit(t *testing.T, dir string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	runGit(t, dir, "init", "-q")
	runGit(t, dir, "config", "user.email", "test@example.com")
	runGit(t, dir, "config", "user.name", "Test")
}

func tdCommitAll(t *testing.T, dir, msg string) {
	t.Helper()
	runGit(t, dir, "add", ".")
	runGit(t, dir, "commit", "-q", "-m", msg)
}

func tdReadFile(t *testing.T, base, rel string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(base, filepath.FromSlash(rel)))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func tdRun(root string, args ...string) (int, string, string) {
	var out, errOut bytes.Buffer
	rc := runTaskDocsWith(root, args, &out, &errOut)
	return rc, out.String(), errOut.String()
}

func TestTaskDocs_unstub(t *testing.T) {
	setup := func(t *testing.T) string {
		t.Helper()
		root := filepath.Join(t.TempDir(), "goinfer")
		tdInitGit(t, root)
		writeTestFile(t, root, "docs/completed/task-alpha.md", "# Alpha\n\n"+tdTestHeader+"\n")
		writeTestFile(t, root, "docs/tasks/task-alpha.md",
			"# Alpha\n\n**Moved.** Archived 2026-10-01; the doc now lives at\n[`completed/task-alpha.md`](../completed/task-alpha.md).\n")
		return root
	}

	t.Run("repoRootPathInGoComment", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "pkg/foo.go", "package pkg\n// See docs/tasks/task-alpha.md for details.\n")
		tdCommitAll(t, root, "init")
		rc, _, _ := tdRun(root, "unstub", "--apply")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		if got := tdReadFile(t, root, "pkg/foo.go"); got != "package pkg\n// See docs/completed/task-alpha.md for details.\n" {
			t.Fatalf("got %q", got)
		}
	})

	t.Run("relativeLinkFromDocsMD", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "docs/guide.md", "Read [alpha](tasks/task-alpha.md).\n")
		tdCommitAll(t, root, "init")
		tdRun(root, "unstub", "--apply")
		if got := tdReadFile(t, root, "docs/guide.md"); got != "Read [alpha](completed/task-alpha.md).\n" {
			t.Fatalf("got %q", got)
		}
	})

	t.Run("sameDirLinkFromDocsTasksMD", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "docs/tasks/task-beta.md", "Follow-up to [alpha](task-alpha.md).\n")
		tdCommitAll(t, root, "init")
		tdRun(root, "unstub", "--apply")
		if got := tdReadFile(t, root, "docs/tasks/task-beta.md"); got != "Follow-up to [alpha](../completed/task-alpha.md).\n" {
			t.Fatalf("got %q", got)
		}
	})

	t.Run("parentRelativePathInGoTest", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "pkg/doc_test.go", "package pkg\nvar p = \"../docs/tasks/task-alpha.md\"\n")
		tdCommitAll(t, root, "init")
		tdRun(root, "unstub", "--apply")
		if got := tdReadFile(t, root, "pkg/doc_test.go"); got != "package pkg\nvar p = \"../docs/completed/task-alpha.md\"\n" {
			t.Fatalf("got %q", got)
		}
	})

	t.Run("linkWithFragment", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "docs/guide.md", "See [sec](tasks/task-alpha.md#phase-2) and docs/tasks/task-alpha.md#s1.\n")
		tdCommitAll(t, root, "init")
		tdRun(root, "unstub", "--apply")
		if got := tdReadFile(t, root, "docs/guide.md"); got != "See [sec](completed/task-alpha.md#phase-2) and docs/completed/task-alpha.md#s1.\n" {
			t.Fatalf("got %q", got)
		}
	})

	t.Run("githubBlobURL", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "README.md", "https://github.com/townsendmerino/goinfer/blob/main/docs/tasks/task-alpha.md\n")
		tdCommitAll(t, root, "init")
		tdRun(root, "unstub", "--apply")
		if got := tdReadFile(t, root, "README.md"); got != "https://github.com/townsendmerino/goinfer/blob/main/docs/completed/task-alpha.md\n" {
			t.Fatalf("got %q", got)
		}
	})

	t.Run("longerAndBareFilenameUnchanged", func(t *testing.T) {
		root := setup(t)
		orig := "See docs/tasks/task-alpha-extra.md and [x](tasks/task-alpha-extra.md)\nand bare task-alpha.md in prose.\n"
		writeTestFile(t, root, "docs/guide.md", orig)
		tdCommitAll(t, root, "init")
		tdRun(root, "unstub", "--apply")
		if got := tdReadFile(t, root, "docs/guide.md"); got != orig {
			t.Fatalf("got %q", got)
		}
	})

	t.Run("frozenFileUnchanged", func(t *testing.T) {
		root := setup(t)
		orig := "Historical note: docs/tasks/task-alpha.md.\n"
		writeTestFile(t, root, "docs/completed/old.md", orig)
		writeTestFile(t, root, "docs/measurements/m1.md", orig)
		tdCommitAll(t, root, "init")
		_, out, _ := tdRun(root, "unstub", "--apply")
		if tdReadFile(t, root, "docs/completed/old.md") != orig || tdReadFile(t, root, "docs/measurements/m1.md") != orig {
			t.Fatal("frozen file modified")
		}
		if !strings.Contains(out, "FROZEN (never edit):        2 file(s)") {
			t.Fatalf("out = %s", out)
		}
	})

	t.Run("generatedPageUnchanged", func(t *testing.T) {
		root := setup(t)
		orig := "<!-- Generated by `go test ./decoder -run Foo -update`; do not edit. -->\n[a](tasks/task-alpha.md)\n"
		writeTestFile(t, root, "docs/gen.md", orig)
		tdCommitAll(t, root, "init")
		_, out, _ := tdRun(root, "unstub", "--apply")
		if tdReadFile(t, root, "docs/gen.md") != orig || !strings.Contains(out, "go test ./decoder -run Foo -update") {
			t.Fatalf("out = %s", out)
		}
	})

	t.Run("onlyAndDeleteStubsAndStage", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "docs/guide.md", "See docs/tasks/task-alpha.md.\n")
		writeTestFile(t, root, "pkg/foo.go", "package pkg\n// docs/tasks/task-alpha.md\n")
		tdCommitAll(t, root, "init")

		tdRun(root, "unstub", "--only", "docs/*", "--delete-stubs", "--apply", "--stage")
		if _, err := os.Stat(filepath.Join(root, "docs/tasks/task-alpha.md")); err != nil {
			t.Fatal("stub should still exist while pkg/foo.go references it")
		}
		if tdReadFile(t, root, "docs/guide.md") != "See docs/completed/task-alpha.md.\n" {
			t.Fatal("docs/guide.md not rewritten")
		}
		if tdReadFile(t, root, "pkg/foo.go") != "package pkg\n// docs/tasks/task-alpha.md\n" {
			t.Fatal("pkg/foo.go should not be rewritten under --only docs/*")
		}

		tdRun(root, "unstub", "--delete-stubs", "--apply", "--stage")
		if _, err := os.Stat(filepath.Join(root, "docs/tasks/task-alpha.md")); !os.IsNotExist(err) {
			t.Fatal("stub should be deleted")
		}
		cmd := exec.Command("git", "-C", root, "diff", "--cached", "--name-only")
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		staged := strings.Fields(string(out))
		sort.Strings(staged)
		if strings.Join(staged, ",") != "docs/guide.md,docs/tasks/task-alpha.md,pkg/foo.go" {
			t.Fatalf("staged = %v", staged)
		}
	})

	t.Run("generatedByRequiresDoNotEdit", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "docs/prose.md", "# Prose\n\nTables generated from the registry are the truth.\n")
		writeTestFile(t, root, "docs/gen_with_cmd.md", "# Matrix\n\nGenerated by `go test ./decoder -run Foo -update`; do not edit.\n")
		ctx := newTDCtx(root, "", "HEAD", &bytes.Buffer{}, &bytes.Buffer{})
		if _, ok := ctx.generatedBy("docs/prose.md"); ok {
			t.Fatal("prose should not be detected as generated")
		}
		if cmd, ok := ctx.generatedBy("docs/gen_with_cmd.md"); !ok || cmd != "go test ./decoder -run Foo -update" {
			t.Fatalf("got (%q, %v)", cmd, ok)
		}
	})

	t.Run("hashedInputsSkippedUnlessFlag", func(t *testing.T) {
		root := setup(t)
		writeTestFile(t, root, "testdata/parity/tiny.json", `{"own": ["scripts/pin_tiny.py"]}`+"\n")
		orig := "# docs/tasks/task-alpha.md\n"
		writeTestFile(t, root, "scripts/pin_tiny.py", orig)
		tdCommitAll(t, root, "init")

		_, out, _ := tdRun(root, "unstub", "--delete-stubs", "--apply")
		if tdReadFile(t, root, "scripts/pin_tiny.py") != orig {
			t.Fatal("hashed input should be skipped by default")
		}
		if _, err := os.Stat(filepath.Join(root, "docs/tasks/task-alpha.md")); err != nil {
			t.Fatal("stub should stay while hashed ref remains")
		}
		if !strings.Contains(out, "HASHED (parity inputs):") || !strings.Contains(out, "scripts/pin_tiny.py") {
			t.Fatalf("out = %s", out)
		}

		tdRun(root, "unstub", "--hashed", "--delete-stubs", "--apply")
		if tdReadFile(t, root, "scripts/pin_tiny.py") != "# docs/completed/task-alpha.md\n" {
			t.Fatal("hashed input should be rewritten with --hashed")
		}
		if _, err := os.Stat(filepath.Join(root, "docs/tasks/task-alpha.md")); !os.IsNotExist(err) {
			t.Fatal("stub should be deleted with --hashed")
		}
	})
}

func TestTaskDocs_layouts(t *testing.T) {
	setupPair := func(t *testing.T) (string, string) {
		t.Helper()
		base, err := filepath.EvalSymlinks(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		repo := filepath.Join(base, "goinfer")
		notes := filepath.Join(base, "goinfer-notes")
		tdInitGit(t, repo)
		tdInitGit(t, notes)
		return repo, notes
	}

	notesWithTasks := func(t *testing.T, notes string) {
		t.Helper()
		writeTestFile(t, notes, "tasks/task-alpha.md", tdTestLedgerDoc)
		writeTestFile(t, notes, "completed/task-cuda-cgofree-spike.md", "# Spike\n\n"+tdTestHeader+"\n> second line\n")
		tdCommitAll(t, notes, "init")
	}

	t.Run("docsLayoutWithoutNotesCheckout", func(t *testing.T) {
		repo, _ := setupPair(t)
		writeTestFile(t, repo, "docs/tasks/task-alpha.md", tdTestLedgerDoc)
		tdCommitAll(t, repo, "init")
		rc, out, errStr := tdRun(repo, "--main", "HEAD", "rank")
		if rc != 0 || !strings.Contains(out, "tasks/task-alpha.md") || !strings.Contains(out, "1/2 closed") || !strings.Contains(errStr, "no notes checkout") {
			t.Fatalf("rc=%d out=%s err=%s", rc, out, errStr)
		}
	})

	t.Run("notesWithoutTasksKeepsReadingDocs", func(t *testing.T) {
		repo, notes := setupPair(t)
		writeTestFile(t, notes, "plans/scoping.md", "# Scoping\n")
		tdCommitAll(t, notes, "init")
		writeTestFile(t, repo, "docs/tasks/task-alpha.md", tdTestLedgerDoc)
		tdCommitAll(t, repo, "init")
		rc, out, _ := tdRun(repo, "--main", "HEAD", "rank")
		if rc != 0 || !strings.Contains(out, "tasks/task-alpha.md") {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
	})

	t.Run("rankReadsSiblingNotesCheckout", func(t *testing.T) {
		repo, notes := setupPair(t)
		notesWithTasks(t, notes)
		writeTestFile(t, repo, "README.md", "x\n")
		tdCommitAll(t, repo, "init")
		rc, out, errStr := tdRun(repo, "--main", "HEAD", "rank")
		if rc != 0 || !strings.Contains(out, "tasks/task-alpha.md") || !strings.Contains(out, "1/2 closed") || !strings.Contains(errStr, "the notes checkout") {
			t.Fatalf("rc=%d out=%s err=%s", rc, out, errStr)
		}
	})

	t.Run("rankReadsExplicitNotesPath", func(t *testing.T) {
		repo, notes := setupPair(t)
		notesWithTasks(t, notes)
		elsewhere := filepath.Join(filepath.Dir(notes), "private-copy")
		if err := os.Rename(notes, elsewhere); err != nil {
			t.Fatal(err)
		}
		writeTestFile(t, repo, "README.md", "x\n")
		tdCommitAll(t, repo, "init")
		_, out, _ := tdRun(repo, "--main", "HEAD", "--notes", elsewhere, "rank")
		if !strings.Contains(out, "tasks/task-alpha.md") {
			t.Fatalf("out = %s", out)
		}
	})

	t.Run("checkCountsAndDanglingCitations", func(t *testing.T) {
		repo, notes := setupPair(t)
		notesWithTasks(t, notes)
		writeTestFile(t, notes, "tasks/task-beta.md", "# Beta\n\nsee docs/tasks/task-alpha.md and docs/tasks/task-gone.md\n")
		tdCommitAll(t, notes, "init")
		writeTestFile(t, repo, "pkg/a.go", "package pkg\n// docs/tasks/task-alpha.md, docs/tasks/task-missing.md\n")
		tdCommitAll(t, repo, "init")
		_, out, _ := tdRun(repo, "--main", "HEAD", "check")
		if !strings.Contains(out, "design records: 2 (2 in tasks/, 0 in tasks/parked/)") ||
			!strings.Contains(out, "1/2 closed") ||
			!strings.Contains(out, "docs/tasks/task-gone.md") ||
			!strings.Contains(out, "docs/tasks/task-missing.md") {
			t.Fatalf("out = %s", out)
		}
		after := strings.Split(out, "no longer exists:")[1]
		if strings.Contains(after, "task-alpha.md") {
			t.Fatalf("task-alpha.md should not be dangling:\n%s", after)
		}
	})

	t.Run("evidenceReadsCommitsFromGoinferCheckout", func(t *testing.T) {
		repo, notes := setupPair(t)
		writeTestFile(t, notes, "tasks/task-alpha.md", "# Alpha\n\n## KV4 one\n\n## KV5 two\n")
		tdCommitAll(t, notes, "notes only: KV4 is mentioned here and must not be found")
		writeTestFile(t, repo, "a.txt", "x\n")
		tdCommitAll(t, repo, "KV4: the work commit")
		_, out, _ := tdRun(repo, "--main", "HEAD", "evidence", "task-alpha")
		if !strings.Contains(out, "KV4: the work commit") || strings.Contains(out, "notes only") {
			t.Fatalf("out = %s", out)
		}
	})

	t.Run("archiveMovesInsideNotesCheckout", func(t *testing.T) {
		repo, notes := setupPair(t)
		notesWithTasks(t, notes)
		writeTestFile(t, repo, "pkg/a.go", "package pkg\n// docs/tasks/task-alpha.md\n")
		tdCommitAll(t, repo, "init")
		repoSHA := clTestGit(t, repo, "rev-parse", "HEAD")
		writeTestFile(t, notes, "tasks/task-beta.md", "# Beta\n\nafter [alpha](task-alpha.md), see docs/tasks/task-alpha.md\n")
		writeTestFile(t, notes, "queues/QUEUE.md", "- `docs/tasks/task-alpha.md` A1 "+repoSHA+"\n")
		tdCommitAll(t, notes, "init")
		var discard bytes.Buffer
		initCtx := newCLCtx(repo, notes)
		initCtx.out = &discard
		initCtx.errOut = &discard
		if rc := initCtx.run(true, false); rc != 0 {
			t.Fatalf("bootstrap notes citation-index failed: %d", rc)
		}
		tdCommitAll(t, notes, "index")
		status := filepath.Join(filepath.Dir(repo), "status.txt")
		_ = os.WriteFile(status, []byte("Closed 2026-11-17: both items shipped.\n"), 0o644)

		_, dry, _ := tdRun(repo, "--main", "HEAD", "archive", "task-alpha", "--status", status)
		if !strings.Contains(dry, "archive tasks/task-alpha.md -> completed/task-alpha.md") ||
			!strings.Contains(dry, "public-tree files still citing docs/tasks/task-alpha.md (left as they are; the citation repoint does them): 1") {
			t.Fatalf("dry = %s", dry)
		}
		if _, err := os.Stat(filepath.Join(notes, "tasks/task-alpha.md")); err != nil {
			t.Fatal("dry run should not move doc")
		}

		rc, out, errStr := tdRun(repo, "--main", "HEAD", "archive", "task-alpha", "--status", status, "--apply", "--stage")
		if rc != 0 {
			t.Fatalf("rc=%d out=%s err=%s", rc, out, errStr)
		}
		if _, err := os.Stat(filepath.Join(notes, "tasks/task-alpha.md")); !os.IsNotExist(err) {
			t.Fatal("old doc should be moved with no stub")
		}
		archived := tdReadFile(t, notes, "completed/task-alpha.md")
		if !strings.Contains(archived, tdTestHeader) || !strings.Contains(archived, "Closed 2026-11-17") {
			t.Fatalf("archived = %s", archived)
		}
		if got := tdReadFile(t, notes, "tasks/task-beta.md"); got != "# Beta\n\nafter [alpha](../completed/task-alpha.md), see docs/completed/task-alpha.md\n" {
			t.Fatalf("task-beta = %q", got)
		}
		if got := tdReadFile(t, notes, "queues/QUEUE.md"); got != "- `docs/completed/task-alpha.md` A1 "+repoSHA+"\n" {
			t.Fatalf("QUEUE = %q", got)
		}
		if got := tdReadFile(t, repo, "pkg/a.go"); got != "package pkg\n// docs/tasks/task-alpha.md\n" {
			t.Fatalf("pkg/a.go = %q", got)
		}
		if !strings.Contains(out, "notes checkout ") {
			t.Fatalf("expected citation lint to examine notes checkout, got:\n%s", out)
		}
	})

	t.Run("archiveAndCheckBeforeNotesHasCompletedDir", func(t *testing.T) {
		repo, notes := setupPair(t)
		writeTestFile(t, notes, "tasks/task-alpha.md", tdTestLedgerDoc)
		tdCommitAll(t, notes, "init")
		writeTestFile(t, repo, "docs/completed/task-cuda-cgofree-spike.md", "# Spike\n\n"+tdTestHeader+"\n> second line\n")
		tdCommitAll(t, repo, "init")
		rc, out, _ := tdRun(repo, "--main", "HEAD", "check")
		if rc != 0 || !strings.Contains(out, "archive: 0 in completed/") {
			t.Fatalf("check: rc=%d out=%s", rc, out)
		}
		status := filepath.Join(filepath.Dir(repo), "status.txt")
		_ = os.WriteFile(status, []byte("Closed 2026-11-17.\n"), 0o644)
		rc, out, errStr := tdRun(repo, "--main", "HEAD", "archive", "task-alpha", "--status", status, "--apply")
		if rc != 0 {
			t.Fatalf("archive: rc=%d out=%s err=%s", rc, out, errStr)
		}
		archived := tdReadFile(t, notes, "completed/task-alpha.md")
		if !strings.Contains(archived, tdTestHeader) || !strings.Contains(archived, "> second line") {
			t.Fatalf("archived = %s", archived)
		}
	})

	t.Run("archiveWithoutReferenceArchiveFails", func(t *testing.T) {
		repo, notes := setupPair(t)
		writeTestFile(t, notes, "tasks/task-alpha.md", tdTestLedgerDoc)
		tdCommitAll(t, notes, "init")
		writeTestFile(t, repo, "README.md", "x\n")
		tdCommitAll(t, repo, "init")
		status := filepath.Join(filepath.Dir(repo), "status.txt")
		_ = os.WriteFile(status, []byte("Closed.\n"), 0o644)
		rc, _, errStr := tdRun(repo, "--main", "HEAD", "archive", "task-alpha", "--status", status)
		if rc == 0 || !strings.Contains(errStr, "reference archive") {
			t.Fatalf("rc=%d err=%s", rc, errStr)
		}
	})

	t.Run("unstubInsideNotesCheckout", func(t *testing.T) {
		repo, notes := setupPair(t)
		writeTestFile(t, notes, "completed/task-alpha.md", "# Alpha\n\n"+tdTestHeader+"\n")
		writeTestFile(t, notes, "tasks/task-alpha.md",
			"# Alpha\n\n**Moved.** Archived 2026-10-01; the doc now lives at\n[`completed/task-alpha.md`](../completed/task-alpha.md).\n")
		writeTestFile(t, notes, "queues/QUEUE.md", "see tasks/task-alpha.md\n")
		tdCommitAll(t, notes, "init")
		writeTestFile(t, repo, "pkg/a.go", "package pkg\n// docs/tasks/task-alpha.md\n")
		tdCommitAll(t, repo, "init")
		rc, _, _ := tdRun(repo, "unstub", "--delete-stubs", "--apply")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		if got := tdReadFile(t, notes, "queues/QUEUE.md"); got != "see completed/task-alpha.md\n" {
			t.Fatalf("QUEUE = %q", got)
		}
		if _, err := os.Stat(filepath.Join(notes, "tasks/task-alpha.md")); !os.IsNotExist(err) {
			t.Fatal("stub should be deleted")
		}
		if got := tdReadFile(t, repo, "pkg/a.go"); got != "package pkg\n// docs/tasks/task-alpha.md\n" {
			t.Fatalf("pkg/a.go = %q", got)
		}
	})
}

// TestTaskDocs_checkDanglingPrefix covers the dangling-path scan in both layouts: without a notes checkout the
// task-doc path is docs/tasks/ with no legacy prefix, and in the notes layout a path is found with or without the
// legacy docs/ prefix.
func TestTaskDocs_checkDanglingPrefix(t *testing.T) {
	t.Run("noNotesCheckout", func(t *testing.T) {
		root := filepath.Join(t.TempDir(), "goinfer")
		tdInitGit(t, root)
		writeTestFile(t, root, "docs/completed/task-cuda-cgofree-spike.md", "# Spike\n\n"+tdTestHeader+"\n")
		writeTestFile(t, root, "docs/tasks/task-alpha.md", tdTestLedgerDoc)
		writeTestFile(t, root, "docs/guide.md", "see docs/tasks/task-alpha.md and docs/tasks/task-gone.md\n")
		tdCommitAll(t, root, "init")
		_, out, errOut := tdRun(root, "--main", "HEAD", "check")
		parts := strings.SplitN(out, "no longer exists:", 2)
		if len(parts) != 2 {
			t.Fatalf("no dangling section; out=%s err=%s", out, errOut)
		}
		if !strings.Contains(parts[1], "docs/tasks/task-gone.md") || strings.Contains(parts[1], "task-alpha.md") {
			t.Fatalf("dangling section wrong:\n%s", parts[1])
		}
	})

	t.Run("notesBarePath", func(t *testing.T) {
		base, err := filepath.EvalSymlinks(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		repo, notes := filepath.Join(base, "goinfer"), filepath.Join(base, "goinfer-notes")
		tdInitGit(t, repo)
		tdInitGit(t, notes)
		writeTestFile(t, notes, "tasks/task-alpha.md", tdTestLedgerDoc)
		writeTestFile(t, notes, "completed/task-cuda-cgofree-spike.md", "# Spike\n\n"+tdTestHeader+"\n")
		writeTestFile(t, notes, "tasks/task-beta.md", "# Beta\n\nsee tasks/task-alpha.md and tasks/task-bare-gone.md\n")
		tdCommitAll(t, notes, "init")
		writeTestFile(t, repo, "README.md", "x\n")
		tdCommitAll(t, repo, "init")
		_, out, _ := tdRun(repo, "--main", "HEAD", "check")
		after := strings.SplitN(out, "no longer exists:", 2)[1]
		if !strings.Contains(after, "tasks/task-bare-gone.md") || strings.Contains(after, "task-alpha.md") {
			t.Fatalf("dangling section wrong:\n%s", after)
		}
	})
}
