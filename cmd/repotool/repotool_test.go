package main

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestBookLinkLint_repoPasses(t *testing.T) {
	if code := bookLinkLint(filepath.Join("..", "..")); code != 0 {
		t.Fatalf("bookLinkLint on repo root exited %d, want 0", code)
	}
}

func TestBookPager_andSearchIndex(t *testing.T) {
	dir := t.TempDir()
	mustWrite := func(name, content string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite("index.md", "# The Book\n\nIntro paragraph.\n")
	mustWrite("01-first.md", "# First Chapter\n\n## Alpha `code` Section\n\nBody with [link](https://example.com) and `inline`.\n")
	mustWrite("02-second.md", "# Second Chapter\n\n```go\nignored()\n```\nVisible prose.\n")

	outIdx := filepath.Join(dir, "search-index.json")
	if err := buildSearchIndex(dir, outIdx); err != nil {
		t.Fatalf("buildSearchIndex: %v", err)
	}
	raw, err := os.ReadFile(outIdx)
	if err != nil {
		t.Fatal(err)
	}
	var recs []searchRecord
	if err := json.Unmarshal(raw, &recs); err != nil {
		t.Fatal(err)
	}
	if len(recs) < 3 {
		t.Fatalf("got %d search records, want >= 3", len(recs))
	}
	foundSlug := false
	for _, r := range recs {
		if r.URL == "01-first.html#alpha-code-section" {
			foundSlug = true
			if strings.Contains(r.Text, "inline") {
				t.Errorf("inline code leaked into search text: %q", r.Text)
			}
		}
		if strings.Contains(r.Text, "ignored") {
			t.Errorf("fenced code leaked into search text: %q", r.Text)
		}
	}
	if !foundSlug {
		t.Errorf("missing expected heading slug record in %+v", recs)
	}

	if err := bookPager(dir); err != nil {
		t.Fatalf("bookPager: %v", err)
	}
	b1, err := os.ReadFile(filepath.Join(dir, "01-first.md"))
	if err != nil {
		t.Fatal(err)
	}
	s1 := string(b1)
	for _, want := range []string{"bk_chapter: true", `bk_prev_url: "./"`, `bk_next_url: "02-second.html"`} {
		if !strings.Contains(s1, want) {
			t.Errorf("01-first.md missing %q:\n%s", want, s1)
		}
	}
}

func TestChangelog_renderAndRelease(t *testing.T) {
	dir := t.TempDir()
	runGit := func(args ...string) {
		t.Helper()
		c := exec.Command("git", args...)
		c.Dir = dir
		if out, err := c.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v (%s)", args, err, out)
		}
	}
	runGit("init", "-q")
	runGit("config", "user.email", "test@example.com")
	runGit("config", "user.name", "test")

	if err := os.MkdirAll(filepath.Join(dir, "changelog.d"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "changelog.d", "2026-12-01-older.md"), []byte("- **Older** entry.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "changelog.d", "2026-12-05-newer.md"), []byte("- **Newer** entry.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cl := "# Changelog\n\n## [Unreleased]\n\nEach unreleased change is a file in `changelog.d/`.\n\n## [v0.1.0] — 2026-11-01\n\n- Old.\n"
	if err := os.WriteFile(filepath.Join(dir, "CHANGELOG.md"), []byte(cl), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "CHANGELOG.md", "changelog.d")
	runGit("commit", "-q", "-m", "init")

	got, err := changelogRender(dir)
	if err != nil {
		t.Fatalf("changelogRender: %v", err)
	}
	want := "\n- **Newer** entry.\n- **Older** entry.\n\n"
	if got != want {
		t.Fatalf("render =\n%q\nwant:\n%q", got, want)
	}

	if err := changelogRelease(dir, "v0.2.0", "2026-12-06"); err != nil {
		t.Fatalf("changelogRelease: %v", err)
	}
	after, err := os.ReadFile(filepath.Join(dir, "CHANGELOG.md"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(after), "## [v0.2.0] — 2026-12-06\n\n- **Newer** entry.\n- **Older** entry.\n\n## [v0.1.0]") {
		t.Fatalf("unexpected CHANGELOG.md after release:\n%s", string(after))
	}
}

func TestCITestSummary_countsAndFailures(t *testing.T) {
	stream := strings.Join([]string{
		`{"Action":"pass","Package":"github.com/townsendmerino/goinfer/decoder","Test":"TestA","Elapsed":1.2}`,
		`{"Action":"pass","Package":"github.com/townsendmerino/goinfer/decoder","Test":"TestA/sub","Elapsed":0.5}`,
		`{"Action":"skip","Package":"github.com/townsendmerino/goinfer/decoder","Test":"TestB","Elapsed":0.0}`,
		`{"Action":"output","Package":"github.com/townsendmerino/goinfer/decoder","Test":"TestC","Output":"boom\n"}`,
		`{"Action":"fail","Package":"github.com/townsendmerino/goinfer/decoder","Test":"TestC","Elapsed":0.3}`,
		`{"Action":"fail","Package":"github.com/townsendmerino/goinfer/decoder","Elapsed":1.5}`,
	}, "\n")

	text, hasPkg, nEvents := summarizeTestJSON(strings.NewReader(stream), 10)
	if !hasPkg || nEvents != 6 {
		t.Fatalf("hasPkg=%v nEvents=%d, want true, 6", hasPkg, nEvents)
	}
	for _, want := range []string{
		"== TESTS: 1 passed, 1 skipped, 1 failed (top-level) ==",
		"== FAILED TESTS (1) ==",
		"--- FAIL decoder TestC",
		"boom",
		"FAIL      1.5s  decoder [1 skipped]",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("summary missing %q:\n%s", want, text)
		}
	}

	_, hasPkgEmpty, _ := summarizeTestJSON(strings.NewReader(""), 10)
	if hasPkgEmpty {
		t.Errorf("empty stream reported hasPkg=true, want false")
	}
}
