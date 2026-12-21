package main

import (
	"bytes"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func gitRun(t *testing.T, cwd string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = cwd
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("git %v in %s: %v\n%s", args, cwd, err, stderr.String())
	}
	return strings.TrimSpace(stdout.String())
}

func gitOrEmpty(cwd string, args ...string) (string, bool) {
	cmd := exec.Command("git", args...)
	cmd.Dir = cwd
	out, err := cmd.Output()
	if err != nil {
		return "", false
	}
	return strings.TrimSpace(string(out)), true
}

func newScratchWorktree(t *testing.T, root string) string {
	t.Helper()
	wt := filepath.Join(t.TempDir(), "wt")
	gitRun(t, root, "worktree", "add", "-q", "--detach", wt, "HEAD")
	t.Cleanup(func() {
		cmd := exec.Command("git", "worktree", "remove", "--force", wt)
		cmd.Dir = root
		_ = cmd.Run()
	})
	return wt
}

// ============================================================================
// scripts/ci_docs_only.sh (was scripts/test_ci_docs_only.py)
// ============================================================================

type subPair struct{ old, new string }

func TestCIDocsOnly(t *testing.T) {
	requireUnixBash(t)
	root := repoRootForBatch8(t)

	idNameBefore, idNameOK := gitOrEmpty(root, "config", "user.name")
	idEmailBefore, idEmailOK := gitOrEmpty(root, "config", "user.email")
	wt := newScratchWorktree(t, root)

	// Per-command identity: a linked worktree shares .git/config with the main checkout.
	identity := []string{"-c", "user.name=ci_docs_only test", "-c", "user.email=ci-docs-only@test"}

	rootBump := func() map[string]subPair {
		path := "backend/metal/go.mod"
		show := gitRun(t, root, "show", "HEAD:"+path)
		m := regexp.MustCompile(`github\.com/townsendmerino/goinfer v\S+`).FindString(show)
		if m == "" {
			t.Fatalf("could not find goinfer version in HEAD:%s", path)
		}
		return map[string]subPair{path: {m, "github.com/townsendmerino/goinfer v9.9.9"}}
	}

	runScript := func(base, head string, extra ...string) string {
		args := append([]string{filepath.Join(root, "scripts", "ci_docs_only.sh")}, extra...)
		args = append(args, base, head)
		cmd := exec.Command("bash", args...)
		cmd.Dir = wt
		out, _ := cmd.Output()
		return strings.TrimSpace(string(out))
	}

	classify := func(edits map[string]string, subs map[string]subPair, both bool) (string, string) {
		base := gitRun(t, wt, "rev-parse", "HEAD")
		for path, text := range edits {
			full := filepath.Join(wt, filepath.FromSlash(path))
			if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
				t.Fatal(err)
			}
			if fi, err := os.Lstat(full); err == nil && fi.Mode()&os.ModeSymlink != 0 {
				if err := os.Remove(full); err != nil {
					t.Fatal(err)
				}
			}
			f, err := os.OpenFile(full, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := f.WriteString(text); err != nil {
				_ = f.Close()
				t.Fatal(err)
			}
			_ = f.Close()
			gitRun(t, wt, "add", path)
		}
		for path, sp := range subs {
			full := filepath.Join(wt, filepath.FromSlash(path))
			raw, err := os.ReadFile(full)
			if err != nil {
				t.Fatal(err)
			}
			text := string(raw)
			if !strings.Contains(text, sp.old) {
				t.Fatalf("%s does not contain %q", path, sp.old)
			}
			if err := os.WriteFile(full, []byte(strings.Replace(text, sp.old, sp.new, 1)), 0o644); err != nil {
				t.Fatal(err)
			}
			gitRun(t, wt, "add", path)
		}
		commitArgs := append(append([]string{}, identity...), "commit", "-q", "-m", "test")
		gitRun(t, wt, commitArgs...)
		head := gitRun(t, wt, "rev-parse", "HEAD")
		verdict := runScript(base, head)
		cls := ""
		if both {
			cls = runScript(base, head, "--classify")
		}
		gitRun(t, wt, "reset", "-q", "--hard", base)
		return verdict, cls
	}

	cls := func(edits map[string]string, subs map[string]subPair) string {
		_, c := classify(edits, subs, true)
		return c
	}

	t.Run("docs_readme_and_run_py_are_docs_only", func(t *testing.T) {
		v, _ := classify(map[string]string{
			"docs/measurements/zz-ci-docs-only-test/README.md": "# a record\n",
			"docs/measurements/zz-ci-docs-only-test/run.py":    "print(1)\n",
		}, nil, false)
		if v != "true" {
			t.Fatalf("got %q, want true", v)
		}
	})

	t.Run("the_root_readme_is_code", func(t *testing.T) {
		if v, _ := classify(map[string]string{"README.md": "\n"}, nil, false); v != "false" {
			t.Fatalf("got %q, want false", v)
		}
	})

	t.Run("a_docs_file_a_test_reads_is_code", func(t *testing.T) {
		if v, _ := classify(map[string]string{"docs/env-vars.md": "\n"}, nil, false); v != "false" {
			t.Fatalf("got %q, want false", v)
		}
	})

	t.Run("records_and_docs_and_site_classes", func(t *testing.T) {
		cases := []struct {
			edits map[string]string
			want  string
		}{
			{map[string]string{"docs/measurements/zz-ci-test.md": "# r\n"}, "records"},
			{map[string]string{"docs/zz-ci-test.md": "x\n"}, "docs"},
			{map[string]string{"changelog.d/zz-ci-test.md": "x\n"}, "docs"},
			{map[string]string{"THIRD_PARTY_LICENSES.md": "\n"}, "docs"},
			{map[string]string{"apps/site/different/zz-ci-test.md": "x\n"}, "docs"},
			{map[string]string{"apps/site/internal/site/templates/models.html": "\n"}, "docs"},
			{map[string]string{"apps/site/internal/site/render.go": "//x\n"}, "full"},
			{map[string]string{"apps/site/go.mod": "\n"}, "full"},
			{map[string]string{"docs/zz-ci-test.md": "x\n", "decoder/doc.go": "//x\n"}, "full"},
			{map[string]string{"docs/zz-ci-test.md": "x\n", "docs/measurements/zz-ci-test.md": "x\n"}, "quick"},
		}
		for _, tc := range cases {
			if got := cls(tc.edits, nil); got != tc.want {
				t.Errorf("edits %v: got %q, want %q", tc.edits, got, tc.want)
			}
		}
		for _, path := range []string{
			"README.md", "CHANGELOG.md", "AGENTS.md", "CLAUDE.md", "apps/site/data/claims.json", "docs/env-vars.md",
			"decoder/doc.go", "scripts/readme_smoke.sh", ".github/workflows/ci.yml", "testdata/env_reads.txt",
		} {
			if got := cls(map[string]string{path: "\n"}, nil); got != "full" {
				t.Errorf("%s: got %q, want full", path, got)
			}
		}
	})

	t.Run("version_bumps_and_go_mod", func(t *testing.T) {
		if got := cls(nil, rootBump()); got != "version" {
			t.Fatalf("root bump: got %q, want version", got)
		}
		if got := cls(nil, map[string]subPair{"go.mod": {"github.com/townsendmerino/aikit/v2 v", "github.com/townsendmerino/aikit/v2 v9."}}); got != "full" {
			t.Fatalf("aikit bump: got %q, want full", got)
		}
		if got := cls(map[string]string{"go.mod": "require example.com/other v1.0.0\n"}, nil); got != "full" {
			t.Fatalf("other dep: got %q, want full", got)
		}
		mixed := rootBump()
		mixed["go.mod"] = subPair{"golang.org/x/sys v", "golang.org/x/sys v9."}
		if got := cls(nil, mixed); got != "full" {
			t.Fatalf("mixed bump: got %q, want full", got)
		}
		if got := cls(map[string]string{"go.mod": "require github.com/townsendmerino/goinfer-evil v1.0.0\n"}, nil); got != "full" {
			t.Fatalf("lookalike: got %q, want full", got)
		}
		if got := cls(map[string]string{"backend/metal/go.sum": "github.com/townsendmerino/goinfer v0.99.0 h1:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=\n"}, nil); got != "version" {
			t.Fatalf("goinfer go.sum: got %q, want version", got)
		}
		if got := cls(map[string]string{"go.sum": "example.com/other v0.99.0 h1:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=\n"}, nil); got != "full" {
			t.Fatalf("other go.sum: got %q, want full", got)
		}
	})

	t.Run("backend_class", func(t *testing.T) {
		for _, path := range []string{"backend/cuda/doc.go", "backend/metal/zz_ci_test.go", "backend/webgpu/testdata/zz-ci-test.txt"} {
			if got := cls(map[string]string{path: "//x\n"}, nil); got != "backend" {
				t.Errorf("%s: got %q, want backend", path, got)
			}
		}
		if got := cls(map[string]string{"backend/cuda/doc.go": "//x\n", "docs/zz-ci-test.md": "x\n"}, nil); got != "backend" {
			t.Errorf("backend+docs: got %q, want backend", got)
		}
		if got := cls(map[string]string{"backend/cuda/doc.go": "//x\n"}, rootBump()); got != "backend" {
			t.Errorf("backend+bump: got %q, want backend", got)
		}
		if got := cls(nil, map[string]subPair{"backend/metal/go.mod": {"github.com/townsendmerino/aikit/v2 v", "github.com/townsendmerino/aikit/v2 v9."}}); got != "backend" {
			t.Errorf("backend go.mod: got %q, want backend", got)
		}
		if got := cls(map[string]string{"backend/metal/go.sum": "example.com/other v0.99.0 h1:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=\n"}, nil); got != "backend" {
			t.Errorf("backend go.sum: got %q, want backend", got)
		}
		for _, edits := range []map[string]string{
			{"backend/cuda/doc.go": "//x\n", "decoder/doc.go": "//x\n"},
			{"backend/cuda/doc.go": "//x\n", "go.mod": "require example.com/other v1.0.0\n"},
			{"backend/cuda/doc.go": "//x\n", "docs/env-vars.md": "\n"},
			{"backend/zz-ci-test.md": "x\n"},
			{"backend/cudax/zz.go": "//x\n"},
		} {
			if got := cls(edits, nil); got != "full" {
				t.Errorf("edits %v: got %q, want full", edits, got)
			}
		}
	})

	t.Run("the_default_mode_does_not_widen", func(t *testing.T) {
		for _, edits := range []map[string]string{
			{"changelog.d/zz-ci-test.md": "x\n"},
			{"SECURITY.md": "x\n"},
			{"apps/site/different/zz-ci-test.md": "x\n"},
			{"backend/cuda/doc.go": "//x\n"},
		} {
			if v, _ := classify(edits, nil, false); v != "false" {
				t.Errorf("%v: got %q, want false", edits, v)
			}
		}
		if v, _ := classify(nil, rootBump(), false); v != "false" {
			t.Errorf("root bump: got %q, want false", v)
		}
		if v, _ := classify(map[string]string{"docs/zz-ci-test.md": "x\n"}, nil, false); v != "true" {
			t.Errorf("docs file: got %q, want true", v)
		}
	})

	t.Run("the_repository_identity_is_untouched", func(t *testing.T) {
		idNameAfter, nameOK := gitOrEmpty(root, "config", "user.name")
		idEmailAfter, emailOK := gitOrEmpty(root, "config", "user.email")
		if idNameAfter != idNameBefore || nameOK != idNameOK || idEmailAfter != idEmailBefore || emailOK != idEmailOK {
			t.Fatalf("git identity changed: (%q,%v,%q,%v) -> (%q,%v,%q,%v)",
				idNameBefore, idNameOK, idEmailBefore, idEmailOK, idNameAfter, nameOK, idEmailAfter, emailOK)
		}
	})
}

// ============================================================================
// scripts/pre_push_range.sh & scripts/pre-push.sh (was scripts/test_pre_push.py)
// ============================================================================

func copyFileWithMode(t *testing.T, src, dst string) {
	t.Helper()
	info, err := os.Stat(src)
	if err != nil {
		if os.IsNotExist(err) {
			return
		}
		t.Fatal(err)
	}
	in, err := os.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		t.Fatal(err)
	}
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, info.Mode())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		t.Fatal(err)
	}
	if err := out.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestPrePushRange(t *testing.T) {
	requireUnixBash(t)
	root := repoRootForBatch8(t)
	wt := newScratchWorktree(t, root)

	identity := []string{"-c", "user.name=pre_push test", "-c", "user.email=pre-push@test"}
	zero := strings.Repeat("0", 40)
	const unformatted = "package zz\n\nfunc  F( ) int {return 1}\n"
	const formatted = "package zz\n\nfunc F() int { return 1 }\n"

	for _, s := range []string{"scripts/pre-push.sh", "scripts/pre_push_range.sh", "scripts/ci_docs_only.sh"} {
		src := filepath.Join(root, filepath.FromSlash(s))
		if _, err := os.Stat(src); err == nil {
			copyFileWithMode(t, src, filepath.Join(wt, filepath.FromSlash(s)))
			gitRun(t, wt, "add", s)
		}
	}
	gitRun(t, wt, append(append([]string{}, identity...), "commit", "-q", "--allow-empty", "-m", "test: the scripts under test")...)
	base := gitRun(t, wt, "rev-parse", "HEAD")

	reset := func() { gitRun(t, wt, "reset", "-q", "--hard", base) }

	commit := func(files map[string]string, subject string, remove []string) string {
		if subject == "" {
			subject = "test"
		}
		for path, text := range files {
			full := filepath.Join(wt, filepath.FromSlash(path))
			if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(full, []byte(text), 0o644); err != nil {
				t.Fatal(err)
			}
			gitRun(t, wt, "add", path)
		}
		for _, path := range remove {
			gitRun(t, wt, "rm", "-q", path)
		}
		gitRun(t, wt, append(append([]string{}, identity...), "commit", "-q", "-m", subject)...)
		return gitRun(t, wt, "rev-parse", "HEAD")
	}

	push := func(lsha, rref, rsha string, hook bool) (int, string) {
		line := "refs/heads/zz " + lsha + " " + rref + " " + rsha + "\n"
		var cmd *exec.Cmd
		if hook {
			cmd = exec.Command("bash", filepath.Join(wt, "scripts", "pre-push.sh"), "origin", "https://example.invalid/goinfer.git")
			cmd.Env = append(os.Environ(), "GOINFER_TIMING_LOCK=inherited")
		} else {
			cmd = exec.Command("bash", filepath.Join(wt, "scripts", "pre_push_range.sh"))
			cmd.Env = os.Environ()
		}
		cmd.Dir = wt
		cmd.Stdin = strings.NewReader(line)
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		err := cmd.Run()
		rc := 0
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				rc = ee.ExitCode()
			} else {
				t.Fatalf("run push script: %v", err)
			}
		}
		return rc, stderr.String()
	}

	assertRefused := func(t *testing.T, rc int, stderr string, needles ...string) {
		t.Helper()
		if rc != 1 {
			t.Fatalf("not refused (rc %d): %s", rc, stderr)
		}
		if !strings.Contains(stderr, "pre-push REFUSED") {
			t.Fatalf("missing 'pre-push REFUSED' in: %s", stderr)
		}
		for _, n := range needles {
			if !strings.Contains(stderr, n) {
				t.Fatalf("missing %q in: %s", n, stderr)
			}
		}
	}

	assertPassed := func(t *testing.T, rc int, stderr string) {
		t.Helper()
		if rc != 0 {
			t.Fatalf("refused (rc %d): %s", rc, stderr)
		}
	}

	hasOriginMain := func() bool {
		_, ok := gitOrEmpty(wt, "rev-parse", "--verify", "origin/main")
		return ok
	}

	t.Run("gofmt_checks", func(t *testing.T) {
		reset()
		head := commit(map[string]string{"zz_prepush_test/a.go": unformatted}, "", nil)
		rc, errOut := push(head, "refs/heads/zz", base, false)
		assertRefused(t, rc, errOut, "gofmt", "zz_prepush_test/a.go")

		reset()
		head = commit(map[string]string{"zz_prepush_test/a.go": formatted}, "", nil)
		rc, errOut = push(head, "refs/heads/zz", base, false)
		assertPassed(t, rc, errOut)

		reset()
		head = commit(map[string]string{"zz_prepush_test/a.go": unformatted}, "", nil)
		if err := os.WriteFile(filepath.Join(wt, "zz_prepush_test", "a.go"), []byte(formatted), 0o644); err != nil {
			t.Fatal(err)
		}
		rc, errOut = push(head, "refs/heads/zz", base, false)
		assertRefused(t, rc, errOut, "zz_prepush_test/a.go")

		reset()
		before := commit(map[string]string{"zz_prepush_test/old.go": unformatted}, "", nil)
		head = commit(map[string]string{"zz_prepush_test/new.go": formatted}, "", nil)
		rc, errOut = push(head, "refs/heads/zz", before, false)
		assertPassed(t, rc, errOut)

		reset()
		before = commit(map[string]string{"zz_prepush_test/old.go": unformatted}, "", nil)
		head = commit(nil, "", []string{"zz_prepush_test/old.go"})
		rc, errOut = push(head, "refs/heads/zz", before, false)
		assertPassed(t, rc, errOut)

		reset()
		rc, errOut = push(zero, "refs/heads/zz", base, false)
		assertPassed(t, rc, errOut)
	})

	t.Run("new_branch_uses_origin_main_merge_base", func(t *testing.T) {
		if !hasOriginMain() {
			t.Skip("shallow clone without origin/main")
		}
		reset()
		head := commit(map[string]string{"zz_prepush_test/a.go": unformatted}, "", nil)
		rc, errOut := push(head, "refs/heads/zz", zero, false)
		assertRefused(t, rc, errOut, "zz_prepush_test/a.go")

		reset()
		head = commit(map[string]string{"zz_prepush_test/a.go": formatted}, "", nil)
		rc, errOut = push(head, "refs/tags/v9.9.9", zero, false)
		assertPassed(t, rc, errOut)
	})

	t.Run("refs_heads_main_checks", func(t *testing.T) {
		reset()
		head := commit(map[string]string{"zz_prepush_test/a.go": formatted}, "", nil)
		rc, errOut := push(head, "refs/heads/main", base, false)
		assertRefused(t, rc, errOut, "refs/heads/main", "gh pr create", "--auto --merge")

		reset()
		head = commit(map[string]string{"docs/zz-prepush-test.md": "# a doc\n"}, "", nil)
		rc, errOut = push(head, "refs/heads/main", base, false)
		assertPassed(t, rc, errOut)

		reset()
		envDocs, err := os.ReadFile(filepath.Join(wt, "docs", "env-vars.md"))
		if err != nil {
			t.Fatal(err)
		}
		head = commit(map[string]string{"docs/env-vars.md": string(envDocs) + "\n"}, "", nil)
		rc, errOut = push(head, "refs/heads/main", base, false)
		assertRefused(t, rc, errOut, "refs/heads/main")

		reset()
		goMod, err := os.ReadFile(filepath.Join(wt, "go.mod"))
		if err != nil {
			t.Fatal(err)
		}
		commit(map[string]string{"zz_prepush_test/a.go": formatted}, "changelog: collect v9.9.9", nil)
		head = commit(map[string]string{"go.mod": string(goMod) + "\n"}, "release: v9.9.9 (test)", nil)
		rc, errOut = push(head, "refs/heads/main", base, false)
		assertPassed(t, rc, errOut)

		reset()
		head = commit(map[string]string{"zz_prepush_test/a.go": unformatted}, "release: v9.9.9 (test)", nil)
		rc, errOut = push(head, "refs/heads/main", base, false)
		assertRefused(t, rc, errOut, "gofmt")

		reset()
		head = commit(map[string]string{"zz_prepush_test/a.go": formatted}, "decoder: prepare the release: v9.9.9", nil)
		rc, errOut = push(head, "refs/heads/main", base, false)
		assertRefused(t, rc, errOut, "refs/heads/main")

		reset()
		head = commit(map[string]string{"zz_prepush_test/a.go": formatted}, "", nil)
		rc, errOut = push(head, "refs/heads/zz", base, false)
		assertPassed(t, rc, errOut)
	})

	t.Run("installed_hook_runs_range_checks_first", func(t *testing.T) {
		reset()
		head := commit(map[string]string{"zz_prepush_test/a.go": formatted}, "", nil)
		rc, errOut := push(head, "refs/heads/main", base, true)
		assertRefused(t, rc, errOut, "refs/heads/main")

		reset()
		head = commit(map[string]string{"zz_prepush_test/a.go": unformatted}, "", nil)
		rc, errOut = push(head, "refs/heads/zz", base, true)
		assertRefused(t, rc, errOut, "zz_prepush_test/a.go")
	})
}
