package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

var clGitRepoVars = map[string]bool{
	"GIT_DIR":                          true,
	"GIT_WORK_TREE":                    true,
	"GIT_INDEX_FILE":                   true,
	"GIT_COMMON_DIR":                   true,
	"GIT_OBJECT_DIRECTORY":             true,
	"GIT_ALTERNATE_OBJECT_DIRECTORIES": true,
	"GIT_NAMESPACE":                    true,
	"GIT_PREFIX":                       true,
}

func clRepoEnv() []string {
	var out []string
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if !clGitRepoVars[k] {
			out = append(out, kv)
		}
	}
	return out
}

func clFindRepoRoot() string {
	wd, err := os.Getwd()
	if err != nil {
		return "."
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return wd
		}
		dir = parent
	}
}

type clSearchError struct{ msg string }

func (e clSearchError) Error() string { return e.msg }

type clCannotSearchError struct{ msg string }

func (e clCannotSearchError) Error() string { return e.msg }

type clPathRoot struct {
	name string
	base string
}

type clPinnedHit struct {
	label string
	text  string
	found bool
}

type clCtx struct {
	root         string
	queue        string
	notesArg     string
	closeTheDoor bool
	out          io.Writer
	errOut       io.Writer

	// Optional test overrides
	modcacheSet          bool
	modcacheOverride     string
	siblingReposOverride func() ([]string, error)
	trackedFilesOverride func() (map[string]bool, bool)

	// Per-run state/caches
	trackedLoaded      bool
	trackedFilesCache  map[string]bool // nil when git unavailable
	notesTrackedCache  map[string]map[string]bool
	notesTrackedLoaded map[string]bool
	modcacheLoaded     bool
	modcacheVal        string
	modcacheErr        error

	pinnedFileCache     map[string]clPinnedHit
	pinnedModulesNeeded map[string]bool
	resolvedFrom        map[[2]string]int
	localOnly           [][2]string
	repointPasses       int
}

func newCLCtx(root, notesArg string) *clCtx {
	absRoot, err := filepath.Abs(root)
	if err == nil {
		root = absRoot
	}
	return &clCtx{
		root:                root,
		queue:               filepath.Join(root, "docs", "QUEUE.md"),
		notesArg:            notesArg,
		closeTheDoor:        true,
		out:                 os.Stdout,
		errOut:              os.Stderr,
		notesTrackedCache:   map[string]map[string]bool{},
		notesTrackedLoaded:  map[string]bool{},
		pinnedFileCache:     map[string]clPinnedHit{},
		pinnedModulesNeeded: map[string]bool{},
		resolvedFrom:        map[[2]string]int{},
	}
}

func (c *clCtx) resetCaches() {
	c.trackedLoaded = false
	c.trackedFilesCache = nil
	c.notesTrackedCache = map[string]map[string]bool{}
	c.notesTrackedLoaded = map[string]bool{}
	c.pinnedFileCache = map[string]clPinnedHit{}
	c.pinnedModulesNeeded = map[string]bool{}
	c.resolvedFrom = map[[2]string]int{}
	c.localOnly = nil
}

func clExpandUser(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if h, err := os.UserHomeDir(); err == nil {
			if p == "~" {
				return h
			}
			return filepath.Join(h, p[2:])
		}
	}
	return p
}

func clIsDir(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

func clIsFile(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

func clExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

func (c *clCtx) notesRoot() string {
	var cand string
	if c.notesArg != "" {
		cand = clExpandUser(c.notesArg)
	} else {
		cand = filepath.Join(filepath.Dir(c.root), "goinfer-notes")
	}
	if !clIsDir(cand) {
		return ""
	}
	if resolved, err := filepath.EvalSymlinks(cand); err == nil {
		if abs, err := filepath.Abs(resolved); err == nil {
			return abs
		}
		return resolved
	}
	if abs, err := filepath.Abs(cand); err == nil {
		return abs
	}
	return cand
}

func (c *clCtx) queueFile() string {
	if n := c.notesRoot(); n != "" {
		p := filepath.Join(n, "queues", "QUEUE.md")
		if clIsFile(p) {
			return p
		}
	}
	if clExists(c.queue) {
		return c.queue
	}
	return ""
}

func (c *clCtx) indexPath() string {
	q := c.queueFile()
	if q == "" {
		q = c.queue
	}
	return filepath.Join(filepath.Dir(q), "citation-index.md")
}

func clIsUnder(path, dir string) bool {
	rel, err := filepath.Rel(dir, path)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && rel != "."
}

func (c *clCtx) docLabel(f string) string {
	if clIsUnder(f, c.root) {
		if rel, err := filepath.Rel(c.root, f); err == nil {
			return filepath.ToSlash(rel)
		}
	}
	if n := c.notesRoot(); n != "" {
		if rel, err := filepath.Rel(n, f); err == nil {
			return "notes:" + filepath.ToSlash(rel)
		}
	}
	return filepath.ToSlash(f)
}

func (c *clCtx) trackedFiles() map[string]bool {
	if c.trackedFilesOverride != nil {
		m, ok := c.trackedFilesOverride()
		if !ok {
			return nil
		}
		return m
	}
	if c.trackedLoaded {
		return c.trackedFilesCache
	}
	c.trackedLoaded = true
	cmd := exec.Command("git", "ls-files", "-z")
	cmd.Dir = c.root
	out, err := cmd.Output()
	if err != nil {
		c.trackedFilesCache = nil
		return nil
	}
	m := map[string]bool{}
	for _, p := range bytes.Split(out, []byte{0}) {
		if len(p) > 0 {
			m[string(p)] = true
		}
	}
	c.trackedFilesCache = m
	return m
}

func (c *clCtx) isTracked(f string) bool {
	if n := c.notesRoot(); n != "" && clIsUnder(f, n) {
		if !c.notesTrackedLoaded[n] {
			c.notesTrackedLoaded[n] = true
			cmd := exec.Command("git", "ls-files", "-z")
			cmd.Dir = n
			cmd.Env = clRepoEnv()
			out, err := cmd.Output()
			if err != nil {
				c.notesTrackedCache[n] = nil
			} else {
				m := map[string]bool{}
				for _, p := range bytes.Split(out, []byte{0}) {
					if len(p) > 0 {
						m[string(p)] = true
					}
				}
				c.notesTrackedCache[n] = m
			}
		}
		t := c.notesTrackedCache[n]
		if t == nil {
			return true
		}
		rel, err := filepath.Rel(n, f)
		return err == nil && t[filepath.ToSlash(rel)]
	}
	t := c.trackedFiles()
	if t == nil {
		return true
	}
	rel, err := filepath.Rel(c.root, f)
	return err == nil && t[filepath.ToSlash(rel)]
}

func clWalkMD(root string) []string {
	var out []string
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() && d.Name() == ".git" {
			return filepath.SkipDir
		}
		if !d.IsDir() && strings.HasSuffix(d.Name(), ".md") {
			out = append(out, p)
		}
		return nil
	})
	sort.Strings(out)
	return out
}

func (c *clCtx) candidateDocs() []string {
	q := c.queueFile()
	n := c.notesRoot()
	idxPath := c.indexPath()
	localIdx := filepath.Join(filepath.Dir(c.queue), "citation-index.md")

	all := clWalkMD(c.root)
	if n != "" {
		for _, f := range clWalkMD(n) {
			rel, err := filepath.Rel(n, f)
			if err != nil {
				continue
			}
			parts := strings.Split(filepath.ToSlash(rel), "/")
			if len(parts) > 0 && parts[0] == "completed" {
				continue
			}
			all = append(all, f)
		}
	}

	var out []string
	for _, f := range all {
		sl := filepath.ToSlash(f)
		if strings.Contains(sl, "/.git/") ||
			strings.Contains(sl, "docs/completed/") ||
			f == c.queue || f == q ||
			f == localIdx || f == idxPath {
			continue
		}
		if strings.Contains(sl, "docs/internal/") {
			continue
		}
		if strings.Contains(sl, "/testdata/") {
			continue
		}
		out = append(out, f)
	}
	return out
}

func (c *clCtx) liveDocs() []string {
	var out []string
	if q := c.queueFile(); q != "" {
		out = append(out, q)
	}
	for _, f := range c.candidateDocs() {
		if !c.isTracked(f) {
			continue
		}
		out = append(out, f)
	}
	return out
}

func (c *clCtx) untrackedLiveDocs() []string {
	if c.trackedFiles() == nil {
		return nil
	}
	var out []string
	for _, f := range c.candidateDocs() {
		if !c.isTracked(f) {
			out = append(out, f)
		}
	}
	return out
}

func (c *clCtx) siblingRepos() ([]string, error) {
	if c.siblingReposOverride != nil {
		return c.siblingReposOverride()
	}
	root := filepath.Dir(filepath.Dir(c.queue))
	if env := os.Getenv("GOINFER_SHA_LINT_REPOS"); env != "" {
		out := []string{root}
		for _, part := range strings.Split(env, ":") {
			if part == "" {
				continue
			}
			pp := clExpandUser(part)
			if !clExists(filepath.Join(pp, ".git")) {
				return nil, clSearchError{fmt.Sprintf("GOINFER_SHA_LINT_REPOS names %s, which is not a git repository", pp)}
			}
			out = append(out, pp)
		}
		return out, nil
	}
	out := []string{root}
	for _, cand := range []string{
		filepath.Join(root, "..", "aikit"),
		filepath.Join(root, "..", "aikit", "aikit"),
	} {
		if abs, err := filepath.Abs(cand); err == nil {
			cand = abs
		}
		if resolved, err := filepath.EvalSymlinks(cand); err == nil {
			cand = resolved
		}
		if clExists(filepath.Join(cand, ".git")) {
			out = append(out, cand)
			break
		}
	}
	return out, nil
}

func clCommitCount(repo string) string {
	cmd := exec.Command("git", "rev-list", "--count", "HEAD")
	cmd.Dir = repo
	cmd.Env = clRepoEnv()
	out, err := cmd.Output()
	if err != nil || strings.TrimSpace(string(out)) == "" {
		return "?"
	}
	return strings.TrimSpace(string(out))
}

const (
	clSubjNotFound = iota
	clSubjFound
	clSubjOrphaned
)

func (c *clCtx) subjectOf(sha string) (string, int, error) {
	repos, err := c.siblingRepos()
	if err != nil {
		return "", clSubjNotFound, err
	}
	baseRoot := filepath.Dir(filepath.Dir(c.queue))
	for _, repo := range repos {
		probe := exec.Command("git", "rev-parse", "--git-dir")
		probe.Dir = repo
		probe.Env = clRepoEnv()
		var probeErr bytes.Buffer
		probe.Stderr = &probeErr
		if err := probe.Run(); err != nil {
			return "", clSubjNotFound, clSearchError{fmt.Sprintf("%s: not a usable git repository (%s)", repo, strings.TrimSpace(probeErr.String()))}
		}
		shallow := exec.Command("git", "rev-parse", "--is-shallow-repository")
		shallow.Dir = repo
		shallow.Env = clRepoEnv()
		if out, err := shallow.Output(); err == nil && strings.TrimSpace(string(out)) == "true" {
			return "", clSubjNotFound, clSearchError{fmt.Sprintf(
				"%s: SHALLOW clone — it contains %s commit(s), so no citation can be resolved and every one would be reported as fabricated.\n"+
					"  This lint needs full history. In GitHub Actions set:\n"+
					"      - uses: actions/checkout@v4\n"+
					"        with:\n"+
					"          fetch-depth: 0\n"+
					"  Locally: git fetch --unshallow", repo, clCommitCount(repo))}
		}
		logCmd := exec.Command("git", "log", "-1", "--format=%s", sha)
		logCmd.Dir = repo
		logCmd.Env = clRepoEnv()
		var logOut, logErr bytes.Buffer
		logCmd.Stdout = &logOut
		logCmd.Stderr = &logErr
		if err := logCmd.Run(); err == nil {
			reach := exec.Command("git", "merge-base", "--is-ancestor", sha, "HEAD")
			reach.Dir = repo
			reach.Env = clRepoEnv()
			if reach.Run() != nil {
				anyRef := exec.Command("git", "for-each-ref", "--contains", sha, "--format=%(refname)")
				anyRef.Dir = repo
				anyRef.Env = clRepoEnv()
				refOut, _ := anyRef.Output()
				refs := strings.Fields(string(refOut))
				if len(refs) == 0 {
					return "", clSubjOrphaned, nil
				}
				remote := false
				for _, rf := range refs {
					if strings.HasPrefix(rf, "refs/remotes/") || strings.HasPrefix(rf, "refs/tags/") {
						remote = true
						break
					}
				}
				if !remote {
					c.localOnly = append(c.localOnly, [2]string{sha, refs[0]})
				}
			}
			subj := strings.TrimSpace(logOut.String())
			if repo != baseRoot {
				subj = fmt.Sprintf("[%s] %s", filepath.Base(repo), subj)
			}
			return subj, clSubjFound, nil
		}
		errLow := strings.ToLower(logErr.String())
		if !strings.Contains(errLow, "unknown revision") &&
			!strings.Contains(errLow, "bad object") &&
			!strings.Contains(errLow, "ambiguous argument") {
			return "", clSubjNotFound, clSearchError{fmt.Sprintf("%s: git failed while resolving %s: %s", repo, sha, strings.TrimSpace(logErr.String()))}
		}
	}
	return "", clSubjNotFound, nil
}

func (c *clCtx) modcacheRoot() (string, error) {
	if c.modcacheSet {
		return c.modcacheOverride, nil
	}
	if c.modcacheLoaded {
		return c.modcacheVal, c.modcacheErr
	}
	c.modcacheLoaded = true
	cmd := exec.Command("go", "env", "GOMODCACHE")
	cmd.Dir = c.root
	out, err := cmd.Output()
	if err != nil {
		if errors.Is(err, exec.ErrNotFound) {
			c.modcacheErr = errors.New("queue_citation_lint: `go` is not on PATH.\n" +
				"  This lint resolves cross-repo citations through the Go module cache, so without\n" +
				"  the toolchain it would report perfectly good aikit citations as unresolvable.\n" +
				"  Refusing to run rather than printing a misleading red.\n" +
				"  Non-interactive shells often lack it (ssh, or a hook invoked from one):\n" +
				"      PATH=$PATH:/usr/local/go/bin git push")
			return "", c.modcacheErr
		}
		c.modcacheVal = ""
		return "", nil
	}
	c.modcacheVal = strings.TrimSpace(string(out))
	return c.modcacheVal, nil
}

func (c *clCtx) requiredModules() map[string]string {
	out := map[string]string{}
	pairs := [][2]string{
		{filepath.Join(c.root, "go.mod"), "github.com/townsendmerino/aikit"},
		{filepath.Join(c.root, "go.mod"), "github.com/townsendmerino/aikit/v2"},
		{filepath.Join(c.root, "backend", "cuda", "go.mod"), "github.com/townsendmerino/aikit/gpu"},
	}
	for _, pair := range pairs {
		raw, err := os.ReadFile(pair[0])
		if err != nil {
			continue
		}
		for _, m := range clRequireRe.FindAllStringSubmatch(string(raw), -1) {
			if m[1] == pair[1] {
				out[m[1]] = m[2]
			}
		}
	}
	return out
}

func (c *clCtx) modcacheDir(mod, ver string) string {
	root, err := c.modcacheRoot()
	if err != nil || root == "" || !clExists(root) {
		return ""
	}
	d := filepath.Join(root, filepath.FromSlash(mod+"@"+ver))
	if clIsDir(d) {
		return d
	}
	return ""
}

func clRepoName(path string) string {
	raw, err := os.ReadFile(filepath.Join(path, "go.mod"))
	if err == nil {
		if m := clModuleRe.FindStringSubmatch(string(raw)); m != nil {
			s := strings.TrimRight(m[1], "/")
			parts := strings.Split(s, "/")
			return parts[len(parts)-1]
		}
	}
	name := filepath.Base(path)
	if before, _, ok := strings.Cut(name, "@"); ok {
		return before
	}
	return name
}

func (c *clCtx) pathRepos() []clPathRoot {
	repos, err := c.siblingRepos()
	if err != nil {
		repos = []string{filepath.Dir(filepath.Dir(c.queue))}
	}
	var roots []clPathRoot
	for _, r := range repos {
		roots = append(roots, clPathRoot{name: clRepoName(r), base: r})
	}
	req := c.requiredModules()
	mods := make([]string, 0, len(req))
	for m := range req {
		mods = append(mods, m)
	}
	sort.Strings(mods)
	for _, mod := range mods {
		if d := c.modcacheDir(mod, req[mod]); d != "" {
			roots = append([]clPathRoot{{name: clRepoName(d), base: d}}, roots...)
		}
	}
	return roots
}

func (c *clCtx) isModcache(base string) bool {
	r, err := c.modcacheRoot()
	if err != nil || r == "" {
		return false
	}
	return strings.HasPrefix(base, r)
}

func (c *clCtx) pathRepoPresent(name string) bool {
	for _, pr := range c.pathRepos() {
		if pr.name == name {
			return true
		}
	}
	return false
}

func (c *clCtx) commitRepoPresent(name string) bool {
	repos, err := c.siblingRepos()
	if err != nil {
		return false
	}
	for _, r := range repos {
		if clRepoName(r) == name && clExists(filepath.Join(r, ".git")) {
			return true
		}
	}
	return false
}

func (c *clCtx) resolveBase(rel string) (string, string) {
	for _, pr := range c.pathRepos() {
		if clIsFile(filepath.Join(pr.base, filepath.FromSlash(rel))) {
			return pr.name, pr.base
		}
	}
	return "", ""
}

func (c *clCtx) movedTo(rel, want string) (int, int) {
	_, rbase := c.resolveBase(rel)
	if rbase == "" || want == "" {
		return 0, 0
	}
	raw, err := os.ReadFile(filepath.Join(rbase, filepath.FromSlash(rel)))
	if err != nil {
		return 0, 0
	}
	var hits []int
	for i, l := range strings.Split(string(raw), "\n") {
		if clTruncRunes(strings.TrimSpace(l), 88) == want {
			hits = append(hits, i+1)
		}
	}
	if len(hits) == 1 {
		return hits[0], 1
	}
	return 0, len(hits)
}

func clRepointCitation(docPath, rel string, oldLine, newLine int) int {
	raw, err := os.ReadFile(docPath)
	if err != nil {
		return 0
	}
	text := string(raw)
	pat := regexp.MustCompile(regexp.QuoteMeta(rel) + ":" + strconv.Itoa(oldLine) + `(?:-(\d+))?`)
	count := 0
	var sb strings.Builder
	pos := 0
	for _, loc := range pat.FindAllStringSubmatchIndex(text, -1) {
		s, e := loc[0], loc[1]
		if e < len(text) && clIsDigitByte(text[e]) {
			continue
		}
		sb.WriteString(text[pos:s])
		pos = e
		count++
		if loc[2] >= 0 {
			endNum, _ := strconv.Atoi(text[loc[2]:loc[3]])
			sb.WriteString(fmt.Sprintf("%s:%d-%d", rel, newLine, endNum+newLine-oldLine))
		} else {
			sb.WriteString(fmt.Sprintf("%s:%d", rel, newLine))
		}
	}
	sb.WriteString(text[pos:])
	if count > 0 {
		_ = os.WriteFile(docPath, []byte(sb.String()), 0o644)
	}
	return count
}

func (c *clCtx) resolvePath(rel string, line int) (string, string, bool) {
	for _, pr := range c.pathRepos() {
		f := filepath.Join(pr.base, filepath.FromSlash(rel))
		if clIsFile(f) {
			kind := "checkout"
			if c.isModcache(pr.base) {
				kind = "module cache"
			}
			c.resolvedFrom[[2]string{kind, pr.name}]++
			raw, _ := os.ReadFile(f)
			lines := strings.Split(string(raw), "\n")
			if line <= len(lines) {
				content := strings.TrimSpace(lines[line-1])
				if clDiscriminating(content) {
					return pr.name, content, true
				}
				if a := clAnchorFor(lines, line); a != "" {
					return pr.name, a, true
				}
				return pr.name, content, true
			}
			return pr.name, "", true
		}
	}
	return "", "", false
}

func (c *clCtx) checkSymbol(rel, name string) (string, string) {
	for _, pr := range c.pathRepos() {
		f := filepath.Join(pr.base, filepath.FromSlash(rel))
		if clIsFile(f) {
			kind := "checkout"
			if c.isModcache(pr.base) {
				kind = "module cache"
			}
			c.resolvedFrom[[2]string{kind, pr.name}]++
			raw, _ := os.ReadFile(f)
			if clDeclaredNames(rel, string(raw))[name] {
				return "ok", pr.name
			}
			return "gone", pr.name
		}
	}
	return "nofile", ""
}

func (c *clCtx) commitResolves(commit string) bool {
	cmd := exec.Command("git", "rev-parse", "--verify", "--quiet", commit+"^{commit}")
	cmd.Dir = c.root
	cmd.Env = clRepoEnv()
	return cmd.Run() == nil
}

func (c *clCtx) gitShow(commit, rel string) (string, bool) {
	cmd := exec.Command("git", "show", commit+":"+rel)
	cmd.Dir = c.root
	cmd.Env = clRepoEnv()
	out, err := cmd.Output()
	if err != nil {
		return "", false
	}
	return string(out), true
}

func (c *clCtx) modulesAt(commit string) map[string]string {
	out := map[string]string{}
	pairs := [][2]string{
		{"go.mod", "github.com/townsendmerino/aikit"},
		{"go.mod", "github.com/townsendmerino/aikit/v2"},
		{"cuda/go.mod", "github.com/townsendmerino/aikit/gpu"},
		{"backend/cuda/go.mod", "github.com/townsendmerino/aikit/gpu"},
	}
	for _, pair := range pairs {
		t, ok := c.gitShow(commit, pair[0])
		if !ok {
			continue
		}
		for _, m := range clRequireRe.FindAllStringSubmatch(t, -1) {
			if m[1] == pair[1] {
				out[m[1]] = m[2]
			}
		}
	}
	return out
}

func (c *clCtx) aikitSiblingRepo() string {
	repos, err := c.siblingRepos()
	if err != nil {
		return ""
	}
	rootRes := c.root
	if r, err := filepath.EvalSymlinks(rootRes); err == nil {
		rootRes = r
	}
	for _, r := range repos {
		rRes := r
		if rr, err := filepath.EvalSymlinks(r); err == nil {
			rRes = rr
		}
		if rRes != rootRes && clRepoName(r) == "aikit" && clExists(filepath.Join(r, ".git")) {
			return r
		}
	}
	return ""
}

func (c *clCtx) aikitGitFileAt(mod, ver, rel string) (searched bool, text string, found bool) {
	repo := c.aikitSiblingRepo()
	if repo == "" {
		return false, "", false
	}
	ref := ver
	if m := clPseudoVerRe.FindStringSubmatch(ver); m != nil {
		ref = m[1]
	} else if strings.HasSuffix(mod, "/gpu") {
		ref = "gpu/" + ver
	}
	chk := exec.Command("git", "rev-parse", "--verify", "--quiet", ref+"^{commit}")
	chk.Dir = repo
	chk.Env = clRepoEnv()
	if chk.Run() != nil {
		return false, "", false
	}
	gitRel := rel
	if strings.HasSuffix(mod, "/gpu") {
		gitRel = "gpu/" + rel
	} else if strings.HasPrefix(rel, "gpu/") {
		return true, "", false
	}
	cmd := exec.Command("git", "show", ref+":"+gitRel)
	cmd.Dir = repo
	cmd.Env = clRepoEnv()
	out, err := cmd.Output()
	if err != nil {
		return true, "", false
	}
	return true, string(out), true
}

func (c *clCtx) fileAt(commit, rel string) (clPinnedHit, error) {
	key := c.root + "\x00" + commit + "\x00" + rel
	if hit, ok := c.pinnedFileCache[key]; ok {
		return hit, nil
	}
	if t, ok := c.gitShow(commit, rel); ok {
		hit := clPinnedHit{label: clRepoName(c.root), text: t, found: true}
		c.pinnedFileCache[key] = hit
		return hit, nil
	}
	mods := c.modulesAt(commit)
	modKeys := make([]string, 0, len(mods))
	for m, v := range mods {
		c.pinnedModulesNeeded[m+"@"+v] = true
		modKeys = append(modKeys, m)
	}
	sort.Strings(modKeys)
	var missing []string
	var hit clPinnedHit
	for _, mod := range modKeys {
		ver := mods[mod]
		if d := c.modcacheDir(mod, ver); d != "" {
			f := filepath.Join(d, filepath.FromSlash(rel))
			if clIsFile(f) {
				raw, _ := os.ReadFile(f)
				hit = clPinnedHit{label: clRepoName(d), text: string(raw), found: true}
				break
			}
			continue
		}
		searched, txt, found := c.aikitGitFileAt(mod, ver, rel)
		if !searched {
			missing = append(missing, mod+"@"+ver)
		} else if found {
			parts := strings.Split(strings.TrimRight(mod, "/"), "/")
			hit = clPinnedHit{label: parts[len(parts)-1], text: txt, found: true}
			break
		}
	}
	if !hit.found && len(missing) > 0 {
		short := commit
		if len(short) > 10 {
			short = short[:10]
		}
		return clPinnedHit{}, clCannotSearchError{fmt.Sprintf(
			"%s is not in this repository at %s, and the module(s) it may belong to are not downloaded: %s — run `go mod download %s`",
			rel, short, strings.Join(missing, ", "), strings.Join(missing, " "))}
	}
	c.pinnedFileCache[key] = hit
	return hit, nil
}

func (c *clCtx) checkPinned(docRel, commit, text string, allow map[string]string) []string {
	var bad []string
	seen := map[string]bool{}
	short := commit
	if len(short) > 10 {
		short = short[:10]
	}
	for _, m := range clFindPathRanges(text, false) {
		top := strings.SplitN(m.rel, "/", 2)[0]
		if _, ok := allow[m.rel]; ok {
			continue
		}
		if _, ok := allow[top]; ok {
			continue
		}
		if seen[m.rel+"\x00"+m.full] {
			continue
		}
		seen[m.rel+"\x00"+m.full] = true
		nums := []int{m.first}
		if m.end2 != "" {
			if n, err := strconv.Atoi(m.end2); err == nil {
				nums = append(nums, n)
			}
		}
		for _, ds := range clDigitsRe.FindAllString(m.extra, -1) {
			if n, err := strconv.Atoi(ds); err == nil {
				nums = append(nums, n)
			}
		}
		got, err := c.fileAt(commit, m.rel)
		if err != nil {
			bad = append(bad, fmt.Sprintf("  %s|%s  CANNOT SEARCH — %s", docRel, m.full, err.Error()))
			continue
		}
		if !got.found {
			bad = append(bad, fmt.Sprintf("  %s|%s  PINNED PATH ABSENT — %s is absent at %s, the commit this record is pinned to", docRel, m.full, m.rel, short))
			continue
		}
		nlines := len(strings.Split(got.text, "\n"))
		if strings.HasSuffix(got.text, "\n") {
			nlines--
		}
		minN, maxN := nums[0], nums[0]
		for _, n := range nums[1:] {
			if n < minN {
				minN = n
			}
			if n > maxN {
				maxN = n
			}
		}
		if minN < 1 || maxN > nlines {
			bad = append(bad, fmt.Sprintf("  %s|%s  PINNED LINE past the end of %s at %s (%d lines)", docRel, m.full, m.rel, short, nlines))
		}
	}
	for _, sm := range clFindSymbols(text) {
		top := strings.SplitN(sm.rel, "/", 2)[0]
		if _, ok := allow[sm.rel]; ok {
			continue
		}
		if _, ok := allow[top]; ok {
			continue
		}
		if seen[sm.rel+"\x00"+sm.name] {
			continue
		}
		seen[sm.rel+"\x00"+sm.name] = true
		got, err := c.fileAt(commit, sm.rel)
		if err != nil {
			bad = append(bad, fmt.Sprintf("  %s|%s:%s  CANNOT SEARCH — %s", docRel, sm.rel, sm.name, err.Error()))
			continue
		}
		if !got.found {
			bad = append(bad, fmt.Sprintf("  %s|%s:%s  PINNED PATH ABSENT — %s is absent at %s, the commit this record is pinned to", docRel, sm.rel, sm.name, sm.rel, short))
		} else if !clDeclaredNames(sm.rel, got.text)[sm.name] {
			bad = append(bad, fmt.Sprintf("  %s|%s:%s  PINNED SYMBOL GONE — %s declared no `%s` at %s", docRel, sm.rel, sm.name, sm.rel, sm.name, short))
		}
	}
	return bad
}

func (c *clCtx) pathAllowlist() map[string]string {
	out := map[string]string{}
	for _, doc := range c.liveDocs() {
		raw, err := os.ReadFile(doc)
		if err != nil {
			continue
		}
		for _, m := range clAllowPathRe.FindAllStringSubmatch(string(raw), -1) {
			out[m[1]] = m[2]
		}
	}
	return out
}

func clAllowlist(text string) map[string]string {
	out := map[string]string{}
	for _, m := range clAllowRe.FindAllStringSubmatch(text, -1) {
		out[m[1]] = m[2]
	}
	return out
}

func (c *clCtx) gitignoredDestinations() [][2]string {
	cmd := exec.Command("git", "ls-files")
	cmd.Dir = c.root
	out, err := cmd.Output()
	if err != nil {
		return nil
	}
	tracked := map[string]bool{}
	for _, f := range strings.Fields(string(out)) {
		tracked[f] = true
	}
	cands := map[string][]string{}
	for _, doc := range c.liveDocs() {
		if !clIsUnder(doc, c.root) {
			continue
		}
		rel, err := filepath.Rel(c.root, doc)
		if err != nil {
			continue
		}
		relSlash := filepath.ToSlash(rel)
		if !tracked[relSlash] {
			continue
		}
		raw, err := os.ReadFile(doc)
		if err != nil {
			continue
		}
		for _, m := range clIgnoredDestRe.FindAllStringSubmatch(string(raw), -1) {
			p := m[1]
			if strings.Contains(p, "*") || tracked[p] || clModelSizeTailRe.MatchString(p) {
				continue
			}
			cands[p] = append(cands[p], relSlash)
		}
	}
	if len(cands) == 0 {
		return nil
	}
	var candKeys []string
	for p := range cands {
		candKeys = append(candKeys, p)
	}
	sort.Strings(candKeys)
	chk := exec.Command("git", "check-ignore", "--stdin")
	chk.Dir = c.root
	chk.Stdin = strings.NewReader(strings.Join(candKeys, "\n"))
	chkOut, _ := chk.Output()
	ignored := strings.Fields(string(chkOut))
	sort.Strings(ignored)
	var hits [][2]string
	for _, p := range ignored {
		for _, doc := range cands[p] {
			hits = append(hits, [2]string{doc, p})
		}
	}
	return hits
}
