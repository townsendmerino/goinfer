package main

import (
	"bytes"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	tdHeaderStart = "> **ARCHIVED — a record, not instructions.**"
	tdLedgerMark  = "<!-- ledger -->"
	tdWorkLines   = 10
	tdUnstubProbe = "\x00UNSTUB_PROBE\x00"
)

var (
	tdFooterRe     = regexp.MustCompile(`\n*<!--\s*doc-reviewed:\s*(\d{4}-\d{2}-\d{2})\s*-->[ \t]*`)
	tdLinkRe       = regexp.MustCompile(`(!?\[[^\]\n]*\]\()([^)\s]+)(\))`)
	tdRefDefRe     = regexp.MustCompile(`(?m)^(\s*\[[^\]\n]+\]:\s*)(\S+)`)
	tdTickRe       = regexp.MustCompile("`([^`\\n]+\\.md(?:#[^`\\n]*)?)`")
	tdGeneratedRe  = regexp.MustCompile(`(?i)do not edit`)
	tdRegenRe      = regexp.MustCompile("go test [^`\\n—]*?-update")
	tdSchemeRe     = regexp.MustCompile(`^[a-z]+:|^#|^/`)
	tdStateCleanRe = regexp.MustCompile(`[^a-z].*$`)
	tdIDCoreRe     = regexp.MustCompile(`[A-Z]{1,4}(?:-[A-Z]{1,4})?-?\d{1,2}[a-z]?`)
	tdNumRe        = regexp.MustCompile(`\d+`)
	tdPrefixTrimRe = regexp.MustCompile(`-?\d.*$`)
	tdSlugDateRe   = regexp.MustCompile(`-\d{4}-\d{2}(-\d{2})?$`)
	tdTerminal     = map[string]bool{"done": true, "killed": true, "moved": true}
	tdStates       = map[string]bool{"done": true, "killed": true, "moved": true, "open": true, "active": true, "blocked": true, "decision": true}
)

type tdCtx struct {
	root           string
	notes          string // "" when no notes checkout with tasks/
	tasks          string
	parked         string
	completed      string
	measurements   string
	headerSource   string
	docsScope      []string
	legacy         string
	frozenPrefixes []string
	mainRef        string
	out            io.Writer
	errOut         io.Writer
	readCache      map[string]bool
}

func newTDCtx(root, notesArg, mainRef string, out, errOut io.Writer) *tdCtx {
	if root == "" {
		if env := os.Getenv("TASK_DOCS_ROOT"); env != "" {
			root = expandHome(env)
		} else {
			root = ccRepoRoot()
		}
	}
	if abs, err := filepath.Abs(root); err == nil {
		root = abs
	}
	if resolved, err := filepath.EvalSymlinks(root); err == nil {
		root = resolved
	}
	c := &tdCtx{
		root:      root,
		mainRef:   mainRef,
		out:       out,
		errOut:    errOut,
		readCache: make(map[string]bool),
	}
	c.configure(notesArg)
	return c
}

func (c *tdCtx) configure(notesArg string) {
	var cand string
	if notesArg != "" {
		cand = expandHome(notesArg)
		if abs, err := filepath.Abs(cand); err == nil {
			cand = abs
		}
		if resolved, err := filepath.EvalSymlinks(cand); err == nil {
			cand = resolved
		}
	} else {
		cand = filepath.Join(filepath.Dir(c.root), "goinfer-notes")
	}
	if isDir(filepath.Join(cand, "tasks")) {
		c.notes = cand
		c.tasks = "tasks/"
		c.parked = "tasks/parked/"
		c.completed = "completed/"
		c.measurements = "measurements/"
		c.docsScope = []string{"."}
		c.legacy = "docs/"
		c.frozenPrefixes = []string{"completed/"}
	} else {
		c.notes = ""
		c.tasks = "docs/tasks/"
		c.parked = "docs/tasks/parked/"
		c.completed = "docs/completed/"
		c.measurements = "docs/measurements/"
		c.docsScope = []string{"docs"}
		c.legacy = ""
		c.frozenPrefixes = []string{"docs/completed/", "docs/releases/", "testdata/"}
	}
	c.headerSource = c.completed + "task-cuda-cgofree-spike.md"
}

func (c *tdCtx) store() string {
	if c.notes != "" {
		return c.notes
	}
	return c.root
}

func tdRunGit(dir string, args ...string) (string, error) {
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GIT_OPTIONAL_LOCKS=0")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return stdout.String(), fmt.Errorf("git %s: %s", strings.Join(args, " "), strings.TrimSpace(stderr.String()))
	}
	return stdout.String(), nil
}

func (c *tdCtx) git(args ...string) (string, error)  { return tdRunGit(c.store(), args...) }
func (c *tdCtx) rgit(args ...string) (string, error) { return tdRunGit(c.root, args...) }

func (c *tdCtx) isAncestor(sha, ref string) bool {
	_, err := c.git("merge-base", "--is-ancestor", sha, ref)
	return err == nil
}

func (c *tdCtx) read(rel string) string {
	b, _ := os.ReadFile(filepath.Join(c.store(), filepath.FromSlash(rel)))
	return string(b)
}

func (c *tdCtx) trackedFiles() ([]string, error) {
	out, err := c.git("ls-files", "-z")
	if err != nil {
		return nil, err
	}
	var res []string
	for _, p := range strings.Split(out, "\x00") {
		if p != "" {
			res = append(res, p)
		}
	}
	return res, nil
}

func tdIsStub(text string) bool {
	nonEmpty := 0
	for _, l := range strings.Split(text, "\n") {
		if strings.TrimSpace(l) != "" {
			nonEmpty++
		}
	}
	return nonEmpty <= 12 && strings.Contains(text, "**Moved.**")
}

func (c *tdCtx) isFrozen(rel string) bool {
	if rel == "CHANGELOG.md" {
		return true
	}
	for _, p := range c.frozenPrefixes {
		if strings.HasPrefix(rel, p) {
			return true
		}
	}
	return strings.HasPrefix(rel, c.measurements) && !strings.HasSuffix(rel, ".sh") && !strings.HasSuffix(rel, ".py")
}

func (c *tdCtx) readByGo(rel string) bool {
	if c.notes != "" {
		return false
	}
	if v, ok := c.readCache[rel]; ok {
		return v
	}
	sh := filepath.Join(c.root, "scripts", "ci_docs_only.sh")
	var val bool
	if _, err := os.Stat(sh); err == nil {
		cmd := exec.Command("bash", sh, "--read", rel)
		cmd.Dir = c.root
		out, _ := cmd.Output()
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		val = len(lines) == 0 || lines[len(lines)-1] != "not-read"
	} else {
		val = !strings.HasSuffix(rel, ".md")
	}
	c.readCache[rel] = val
	return val
}

func (c *tdCtx) isDocsOnly(rel string) bool {
	if c.notes != "" {
		return true
	}
	inScope := rel == "RELEASING.md" || strings.HasPrefix(rel, "docs/") || strings.HasPrefix(rel, ".claude/")
	return inScope && !c.readByGo(rel)
}

func (c *tdCtx) generatedBy(rel string) (string, bool) {
	if !strings.HasSuffix(rel, ".md") {
		return "", false
	}
	lines := strings.Split(c.read(rel), "\n")
	if len(lines) > 8 {
		lines = lines[:8]
	}
	head := strings.Join(lines, "\n")
	if !tdGeneratedRe.MatchString(head) {
		return "", false
	}
	m := tdRegenRe.FindString(head)
	return strings.TrimSpace(m), true
}

func (c *tdCtx) resolveDoc(arg string) (string, error) {
	name := path.Base(filepath.ToSlash(arg))
	if !strings.HasSuffix(name, ".md") {
		name += ".md"
	}
	for _, rel := range []string{c.tasks + name, c.parked + name} {
		p := filepath.Join(c.store(), filepath.FromSlash(rel))
		if raw, err := os.ReadFile(p); err == nil && !tdIsStub(string(raw)) {
			return rel, nil
		}
	}
	return "", fmt.Errorf("%s: no live doc of that name in %s or %s", arg, c.tasks, c.parked)
}

func (c *tdCtx) globMD(dirRel, pattern string) []string {
	matches, _ := filepath.Glob(filepath.Join(c.store(), filepath.FromSlash(dirRel), pattern))
	sort.Strings(matches)
	out := make([]string, 0, len(matches))
	for _, m := range matches {
		rel, err := filepath.Rel(c.store(), m)
		if err == nil {
			out = append(out, filepath.ToSlash(rel))
		}
	}
	return out
}

func (c *tdCtx) liveDocsOnDisk() []string {
	var out []string
	for _, d := range []string{c.tasks, c.parked} {
		for _, rel := range c.globMD(d, "*.md") {
			if !tdIsStub(c.read(rel)) {
				out = append(out, rel)
			}
		}
	}
	return out
}

func (c *tdCtx) stubsOnDisk() []string {
	var out []string
	for _, d := range []string{c.tasks, c.parked} {
		for _, rel := range c.globMD(d, "*.md") {
			if tdIsStub(c.read(rel)) {
				out = append(out, rel)
			}
		}
	}
	return out
}

func (c *tdCtx) uncommitted(paths []string) map[string]string {
	if len(paths) == 0 {
		paths = c.docsScope
	}
	args := append([]string{"status", "--porcelain", "--untracked-files=all", "--"}, paths...)
	outStr, _ := c.git(args...)
	res := make(map[string]string)
	for _, line := range strings.Split(outStr, "\n") {
		if len(line) < 4 {
			continue
		}
		code := line[:2]
		rel := strings.Trim(strings.TrimSpace(line[3:]), `"`)
		if strings.HasSuffix(rel, ".md") {
			if code == "??" {
				res[rel] = "untracked"
			} else {
				res[rel] = "modified"
			}
		}
	}
	return res
}

func (c *tdCtx) worktrees() []string {
	outStr, _ := c.git("worktree", "list", "--porcelain")
	var wts []string
	for _, l := range strings.Split(outStr, "\n") {
		if strings.HasPrefix(l, "worktree ") {
			wts = append(wts, strings.TrimPrefix(l, "worktree "))
		}
	}
	if len(wts) == 0 {
		return []string{c.store()}
	}
	return wts
}

type tdDirtyEntry struct {
	wt    string
	rel   string
	state string
}

func (c *tdCtx) uncommittedEverywhere(paths []string) []tdDirtyEntry {
	if len(paths) == 0 {
		paths = c.docsScope
	}
	var out []tdDirtyEntry
	for _, wt := range c.worktrees() {
		args := append([]string{"status", "--porcelain", "--untracked-files=all", "--"}, paths...)
		s, _ := tdRunGit(wt, args...)
		for _, line := range strings.Split(s, "\n") {
			if len(line) < 4 {
				continue
			}
			code := line[:2]
			rel := strings.Trim(strings.TrimSpace(line[3:]), `"`)
			if strings.HasSuffix(rel, ".md") && !strings.HasPrefix(rel, c.measurements) {
				st := "modified"
				if code == "??" {
					st = "untracked"
				}
				out = append(out, tdDirtyEntry{wt: wt, rel: rel, state: st})
			}
		}
	}
	return out
}

func tdHome(p string) string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return p
	}
	if strings.HasPrefix(p, home) {
		return "~" + p[len(home):]
	}
	return p
}

// ---------------------------------------------------------------- ledger

type tdLedgerRow struct {
	id    string
	state string
	rest  []string
}

func tdLedger(text string) ([]tdLedgerRow, bool) {
	idx := strings.Index(text, tdLedgerMark)
	if idx < 0 {
		return nil, false
	}
	after := strings.TrimLeft(text[idx+len(tdLedgerMark):], "\n")
	var rows []tdLedgerRow
	for _, line := range strings.Split(after, "\n") {
		if !strings.HasPrefix(strings.TrimLeft(line, " \t"), "|") {
			break
		}
		trimmed := strings.Trim(strings.TrimSpace(line), "|")
		rawCells := strings.Split(trimmed, "|")
		cells := make([]string, len(rawCells))
		for i, rc := range rawCells {
			cells[i] = strings.TrimSpace(rc)
		}
		if len(cells) < 2 {
			continue
		}
		if strings.Trim(cells[0], "-: ") == "" || strings.EqualFold(cells[0], "id") {
			continue
		}
		st := tdStateCleanRe.ReplaceAllString(strings.ToLower(strings.Trim(cells[1], "*` ")), "")
		rows = append(rows, tdLedgerRow{
			id:    strings.Trim(cells[0], "*` "),
			state: st,
			rest:  cells[2:],
		})
	}
	return rows, true
}

func tdLedgerSummary(text string) string {
	rows, ok := tdLedger(text)
	if !ok {
		return "no ledger"
	}
	closed := 0
	var bad []string
	for _, r := range rows {
		if tdTerminal[r.state] {
			closed++
		}
		if !tdStates[r.state] {
			bad = append(bad, r.id)
		}
	}
	note := ""
	if len(bad) > 0 {
		note = "; unknown state on " + strings.Join(bad, ", ")
	}
	closable := ""
	if len(rows) > 0 && closed == len(rows) {
		closable = " — CLOSABLE"
	}
	return fmt.Sprintf("%d/%d closed%s%s", closed, len(rows), note, closable)
}

// ---------------------------------------------------------------- rank

func (c *tdCtx) cmdRank(args []string) int {
	fs := flag.NewFlagSet("task-docs rank", flag.ContinueOnError)
	fs.SetOutput(c.errOut)
	top := fs.Int("top", 0, "show only top N docs")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	logOut, err := c.git("log", "--all", "--format=%x00%H %cI", "--numstat", "--", c.tasks)
	if err != nil {
		fmt.Fprintln(c.errOut, err)
		return 1
	}
	type workInfo struct {
		when  time.Time
		sha   string
		lines int
	}
	last := make(map[string]workInfo)
	touched := make(map[string]time.Time)
	count := make(map[string]int)

	chunks := strings.Split(logOut, "\x00")
	for _, chunk := range chunks[1:] {
		var lines []string
		for _, l := range strings.Split(strings.TrimSpace(chunk), "\n") {
			if l != "" {
				lines = append(lines, l)
			}
		}
		if len(lines) == 0 {
			continue
		}
		hdr := strings.SplitN(lines[0], " ", 2)
		if len(hdr) != 2 {
			continue
		}
		sha, iso := hdr[0], hdr[1]
		when, err := time.Parse(time.RFC3339, iso)
		if err != nil {
			continue
		}
		for _, row := range lines[1:] {
			parts := strings.Split(row, "\t")
			if len(parts) < 3 {
				continue
			}
			added, deleted, f := parts[0], parts[1], parts[2]
			if !strings.HasSuffix(f, ".md") {
				continue
			}
			count[f]++
			na, _ := strconv.Atoi(added)
			nd, _ := strconv.Atoi(deleted)
			n := na + nd
			if _, ok := touched[f]; !ok {
				touched[f] = when
			}
			prev, exists := last[f]
			if !exists || (prev.lines < tdWorkLines && n >= tdWorkLines) {
				last[f] = workInfo{when: when, sha: sha, lines: n}
			}
		}
	}

	dirty := c.uncommittedEverywhere([]string{c.tasks})
	elsewhereOut, _ := c.git("log", "--all", "--not", c.mainRef, "--format=", "--name-only", "--", c.completed)
	elsewhere := make(map[string]bool)
	for _, f := range strings.Fields(elsewhereOut) {
		elsewhere[f] = true
	}

	lsTreeOut, err := c.git("ls-tree", "-r", "--name-only", c.mainRef, "--", c.tasks)
	if err != nil {
		fmt.Fprintln(c.errOut, err)
		return 1
	}
	var onRef []string
	onRefSet := make(map[string]bool)
	for _, p := range strings.Fields(lsTreeOut) {
		if strings.HasSuffix(p, ".md") {
			onRef = append(onRef, p)
			onRefSet[p] = true
		}
	}
	texts := make(map[string]string, len(onRef))
	for _, p := range onRef {
		txt, _ := c.git("show", c.mainRef+":"+p)
		texts[p] = txt
	}

	type rankRow struct {
		when  time.Time
		rel   string
		born  string
		count int
		flags []string
	}
	var rows []rankRow
	modified := make(map[string]bool)
	for _, d := range dirty {
		if d.state == "modified" {
			modified[d.rel] = true
		}
		if d.state != "untracked" || onRefSet[d.rel] {
			continue
		}
		full := filepath.Join(d.wt, filepath.FromSlash(d.rel))
		raw, err := os.ReadFile(full)
		if err != nil {
			continue
		}
		st, err := os.Stat(full)
		if err != nil {
			continue
		}
		key := fmt.Sprintf("%s  (only in %s)", d.rel, tdHome(d.wt))
		texts[key] = string(raw)
		mt := st.ModTime()
		rows = append(rows, rankRow{
			when:  mt,
			rel:   key,
			born:  mt.Format("2006-01-02"),
			count: 0,
			flags: []string{"UNCOMMITTED: never committed on any ref"},
		})
	}

	for _, rel := range onRef {
		if tdIsStub(texts[rel]) {
			continue
		}
		var flags []string
		if elsewhere[c.completed+path.Base(rel)] {
			flags = append(flags, "ARCHIVED ON AN UNMERGED REF (another session is closing it)")
		}
		wi, ok := last[rel]
		if !ok {
			continue
		}
		if touched[rel].After(wi.when) {
			flags = append(flags, fmt.Sprintf("touched %s", touched[rel].Local().Format("2006-01-02")))
		}
		if modified[rel] {
			flags = append(flags, "uncommitted edits in a worktree")
		}
		if !c.isAncestor(wi.sha, c.mainRef) {
			flags = append(flags, fmt.Sprintf("latest work not on %s", c.mainRef))
		}
		rows = append(rows, rankRow{when: wi.when, rel: rel, count: count[rel], flags: flags})
	}

	sort.SliceStable(rows, func(i, j int) bool { return rows[i].when.After(rows[j].when) })
	if *top > 0 && len(rows) > *top {
		rows = rows[:*top]
	}

	fmt.Fprintf(c.out, "%2s  %-16s  %-10s  %7s  %5s  %-10s  doc  [ledger; flags]\n",
		"#", "last worked", "created", "commits", "lines", "reviewed")
	for i, r := range rows {
		text := texts[r.rel]
		born := r.born
		if born == "" {
			bOut, _ := c.git("log", "--all", "--follow", "--diff-filter=A", "--format=%cs", "--", r.rel)
			parts := strings.Fields(bOut)
			if len(parts) > 0 {
				born = parts[len(parts)-1]
			} else {
				born = "?"
			}
		}
		footMatches := tdFooterRe.FindAllStringSubmatch(text, -1)
		reviewed := "none"
		if len(footMatches) > 0 {
			reviewed = footMatches[len(footMatches)-1][1]
		}
		extraParts := append([]string{tdLedgerSummary(text)}, r.flags...)
		lineCount := 0
		if text != "" {
			lineCount = len(strings.Split(strings.TrimSuffix(text, "\n"), "\n"))
		}
		fmt.Fprintf(c.out, "%2d  %s  %-10s  %7d  %5d  %-10s  %s  [%s]\n",
			i+1, r.when.Local().Format("2006-01-02 15:04"), born, r.count, lineCount,
			reviewed, strings.TrimPrefix(r.rel, "docs/"), strings.Join(extraParts, "; "))
	}
	return 0
}

// ---------------------------------------------------------------- check

func (c *tdCtx) actualCounts() (total, inTasks, inParked int) {
	for _, rel := range c.globMD(c.tasks, "task-*.md") {
		if !tdIsStub(c.read(rel)) {
			inTasks++
		}
	}
	for _, rel := range c.globMD(c.parked, "task-*.md") {
		if !tdIsStub(c.read(rel)) {
			inParked++
		}
	}
	return inTasks + inParked, inTasks, inParked
}

func (c *tdCtx) archiveCount() int {
	entries, err := os.ReadDir(filepath.Join(c.store(), filepath.FromSlash(c.completed)))
	if err != nil {
		return 0
	}
	return len(entries)
}

func (c *tdCtx) references(rel string) []string {
	outStr, _ := c.git("grep", "-l", "-I", "-F", path.Base(rel), "--", ".")
	var out []string
	for _, f := range strings.Split(outStr, "\n") {
		f = strings.TrimSpace(f)
		if f == "" || f == rel || c.isFrozen(f) {
			continue
		}
		if _, changed := tdRewriteRefs(c.read(f), f, rel, rel+".probe"); changed {
			out = append(out, f)
		}
	}
	return out
}

func (c *tdCtx) cmdCheck(args []string) int {
	fs := flag.NewFlagSet("task-docs check", flag.ContinueOnError)
	fs.SetOutput(c.errOut)
	strict := fs.Bool("strict", false, "exit 1 on problems")
	verbose := fs.Bool("v", false, "list live docs without a footer")
	fs.BoolVar(verbose, "verbose", false, "list live docs without a footer")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	problems := 0
	dirty := c.uncommittedEverywhere(nil)
	sort.Slice(dirty, func(i, j int) bool {
		if dirty[i].state != dirty[j].state {
			return dirty[i].state < dirty[j].state
		}
		return dirty[i].rel < dirty[j].rel
	})
	fmt.Fprintln(c.out, "Uncommitted docs in this repo's worktrees (an untracked design record can be lost; commit it or say why not):")
	for _, d := range dirty {
		fmt.Fprintf(c.out, "  %-9s  %s  (%s)\n", d.state, d.rel, tdHome(d.wt))
		if d.state == "untracked" {
			problems++
		}
	}
	if len(dirty) == 0 {
		fmt.Fprintln(c.out, "  none")
	}

	files, _ := c.trackedFiles()
	var missing []string
	for _, p := range files {
		if !strings.HasPrefix(p, c.completed) || !strings.HasSuffix(p, ".md") {
			continue
		}
		lines := strings.Split(c.read(p), "\n")
		if len(lines) > 40 {
			lines = lines[:40]
		}
		if !strings.Contains(strings.Join(lines, "\n"), tdHeaderStart) {
			missing = append(missing, p)
		}
	}
	fmt.Fprintf(c.out, "\nArchived docs without the ARCHIVED header (%s has it): %d\n", c.headerSource, len(missing))
	for _, p := range missing {
		fmt.Fprintf(c.out, "  %s\n", p)
	}
	problems += len(missing)

	live := c.liveDocsOnDisk()
	var noFoot []string
	for _, p := range live {
		if !tdFooterRe.MatchString(c.read(p)) {
			noFoot = append(noFoot, p)
		}
	}
	fmt.Fprintf(c.out, "\nLive docs without a <!-- doc-reviewed: --> footer: %d of %d\n", len(noFoot), len(live))
	if *verbose {
		for _, p := range noFoot {
			fmt.Fprintf(c.out, "  %s\n", p)
		}
	}

	fmt.Fprintln(c.out, "\nLedgers:")
	without := 0
	for _, p := range live {
		txt := c.read(p)
		if _, ok := tdLedger(txt); !ok {
			without++
		} else {
			fmt.Fprintf(c.out, "  %-34s  %s\n", tdLedgerSummary(txt), p)
		}
	}
	fmt.Fprintf(c.out, "  %d of %d live docs have no ledger\n", without, len(live))

	total, inTasks, inParked := c.actualCounts()
	stubs := c.stubsOnDisk()
	fmt.Fprintln(c.out, "\nDesign records and the archive, counted from the tree (pointer stubs are not design records):")
	fmt.Fprintf(c.out, "  design records: %d (%d in tasks/, %d in tasks/parked/), plus %d pointer stubs\n",
		total, inTasks, inParked, len(stubs))
	fmt.Fprintf(c.out, "  archive: %d in completed/\n", c.archiveCount())

	fmt.Fprintln(c.out, "\nPointer stubs, and how many live files still use the old path:")
	for _, rel := range stubs {
		users := c.references(rel)
		suffix := ""
		if len(users) == 0 {
			suffix = "  <- nothing uses it; the stub can go"
		}
		fmt.Fprintf(c.out, "  %3d files  %s%s\n", len(users), rel, suffix)
	}

	fmt.Fprintf(c.out, "\nLive references to a %s path that no longer exists:\n", c.tasks)
	type scanSpec struct {
		base  string
		head  string
		strip string
	}
	// head matches a task-doc path with or without the legacy prefix; it is used both as RE2 and as git grep -E
	// (POSIX ERE), so it uses only syntax the two share.
	head := regexp.QuoteMeta(c.tasks)
	if c.legacy != "" {
		head = "(" + regexp.QuoteMeta(c.legacy) + ")?" + head
	}
	scans := []scanSpec{{c.store(), head, c.legacy}}
	if c.notes != "" {
		scans = append(scans, scanSpec{c.root, "docs/tasks/", "docs/"})
	}
	dangling := 0
	for _, sc := range scans {
		pat := regexp.MustCompile(sc.head + `(?:parked/)?[A-Za-z0-9._-]+\.md`)
		var grepOut string
		if sc.base == c.store() {
			grepOut, _ = c.git("grep", "-l", "-I", "-E", sc.head, "--", ".")
		} else {
			grepOut, _ = c.rgit("grep", "-l", "-I", "-E", sc.head, "--", ".")
		}
		for _, f := range strings.Split(grepOut, "\n") {
			f = strings.TrimSpace(f)
			if f == "" {
				continue
			}
			if sc.base == c.store() && c.isFrozen(f) {
				continue
			}
			raw, err := os.ReadFile(filepath.Join(sc.base, filepath.FromSlash(f)))
			if err != nil {
				continue
			}
			body := string(raw)
			for _, idx := range pat.FindAllStringIndex(body, -1) {
				if idx[0] > 0 && tdIsIdentOrHyphen(body[idx[0]-1]) {
					continue
				}
				matched := body[idx[0]:idx[1]]
				target := strings.TrimPrefix(matched, sc.strip)
				if _, err := os.Stat(filepath.Join(c.store(), filepath.FromSlash(target))); err != nil {
					dangling++
					lineNo := strings.Count(body[:idx[0]], "\n") + 1
					fmt.Fprintf(c.out, "  %s:%d  %s\n", f, lineNo, matched)
				}
			}
		}
	}
	if dangling == 0 {
		fmt.Fprintln(c.out, "  none")
	} else {
		fmt.Fprintf(c.out, "  (%d)\n", dangling)
	}
	if *strict && problems > 0 {
		return 1
	}
	return 0
}

func tdIsIdentOrHyphen(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_' || b == '-'
}

func tdIsAlnum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func tdIsPathBoundary(b byte) bool {
	return tdIsIdentOrHyphen(b) || b == '.'
}

// ---------------------------------------------------------------- evidence

func tdFindIDs(s string) []string {
	var out []string
	for _, idx := range tdIDCoreRe.FindAllStringIndex(s, -1) {
		if idx[0] > 0 && (tdIsAlnum(s[idx[0]-1]) || s[idx[0]-1] == '-') {
			continue
		}
		if idx[1] < len(s) && tdIsAlnum(s[idx[1]]) {
			continue
		}
		out = append(out, s[idx[0]:idx[1]])
	}
	return out
}

func tdPrefix(t string) string { return tdPrefixTrimRe.ReplaceAllString(t, "") }

func tdDocIDs(text string) []string {
	var anchors []string
	for _, line := range strings.Split(text, "\n") {
		s := strings.TrimSpace(line)
		if strings.HasPrefix(s, "|") && strings.Count(s, "|") > 1 {
			parts := strings.Split(s, "|")
			anchors = append(anchors, tdFindIDs(parts[1])...)
		} else if strings.HasPrefix(s, "#") || strings.HasPrefix(s, "**") || strings.HasPrefix(s, "- **") {
			lim := min(60, len(s))
			anchors = append(anchors, tdFindIDs(s[:lim])...)
		}
	}
	nums := make(map[string]map[string]bool)
	for _, t := range anchors {
		p := tdPrefix(t)
		if nums[p] == nil {
			nums[p] = make(map[string]bool)
		}
		if n := tdNumRe.FindString(t); n != "" {
			nums[p][n] = true
		}
	}
	own := make(map[string]bool)
	for p, ns := range nums {
		if len(ns) >= 2 {
			own[p] = true
		}
	}
	seenMap := make(map[string]bool)
	var seen []string
	for _, t := range tdFindIDs(text) {
		if own[tdPrefix(t)] && !seenMap[t] {
			seenMap[t] = true
			seen = append(seen, t)
		}
	}
	sort.Slice(seen, func(i, j int) bool {
		pi, pj := tdPrefix(seen[i]), tdPrefix(seen[j])
		if pi != pj {
			return pi < pj
		}
		ni, _ := strconv.Atoi(tdNumRe.FindString(seen[i]))
		nj, _ := strconv.Atoi(tdNumRe.FindString(seen[j]))
		if ni != nj {
			return ni < nj
		}
		return seen[i] < seen[j]
	})
	return seen
}

func (c *tdCtx) cmdEvidence(args []string) int {
	// Accept positional doc before or after -n.
	var docArg string
	var flagArgs []string
	for i := 0; i < len(args); i++ {
		if args[i] == "-n" && i+1 < len(args) {
			flagArgs = append(flagArgs, args[i], args[i+1])
			i++
		} else if strings.HasPrefix(args[i], "-") {
			flagArgs = append(flagArgs, args[i])
		} else if docArg == "" {
			docArg = args[i]
		}
	}
	fs := flag.NewFlagSet("task-docs evidence", flag.ContinueOnError)
	fs.SetOutput(c.errOut)
	nShow := fs.Int("n", 3, "commits shown per ID")
	if err := fs.Parse(flagArgs); err != nil {
		return 2
	}
	if docArg == "" {
		fmt.Fprintln(c.errOut, "task-docs evidence: DOC is required")
		return 2
	}
	rel, err := c.resolveDoc(docArg)
	if err != nil {
		fmt.Fprintln(c.errOut, err)
		return 1
	}
	stem := strings.TrimSuffix(path.Base(rel), path.Ext(rel))
	slug := tdSlugDateRe.ReplaceAllString(strings.TrimPrefix(stem, "task-"), "")
	ids := tdDocIDs(c.read(rel))

	famCounts := make(map[string]int)
	for _, t := range ids {
		famCounts[tdPrefix(t)]++
	}
	mainFam := ""
	bestCnt := 0
	for p, cnt := range famCounts {
		if len(p) >= 2 && (cnt > bestCnt || (cnt == bestCnt && p < mainFam)) {
			mainFam = p
			bestCnt = cnt
		}
	}
	ctxParts := []string{regexp.QuoteMeta(stem), regexp.QuoteMeta(slug), regexp.QuoteMeta(strings.ReplaceAll(slug, "-", " "))}
	ctxRe := regexp.MustCompile("(?i)" + strings.Join(ctxParts, "|"))
	var mainFamRe *regexp.Regexp
	if mainFam != "" {
		mainFamRe = regexp.MustCompile("(?i)" + regexp.QuoteMeta(mainFam) + `\d`)
	}
	matchesCtx := func(s string) bool {
		if ctxRe.MatchString(s) {
			return true
		}
		if mainFamRe != nil {
			for _, idx := range mainFamRe.FindAllStringIndex(s, -1) {
				if idx[0] == 0 || !tdIsAlnum(s[idx[0]-1]) {
					return true
				}
			}
		}
		return false
	}

	famHint := ""
	if mainFam != "" {
		famHint = fmt.Sprintf(" or any %sn", mainFam)
	}
	fmt.Fprintf(c.out, "%s: %d item IDs (%s)\n", rel, len(ids), strings.Join(ids, ", "))
	fmt.Fprintf(c.out, "A commit counts as this doc's when it names an ID of a two-letter-or-longer family, or names an ID and also the\ndoc ('%s'%s). Newest first; a hint for the reviewer, not a verdict.\n\n", slug, famHint)

	for _, t := range ids {
		pat := fmt.Sprintf(`(^|[^A-Za-z0-9-])%s([^A-Za-z0-9]|$)`, regexp.QuoteMeta(t))
		rawLog, _ := c.rgit("log", c.mainRef, "-E", "--grep="+pat, "--format=%h %cs %s\x1f%b\x1e")
		var entries [][2]string
		for _, e := range strings.Split(rawLog, "\x1e") {
			if strings.TrimSpace(e) == "" {
				continue
			}
			subj, body, _ := strings.Cut(e, "\x1f")
			entries = append(entries, [2]string{strings.TrimSpace(subj), body})
		}
		var mine []string
		for _, e := range entries {
			if len(tdPrefix(t)) >= 2 || matchesCtx(e[0]+e[1]) {
				mine = append(mine, e[0])
			}
		}
		brOut, _ := c.rgit("log", "--all", "--not", c.mainRef, "-E", "--grep="+pat, "--format=%h")
		br := strings.Fields(brOut)
		ofNote := ""
		if len(entries) != len(mine) {
			ofNote = fmt.Sprintf(" (of %d naming %s)", len(entries), t)
		}
		brNote := ""
		if len(br) > 0 {
			brNote = fmt.Sprintf(", %d on unmerged refs", len(br))
		}
		fmt.Fprintf(c.out, "%-8s %3d this doc's%s%s\n", t, len(mine), ofNote, brNote)
		for i, s := range mine {
			if i >= *nShow {
				break
			}
			if len(s) > 150 {
				s = s[:150]
			}
			fmt.Fprintf(c.out, "         %s\n", s)
		}
	}
	return 0
}

// ---------------------------------------------------------------- entrypoint

func runTaskDocs(args []string) int {
	return runTaskDocsWith("", args, os.Stdout, os.Stderr)
}

func runTaskDocsWith(root string, args []string, out, errOut io.Writer) int {
	mainRef := "origin/main"
	notesArg := ""
	var rest []string
	for i := 0; i < len(args); i++ {
		if args[i] == "--main" && i+1 < len(args) {
			mainRef = args[i+1]
			i++
			continue
		}
		if args[i] == "--notes" && i+1 < len(args) {
			notesArg = args[i+1]
			i++
			continue
		}
		rest = append(rest, args[i])
	}
	if len(rest) == 0 {
		fmt.Fprintln(errOut, "usage: repotool task-docs [--main REF] [--notes PATH] <rank|check|evidence|archive|unstub> [args...]")
		return 2
	}
	ctx := newTDCtx(root, notesArg, mainRef, out, errOut)
	where := filepath.Join(ctx.root, "docs")
	why := "no notes checkout with a tasks/ directory"
	if ctx.notes != "" {
		where = ctx.notes
		why = "the notes checkout"
	}
	fmt.Fprintf(errOut, "task_docs: task docs read from %s (%s)\n", where, why)
	switch rest[0] {
	case "rank":
		return ctx.cmdRank(rest[1:])
	case "check":
		return ctx.cmdCheck(rest[1:])
	case "evidence":
		return ctx.cmdEvidence(rest[1:])
	case "archive":
		return ctx.cmdArchive(rest[1:])
	case "unstub":
		return ctx.cmdUnstub(rest[1:])
	default:
		fmt.Fprintf(errOut, "task-docs: unknown subcommand %q\n", rest[0])
		return 2
	}
}
