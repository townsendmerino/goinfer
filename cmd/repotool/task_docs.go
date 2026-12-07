package main

import (
	"bytes"
	"encoding/json"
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
	scans := []scanSpec{{c.store(), regexp.QuoteMeta(c.legacy) + "?" + regexp.QuoteMeta(c.tasks), c.legacy}}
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

// ---------------------------------------------------------------- path & ref rewriting

func posixRel(base, target string) string {
	base = path.Clean(base)
	target = path.Clean(target)
	if base == "" || base == "." {
		return target
	}
	if base == target {
		return "."
	}
	bParts := strings.Split(base, "/")
	tParts := strings.Split(target, "/")
	i := 0
	for i < len(bParts) && i < len(tParts) && bParts[i] == tParts[i] {
		i++
	}
	var out []string
	for j := i; j < len(bParts); j++ {
		out = append(out, "..")
	}
	out = append(out, tParts[i:]...)
	return strings.Join(out, "/")
}

func tdRetarget(target, fromFile, oldPath, newPath string) (string, bool) {
	if tdSchemeRe.MatchString(target) {
		return "", false
	}
	p, frag, hasFrag := strings.Cut(target, "#")
	if p == "" {
		return "", false
	}
	suffix := ""
	if hasFrag {
		suffix = "#" + frag
	}
	if p == oldPath {
		return newPath + suffix, true
	}
	base := path.Dir(fromFile)
	if base == "." {
		base = ""
	}
	if path.Clean(path.Join(base, p)) == oldPath {
		return posixRel(base, newPath) + suffix, true
	}
	return "", false
}

func tdReplaceRepoRoot(s, oldPath, newPath string) string {
	var b strings.Builder
	pos := 0
	for {
		idx := strings.Index(s[pos:], oldPath)
		if idx < 0 {
			b.WriteString(s[pos:])
			break
		}
		abs := pos + idx
		b.WriteString(s[pos:abs])
		if abs == 0 || !tdIsPathBoundary(s[abs-1]) {
			b.WriteString(newPath)
		} else {
			b.WriteString(oldPath)
		}
		pos = abs + len(oldPath)
	}
	return b.String()
}

func tdRewriteRefs(text, fromFile, oldPath, newPath string) (string, bool) {
	out := tdLinkRe.ReplaceAllStringFunc(text, func(m string) string {
		sub := tdLinkRe.FindStringSubmatch(m)
		if t, ok := tdRetarget(sub[2], fromFile, oldPath, newPath); ok {
			return sub[1] + t + sub[3]
		}
		return m
	})
	out = tdRefDefRe.ReplaceAllStringFunc(out, func(m string) string {
		sub := tdRefDefRe.FindStringSubmatch(m)
		if t, ok := tdRetarget(sub[2], fromFile, oldPath, newPath); ok {
			return sub[1] + t
		}
		return m
	})
	out = tdTickRe.ReplaceAllStringFunc(out, func(m string) string {
		sub := tdTickRe.FindStringSubmatch(m)
		if t, ok := tdRetarget(sub[1], fromFile, oldPath, newPath); ok {
			return "`" + t + "`"
		}
		return m
	})
	out = tdReplaceRepoRoot(out, oldPath, newPath)
	return out, out != text
}

func tdMoveOutboundLinks(text, oldPath, newPath string) string {
	oldDir, newDir := path.Dir(oldPath), path.Dir(newPath)
	fix := func(target string) string {
		if tdSchemeRe.MatchString(target) {
			return target
		}
		p, frag, hasFrag := strings.Cut(target, "#")
		if p == "" || strings.HasPrefix(p, "docs/") || strings.HasPrefix(p, "./docs/") {
			return target
		}
		moved := posixRel(newDir, path.Clean(path.Join(oldDir, p)))
		if hasFrag {
			return moved + "#" + frag
		}
		return moved
	}
	out := tdLinkRe.ReplaceAllStringFunc(text, func(m string) string {
		sub := tdLinkRe.FindStringSubmatch(m)
		return sub[1] + fix(sub[2]) + sub[3]
	})
	return tdRefDefRe.ReplaceAllStringFunc(out, func(m string) string {
		sub := tdRefDefRe.FindStringSubmatch(m)
		return sub[1] + fix(sub[2])
	})
}

func tdArchivedText(text, status, header string) string {
	lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	var title string
	body := text
	if len(lines) > 0 && strings.HasPrefix(lines[0], "# ") {
		title = lines[0]
		body = strings.TrimLeft(strings.Join(lines[1:], "\n"), "\n")
	}
	body = strings.TrimRight(tdFooterRe.ReplaceAllString(body, ""), " \t\r\n") + "\n"
	st := strings.TrimSpace(status)
	if !strings.HasPrefix(st, ">") {
		var quoted []string
		for _, l := range strings.Split(st, "\n") {
			if l != "" {
				quoted = append(quoted, "> "+l)
			} else {
				quoted = append(quoted, ">")
			}
		}
		st = strings.Join(quoted, "\n")
	}
	var parts []string
	if title != "" {
		parts = append(parts, title, "")
	}
	parts = append(parts, header, "", st, "", body)
	return strings.Join(parts, "\n")
}

func tdStubText(text, oldPath, newPath, line string) string {
	title := "# " + strings.TrimSuffix(path.Base(oldPath), path.Ext(oldPath))
	if strings.HasPrefix(text, "# ") {
		title, _, _ = strings.Cut(text, "\n")
	}
	link := posixRel(path.Dir(oldPath), newPath)
	what := ""
	if strings.TrimSpace(line) != "" {
		what = " " + strings.TrimSpace(line)
	}
	return fmt.Sprintf("%s\n\n**Moved.** Archived %s; the doc now lives at\n[`%s`](%s).%s Pointer kept here because other pages and code comments\nlink to this path.\n",
		title, time.Now().Format("2006-01-02"), strings.TrimPrefix(newPath, "docs/"), link, what)
}

func (c *tdCtx) canonicalHeader() (string, error) {
	src := filepath.Join(c.store(), filepath.FromSlash(c.headerSource))
	if _, err := os.Stat(src); err != nil {
		src = filepath.Join(c.root, "docs", "completed", path.Base(c.headerSource))
	}
	raw, err := os.ReadFile(src)
	if err != nil {
		return "", fmt.Errorf("the reference archive %s is in neither %s nor %s",
			c.headerSource, c.store(), filepath.Join(c.root, "docs", "completed"))
	}
	lines := strings.Split(string(raw), "\n")
	start := -1
	for i, l := range lines {
		if strings.HasPrefix(l, tdHeaderStart) {
			start = i
			break
		}
	}
	if start < 0 {
		return "", fmt.Errorf("reference archive %s does not contain %s", src, tdHeaderStart)
	}
	end := start
	for end < len(lines) && strings.HasPrefix(lines[end], ">") {
		end++
	}
	return strings.Join(lines[start:end], "\n"), nil
}

func tdUnifiedDiff(before, after, fromName, toName string) string {
	if before == after {
		return ""
	}
	aLines := strings.Split(strings.TrimSuffix(before, "\n"), "\n")
	bLines := strings.Split(strings.TrimSuffix(after, "\n"), "\n")
	var b strings.Builder
	fmt.Fprintf(&b, "--- %s\n+++ %s\n", fromName, toName)
	maxLen := max(len(aLines), len(bLines))
	for i := 0; i < maxLen; i++ {
		var a, bl string
		hasA, hasB := i < len(aLines), i < len(bLines)
		if hasA {
			a = aLines[i]
		}
		if hasB {
			bl = bLines[i]
		}
		if hasA && hasB && a == bl {
			continue
		}
		if hasA {
			fmt.Fprintf(&b, "-%s\n", a)
		}
		if hasB {
			fmt.Fprintf(&b, "+%s\n", bl)
		}
	}
	return b.String()
}

// ---------------------------------------------------------------- archive

func (c *tdCtx) cmdArchive(args []string) int {
	var docArg string
	var flagArgs []string
	for i := 0; i < len(args); i++ {
		if (args[i] == "--status" || args[i] == "--refs" || args[i] == "--stub-line") && i+1 < len(args) {
			flagArgs = append(flagArgs, args[i], args[i+1])
			i++
		} else if strings.HasPrefix(args[i], "-") {
			flagArgs = append(flagArgs, args[i])
		} else if docArg == "" {
			docArg = args[i]
		}
	}
	fs := flag.NewFlagSet("task-docs archive", flag.ContinueOnError)
	fs.SetOutput(c.errOut)
	statusPath := fs.String("status", "", "status block file ('-' for stdin)")
	refsMode := fs.String("refs", "auto", "auto|docs|all|stub")
	stubLine := fs.String("stub-line", "", "one sentence for the pointer stub")
	apply := fs.Bool("apply", false, "write files and run citation lint")
	stage := fs.Bool("stage", false, "git add changed paths")
	if err := fs.Parse(flagArgs); err != nil {
		return 2
	}
	if docArg == "" || *statusPath == "" {
		fmt.Fprintln(c.errOut, "task-docs archive: DOC and --status are required")
		return 2
	}
	oldPath, err := c.resolveDoc(docArg)
	if err != nil {
		fmt.Fprintln(c.errOut, err)
		return 1
	}
	if _, dirty := c.uncommitted([]string{c.tasks})[oldPath]; dirty {
		fmt.Fprintf(c.errOut, "%s has uncommitted changes; commit them first, so the archive commit is only the archive\n", oldPath)
		return 1
	}
	newPath := c.completed + path.Base(oldPath)
	if _, err := os.Stat(filepath.Join(c.store(), filepath.FromSlash(newPath))); err == nil {
		fmt.Fprintf(c.errOut, "%s already exists\n", newPath)
		return 1
	}
	var statusBytes []byte
	if *statusPath == "-" {
		statusBytes, err = io.ReadAll(os.Stdin)
	} else {
		statusBytes, err = os.ReadFile(*statusPath)
	}
	if err != nil {
		fmt.Fprintln(c.errOut, err)
		return 1
	}
	status := string(statusBytes)
	if strings.TrimSpace(status) == "" {
		fmt.Fprintln(c.errOut, "the status block is empty: say what closed the doc, what the tree says now, and what it did not own")
		return 1
	}
	header, err := c.canonicalHeader()
	if err != nil {
		fmt.Fprintln(c.errOut, err)
		return 1
	}

	refs := c.references(oldPath)
	generated := make(map[string]string)
	var codeSide []string
	for _, f := range refs {
		if cmd, ok := c.generatedBy(f); ok {
			generated[f] = cmd
			codeSide = append(codeSide, f)
		} else if !c.isDocsOnly(f) {
			codeSide = append(codeSide, f)
		}
	}
	mode := *refsMode
	if mode == "auto" {
		if len(codeSide) > 0 {
			mode = "docs+stub"
		} else {
			mode = "docs"
		}
	}
	var repoint []string
	repointSet := make(map[string]bool)
	for _, f := range refs {
		if _, isGen := generated[f]; isGen {
			continue
		}
		if mode == "all" || ((mode == "docs" || mode == "docs+stub") && c.isDocsOnly(f)) {
			repoint = append(repoint, f)
			repointSet[f] = true
		}
	}
	keepStub := mode == "stub" || mode == "docs+stub" || len(generated) > 0

	text := c.read(oldPath)
	planned := map[string]string{
		newPath: tdArchivedText(tdMoveOutboundLinks(text, oldPath, newPath), status, header),
	}
	for _, f := range repoint {
		if out, changed := tdRewriteRefs(c.read(f), f, oldPath, newPath); changed {
			planned[f] = out
		}
	}
	if keepStub {
		planned[oldPath] = tdStubText(text, oldPath, newPath, *stubLine)
	}

	fmt.Fprintf(c.out, "archive %s -> %s\n", oldPath, newPath)
	fmt.Fprintf(c.out, "  live references (frozen records excluded): %d file(s), %d outside docs/ and .claude/\n", len(refs), len(codeSide))
	if c.notes != "" {
		pubOut, _ := c.rgit("grep", "-l", "-I", "-F", "docs/tasks/"+path.Base(oldPath), "--", ".")
		pubCount := 0
		for _, f := range strings.Split(pubOut, "\n") {
			f = strings.TrimSpace(f)
			if f != "" && !strings.HasPrefix(f, "docs/completed/") && !strings.HasPrefix(f, "testdata/") {
				pubCount++
			}
		}
		fmt.Fprintf(c.out, "  public-tree files still citing docs/tasks/%s (left as they are; the citation repoint does them): %d\n",
			path.Base(oldPath), pubCount)
	}
	stubNote := ""
	if keepStub {
		stubNote = "; leave a pointer stub at the old path"
	}
	fmt.Fprintf(c.out, "  mode %s: re-point %d file(s)%s\n", mode, len(repoint), stubNote)
	var unpointed []string
	for _, f := range refs {
		if !repointSet[f] {
			unpointed = append(unpointed, f)
		}
	}
	sort.Strings(unpointed)
	for _, f := range unpointed {
		why := ""
		if cmd, isGen := generated[f]; isGen {
			if cmd == "" {
				cmd = "its regenerate command"
			}
			why = fmt.Sprintf("  (generated: re-point its generator, then `%s`)", cmd)
		}
		fmt.Fprintf(c.out, "    still pointing at the stub: %s%s\n", f, why)
	}
	if !*apply {
		keys := make([]string, 0, len(planned))
		for k := range planned {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, f := range keys {
			before := c.read(f)
			fromName := "a/" + f
			if f == newPath || f == oldPath {
				before = text
				if f == newPath {
					fromName = "a/" + oldPath
				}
			}
			fmt.Fprint(c.out, tdUnifiedDiff(before, planned[f], fromName, "b/"+f))
		}
		fmt.Fprintln(c.out, "\n(dry run: nothing written; add --apply)")
		return 0
	}

	_ = os.MkdirAll(filepath.Dir(filepath.Join(c.store(), filepath.FromSlash(newPath))), 0o755)
	if _, err := c.git("mv", oldPath, newPath); err != nil {
		fmt.Fprintln(c.errOut, err)
		return 1
	}
	changedSet := make(map[string]bool)
	for f, out := range planned {
		if err := os.WriteFile(filepath.Join(c.store(), filepath.FromSlash(f)), []byte(out), 0o644); err != nil {
			fmt.Fprintln(c.errOut, err)
			return 1
		}
		changedSet[f] = true
	}
	if keepStub {
		changedSet[oldPath] = true
	}
	changed := sortedKeys(changedSet)

	lintArgs := []string{"scripts/queue_citation_lint.py"}
	if c.notes != "" {
		lintArgs = append(lintArgs, "--notes", c.notes)
	}
	pyBin := "python3"
	if _, err := exec.LookPath(pyBin); err != nil {
		pyBin = "python"
	}
	lintCmd := exec.Command(pyBin, lintArgs...)
	lintCmd.Dir = c.root
	lintCmd.Stdout = c.out
	lintCmd.Stderr = c.errOut
	lintRC := 0
	if err := lintCmd.Run(); err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			lintRC = ee.ExitCode()
		} else {
			lintRC = 1
		}
	}
	lintHint := ""
	if lintRC != 0 {
		lintHint = " — read it; rows keyed to the moved doc are refreshed by `--update`, never by deleting a citation"
	}
	fmt.Fprintf(c.out, "\ncitation lint exit %d%s\n", lintRC, lintHint)

	if *stage {
		addArgs := append([]string{"add", "--"}, changed...)
		if _, err := c.git(addArgs...); err != nil {
			fmt.Fprintln(c.errOut, err)
			return 1
		}
		fmt.Fprintf(c.out, "staged (with the rename): %s\n", strings.Join(changed, " "))
	} else {
		fmt.Fprintf(c.out, "the rename is staged; stage the rest with: git add -- %s\n", strings.Join(changed, " "))
	}
	subjStub := ""
	if keepStub {
		subjStub = "; a pointer stub stays at the old path"
	}
	fmt.Fprintf(c.out, "suggested subject: docs: archive %s (<what closed it>); its path updated in %d file(s)%s\n",
		strings.TrimSuffix(path.Base(oldPath), path.Ext(oldPath)), len(repoint), subjStub)
	return lintRC
}

// ---------------------------------------------------------------- unstub

func (c *tdCtx) stubTarget(rel string) (string, string) {
	m := tdLinkRe.FindStringSubmatch(c.read(rel))
	if m == nil {
		return "", "no markdown link found"
	}
	raw, _, _ := strings.Cut(m[2], "#")
	if raw == "" || tdSchemeRe.MatchString(raw) {
		return "", fmt.Sprintf("non-local link %q", m[2])
	}
	base := path.Dir(rel)
	if base == "." {
		base = ""
	}
	target := path.Clean(path.Join(base, raw))
	if _, err := os.Stat(filepath.Join(c.store(), filepath.FromSlash(target))); err != nil {
		return "", fmt.Sprintf("target %s does not exist", target)
	}
	if tdIsStub(c.read(target)) {
		return "", fmt.Sprintf("target %s is itself a stub", target)
	}
	return target, ""
}

func (c *tdCtx) frozenReferences(rel string) []string {
	outStr, _ := c.git("grep", "-l", "-I", "-F", path.Base(rel), "--", ".")
	var out []string
	for _, f := range strings.Split(outStr, "\n") {
		f = strings.TrimSpace(f)
		if f == "" || f == rel || !c.isFrozen(f) {
			continue
		}
		if _, changed := tdRewriteRefs(c.read(f), f, rel, rel+".probe"); changed {
			out = append(out, f)
		}
	}
	return out
}

func tdCountMentions(text, fromFile, oldPath string) int {
	probed, changed := tdRewriteRefs(text, fromFile, oldPath, tdUnstubProbe)
	if !changed {
		return 0
	}
	return strings.Count(probed, tdUnstubProbe)
}

func tdFnmatch(pattern, name string) bool {
	var b strings.Builder
	b.WriteString("^")
	for i := 0; i < len(pattern); i++ {
		switch pattern[i] {
		case '*':
			b.WriteString(".*")
		case '?':
			b.WriteByte('.')
		default:
			b.WriteString(regexp.QuoteMeta(pattern[i : i+1]))
		}
	}
	b.WriteString("$")
	re, err := regexp.Compile(b.String())
	if err != nil {
		return false
	}
	return re.MatchString(name)
}

func tdMatchesOnly(rel string, globs []string) bool {
	if len(globs) == 0 {
		return true
	}
	for _, g := range globs {
		if tdFnmatch(g, rel) {
			return true
		}
	}
	return false
}

func (c *tdCtx) parityHashedFiles() map[string]bool {
	out := make(map[string]bool)
	parityDir := filepath.Join(c.root, "testdata", "parity")
	if c.notes != "" || !isDir(parityDir) {
		return out
	}
	matches, _ := filepath.Glob(filepath.Join(parityDir, "*.json"))
	for _, p := range matches {
		raw, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		var data map[string]any
		if json.Unmarshal(raw, &data) != nil {
			continue
		}
		addList := func(v any) {
			arr, ok := v.([]any)
			if !ok {
				return
			}
			for _, item := range arr {
				if s, ok := item.(string); ok && !strings.HasSuffix(s, ".go") {
					out[s] = true
				}
			}
		}
		addList(data["own"])
		addList(data["covers"])
		if filepath.Base(p) == "shared_sets.json" {
			for _, v := range data {
				addList(v)
			}
		}
	}
	return out
}

func (c *tdCtx) cmdUnstub(args []string) int {
	fs := flag.NewFlagSet("task-docs unstub", flag.ContinueOnError)
	fs.SetOutput(c.errOut)
	var only stringSliceFlag
	fs.Var(&only, "only", "glob limiting rewritten files (repeatable)")
	hashed := fs.Bool("hashed", false, "also rewrite non-Go parity-hashed files")
	deleteStubs := fs.Bool("delete-stubs", false, "delete stubs with no remaining refs")
	apply := fs.Bool("apply", false, "write rewritten files and delete eligible stubs")
	stage := fs.Bool("stage", false, "git add changed paths")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	stubs := c.stubsOnDisk()
	type stubPair struct{ stub, target string }
	var valid []stubPair
	type skipPair struct{ stub, reason string }
	var skipped []skipPair
	for _, s := range stubs {
		target, errReason := c.stubTarget(s)
		if errReason != "" {
			skipped = append(skipped, skipPair{s, errReason})
		} else {
			valid = append(valid, stubPair{s, target})
		}
	}

	classFiles := map[string]map[string]bool{
		"FROZEN": {}, "GENERATED": {}, "HASHED": {}, "REPOINT": {},
	}
	classMentions := make(map[string]int)
	goFiles := make(map[string]bool)
	goMentions := 0
	genCmds := make(map[string]string)
	blocked := make(map[string][]string)
	hashedFiles := c.parityHashedFiles()
	readByGoFiles := make(map[string]bool)
	planned := make(map[string]string)
	stubNonGenRefs := make(map[string][]string)

	for _, vp := range valid {
		s, target := vp.stub, vp.target
		for _, f := range c.frozenReferences(s) {
			classFiles["FROZEN"][f] = true
			classMentions["FROZEN"] += tdCountMentions(c.read(f), f, s)
		}
		var nonGen []string
		for _, f := range c.references(s) {
			txt := c.read(f)
			if cmd, isGen := c.generatedBy(f); isGen {
				classFiles["GENERATED"][f] = true
				classMentions["GENERATED"] += tdCountMentions(txt, f, s)
				if cmd != "" {
					genCmds[f] = cmd
				} else {
					blocked[f] = append(blocked[f], s)
				}
				continue
			}
			if hashedFiles[f] {
				nonGen = append(nonGen, f)
				classFiles["HASHED"][f] = true
				classMentions["HASHED"] += tdCountMentions(txt, f, s)
				if *hashed && tdMatchesOnly(f, only) {
					cur := txt
					if prev, ok := planned[f]; ok {
						cur = prev
					}
					if out, changed := tdRewriteRefs(cur, f, s, target); changed {
						planned[f] = out
					}
				}
				continue
			}
			nonGen = append(nonGen, f)
			classFiles["REPOINT"][f] = true
			n := tdCountMentions(txt, f, s)
			classMentions["REPOINT"] += n
			if strings.HasSuffix(f, ".go") {
				goFiles[f] = true
				goMentions += n
			}
			if strings.HasPrefix(f, "docs/") && c.readByGo(f) {
				readByGoFiles[f] = true
			}
			if tdMatchesOnly(f, only) {
				cur := txt
				if prev, ok := planned[f]; ok {
					cur = prev
				}
				if out, changed := tdRewriteRefs(cur, f, s, target); changed {
					planned[f] = out
				}
			}
		}
		stubNonGenRefs[s] = nonGen
	}

	var deletable []string
	type keptStub struct {
		stub string
		n    int
	}
	var kept []keptStub
	if *deleteStubs {
		for _, vp := range valid {
			rem := 0
			for _, f := range stubNonGenRefs[vp.stub] {
				cur := c.read(f)
				if prev, ok := planned[f]; ok {
					cur = prev
				}
				if _, changed := tdRewriteRefs(cur, f, vp.stub, vp.target); changed {
					rem++
				}
			}
			if rem == 0 {
				deletable = append(deletable, vp.stub)
			} else {
				kept = append(kept, keptStub{vp.stub, rem})
			}
		}
	}

	fmt.Fprintf(c.out, "unstub: %d valid stub(s), %d skipped\n", len(valid), len(skipped))
	for _, sk := range skipped {
		fmt.Fprintf(c.out, "  SKIPPED %s: %s\n", sk.stub, sk.reason)
	}
	fmt.Fprintln(c.out, "  counts by class:")
	fmt.Fprintf(c.out, "    FROZEN (never edit):     %4d file(s), %4d mention(s)\n", len(classFiles["FROZEN"]), classMentions["FROZEN"])
	fmt.Fprintf(c.out, "    GENERATED (regenerate):  %4d file(s), %4d mention(s)\n", len(classFiles["GENERATED"]), classMentions["GENERATED"])
	fmt.Fprintf(c.out, "    HASHED (parity inputs):  %4d file(s), %4d mention(s)\n", len(classFiles["HASHED"]), classMentions["HASHED"])
	fmt.Fprintf(c.out, "    EVERYTHING ELSE:         %4d file(s), %4d mention(s)  (Go: %d file(s), %d mention(s))\n",
		len(classFiles["REPOINT"]), classMentions["REPOINT"], len(goFiles), goMentions)
	if len(only) > 0 {
		fmt.Fprintf(c.out, "    --only %v: matched %d file(s) to rewrite\n", []string(only), len(planned))
	}
	if len(classFiles["HASHED"]) > 0 && !*hashed {
		fmt.Fprintln(c.out, "  hashed inputs (skipped; pass --hashed to rewrite):")
		for _, f := range sortedKeys(classFiles["HASHED"]) {
			fmt.Fprintf(c.out, "    %s\n", f)
		}
	}
	if len(genCmds) > 0 {
		fmt.Fprintln(c.out, "  regenerate commands:")
		keys := make([]string, 0, len(genCmds))
		for k := range genCmds {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, f := range keys {
			fmt.Fprintf(c.out, "    %s: %s\n", f, genCmds[f])
		}
	}
	if len(blocked) > 0 {
		fmt.Fprintln(c.out, "  BLOCKED (generated_by returned no regenerate command):")
		keys := make([]string, 0, len(blocked))
		for k := range blocked {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, f := range keys {
			fmt.Fprintf(c.out, "    %s  (mentions: %s)\n", f, strings.Join(blocked[f], ", "))
		}
	}
	if len(readByGoFiles) > 0 {
		fmt.Fprintln(c.out, "  docs read by Go tests (re-run their tests with -v):")
		for _, f := range sortedKeys(readByGoFiles) {
			fmt.Fprintf(c.out, "    %s\n", f)
		}
	}
	if *deleteStubs {
		fmt.Fprintf(c.out, "  stubs eligible for deletion: %d (kept with remaining refs: %d)\n", len(deletable), len(kept))
		for _, s := range deletable {
			fmt.Fprintf(c.out, "    delete %s\n", s)
		}
		for _, k := range kept {
			fmt.Fprintf(c.out, "    keep %s (%d non-frozen, non-generated file(s) still mention it)\n", k.stub, k.n)
		}
	}

	if !*apply {
		keys := make([]string, 0, len(planned))
		for k := range planned {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, f := range keys {
			fmt.Fprint(c.out, tdUnifiedDiff(c.read(f), planned[f], "a/"+f, "b/"+f))
		}
		fmt.Fprintln(c.out, "\n(dry run: nothing written; add --apply)")
		return 0
	}

	changedSet := make(map[string]bool)
	for f, out := range planned {
		if err := os.WriteFile(filepath.Join(c.store(), filepath.FromSlash(f)), []byte(out), 0o644); err != nil {
			fmt.Fprintln(c.errOut, err)
			return 1
		}
		changedSet[f] = true
	}
	for _, s := range deletable {
		if err := os.Remove(filepath.Join(c.store(), filepath.FromSlash(s))); err != nil {
			fmt.Fprintln(c.errOut, err)
			return 1
		}
		changedSet[s] = true
	}
	changed := sortedKeys(changedSet)
	if *stage && len(changed) > 0 {
		addArgs := append([]string{"add", "--"}, changed...)
		if _, err := c.git(addArgs...); err != nil {
			fmt.Fprintln(c.errOut, err)
			return 1
		}
		fmt.Fprintf(c.out, "staged %d path(s)\n", len(changed))
	} else if len(changed) > 0 {
		fmt.Fprintf(c.out, "wrote %d file(s), deleted %d stub(s)\n", len(planned), len(deletable))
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
