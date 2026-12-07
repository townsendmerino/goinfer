package main

import (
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
	"strings"
	"time"
)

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
	return c.applyArchive(oldPath, newPath, planned, keepStub, *stage, len(repoint))
}

func (c *tdCtx) applyArchive(oldPath, newPath string, planned map[string]string, keepStub, stage bool, repointCount int) int {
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

	if stage {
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
		strings.TrimSuffix(path.Base(oldPath), path.Ext(oldPath)), repointCount, subjStub)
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
	return c.applyUnstub(planned, deletable, *stage)
}

func (c *tdCtx) applyUnstub(planned map[string]string, deletable []string, stage bool) int {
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
	if stage && len(changed) > 0 {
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
