package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

func clVerdictLine(rc int) string {
	if rc == 0 {
		return "VERDICT: PASS — citation lint: every citation resolves"
	}
	why := "citations do not resolve"
	if rc == 2 {
		why = "a search could not run"
	}
	return fmt.Sprintf("VERDICT: FAIL — citation lint: %s (exit %d; the reasons are printed above); the pre-push hook refuses this push", why, rc)
}

func (c *clCtx) runPinnedModules() int {
	c.pinnedModulesNeeded = map[string]bool{}
	c.pinnedFileCache = map[string]clPinnedHit{}
	pallow := c.pathAllowlist()
	queue := c.queueFile()
	body := ""
	if queue != "" {
		if raw, err := os.ReadFile(queue); err == nil {
			body = clBodyWithoutIndex(string(raw))
		}
	}
	for _, doc := range c.liveDocs() {
		dbody := body
		if doc != queue {
			raw, _ := os.ReadFile(doc)
			dbody = string(raw)
		}
		commit, _ := clPinnedMarker(dbody)
		if commit != "" && c.commitResolves(commit) {
			_ = c.checkPinned(c.docLabel(doc), commit, dbody, pallow)
		}
	}
	c.pinnedFileCache = map[string]clPinnedHit{}
	mods := make([]string, 0, len(c.pinnedModulesNeeded))
	for m := range c.pinnedModulesNeeded {
		mods = append(mods, m)
	}
	sort.Strings(mods)
	for _, m := range mods {
		fmt.Fprintln(c.out, m)
	}
	return 0
}

type clPathEntry struct {
	key string
	rel string
	ln  int
}

type clSymEntry struct {
	doc  string
	rel  string
	name string
}

type clResolvedPath struct {
	repo    string
	content string
	absent  bool // true when foreign repo absent
}

type clRunState struct {
	queue      string
	text       string
	body       string
	ipath      string
	itext      string
	pallow     map[string]string
	allowed    map[string]string
	paths      []clPathEntry
	symbols    []clSymEntry
	pinnedDocs map[string]string
	resolved   map[string]string
	unresolved []string
	orphaned   []string
	presolved  map[string]clResolvedPath
	pidxPrior  map[string]string
	bresolved  map[string]string
	bmissing   []string
}

func (c *clCtx) run(update, pinnedMods bool) int {
	c.repointPasses = 0
	c.resolvedFrom = map[[2]string]int{}
	c.localOnly = nil
	if _, err := c.modcacheRoot(); err != nil {
		fmt.Fprintln(c.errOut, err.Error())
		return 1
	}
	if pinnedMods {
		return c.runPinnedModules()
	}
	rc := c.runInner(update)
	fmt.Fprintln(c.out, clVerdictLine(rc))
	return rc
}

func (c *clCtx) runInner(update bool) int {
	queue := c.queueFile()
	notes := c.notesRoot()
	if notes == "" {
		fmt.Fprintln(c.out, "queue_citation_lint: no notes checkout (a sibling ../goinfer-notes, or --notes PATH): the task, queue, plan and scoping docs kept there were NOT examined here.")
	} else {
		fmt.Fprintf(c.out, "queue_citation_lint: notes checkout %s: its markdown documents are examined with this repository's (its completed/ is excluded like docs/completed/).\n", notes)
	}
	if queue == "" {
		fmt.Fprintln(c.out, "queue_citation_lint: PRIVATE ROWS SKIPPED — no queue file (docs/QUEUE.md is absent and no notes checkout holds queues/QUEUE.md): the queue's commit citations were NOT checked here.")
		if update {
			fmt.Fprintln(c.out, "queue_citation_lint --update: no queue, so no index to write.")
			return 0
		}
	}
	text := ""
	if queue != "" {
		raw, _ := os.ReadFile(queue)
		text = string(raw)
	}
	body := clBodyWithoutIndex(text)
	ipath := c.indexPath()
	itext := text
	if raw, err := os.ReadFile(ipath); err == nil {
		itext = string(raw)
	}

	if c.trackedFiles() == nil {
		fmt.Fprintln(c.out, "queue_citation_lint: git ls-files unavailable here (no repository, or git missing) — linting every markdown file in the tree, tracked or not, matching pre-J0 behavior.")
	} else if untracked := c.untrackedLiveDocs(); len(untracked) > 0 {
		fmt.Fprintf(c.out, "queue_citation_lint: note: %d untracked doc(s) not linted (commit them to bring their citations under the gate):\n", len(untracked))
		for _, f := range untracked {
			fmt.Fprintf(c.out, "    %s\n", c.docLabel(f))
		}
	}

	found := clFindSHAs(body)
	sort.Strings(found)
	if len(found) == 0 && queue != "" {
		fmt.Fprintln(c.errOut, "queue_sha_lint: found ZERO SHA citations — the queue always cites some, so the extractor is broken rather than the file being clean.")
		return 1
	}

	st := &clRunState{
		queue:      queue,
		text:       text,
		body:       body,
		ipath:      ipath,
		itext:      itext,
		pallow:     c.pathAllowlist(),
		allowed:    clAllowlist(text),
		pinnedDocs: map[string]string{},
		resolved:   map[string]string{},
		presolved:  map[string]clResolvedPath{},
		pidxPrior:  map[string]string{},
		bresolved:  map[string]string{},
	}

	if rc := c.collectDocCitations(st); rc != 0 {
		return rc
	}
	if rc := c.resolveSHAsAndPaths(st, found); rc != 0 {
		return rc
	}
	if update {
		return c.runUpdate(st)
	}
	return c.runCheck(st)
}

func (c *clCtx) collectDocCitations(st *clRunState) int {
	var preBad []string
	seenPath := map[string]bool{}
	seenSym := map[string]bool{}
	for _, doc := range c.liveDocs() {
		raw, _ := os.ReadFile(doc)
		dbody := string(raw)
		if doc == st.queue {
			dbody = st.body
		}
		relDoc := c.docLabel(doc)
		commit, perr := clPinnedMarker(dbody)
		if perr != "" {
			preBad = append(preBad, fmt.Sprintf("  %s  %s", relDoc, perr))
		}
		if commit != "" {
			if c.commitResolves(commit) {
				preBad = append(preBad, c.checkPinned(relDoc, commit, dbody, st.pallow)...)
				st.pinnedDocs[relDoc] = commit
			} else {
				preBad = append(preBad, fmt.Sprintf("  %s  pinned to %s, which does not resolve in this repository (a rebased-away or mistyped commit)", relDoc, commit))
			}
			continue
		}
		for _, pm := range clFindPaths(dbody) {
			key := fmt.Sprintf("%s|%s:%d", relDoc, pm.rel, pm.line)
			if !seenPath[key] {
				seenPath[key] = true
				st.paths = append(st.paths, clPathEntry{key: key, rel: pm.rel, ln: pm.line})
			}
		}
		for _, sm := range clFindSymbols(dbody) {
			sk := relDoc + "\x00" + sm.rel + "\x00" + sm.name
			if !seenSym[sk] {
				seenSym[sk] = true
				st.symbols = append(st.symbols, clSymEntry{doc: relDoc, rel: sm.rel, name: sm.name})
			}
		}
	}
	if c.closeTheDoor {
		perDoc := map[string][]string{}
		for _, pe := range st.paths {
			top := strings.SplitN(pe.rel, "/", 2)[0]
			if _, ok := st.pallow[pe.rel]; ok {
				continue
			}
			if _, ok := st.pallow[top]; ok {
				continue
			}
			d, _, _ := strings.Cut(pe.key, "|")
			perDoc[d] = append(perDoc[d], fmt.Sprintf("%s:%d", pe.rel, pe.ln))
		}
		docs := make([]string, 0, len(perDoc))
		for d := range perDoc {
			docs = append(docs, d)
		}
		sort.Strings(docs)
		for _, d := range docs {
			cs := perDoc[d]
			shown := cs
			ellipsis := ""
			if len(cs) > 6 {
				shown = cs[:6]
				ellipsis = ", ..."
			}
			preBad = append(preBad, fmt.Sprintf("  %s  %d path:line citation(s) in an unpinned doc (%s%s) — %s",
				d, len(cs), strings.Join(shown, ", "), ellipsis, clDoorMessage))
		}
	}
	if len(preBad) > 0 {
		fmt.Fprintln(c.errOut, "queue_citation_lint: docs/QUEUE.md citations are not sound:")
		fmt.Fprintln(c.errOut, strings.Join(preBad, "\n"))
		return 1
	}
	return 0
}

func (c *clCtx) resolveSHAsAndPaths(st *clRunState, found []string) int {
	for _, sha := range found {
		subj, status, err := c.subjectOf(sha)
		if err != nil {
			var se clSearchError
			if errors.As(err, &se) {
				fmt.Fprintf(c.errOut, "queue_sha_lint: CANNOT SEARCH — %s\n", se.Error())
				fmt.Fprintln(c.errOut, "  This is not a missing SHA. Fix the repository path and re-run; reporting citations as unresolved from here would be a false red.")
				return 2
			}
			fmt.Fprintln(c.errOut, err.Error())
			return 2
		}
		switch status {
		case clSubjOrphaned:
			if why, ok := st.allowed[sha]; ok {
				st.resolved[sha] = "(unresolvable here) " + why
			} else {
				st.orphaned = append(st.orphaned, sha)
			}
		case clSubjNotFound:
			if why, ok := st.allowed[sha]; ok {
				st.resolved[sha] = "(unresolvable here) " + why
			} else {
				st.unresolved = append(st.unresolved, sha)
			}
		default:
			st.resolved[sha] = subj
		}
	}

	pidx0 := map[string]string{}
	if idx := strings.Index(st.itext, clMarkBegin); idx >= 0 {
		for _, ln := range strings.Split(st.itext[idx+len(clMarkBegin):], "\n") {
			if m := clIdxPathRowRe.FindStringSubmatch(strings.TrimSpace(ln)); m != nil {
				pidx0[m[1]] = m[2]
				st.pidxPrior[m[1]] = strings.ReplaceAll(m[3], `\|`, "|")
			}
		}
	}

	var pmissing [][2]string
	for _, pe := range st.paths {
		top := strings.SplitN(pe.rel, "/", 2)[0]
		if _, ok := st.pallow[pe.rel]; ok {
			continue
		}
		if _, ok := st.pallow[top]; ok {
			continue
		}
		repo, content, ok := c.resolvePath(pe.rel, pe.ln)
		if !ok {
			if recRepo := pidx0[pe.key]; recRepo != "" && !c.pathRepoPresent(recRepo) {
				st.presolved[pe.key] = clResolvedPath{repo: recRepo, absent: true}
				continue
			}
			pmissing = append(pmissing, [2]string{pe.key, pe.rel})
		} else {
			st.presolved[pe.key] = clResolvedPath{repo: repo, content: content}
		}
	}

	var symBad []string
	for _, se := range st.symbols {
		top := strings.SplitN(se.rel, "/", 2)[0]
		if _, ok := st.pallow[se.rel]; ok {
			continue
		}
		if _, ok := st.pallow[top]; ok {
			continue
		}
		status, _ := c.checkSymbol(se.rel, se.name)
		if status == "nofile" {
			pmissing = append(pmissing, [2]string{fmt.Sprintf("%s|%s:%s", se.doc, se.rel, se.name), se.rel})
		} else if status == "gone" {
			symBad = append(symBad, fmt.Sprintf("  %s|%s:%s  SYMBOL GONE — %s declares no `%s` (renamed, moved to another file, or deleted); name the declaration it became, or pin this record (`citations-at`)",
				se.doc, se.rel, se.name, se.rel, se.name))
		}
	}

	if len(pmissing) > 0 {
		var repoNames []string
		for _, pr := range c.pathRepos() {
			repoNames = append(repoNames, pr.name)
		}
		fmt.Fprintln(c.errOut, "queue_citation_lint: path citation(s) resolve in NO repository:")
		for _, pm := range pmissing {
			fmt.Fprintf(c.errOut, "  %s  — searched: %s\n", pm[0], strings.Join(repoNames, ", "))
		}
		fmt.Fprintln(c.errOut, "  A path that resolves nowhere is a hard error, not a not-found: either the")
		fmt.Fprintln(c.errOut, "  citation names no real file, or it omits the repo it belongs to.")
		return 2
	}
	if len(symBad) > 0 {
		fmt.Fprintln(c.errOut, "queue_citation_lint: docs/QUEUE.md citations are not sound:")
		fmt.Fprintln(c.errOut, strings.Join(symBad, "\n"))
		return 1
	}

	seenBare := map[string]bool{}
	var bares []string
	for _, rel := range clFindBares(st.body) {
		if !seenBare[rel] {
			seenBare[rel] = true
			bares = append(bares, rel)
		}
	}
	sort.Strings(bares)
	for _, rel := range bares {
		hit := ""
		for _, pr := range c.pathRepos() {
			if clIsFile(filepath.Join(pr.base, filepath.FromSlash(rel))) {
				hit = pr.name
				break
			}
		}
		if hit != "" {
			st.bresolved[rel] = hit
		} else {
			st.bmissing = append(st.bmissing, rel)
		}
	}
	return 0
}

func (c *clCtx) runUpdate(st *clRunState) int {
	var launder, repointed []string
	pkeys := make([]string, 0, len(st.presolved))
	for k := range st.presolved {
		pkeys = append(pkeys, k)
	}
	sort.Strings(pkeys)
	for _, key := range pkeys {
		rp := st.presolved[key]
		oldrec := st.pidxPrior[key]
		if rp.absent || oldrec == "" || !clDiscriminating(oldrec) {
			continue
		}
		if clTruncRunes(rp.content, 88) == oldrec {
			continue
		}
		docPart, rest, _ := strings.Cut(key, "|")
		lastColon := strings.LastIndexByte(rest, ':')
		rel := rest[:lastColon]
		oldLine, _ := strconv.Atoi(rest[lastColon+1:])
		if _, rbase := c.resolveBase(rel); rbase == "" {
			continue
		}
		at, count := c.movedTo(rel, oldrec)
		if at > 0 {
			docPath := filepath.Join(c.root, filepath.FromSlash(docPart))
			if clIsFile(docPath) && clRepointCitation(docPath, rel, oldLine, at) > 0 {
				repointed = append(repointed, fmt.Sprintf("  %s -> :%d", key, at))
				continue
			}
			launder = append(launder, fmt.Sprintf("  %s  SHIFTED to line %d, but the citation could not be found in %s to re-point. Fix it by hand, then re-run --update.", key, at, docPath))
		} else if count > 1 {
			launder = append(launder, fmt.Sprintf("  %s  AMBIGUOUS — the recorded content `%s` now appears %d times in %s; re-pointing would be a guess. Cite the intended line by hand, then re-run --update.", key, clTruncRunes(oldrec, 48), count, rel))
		} else {
			got := "(line does not exist in the file)"
			if rp.content != "" {
				got = clTruncRunes(rp.content, 48)
			}
			launder = append(launder, fmt.Sprintf("  %s  CONTENT GONE — `%s` no longer appears anywhere in %s (not shifted, deleted or rewritten). --update would re-key this to `%s` — whatever happens to be there now — instead of refusing. Point the citation at real, current content, then re-run --update.", key, clTruncRunes(oldrec, 48), rel, got))
		}
	}
	if len(launder) > 0 {
		fmt.Fprintln(c.errOut, "queue_citation_lint --update: refusing to weaken shifted citation(s):")
		fmt.Fprintln(c.errOut, strings.Join(launder, "\n"))
		return 1
	}
	if len(repointed) > 0 {
		fmt.Fprintf(c.out, "queue_citation_lint --update: re-pointed %d moved-but-unchanged citation(s) in the prose:\n", len(repointed))
		fmt.Fprintln(c.out, strings.Join(repointed, "\n"))
		if c.repointPasses < 3 {
			c.repointPasses++
			return c.runInner(true)
		}
		fmt.Fprintln(c.errOut, "queue_citation_lint --update: citations still shifting after 3 passes")
		return 1
	}

	lines := []string{
		clMarkBegin, "", "## SHA index", "",
		"Generated. Every commit id cited above, with the subject it resolved to at the time",
		"of generation. Regenerate with `go run ./cmd/repotool citation-lint --update`.", "",
		"| sha | subject |", "|---|---|",
	}
	shas := make([]string, 0, len(st.resolved))
	for sha := range st.resolved {
		shas = append(shas, sha)
	}
	sort.Strings(shas)
	for _, sha := range shas {
		if _, ok := st.allowed[sha]; ok {
			continue
		}
		lines = append(lines, fmt.Sprintf("| `%s` | %s |", sha, strings.ReplaceAll(st.resolved[sha], "|", `\|`)))
	}
	for _, sha := range st.unresolved {
		lines = append(lines, fmt.Sprintf("| `%s` | **UNRESOLVED** |", sha))
	}
	if !c.closeTheDoor {
		lines = append(lines, "", "## Path index", "",
			"Generated. Every `file:line` cited above, the repo it resolved in, and the trimmed",
			"content of that line. A line that MOVED is reported with its new number; content that",
			"has VANISHED is red, because the citation then claims something the file no longer",
			"supports.", "",
			`| doc \| path:line | repo | line content |`, "|---|---|---|")
		for _, key := range pkeys {
			rp := st.presolved[key]
			if rp.absent {
				continue
			}
			keyable := clDiscriminating(rp.content) || strings.HasPrefix(rp.content, "anchor: ")
			bodyTxt := "UNKEYABLE"
			if keyable {
				bodyTxt = strings.ReplaceAll(clTruncRunes(rp.content, 88), "|", `\|`)
			}
			lines = append(lines, fmt.Sprintf("| `%s` | %s | `%s` |", key, rp.repo, bodyTxt))
		}
	}
	lines = append(lines, "", "## Bare file index", "",
		"Generated. Every file referenced WITHOUT a line number, and the repo it resolves in.",
		"Existence only — there is no line to key content against, which is recorded rather",
		"than papered over.", "",
		"| file | repo |", "|---|---|")
	bkeys := make([]string, 0, len(st.bresolved))
	for rel := range st.bresolved {
		bkeys = append(bkeys, rel)
	}
	sort.Strings(bkeys)
	for _, rel := range bkeys {
		lines = append(lines, fmt.Sprintf("| `%s` | %s |", rel, st.bresolved[rel]))
	}
	for _, rel := range st.bmissing {
		lines = append(lines, fmt.Sprintf("| `%s` | **RESOLVES NOWHERE** |", rel))
	}
	lines = append(lines, "", clMarkEnd, "")

	header := "# Citation index\n\n" +
		"Generated by `go run ./cmd/repotool citation-lint --update` from every citation in the live docs " +
		"(`docs/QUEUE.md` and the rest). Do not edit by hand, and do not cite this file. It moved out of " +
		"`docs/QUEUE.md` on 2026-09-24 so the index churn stops colliding with hand-written entries.\n\n"
	_ = os.WriteFile(st.ipath, []byte(header+strings.Join(lines, "\n")), 0o644)
	if strings.Contains(st.text, clMarkBegin) {
		tail := clTailAfterIndex(st.text)
		out := strings.TrimRight(st.body, "\n") + "\n"
		if strings.TrimSpace(tail) != "" {
			out += "\n" + strings.TrimLeft(tail, "\n")
		}
		_ = os.WriteFile(st.queue, []byte(out), 0o644)
	}
	fmt.Fprintf(c.out, "queue_sha_lint: indexed %d SHAs (%d unresolved)\n", len(st.resolved), len(st.unresolved))
	if len(st.unresolved) > 0 {
		return 1
	}
	return 0
}

func (c *clCtx) runCheck(st *clRunState) int {
	if !strings.Contains(st.itext, clMarkEnd) && st.queue != "" {
		fmt.Fprintln(c.errOut, "queue_sha_lint: no citation index (docs/citation-index.md) — run with --update")
		return 1
	}

	index := map[string]string{}
	pindex := map[string][2]string{}
	bindex := map[string]string{}
	if idx := strings.Index(st.itext, clMarkBegin); idx >= 0 {
		for _, ln := range strings.Split(st.itext[idx+len(clMarkBegin):], "\n") {
			s := strings.TrimSpace(ln)
			if m := clIdxSHARowRe.FindStringSubmatch(s); m != nil {
				index[m[1]] = m[2]
			} else if m := clIdxPathRowRe.FindStringSubmatch(s); m != nil {
				pindex[m[1]] = [2]string{m[2], m[3]}
			} else if m := clIdxBareRowRe.FindStringSubmatch(s); m != nil {
				bindex[m[1]] = m[2]
			}
		}
	}

	var bad, shiftedOK, unkeyable []string
	var skippedForeign [][2]string

	for _, sha := range st.unresolved {
		rec := index[sha]
		if m := clForeignTagRe.FindStringSubmatch(rec); m != nil && !c.commitRepoPresent(m[1]) {
			skippedForeign = append(skippedForeign, [2]string{sha, m[1]})
			continue
		}
		bad = append(bad, fmt.Sprintf("  %s  DOES NOT RESOLVE — fabricated, mistyped, or from a dropped branch", sha))
	}
	for _, sha := range st.orphaned {
		bad = append(bad, fmt.Sprintf("  %s  ORPHANED — it resolves in this local object store but is reachable from NO ref.\n"+
			"      An amended, rebased or deleted-branch commit. It survives here in the reflog until gc, and is a hard failure in any fresh clone, so a green on this machine would not travel.\n"+
			"      Re-point the citation at the commit that replaced it.", sha))
	}
	resKeys := make([]string, 0, len(st.resolved))
	for sha := range st.resolved {
		resKeys = append(resKeys, sha)
	}
	sort.Strings(resKeys)
	for _, sha := range resKeys {
		if _, ok := st.allowed[sha]; ok {
			continue
		}
		subj := st.resolved[sha]
		rec, ok := index[sha]
		if !ok {
			bad = append(bad, fmt.Sprintf("  %s  cited but absent from the index — run --update", sha))
		} else if strings.ReplaceAll(rec, `\|`, "|") != subj {
			bad = append(bad, fmt.Sprintf("  %s  subject changed\n      indexed: %s\n      actual:  %s", sha, rec, subj))
		}
	}
	unresSet := map[string]bool{}
	for _, s := range st.unresolved {
		unresSet[s] = true
	}
	idxKeys := make([]string, 0, len(index))
	for sha := range index {
		idxKeys = append(idxKeys, sha)
	}
	sort.Strings(idxKeys)
	for _, sha := range idxKeys {
		if _, ok := st.resolved[sha]; !ok && !unresSet[sha] {
			if _, ok := st.allowed[sha]; !ok {
				bad = append(bad, fmt.Sprintf("  %s  indexed but no longer cited — run --update", sha))
			}
		}
	}

	c.checkIndexedPaths(st, pindex, &bad, &shiftedOK, &unkeyable, &skippedForeign)

	for _, rel := range st.bmissing {
		rec := bindex[rel]
		if rec != "" && rec != "**RESOLVES NOWHERE**" && !c.pathRepoPresent(rec) {
			skippedForeign = append(skippedForeign, [2]string{rel, rec})
			continue
		}
		var names []string
		for _, pr := range c.pathRepos() {
			names = append(names, pr.name)
		}
		bad = append(bad, fmt.Sprintf("  %s  bare reference resolves in NO repository (%s) — moved package, deleted, or a typo", rel, strings.Join(names, ", ")))
	}

	if len(shiftedOK) > 0 {
		fmt.Fprintf(c.out, "queue_citation_lint: %d cited line(s) MOVED but are unchanged — accepted; `--update` re-points the prose to the new line numbers:\n", len(shiftedOK))
		shown := shiftedOK
		if len(shown) > 20 {
			shown = shown[:20]
		}
		fmt.Fprintln(c.out, strings.Join(shown, "\n"))
		if len(shiftedOK) > 20 {
			fmt.Fprintf(c.out, "  … and %d more\n", len(shiftedOK)-20)
		}
	}
	if len(bad) > 0 {
		fmt.Fprintln(c.errOut, "queue_citation_lint: docs/QUEUE.md citations are not sound:")
		fmt.Fprintln(c.errOut, strings.Join(bad, "\n"))
		return 1
	}
	return c.printSummaryAndFinalize(st, unkeyable, skippedForeign)
}

func (c *clCtx) checkIndexedPaths(st *clRunState, pindex map[string][2]string, bad, shiftedOK, unkeyable *[]string, skippedForeign *[][2]string) {
	for _, pe := range st.paths {
		top := strings.SplitN(pe.rel, "/", 2)[0]
		if _, ok := st.pallow[pe.rel]; ok {
			continue
		}
		if _, ok := st.pallow[top]; ok {
			continue
		}
		rec, hasRec := pindex[pe.key]
		if hasRec && rec[0] != "" && !c.pathRepoPresent(rec[0]) {
			*skippedForeign = append(*skippedForeign, [2]string{pe.key, rec[0]})
			continue
		}
		rp := st.presolved[pe.key]
		if !hasRec {
			*bad = append(*bad, fmt.Sprintf("  %s  cited but absent from the path index — run --update", pe.key))
			continue
		}
		want := strings.ReplaceAll(rec[1], `\|`, "|")
		if want == "UNKEYABLE" || !(clDiscriminating(rp.content) || strings.HasPrefix(rp.content, "anchor: ")) {
			*unkeyable = append(*unkeyable, pe.key)
			continue
		}
		if clTruncRunes(rp.content, 88) == want {
			continue
		}
		if strings.HasPrefix(want, "anchor: ") {
			decl := strings.TrimPrefix(want, "anchor: ")
			foundAnchor := false
			for _, pr := range c.pathRepos() {
				f := filepath.Join(pr.base, filepath.FromSlash(pe.rel))
				if raw, err := os.ReadFile(f); err == nil {
					for _, l := range strings.Split(string(raw), "\n") {
						if clTruncRunes(strings.TrimSpace(l), 80) == decl {
							foundAnchor = true
							break
						}
					}
				}
				if foundAnchor {
					break
				}
			}
			if !foundAnchor {
				*bad = append(*bad, fmt.Sprintf("  %s  ANCHOR GONE — the citation pointed at `%s`, which is no longer in the file", pe.key, clTruncRunes(decl, 52)))
			}
			continue
		}
		rname, rbase := c.resolveBase(pe.rel)
		foundAt, foundN := c.movedTo(pe.rel, want)
		var elsewhere []string
		if foundAt == 0 && foundN == 0 && want != "" {
			for _, pr := range c.pathRepos() {
				if pr.base == rbase {
					continue
				}
				f := filepath.Join(pr.base, filepath.FromSlash(pe.rel))
				if raw, err := os.ReadFile(f); err == nil {
					for _, l := range strings.Split(string(raw), "\n") {
						if clTruncRunes(strings.TrimSpace(l), 88) == want {
							elsewhere = append(elsewhere, pr.base)
							break
						}
					}
				}
			}
		}
		if foundAt > 0 {
			*shiftedOK = append(*shiftedOK, fmt.Sprintf("  %s -> :%d", pe.key, foundAt))
		} else if foundN > 1 {
			*bad = append(*bad, fmt.Sprintf("  %s  AMBIGUOUS — the recorded content now appears %d times in %s; which one the prose means is a guess. Cite the intended line and re-run --update.", pe.key, foundN, pe.rel))
		} else if len(elsewhere) > 0 {
			*bad = append(*bad, fmt.Sprintf("  %s  VERSION MISMATCH — the recorded content is NOT in the %s copy this repo resolves against, but IS in: %s. The citation is keyed to a different version than goinfer requires; re-cite against the required one. NO line number is offered — it would name a line in another file.", pe.key, rname, strings.Join(elsewhere, ", ")))
		} else {
			*bad = append(*bad, fmt.Sprintf("  %s  CONTENT ABSENT — the line now reads %q, and the recorded content %q is nowhere in the file. The citation claims something the file no longer supports.", pe.key, clTruncRunes(rp.content, 60), clTruncRunes(want, 60)))
		}
	}
}

func (c *clCtx) printSummaryAndFinalize(st *clRunState, unkeyable []string, skippedForeign [][2]string) int {
	if len(st.allowed) > 0 {
		fmt.Fprintf(c.out, "queue_sha_lint: %d citation(s) DECLARED unresolvable here:\n", len(st.allowed))
		ak := make([]string, 0, len(st.allowed))
		for k := range st.allowed {
			ak = append(ak, k)
		}
		sort.Strings(ak)
		for _, k := range ak {
			fmt.Fprintf(c.out, "    %s  %s\n", k, st.allowed[k])
		}
	}
	if len(unkeyable) > 0 {
		fmt.Fprintf(c.out, "queue_citation_lint: %d citation(s) UNKEYABLE — the cited line's content does not discriminate (a bare `//`, a brace, a blank), so a match would be coincidence:\n", len(unkeyable))
		sort.Strings(unkeyable)
		for _, k := range unkeyable {
			fmt.Fprintf(c.out, "    %s\n", k)
		}
	}
	if len(skippedForeign) > 0 {
		fmt.Fprintf(c.out, "queue_citation_lint: SKIPPED %d citation(s) — the repo they resolved in is not checked out here:\n", len(skippedForeign))
		sort.Slice(skippedForeign, func(i, j int) bool {
			if skippedForeign[i][0] != skippedForeign[j][0] {
				return skippedForeign[i][0] < skippedForeign[j][0]
			}
			return skippedForeign[i][1] < skippedForeign[j][1]
		})
		for _, sf := range skippedForeign {
			fmt.Fprintf(c.out, "    %s  (recorded in: %s)\n", sf[0], sf[1])
		}
	}
	symDocs := map[string]bool{}
	for _, s := range st.symbols {
		symDocs[s.doc] = true
	}
	pathDocs := map[string]bool{}
	for _, p := range st.paths {
		d, _, _ := strings.Cut(p.key, "|")
		pathDocs[d] = true
	}
	fmt.Fprintf(c.out, "queue_citation_lint: %d symbol citation(s) (path.go:Name) across %d live document(s), each checked against the declarations the file has now; %d PINNED record(s) checked at their commits (citations-at), never against HEAD and never rewritten.\n",
		len(st.symbols), len(symDocs), len(st.pinnedDocs))

	allMD := clWalkMD(c.root)
	buried, internal := 0, 0
	for _, f := range allMD {
		sl := filepath.ToSlash(f)
		if strings.Contains(sl, "docs/completed/") {
			buried++
		}
		if strings.Contains(sl, "docs/internal/") {
			internal++
		}
	}
	fmt.Fprintf(c.out, "queue_citation_lint: EXAMINED %d live markdown document(s) of %d in the tree (%d excluded as docs/completed/ by the archival rule below; %d excluded as docs/internal/, which is gitignored and so resolves on this machine only). A document that leaves this denominator leaves the lint silently.\n",
		len(c.liveDocs()), len(allMD), buried, internal)
	fmt.Fprintf(c.out, "queue_citation_lint: VALIDATED %d commit citation(s) in the queue, %d path:line citation(s) across %d live document(s), and %d bare file reference(s) in the queue (existence only).\n",
		len(st.resolved)-len(st.allowed), len(st.paths)-len(unkeyable), len(pathDocs), len(st.bresolved))

	if len(unkeyable) > 0 {
		fmt.Fprintf(c.out, "  %d path citation(s) are EXISTENCE-CHECKED ONLY — their line content does not discriminate, so a shift in them is invisible.\n", len(unkeyable))
	}
	if len(c.localOnly) > 0 {
		fmt.Fprintf(c.out, "  %d citation(s) resolve here ONLY VIA A LOCAL REF — they will fail in CI until pushed, because CI has only the published refs:\n", len(c.localOnly))
		seen := map[[2]string]bool{}
		var uniq [][2]string
		for _, lo := range c.localOnly {
			if !seen[lo] {
				seen[lo] = true
				uniq = append(uniq, lo)
			}
		}
		sort.Slice(uniq, func(i, j int) bool { return uniq[i][0] < uniq[j][0] })
		for _, lo := range uniq {
			fmt.Fprintf(c.out, "    %s  reachable from %s — push it, or allowlist it with a reason\n", lo[0], lo[1])
		}
		fmt.Fprintln(c.out, "    Not failed here on purpose: citing a commit in the same push that creates it is normal. CI is the enforcement; this is the advance warning.")
	}

	nmc, nco := 0, 0
	for k, v := range c.resolvedFrom {
		if k[0] == "module cache" {
			nmc += v
		} else {
			nco += v
		}
	}
	fmt.Fprintf(c.out, "  CROSS-REPO RESOLUTION: %d path lookup(s) answered from the MODULE CACHE at the version go.mod requires, %d from a checkout.\n", nmc, nco)
	req := c.requiredModules()
	reqKeys := make([]string, 0, len(req))
	for m := range req {
		reqKeys = append(reqKeys, m)
	}
	sort.Strings(reqKeys)
	var coldModules []string
	for _, mod := range reqKeys {
		ver := req[mod]
		parts := strings.Split(strings.TrimRight(mod, "/"), "/")
		name := parts[len(parts)-1]
		cached := c.modcacheDir(mod, ver) != ""
		sib := c.commitRepoPresent(name)
		state := "NOWHERE"
		if cached {
			state = "module cache @ " + ver
		} else if sib {
			state = "sibling checkout"
		}
		fmt.Fprintf(c.out, "    %s -> %s\n", mod, state)
		if !cached && !sib {
			fmt.Fprintf(c.out, "      COLD CACHE and no checkout — citations into %s could not be searched. Run `go mod download` before this lint; a skip here would be a green that covers nothing.\n", name)
			coldModules = append(coldModules, mod)
		}
	}
	if nmc == 0 && len(req) > 0 {
		fmt.Fprintln(c.out, "    NOTE: zero lookups used the module cache. Either no citation points into a required module, or the pinning is not being exercised here — the second is the exercised-but-never-triggered shape and worth checking.")
	}
	fmt.Fprintln(c.out, "  docs/completed/ is EXCLUDED on purpose — archived records are supposed to age with the code they described, and linting them would fight the archival rule.")
	fmt.Fprintln(c.out, "  NOT validated: RELEVANCE. A commit citation is checked to resolve and to match its recorded subject; nothing checks that the commit SUPPORTS the claim made about it.")
	fmt.Fprintln(c.out, "  Also NOT validated: every test name, tag, env var and URL — and for the bare file references, WHAT IS SAID ABOUT THEM, since there is no line to key against.")
	fmt.Fprintln(c.out, "  A lint on a document raises trust in EVERY citation in it, not only the kinds it checks — so the scope is printed with the green.")

	ignoredDests := c.gitignoredDestinations()
	if len(ignoredDests) > 0 {
		fmt.Fprintln(c.errOut, "queue_citation_lint: FORBIDDEN DESTINATION — a committed document cites a path under a gitignored directory:")
		for _, id := range ignoredDests {
			fmt.Fprintf(c.errOut, "    %s  ->  %s\n", id[0], id[1])
		}
		fmt.Fprintln(c.errOut, "  No reader outside this machine can reach it, and an uncommitted target has NO HISTORY — nobody can ever establish whether it existed. Either move the target to a committed location, or drop the pointer and keep the claim's real support (the commit).")
		return 1
	}
	fmt.Fprintln(c.out, "  GITIGNORED DESTINATIONS: none. A committed document citing a path under a gitignored directory is red without an existence test — the gitignore status decides, because an uncommitted target has no history to audit.")

	if len(coldModules) > 0 {
		fmt.Fprintf(c.errOut, "queue_citation_lint: CANNOT SEARCH — no module cache and no checkout for: %s\n", strings.Join(coldModules, ", "))
		fmt.Fprintln(c.errOut, "  This is a hard failure on purpose. Citations into these modules were not checked, and calling that a skip would make the green cover nothing.")
		fmt.Fprintln(c.errOut, "  Fix: run `go mod download` (CI does `go build ./...`) before this lint.")
		return 1
	}
	return 0
}

func runCitationLintInRepo(root, notes string, out, errOut io.Writer) int {
	ctx := newCLCtx(root, notes)
	ctx.out = out
	ctx.errOut = errOut
	return ctx.run(false, false)
}

func runCitationLint(args []string) int {
	update := false
	pinnedMods := false
	notes := ""
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--update":
			update = true
		case "--pinned-modules":
			pinnedMods = true
		case "--notes":
			if i+1 < len(args) {
				i++
				notes = args[i]
			}
		}
	}
	ctx := newCLCtx(clFindRepoRoot(), notes)
	return ctx.run(update, pinnedMods)
}
