package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

const migReviewLines = 40

var migRecordDocs = map[string]bool{
	"docs/audit-2026-09-10.md":       true,
	"docs/audit-metal-2026-09-12.md": true,
	"docs/audit-metal-2026-09-30.md": true,
}

func migIsRecord(rel string) bool {
	return migRecordDocs[rel] ||
		strings.HasPrefix(rel, "docs/measurements/") ||
		strings.HasPrefix(rel, "apps/site/different/REVIEW-")
}

func migProseNames(name, prose string) bool {
	parts := strings.Split(name, ".")
	tail := parts[len(parts)-1]
	if tail == "" {
		return false
	}
	for i := 0; i < len(prose); {
		idx := strings.Index(prose[i:], tail)
		if idx < 0 {
			return false
		}
		pos := i + idx
		end := pos + len(tail)
		beforeOK := pos == 0 || !clIsWordByte(prose[pos-1])
		afterOK := end == len(prose) || !clIsWordByte(prose[end])
		if beforeOK && afterOK {
			return true
		}
		i = pos + 1
	}
	return false
}

func migLoadIndex(ctx *clCtx) map[string]string {
	out := map[string]string{}
	ip := ctx.indexPath()
	raw, err := os.ReadFile(ip)
	if err != nil {
		return out
	}
	t := string(raw)
	idx := strings.Index(t, clMarkBegin)
	if idx < 0 {
		return out
	}
	for _, ln := range strings.Split(t[idx+len(clMarkBegin):], "\n") {
		if m := clIdxPathRowRe.FindStringSubmatch(strings.TrimSpace(ln)); m != nil {
			out[m[1]] = strings.ReplaceAll(m[3], `\|`, "|")
		}
	}
	return out
}

func migLocate(index map[string]string, doc, rel string, line int, first bool, lines []string) (int, string, bool) {
	rec := ""
	if first {
		rec = index[fmt.Sprintf("%s|%s:%d", doc, rel, line)]
	}
	if rec != "" && rec != "UNKEYABLE" {
		if strings.HasPrefix(rec, "anchor: ") {
			decl := strings.TrimPrefix(rec, "anchor: ")
			var hits []int
			for i, l := range lines {
				if clTruncRunes(strings.TrimSpace(l), 80) == decl {
					hits = append(hits, i+1)
				}
			}
			if len(hits) == 1 {
				return hits[0], "anchor", true
			}
			why := "gone"
			if len(hits) > 0 {
				why = fmt.Sprintf("now at %d places", len(hits))
			}
			return 0, fmt.Sprintf("its recorded anchor `%s` is %s", clTruncRunes(decl, 50), why), false
		}
		if line >= 1 && line <= len(lines) && clTruncRunes(strings.TrimSpace(lines[line-1]), 88) == rec {
			return line, "cited", true
		}
		var hits []int
		for i, l := range lines {
			if clTruncRunes(strings.TrimSpace(l), 88) == rec {
				hits = append(hits, i+1)
			}
		}
		if len(hits) == 1 {
			return hits[0], "moved", true
		}
		why := "gone"
		if len(hits) > 0 {
			why = fmt.Sprintf("now at %d places", len(hits))
		}
		return 0, fmt.Sprintf("its recorded content `%s` is %s", clTruncRunes(rec, 50), why), false
	}
	return line, "unkeyed", true
}

type migClassifyResult struct {
	status    string // "ok" or "hand"
	name      string // declaration name if ok, reason if hand
	declLen   int
	citedText string
	how       string
	naiveName string
}

type migClassifyFn func(rel string, line int, doc string, first bool, prose string) migClassifyResult

func migMakeClassifier(ctx *clCtx, index map[string]string) migClassifyFn {
	return func(rel string, line int, doc string, first bool, prose string) migClassifyResult {
		_, base := ctx.resolveBase(rel)
		if base == "" {
			return migClassifyResult{status: "hand", name: "the file resolves in no repository here"}
		}
		raw, err := os.ReadFile(filepath.Join(base, filepath.FromSlash(rel)))
		if err != nil {
			return migClassifyResult{status: "hand", name: "the file resolves in no repository here"}
		}
		lines := strings.Split(string(raw), "\n")
		if line < 1 || line > len(lines) {
			return migClassifyResult{status: "hand", name: fmt.Sprintf("line %d is past the end of the file (%d lines)", line, len(lines))}
		}
		at, how, ok := migLocate(index, doc, rel, line, first, lines)
		if !ok {
			return migClassifyResult{status: "hand", name: how, citedText: strings.TrimSpace(lines[line-1])}
		}
		cited := strings.TrimSpace(lines[at-1])

		declAt := func(n int) (name string, nLen, dup int, kind string) {
			if strings.HasSuffix(rel, ".py") {
				nm, s, e, found := clPyEnclosing(lines, n)
				if !found {
					return "", 0, 0, "none"
				}
				return nm, e - s + 1, 1, "py"
			}
			if strings.HasSuffix(rel, ".go") {
				d := clEnclosingDeclaration(lines, n)
				if d == nil {
					return "", 0, 0, "none"
				}
				count := 0
				for _, x := range clGoDecls(lines) {
					if x.name == d.name {
						count++
					}
				}
				return d.name, d.end - d.start + 1, count, "go"
			}
			return "", 0, 0, "unsupported"
		}

		name, nLen, dup, kind := declAt(at)
		if kind == "unsupported" {
			return migClassifyResult{status: "hand", name: "no symbol form exists for this file type (a .sh line citation stays a line number)", citedText: cited, how: how}
		}
		if kind == "none" {
			return migClassifyResult{status: "hand", name: "outside any declaration (package clause, import block, file-level comment, or a gap between declarations)", citedText: cited, how: how}
		}
		if kind == "go" && (name == "init" || dup != 1) {
			return migClassifyResult{status: "hand", name: fmt.Sprintf("`%s` is not unique in the file (%d declarations), so it names nothing in particular", name, dup), citedText: cited, how: how}
		}
		if how == "unkeyed" && !migProseNames(name, prose) {
			return migClassifyResult{status: "hand", name: fmt.Sprintf("the index recorded no content for this number, and the prose does not name `%s`, the declaration it lands in now", name), citedText: cited, how: how}
		}
		naiveName, _, _, _ := declAt(line)
		return migClassifyResult{status: "ok", name: name, declLen: nLen, citedText: cited, how: how, naiveName: naiveName}
	}
}

type migEvent struct {
	kind   string   // "hand" or "ok"
	hand   []string // 4-col row for hand
	review []string // 6-col row for review (nil if not over threshold)
	drift  []string // 4-col row for drift (nil if no drift)
}

func migConvertText(text, relDoc string, classify migClassifyFn, allow map[string]bool) (string, []migEvent) {
	matches := clFindPathRanges(text, true)
	if len(matches) == 0 {
		return text, nil
	}
	var events []migEvent
	var sb strings.Builder
	pos := 0
	for _, m := range matches {
		sb.WriteString(text[pos:m.start])
		pos = m.end
		top := strings.SplitN(m.rel, "/", 2)[0]
		if allow[m.rel] || allow[top] {
			sb.WriteString(m.full)
			continue
		}
		pStart := m.start - 320
		if pStart < 0 {
			pStart = 0
		}
		pEnd := m.end + 320
		if pEnd > len(text) {
			pEnd = len(text)
		}
		prose := text[pStart:pEnd]
		items := []int{m.first}
		for _, em := range clMigExtraRe.FindAllStringSubmatch(m.extra, -1) {
			if n, err := strconv.Atoi(em[1]); err == nil {
				items = append(items, n)
			}
		}
		var names []string
		seenName := map[string]bool{}
		longest, cited := 0, ""
		var drift []string
		failed := false
		for k, ln := range items {
			res := classify(m.rel, ln, relDoc, k == 0, prose)
			if res.status == "hand" {
				events = append(events, migEvent{
					kind: "hand",
					hand: []string{relDoc, m.full, res.name, clTruncRunes(res.citedText, 100)},
				})
				sb.WriteString(m.full)
				failed = true
				break
			}
			if !seenName[res.name] {
				seenName[res.name] = true
				names = append(names, res.name)
			}
			if res.declLen > longest {
				longest = res.declLen
				cited = res.citedText
			}
			if cited == "" {
				cited = res.citedText
			}
			if res.naiveName != "" && res.naiveName != res.name {
				drift = append(drift, fmt.Sprintf("%s -> %s (%s)", res.naiveName, res.name, res.how))
			}
		}
		if failed {
			continue
		}
		parts := make([]string, len(names))
		for i, nm := range names {
			parts[i] = m.rel + ":" + nm
		}
		newCite := strings.Join(parts, ", ")
		var note []string
		if m.end2 != "" || m.extra != "" {
			if m.end2 != "" && m.extra == "" {
				note = append(note, "range")
			} else {
				note = append(note, "list")
			}
		}
		if len(names) > 1 {
			note = append(note, fmt.Sprintf("%d declarations", len(names)))
		}
		var revRow, driftRow []string
		if longest > migReviewLines {
			revRow = []string{relDoc, m.full, newCite, strconv.Itoa(longest), clTruncRunes(cited, 100), strings.Join(note, "+")}
		}
		if len(drift) > 0 {
			driftRow = []string{relDoc, m.full, newCite, strings.Join(drift, "; ")}
		}
		events = append(events, migEvent{kind: "ok", review: revRow, drift: driftRow})
		sb.WriteString(newCite)
	}
	sb.WriteString(text[pos:])
	return sb.String(), events
}

func migReadTSV(path string) [][]string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	lines := strings.Split(string(raw), "\n")
	if len(lines) <= 1 {
		return nil
	}
	var rows [][]string
	for _, l := range lines[1:] {
		if strings.TrimSpace(l) == "" {
			continue
		}
		rows = append(rows, strings.Split(strings.TrimRight(l, "\r\n"), "\t"))
	}
	return rows
}

func migWriteTSV(path string, header []string, rows [][]string) error {
	sort.Slice(rows, func(i, j int) bool {
		return strings.Join(rows[i], "\t") < strings.Join(rows[j], "\t")
	})
	var sb strings.Builder
	sb.WriteString(strings.Join(header, "\t") + "\n")
	for _, r := range rows {
		sb.WriteString(strings.Join(r, "\t") + "\n")
	}
	return os.WriteFile(path, []byte(sb.String()), 0o644)
}

func runMigrateCitations(args []string) int {
	dryRun := false
	outDir := ""
	var docArgs []string
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--dry-run":
			dryRun = true
		case "--out":
			if i+1 < len(args) {
				i++
				outDir = args[i]
			}
		default:
			docArgs = append(docArgs, args[i])
		}
	}
	root := clFindRepoRoot()
	ctx := newCLCtx(root, "")
	if outDir == "" {
		outDir = filepath.Join(root, "docs", "measurements", "code-comments-2026-10")
	}

	var docPaths []string
	if len(docArgs) > 0 {
		for _, a := range docArgs {
			if filepath.IsAbs(a) {
				docPaths = append(docPaths, a)
			} else {
				docPaths = append(docPaths, filepath.Join(root, a))
			}
		}
	} else {
		docPaths = ctx.liveDocs()
	}

	type target struct{ path, rel string }
	var targets []target
	for _, d := range docPaths {
		rel, err := filepath.Rel(root, d)
		if err != nil {
			continue
		}
		rel = filepath.ToSlash(rel)
		if migIsRecord(rel) {
			continue
		}
		raw, err := os.ReadFile(d)
		if err != nil {
			continue
		}
		if commit, _ := clPinnedMarker(string(raw)); commit != "" {
			continue
		}
		targets = append(targets, target{path: d, rel: rel})
	}

	allowMap := map[string]bool{}
	for k := range ctx.pathAllowlist() {
		allowMap[k] = true
	}
	classify := migMakeClassifier(ctx, migLoadIndex(ctx))

	var review, hand, drift [][]string
	nConverted, nHand, nReview, nDrifted, nAnchors := 0, 0, 0, 0, 0
	perDoc := map[string]int{}
	for _, tgt := range targets {
		raw, err := os.ReadFile(tgt.path)
		if err != nil {
			continue
		}
		text := string(raw)
		bodyEnd := len(text)
		if tgt.path == ctx.queue {
			if idx := strings.Index(text, clMarkBegin); idx >= 0 {
				bodyEnd = idx
			}
		}
		head, tail := text[:bodyEnd], text[bodyEnd:]
		newHead, evs := migConvertText(head, tgt.rel, classify, allowMap)
		for _, e := range evs {
			if e.kind == "hand" {
				nHand++
				hand = append(hand, e.hand)
			} else {
				nConverted++
				perDoc[tgt.rel]++
				if e.review != nil {
					nReview++
					review = append(review, e.review)
				}
				if e.drift != nil {
					nDrifted++
					drift = append(drift, e.drift)
				}
			}
		}
		if anchors := clMigAnchorRe.FindAllStringIndex(newHead, -1); len(anchors) > 0 {
			newHead = clMigAnchorRe.ReplaceAllString(newHead, "$1)")
			nAnchors += len(anchors)
		}
		if newHead+tail != text && !dryRun {
			_ = os.WriteFile(tgt.path, []byte(newHead+tail), 0o644)
		}
	}

	if !dryRun {
		_ = os.MkdirAll(outDir, 0o755)
		rv := map[string][]string{}
		for _, r := range migReadTSV(filepath.Join(outDir, "review-list.tsv")) {
			if len(r) >= 3 {
				rv[r[0]+"\x00"+r[1]+"\x00"+r[2]] = r
			}
		}
		for _, r := range review {
			rv[r[0]+"\x00"+r[1]+"\x00"+r[2]] = r
		}
		var rvRows [][]string
		for _, r := range rv {
			rvRows = append(rvRows, r)
		}
		_ = migWriteTSV(filepath.Join(outDir, "review-list.tsv"), []string{"doc", "old_cite", "new_cite", "decl_lines", "cited_line", "note"}, rvRows)

		dr := map[string][]string{}
		for _, r := range migReadTSV(filepath.Join(outDir, "drift-list.tsv")) {
			if len(r) >= 3 {
				dr[r[0]+"\x00"+r[1]+"\x00"+r[2]] = r
			}
		}
		for _, r := range drift {
			dr[r[0]+"\x00"+r[1]+"\x00"+r[2]] = r
		}
		var drRows [][]string
		for _, r := range dr {
			drRows = append(drRows, r)
		}
		_ = migWriteTSV(filepath.Join(outDir, "drift-list.tsv"), []string{"doc", "old_cite", "new_cite", "stale_number_would_have_named -> resolved_by_recorded_content"}, drRows)

		hd := map[string][]string{}
		for _, r := range migReadTSV(filepath.Join(outDir, "hand-list.tsv")) {
			if len(r) >= 2 {
				hd[r[0]+"\x00"+r[1]] = r
			}
		}
		for _, r := range hand {
			hd[r[0]+"\x00"+r[1]] = r
		}
		var liveRows [][]string
		for _, r := range hd {
			p := filepath.Join(root, filepath.FromSlash(r[0]))
			if b, err := os.ReadFile(p); err == nil && strings.Contains(string(b), r[1]) {
				liveRows = append(liveRows, r)
			}
		}
		_ = migWriteTSV(filepath.Join(outDir, "hand-list.tsv"), []string{"doc", "old_cite", "reason", "cited_line"}, liveRows)
	}

	dryNote := ""
	if dryRun {
		dryNote = " (DRY RUN: nothing written)"
	}
	fmt.Printf("docs examined: %d; converted: %d in %d doc(s); left for hand conversion: %d; whose stale number named a DIFFERENT declaration than the recorded content: %d; in a declaration over %d lines (review list): %d; #L link anchors stripped: %d%s\n",
		len(targets), nConverted, len(perDoc), nHand, nDrifted, migReviewLines, nReview, nAnchors, dryNote)
	type kv struct {
		k string
		v int
	}
	var top []kv
	for k, v := range perDoc {
		top = append(top, kv{k, v})
	}
	sort.Slice(top, func(i, j int) bool {
		if top[i].v != top[j].v {
			return top[i].v > top[j].v
		}
		return top[i].k < top[j].k
	})
	for i := 0; i < len(top) && i < 8; i++ {
		fmt.Printf("  %4d  %s\n", top[i].v, top[i].k)
	}
	return 0
}
