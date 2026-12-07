package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// Matches "**P24 · ..." or "- **P24 · ..." with an optional "(original)"-style
// parenthetical annotation before the required " · " separator.
var dicBulletRe = regexp.MustCompile(`^(?:-\s+)?\*\*([A-Z]{1,4}-?\d{1,4}[a-z]?)\s*(\([^)]*\))?\s*·`)

type dicHit struct {
	line int
	text string
}

func expandHome(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			if p == "~" {
				return home
			}
			return filepath.Join(home, p[2:])
		}
	}
	return p
}

func isDir(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

func dicQueueDir(root, notesFlag string) string {
	var cand string
	if notesFlag != "" {
		cand = expandHome(notesFlag)
	} else {
		cand = filepath.Join(filepath.Dir(root), "goinfer-notes")
	}
	if q := filepath.Join(cand, "queues"); isDir(q) {
		return q
	}
	return filepath.Join(root, "docs")
}

func dicScopedFiles(root, notesFlag string) []string {
	base := dicQueueDir(root, notesFlag)
	matches, _ := filepath.Glob(filepath.Join(base, "queue-*.md"))
	sort.Strings(matches)
	queueMD := filepath.Join(base, "QUEUE.md")
	if _, err := os.Stat(queueMD); err == nil {
		matches = append(matches, queueMD)
	}
	return matches
}

func dicFindCollisions(path string) (map[string][]dicHit, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	type entry struct {
		line       int
		text       string
		isOriginal bool
	}
	hits := make(map[string][]entry)
	lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	for idx, line := range lines {
		m := dicBulletRe.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		itemID := m[1]
		paren := m[2]
		isOrig := paren != "" && strings.Contains(strings.ToLower(paren), "original")
		hits[itemID] = append(hits[itemID], entry{
			line:       idx + 1,
			text:       strings.TrimSpace(line),
			isOriginal: isOrig,
		})
	}
	collisions := make(map[string][]dicHit)
	for itemID, entries := range hits {
		var current []dicHit
		for _, e := range entries {
			if !e.isOriginal {
				current = append(current, dicHit{line: e.line, text: e.text})
			}
		}
		if len(current) > 1 {
			collisions[itemID] = current
		}
	}
	return collisions, nil
}

func runDocIDCollisions(args []string) int {
	return runDocIDCollisionsWith(args, os.Stdout)
}

func runDocIDCollisionsWith(args []string, out io.Writer) int {
	fs := flag.NewFlagSet("doc-id-collisions", flag.ContinueOnError)
	notesFlag := fs.String("notes", "", "path to private notes checkout")
	rootFlag := fs.String("root", "", "goinfer repository root (default: git top-level)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	root := *rootFlag
	if root == "" {
		root = ccRepoRoot()
	}
	if abs, err := filepath.Abs(root); err == nil {
		root = abs
	}
	qdir := dicQueueDir(root, *notesFlag)
	files := dicScopedFiles(root, *notesFlag)
	if len(files) == 0 {
		fmt.Fprintf(out, "doc_id_collisions: no queue docs under %s: nothing to check (pass --notes PATH for the notes checkout).\n", qdir)
		return 0
	}
	anyCollision := false
	for _, path := range files {
		collisions, err := dicFindCollisions(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "doc-id-collisions: %v\n", err)
			return 1
		}
		if len(collisions) == 0 {
			continue
		}
		anyCollision = true
		shownPath := path
		if rel, err := filepath.Rel(root, path); err == nil && !strings.HasPrefix(rel, "..") {
			shownPath = rel
		}
		fmt.Fprintf(out, "%s:\n", shownPath)
		ids := make([]string, 0, len(collisions))
		for id := range collisions {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		for _, id := range ids {
			hs := collisions[id]
			fmt.Fprintf(out, "  %s defined %d times:\n", id, len(hs))
			for _, h := range hs {
				shown := h.text
				if len([]rune(shown)) > 100 {
					shown = string([]rune(shown)[:97]) + "..."
				}
				fmt.Fprintf(out, "    :%d  %s\n", h.line, shown)
			}
		}
		fmt.Fprintln(out)
	}
	if !anyCollision {
		fmt.Fprintf(out, "doc_id_collisions: no duplicate queue-item IDs found in the %d queue doc(s) under %s.\n", len(files), qdir)
		return 0
	}
	fmt.Fprintln(out, "Each ID above names two different findings under the same number, within one file. "+
		"Rename the newer one to the next free number in its series (or fold the two together if "+
		"they're actually the same finding) — do not just pick one to keep silently, since a live "+
		"cross-reference may point at either. If a hit above is actually a deliberate retraction "+
		"pair or lifecycle update that this script's exclusions don't yet recognize, that's worth "+
		"teaching the script, not just ignoring the report.")
	return 1
}
