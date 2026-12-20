package site

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// BookChapter is one chapter of the primer (docs/book), for the Home page's list.
type BookChapter struct {
	Num   int
	Title string
	File  string // the built page, relative to the book's root
}

var chapterRE = regexp.MustCompile(`^(\d{2})-.+\.md$`)
var chapterTitleRE = regexp.MustCompile(`^#\s+Chapter\s+(\d+)\s+—\s+(.+)$`)

// LoadBook lists the book's numbered chapters from docs/book, in order. The glossary is not a chapter.
func LoadBook(root string) ([]BookChapter, error) {
	dir := filepath.Join(root, "docs", "book")
	ents, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []BookChapter
	for _, e := range ents {
		m := chapterRE.FindStringSubmatch(e.Name())
		if m == nil {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			return nil, err
		}
		first, _, _ := strings.Cut(string(b), "\n")
		t := chapterTitleRE.FindStringSubmatch(first)
		if t == nil {
			continue // the glossary and any page that is not "Chapter N — Title"
		}
		var n int
		fmt.Sscanf(t[1], "%d", &n)
		out = append(out, BookChapter{Num: n, Title: strings.TrimSpace(t[2]), File: strings.TrimSuffix(e.Name(), ".md") + ".html"})
	}
	slices.SortFunc(out, func(a, b BookChapter) int { return cmp.Compare(a.Num, b.Num) })
	if len(out) == 0 {
		return nil, fmt.Errorf("docs/book has no chapters")
	}
	return out, nil
}

// MachineNote is the line under a machine's answer on Home, derived from the charts and the claims so it cannot say more
// than they do.
func (m *Model) MachineNote(key string) string {
	var mach Machine
	for _, x := range m.Machines {
		if x.Key == key {
			mach = x
		}
	}
	var parts []string
	if m.Speeds != nil {
		for _, s := range m.Speeds.Sections {
			if s.Key != key {
				continue
			}
			shown, best := 0, 0
			for _, c := range s.Cards {
				if c.Model.Checkpoint == "" {
					continue
				}
				shown++
				if c.Charts[0].GoinferBar().Best {
					best++
				}
			}
			parts = append(parts, fmt.Sprintf("Writing speed on %s. %s. goinfer is best or tied for best on %d of the %d models compared here.",
				mach.Path, strings.TrimSuffix(s.Cond, "."), best, shown))
		}
	}
	var alone []string
	for _, c := range m.Vetted {
		if s := c.Speed[key]; s != nil && s.Tok != nil {
			alone = append(alone, c.Label+" "+s.Date)
		}
	}
	if len(alone) > 0 {
		parts = append(parts, "goinfer alone, with no other engine to compare: "+strings.Join(alone, ", ")+".")
	}
	if len(parts) == 0 {
		return mach.Path + ": no speed measured on this machine."
	}
	return strings.Join(parts, " ")
}
