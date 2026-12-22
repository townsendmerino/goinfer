package site

import (
	"fmt"
	"html"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// Verify is the gate on what a build wrote: every family in the capability matrix
// has a page that names it, the Models page links every one, and every measured figure that a claim carries is on its
// checkpoint's page with its date. It reads the files back, so a template or a loop that quietly skips a family fails
// here and not in production.
func Verify(out string, m *Model, ws []*Writeup, drafts bool) error {
	read := func(rel string) (string, error) {
		b, err := os.ReadFile(filepath.Join(out, filepath.FromSlash(rel)))
		return string(b), err
	}
	idx, err := read("models/index.html")
	if err != nil {
		return fmt.Errorf("verify: the Models page is missing: %w", err)
	}
	var bad []string
	// Embeddings are not a family, so nothing above generates them; a hand-written section covers them.
	if !strings.Contains(idx, `id="embeddings"`) || !strings.Contains(idx, "/v1/embeddings") {
		bad = append(bad, "the Models page has no Embeddings section")
	}
	// Whisper is not a family either (it has no chat route), so the transcription endpoint has a hand-written section too.
	if !strings.Contains(idx, `id="speech"`) || !strings.Contains(idx, "/v1/audio/transcriptions") {
		bad = append(bad, "the Models page has no Speech section")
	}
	// The Ollama section: its heading, its headline sentence, and every tag in the data, in the built page.
	if m.Ollama != nil {
		if !strings.Contains(idx, `id="ollama"`) || !strings.Contains(idx, html.EscapeString(m.Ollama.Headline)) {
			bad = append(bad, "the Models page has no Coming from Ollama? section, or it lacks the headline")
		}
		for _, e := range m.Ollama.Entries {
			if !strings.Contains(idx, "<code>"+html.EscapeString(e.Tag)+"</code>") {
				bad = append(bad, fmt.Sprintf("the Ollama section does not list %s", e.Tag))
			}
		}
	}
	// Every chart is on the Models page, with each engine's figure and the badge on the right one.
	if m.Speeds != nil {
		for _, s := range m.Speeds.Sections {
			for _, c := range s.Cards {
				bad = append(bad, missingCharts(idx, "the Models page", c.Charts)...)
			}
		}
	}
	// Home links chapter 11 of the book prominently.
	home, err := read("index.html")
	if err != nil {
		return fmt.Errorf("verify: the Home page is missing: %w", err)
	}
	for _, c := range m.Book {
		if c.Num == 11 && !strings.Contains(home, `id="chapter11"`) {
			bad = append(bad, "the Home page has no chapter 11 link")
		}
	}
	// Every visible writeup has a page that names it and lists what it doesn't do, and the index links it. A draft must
	// never be linked from a deploy: the index of a non-preview build has no draft in it.
	di, err := read("different/index.html")
	if err != nil {
		return fmt.Errorf("verify: the What's different page is missing: %w", err)
	}
	// Every doc has a page, and none keeps a relative link: each was rewritten to a docs page or to GitHub.
	if _, err := read("docs/index.html"); err != nil {
		return fmt.Errorf("verify: the Docs page is missing: %w", err)
	}
	relLink := regexp.MustCompile(`href="(?:\./|\.\./|[a-zA-Z0-9_-]+\.md)`)
	for _, d := range m.Docs {
		page, err := read("docs/" + d.Slug + "/index.html")
		switch {
		case err != nil:
			bad = append(bad, fmt.Sprintf("doc %q has no page", d.Slug))
		case !strings.Contains(page, html.EscapeString(d.Title)):
			bad = append(bad, fmt.Sprintf("doc %q: its page never carries its title", d.Slug))
		case relLink.MatchString(page):
			bad = append(bad, fmt.Sprintf("doc %q still has a relative link", d.Slug))
		}
	}
	// The Download page names every binary and carries its checksum, or the build had no release data and says so.
	dl, err := read("download/index.html")
	if err != nil {
		return fmt.Errorf("verify: the Download page is missing: %w", err)
	}
	if m.Download != nil {
		for _, k := range m.Download.Kinds {
			for key, f := range k.Files {
				if !strings.Contains(dl, f.Name) || !strings.Contains(dl, f.SHA) || !strings.Contains(dl, f.URL) {
					bad = append(bad, fmt.Sprintf("download: %s (%s) is not fully on the page", f.Name, key))
				}
			}
		}
	} else if !strings.Contains(dl, "built without release data") {
		bad = append(bad, "download: a build without release data must say so on the page")
	}
	// The page says what goinfer has been run on, from the same list every speed is gated on, and where to report.
	for _, mc := range m.Machines {
		if !strings.Contains(dl, html.EscapeString(mc.Label)) {
			bad = append(bad, fmt.Sprintf("download: the page never names machine %q, which speeds are measured on", mc.Label))
		}
	}
	for _, want := range []string{"check --hardware", "template=bug.yml", "hardware-matrix.md"} {
		if !strings.Contains(dl, want) {
			bad = append(bad, fmt.Sprintf("download: the \"what it has been run on\" section lost %q", want))
		}
	}
	for _, w := range ws {
		page, err := read("different/" + w.Slug + "/index.html")
		switch {
		case err != nil:
			bad = append(bad, fmt.Sprintf("writeup %q has no page", w.Slug))
			continue
		case !strings.Contains(page, html.EscapeString(w.Title)):
			bad = append(bad, fmt.Sprintf("writeup %q: its page never names it", w.Slug))
		case !strings.Contains(page, "What it doesn&#39;t do") && !strings.Contains(page, "What it doesn't do"):
			bad = append(bad, fmt.Sprintf("writeup %q: its page has no \"What it doesn't do\" section", w.Slug))
		}
		if !strings.Contains(di, `href="/different/`+w.Slug+`/"`) {
			bad = append(bad, fmt.Sprintf("writeup %q is not linked from the What's different page", w.Slug))
		}
		if w.Draft() && !drafts {
			bad = append(bad, fmt.Sprintf("writeup %q is an unreviewed draft in a deploy build", w.Slug))
		}
	}
	for _, f := range m.Families {
		page, err := read("models/" + f.Name + "/index.html")
		switch {
		case err != nil:
			bad = append(bad, fmt.Sprintf("family %q has no page", f.Name))
			continue
		case !strings.Contains(page, html.EscapeString(f.DisplayName)):
			bad = append(bad, fmt.Sprintf("family %q: its page never names it (%q)", f.Name, f.DisplayName))
		case !strings.Contains(page, "What hasn't been shown"):
			bad = append(bad, fmt.Sprintf("family %q: its page has no \"What hasn't been shown\" list", f.Name))
		}
		if !strings.Contains(idx, `href="/models/`+f.Name+`/"`) {
			bad = append(bad, fmt.Sprintf("family %q is not linked from the Models page", f.Name))
		}
		if m.Speeds != nil {
			for _, ms := range m.Speeds.Families[f.Name] {
				for _, b := range ms.Blocks {
					for _, g := range b.Groups {
						bad = append(bad, missingCharts(page, "family "+f.Name, g.Charts)...)
					}
				}
			}
		}
		for _, c := range f.Checkpoints {
			// The decisions row: a measured checkpoint's page carries both figures, an unmeasured one says so.
			if d := c.Decision; d != nil {
				if !strings.Contains(page, d.Top1) || !strings.Contains(page, d.ECE) {
					bad = append(bad, fmt.Sprintf("checkpoint %q: decision figures %s / %s are not on its page", c.ID, d.Top1, d.ECE))
				}
			} else if !strings.Contains(page, "Label scoring, unmeasured.") {
				bad = append(bad, fmt.Sprintf("checkpoint %q: no decisions row", c.ID))
			}
			for key, rows := range c.TTFT {
				for _, t := range rows {
					if !strings.Contains(page, ">"+msText(t.Value)+"<") || !strings.Contains(page, ">"+msText(t.Peer)+"<") {
						bad = append(bad, fmt.Sprintf("checkpoint %q: its %s time to first token at %d tokens is not on its page", c.ID, key, t.Prompt))
					}
				}
			}
			for key, s := range c.Speed {
				if s.Tok != nil && (!strings.Contains(page, num(s.Tok)) || !strings.Contains(page, s.Date)) {
					bad = append(bad, fmt.Sprintf("checkpoint %q: its %s speed %s (%s) is not on its page", c.ID, key, num(s.Tok), s.Date))
				}
			}
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("the site failed its gates (%d):\n  %s", len(bad), strings.Join(bad, "\n  "))
	}
	return nil
}

// missingCharts lists the charts that a page lacks or shows with another figure, gap or badge than the model has.
func missingCharts(page, where string, charts []*Chart) []string {
	var bad []string
	for _, c := range charts {
		_, rest, ok := strings.Cut(page, `data-k="`+html.EscapeString(c.Key)+`"`)
		list, _, closed := strings.Cut(rest, "</ul>")
		if !ok || !closed {
			bad = append(bad, fmt.Sprintf("%s: no chart %s", where, c.Key))
			continue
		}
		for _, b := range c.Bars {
			_, rest, ok := strings.Cut(list, `data-e="`+b.Engine+`"`)
			row, _, closed := strings.Cut(rest, "</li>")
			figure := ">not measured<"
			if b.Value != "" {
				figure = ">" + b.Value + "</b>"
			}
			if !ok || !closed || !strings.Contains(row, figure) || !strings.Contains(row, b.Gap) || strings.Contains(row, "Best") != b.Best {
				bad = append(bad, fmt.Sprintf("%s: chart %s does not show %s as computed (%q, best %v)", where, c.Key, b.Name, b.Value, b.Best))
			}
		}
	}
	return bad
}
