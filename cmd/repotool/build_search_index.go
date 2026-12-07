package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode"
)

var (
	searchFenceRe   = regexp.MustCompile("(?s)```.*?```")
	searchInlineRe  = regexp.MustCompile("`[^`]*`")
	searchLinkRe    = regexp.MustCompile(`\[([^\]]*)\]\([^)]*\)`)
	searchMDCharsRe = regexp.MustCompile(`[*_>#|]+`)
	searchWSRe      = regexp.MustCompile(`\s+`)
)

type searchRecord struct {
	Chapter string `json:"chapter"`
	URL     string `json:"url"`
	Heading string `json:"heading"`
	Text    string `json:"text"`
}

func runBuildSearchIndex(args []string) int {
	if len(args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: repotool build-search-index <staged-dir> <out.json>")
		return 2
	}
	if err := buildSearchIndex(args[0], args[1]); err != nil {
		fmt.Fprintf(os.Stderr, "search index: %v\n", err)
		return 1
	}
	return 0
}

func searchSlug(heading string) string {
	s := strings.ToLower(strings.TrimSpace(heading))
	s = searchInlineRe.ReplaceAllStringFunc(s, func(m string) string {
		return strings.Trim(m, "`")
	})
	s = searchLinkRe.ReplaceAllString(s, "$1")
	var b strings.Builder
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || unicode.IsSpace(r) || r == '-' {
			b.WriteRune(r)
		}
	}
	return strings.Trim(searchWSRe.ReplaceAllString(b.String(), "-"), "-")
}

func searchClean(text string) string {
	text = searchFenceRe.ReplaceAllString(text, " ")
	text = searchInlineRe.ReplaceAllString(text, " ")
	text = searchLinkRe.ReplaceAllString(text, "$1")
	text = searchMDCharsRe.ReplaceAllString(text, " ")
	return strings.TrimSpace(searchWSRe.ReplaceAllString(text, " "))
}

func buildSearchIndex(src, out string) error {
	matches, err := filepath.Glob(filepath.Join(src, "*.md"))
	if err != nil {
		return err
	}
	sort.Strings(matches)

	records := make([]searchRecord, 0)
	for _, md := range matches {
		raw, err := os.ReadFile(md)
		if err != nil {
			return err
		}
		stem := strings.TrimSuffix(filepath.Base(md), ".md")
		pageURL := stem + ".html"
		if stem == "index" {
			pageURL = "index.html"
		}
		lines := strings.Split(string(raw), "\n")
		title := stem
		for _, l := range lines {
			if strings.HasPrefix(l, "# ") {
				title = strings.TrimSpace(l[2:])
				break
			}
		}
		var heading string
		hasHeading := false
		var buf []string
		flush := func() {
			body := searchClean(strings.Join(buf, "\n"))
			if body == "" && !hasHeading {
				return
			}
			runes := []rune(body)
			if len(runes) > 1200 {
				body = string(runes[:1200])
			}
			u := pageURL
			h := title
			if hasHeading {
				u = pageURL + "#" + searchSlug(heading)
				h = heading
			}
			records = append(records, searchRecord{
				Chapter: title,
				URL:     u,
				Heading: h,
				Text:    body,
			})
		}
		for _, line := range lines {
			if strings.HasPrefix(line, "## ") {
				flush()
				heading = strings.TrimSpace(line[3:])
				hasHeading = true
				buf = nil
			} else if !strings.HasPrefix(line, "# ") {
				buf = append(buf, line)
			}
		}
		flush()
	}

	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(records); err != nil {
		return err
	}
	data := bytes.TrimSuffix(buf.Bytes(), []byte("\n"))
	if err := os.WriteFile(out, data, 0o644); err != nil {
		return err
	}
	fmt.Printf("search index: %d sections from %d pages -> %s (%d bytes)\n", len(records), len(matches), out, len(data))
	return nil
}
