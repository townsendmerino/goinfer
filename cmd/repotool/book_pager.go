package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

var bookChapterFileRe = regexp.MustCompile(`^\d{2}-.+\.md$`)

type bookPage struct {
	name  string
	title string
}

func runBookPager(args []string) int {
	if len(args) != 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool book-pager STAGED_DIR")
		return 2
	}
	if err := bookPager(args[0]); err != nil {
		fmt.Fprintf(os.Stderr, "book pager: %v\n", err)
		return 1
	}
	return 0
}

func bookPager(src string) error {
	entries, err := os.ReadDir(src)
	if err != nil {
		return err
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && bookChapterFileRe.MatchString(e.Name()) {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)

	pages := []bookPage{{name: "index.md", title: "Contents"}}
	for _, n := range names {
		raw, err := os.ReadFile(filepath.Join(src, n))
		if err != nil {
			return err
		}
		first, _, _ := strings.Cut(string(raw), "\n")
		first = strings.TrimSpace(first)
		if !strings.HasPrefix(first, "# ") {
			return fmt.Errorf("%s: the first line is not a '# Title' heading, so the pager has no title for it", n)
		}
		pages = append(pages, bookPage{name: n, title: strings.TrimSpace(first[2:])})
	}

	pageURL := func(name string) string {
		if name == "index.md" {
			return "./"
		}
		return strings.TrimSuffix(name, ".md") + ".html"
	}
	quoteJSON := func(s string) (string, error) {
		var b strings.Builder
		enc := json.NewEncoder(&b)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(s); err != nil {
			return "", err
		}
		return strings.TrimSuffix(b.String(), "\n"), nil
	}

	for i, p := range pages {
		path := filepath.Join(src, p.name)
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		body := string(raw)
		if strings.HasPrefix(body, "---\n") {
			return fmt.Errorf("%s already has front matter; merge the book's prev/next keys into it instead of overwriting", p.name)
		}
		fm := []string{"---"}
		if p.name != "index.md" {
			fm = append(fm, "bk_chapter: true")
		}
		if i > 0 {
			u, _ := quoteJSON(pageURL(pages[i-1].name))
			t, _ := quoteJSON(pages[i-1].title)
			fm = append(fm, "bk_prev_url: "+u, "bk_prev_title: "+t)
		}
		if i+1 < len(pages) {
			u, _ := quoteJSON(pageURL(pages[i+1].name))
			t, _ := quoteJSON(pages[i+1].title)
			fm = append(fm, "bk_next_url: "+u, "bk_next_title: "+t)
		}
		fm = append(fm, "---")
		if err := os.WriteFile(path, []byte(strings.Join(fm, "\n")+"\n"+body), 0o644); err != nil {
			return err
		}
	}
	fmt.Printf("book pager: previous/next written on %d pages\n", len(pages))
	return nil
}
