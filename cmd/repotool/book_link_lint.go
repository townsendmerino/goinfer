package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

var (
	bookSelfBlobRe = regexp.MustCompile(`\]\(https://github\.com/townsendmerino/goinfer/blob/main/([^)#\s]+)(?:#[^)\s]*)?\)`)
	bookRelativeRe = regexp.MustCompile(`\]\((\./[^)\s]+)\)`)
)

const bookLinkMinLinks = 20

func runBookLinkLint(args []string) int {
	root := "."
	if len(args) > 0 {
		root = args[0]
	}
	return bookLinkLint(root)
}

func bookLinkLint(root string) int {
	bookDir := filepath.Join(root, "docs", "book")
	info, err := os.Stat(bookDir)
	if err != nil || !info.IsDir() {
		fmt.Fprintf(os.Stderr, "book_link_lint: no book at %s\n", bookDir)
		return 1
	}
	matches, err := filepath.Glob(filepath.Join(bookDir, "*.md"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "book_link_lint: %v\n", err)
		return 1
	}
	sort.Strings(matches)

	var dead []string
	total := 0
	for _, md := range matches {
		data, err := os.ReadFile(md)
		if err != nil {
			fmt.Fprintf(os.Stderr, "book_link_lint: read %s: %v\n", md, err)
			return 1
		}
		body := string(data)
		name := filepath.Base(md)
		for _, m := range bookSelfBlobRe.FindAllStringSubmatch(body, -1) {
			total++
			target := filepath.Join(root, filepath.FromSlash(m[1]))
			if _, err := os.Stat(target); err != nil {
				dead = append(dead, fmt.Sprintf("  %s: blob link -> %s does NOT exist (renamed or deleted; fix the link, do not delete the citation)", name, m[1]))
			}
		}
		for _, m := range bookRelativeRe.FindAllStringSubmatch(body, -1) {
			total++
			rel := m[1]
			target := filepath.Join(bookDir, filepath.FromSlash(rel))
			if _, err := os.Stat(target); err != nil {
				dead = append(dead, fmt.Sprintf("  %s: relative link -> %s does NOT exist (figures must live in docs/book/ so the Pages build stages them flat)", name, rel))
			}
		}
	}
	if len(dead) > 0 {
		fmt.Fprintln(os.Stderr, "book_link_lint: dead links out of docs/book/:")
		fmt.Fprintln(os.Stderr, strings.Join(dead, "\n"))
		return 1
	}
	if total < bookLinkMinLinks {
		fmt.Fprintf(os.Stderr, "book_link_lint: only %d links found, expected >= %d.\n", total, bookLinkMinLinks)
		return 1
	}
	fmt.Printf("book_link_lint: %d links out of docs/book/, all resolve\n", total)
	return 0
}
