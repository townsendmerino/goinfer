// Command speed writes apps/site/data/speed.json, the figures and grades behind the site's speed and memory charts, from
// the grader output that apps/site/data/speed-sources.json names.
//
//	cd apps/site && GOWORK=off go run ./cmd/speed -repo ../..
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/townsendmerino/goinfer/site/internal/site"
)

func main() {
	repo := flag.String("repo", "../..", "the repository root")
	flag.Parse()
	if err := run(*repo); err != nil {
		fmt.Fprintln(os.Stderr, "speed:", err)
		os.Exit(1)
	}
}

func run(repo string) error {
	src, err := site.LoadSpeedSources(repo)
	if err != nil {
		return err
	}
	b, err := site.GenerateSpeed(repo, src)
	if err != nil {
		return err
	}
	out := filepath.Join(repo, "apps", "site", "data", "speed.json")
	if err := os.WriteFile(out, b, 0o644); err != nil {
		return err
	}
	fmt.Printf("wrote %s (%d bytes)\n", out, len(b))
	return nil
}
