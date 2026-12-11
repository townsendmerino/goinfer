package main

import (
	"os"
	"path/filepath"
	"testing"
)

// A .go file under a directory that is its own module only to leave the module zip belongs to no package `touched` can
// list. A real submodule, and a testdata directory without a go.mod, are not that.
func TestTouched_zipOnly(t *testing.T) {
	root := t.TempDir()
	for _, f := range []string{"docs/go.mod", "decoder/testdata/go.mod", "backend/x/go.mod", "chat/testdata/p.go"} {
		p := filepath.Join(root, filepath.FromSlash(f))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	c := &touchedCtx{root: root}
	for f, want := range map[string]bool{
		"docs/measurements/a/testdata/b.go": true,
		"decoder/testdata/prog/main.go":     true,
		"decoder/model.go":                  false,
		"backend/x/k.go":                    false,
		"chat/testdata/p.go":                false,
	} {
		if got := c.zipOnly(f); got != want {
			t.Errorf("zipOnly(%q) = %v, want %v", f, got, want)
		}
	}
}
