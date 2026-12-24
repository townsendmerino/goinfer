package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// TestBPOllamaBlob_manifestFolders resolves a tag as Ollama 0.40.25 does. A tag it creates is manifests-v2/ollama.com/...,
// a link to the manifest among the blobs, and it serves that entry over one of the same name under
// manifests/registry.ollama.ai. It falls back to the older folder when the new entry is absent or its link dangles, and
// not when the entry is there but unreadable: Ollama then fails to load the tag, so there is no blob to report.
func TestBPOllamaBlob_manifestFolders(t *testing.T) {
	store := t.TempDir()
	write := func(path, body string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	manifest := func(digest, extra string) string {
		return fmt.Sprintf(`{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json","config":{"digest":"sha256:c0","size":115},`+
			`"layers":[{"mediaType":"application/vnd.ollama.image.template","digest":"sha256:7e","size":83},{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:%s","size":4683074240%s}]}`, digest, extra)
	}
	v1 := func(name, digest string) {
		t.Helper()
		write(filepath.Join(store, "manifests", "registry.ollama.ai", filepath.FromSlash(name)), manifest(digest, ""))
	}
	v2Path := func(name string) string {
		return filepath.Join(store, "manifests-v2", "ollama.com", filepath.FromSlash(name))
	}
	link := func(name, target string) {
		t.Helper()
		path := v2Path(name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		rel, err := filepath.Rel(filepath.Dir(path), filepath.Join(store, "blobs", target))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(rel, path); err != nil {
			t.Skipf("no symlinks here: %v", err)
		}
	}
	v2 := func(name, digest string) {
		t.Helper()
		body := manifest(digest, `,"from":"model.gguf"`)
		sum := sha256.Sum256([]byte(body))
		blob := "sha256-" + hex.EncodeToString(sum[:])
		write(filepath.Join(store, "blobs", blob), body)
		link(name, blob)
	}

	v1("library/old/latest", "aa")
	v2("library/new/latest", "bb")
	v1("library/both/q4", "aa")
	v2("library/both/q4", "bb")
	v2("someone/new/latest", "cc")
	v1("library/dangling/latest", "aa")
	link("library/dangling/latest", "sha256-gone")
	v1("library/corrupt/latest", "aa")
	write(v2Path("library/corrupt/latest"), "{not json")

	for _, tc := range []struct{ name, tag, want string }{
		{"v1 only", "old", "sha256-aa"},
		{"v2 only", "new", "sha256-bb"},
		{"v2 only, explicit version", "new:latest", "sha256-bb"},
		{"v2 only, a user's model", "someone/new", "sha256-cc"},
		{"both: v2 wins", "both:q4", "sha256-bb"},
		{"v2 link dangles: v1", "dangling", "sha256-aa"},
		{"v2 corrupt: no blob", "corrupt", ""},
		{"in neither", "absent", ""},
	} {
		want := ""
		if tc.want != "" {
			want = filepath.Join(store, "blobs", tc.want)
		}
		if got := bpOllamaBlob(store, tc.tag); got != want {
			t.Errorf("%s: blob of %q = %q, want %q", tc.name, tc.tag, got, want)
		}
	}
}
