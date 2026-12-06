package decoder

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// A GGUF sidecar records the stamp of the generation_config.json beside the GGUF it was built from, so deleting that file
// makes the sidecar stale: the bundle baked in the EOS set resolved from it, and an mtime cannot see a deletion.
func TestSidecar_deletedGenerationConfigMakesItStale(t *testing.T) {
	dir := t.TempDir()
	src := q4kTinyGGUF(t, dir)
	gc := filepath.Join(filepath.Dir(src), "generation_config.json")
	if err := os.WriteFile(gc, []byte(`{"eos_token_id":[1,2]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-time.Hour)
	for _, p := range []string{src, gc} {
		if err := os.Chtimes(p, old, old); err != nil {
			t.Fatal(err)
		}
	}
	cache := filepath.Join(dir, "m.q4k.giw")
	if err := TranscodeGIW(context.Background(), src, cache, "q4k", false, GIWTargetForBackend("cpu")); err != nil {
		t.Fatalf("TranscodeGIW: %v", err)
	}
	if !cacheFresh(cache, src) {
		t.Fatal("a sidecar just built beside its generation_config.json is not fresh")
	}
	if err := os.Remove(gc); err != nil {
		t.Fatal(err)
	}
	if cacheFresh(cache, src) {
		t.Error("the generation_config.json the sidecar was built with was deleted, but the sidecar is still fresh")
	}
}
