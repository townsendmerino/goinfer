package sidecar

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestCacheFresh_weightScalesNeedTheMarker: a sidecar of a source whose load applies weight scales is fresh only with a
// marker listing exactly those scales. One built before the loader applied them (no marker) holds the weights unscaled
// and loads without error, so mtime and the load check alone would keep it forever.
func TestCacheFresh_weightScalesNeedTheMarker(t *testing.T) {
	dir := t.TempDir()
	src, cache := filepath.Join(dir, "m.gguf"), filepath.Join(dir, "m.int4.v18.giw")
	for _, p := range []string{src, cache} {
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	old := time.Now().Add(-time.Hour)
	if err := os.Chtimes(src, old, old); err != nil {
		t.Fatal(err)
	}
	applied := []string{"blk.0.attn_output.scale", "blk.0.ffn_down_exps.scale"}
	ops := Ops{
		SelfCheck:     func(context.Context, string) error { return nil },
		GGUFShards:    func(p string) ([]string, error) { return []string{p}, nil },
		AppliedScales: func(string) ([]string, error) { return applied, nil },
		// No generation_config.json beside the source, and none recorded.
		BundleGenerationConfig: func(string) (string, error) { return "", nil },
	}
	if CacheFresh(ops, cache, src) {
		t.Fatal("a sidecar with no scales marker is fresh for a source that applies weight scales")
	}
	if err := writeScalesMarker(ops, src, cache); err != nil {
		t.Fatal(err)
	}
	if !CacheFresh(ops, cache, src) {
		t.Fatal("a sidecar whose marker lists the source's scales is not fresh")
	}
	applied = append(applied, "blk.1.ffn_down_exps.scale")
	if CacheFresh(ops, cache, src) {
		t.Fatal("a marker listing other scales than the source applies passed")
	}
	applied = nil
	if !CacheFresh(ops, cache, src) {
		t.Fatal("a source that applies no weight scales needs no marker, but the sidecar is not fresh")
	}
	if err := writeScalesMarker(ops, src, cache); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(ScalesMarkerPath(cache)); !os.IsNotExist(err) {
		t.Fatalf("a transcode that applied no scales left a marker: %v", err)
	}
}
