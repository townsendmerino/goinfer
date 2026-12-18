//go:build goinfer_testhooks

package modelload

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/pull"
)

// sparse makes path a file of size bytes that takes no room on disk.
func sparse(t *testing.T, path string, size int64) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := f.Truncate(size); err != nil {
		t.Skipf("no sparse files here: %v", err)
	}
}

// A load that writes a sidecar in the pull cache says what the older-format ones there take, once the sidecar is
// written, and deletes none of them. It says nothing when it finds its sidecar already built, when they are small, or
// when the model is outside the cache.
func TestLoad_saysWhatOldSidecarsInThePullCacheTake(t *testing.T) {
	old := func(v int) string { return fmt.Sprintf("other.int4.cpu.v%d.giw", v) }
	const note = "cache prune-sidecars -apply"
	for _, tc := range []struct {
		name    string
		inCache bool
		size    int64
		want    bool
	}{
		{"over the floor", true, staleNoticeFloor + 1, true},
		{"small", true, 4096, false},
		{"a model outside the cache", false, staleNoticeFloor + 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src, rec := moeSource(t)
			home := t.TempDir()
			for _, k := range []string{"HOME", "XDG_CACHE_HOME", "LocalAppData"} {
				t.Setenv(k, home)
			}
			root, err := pull.CacheRoot()
			if err != nil {
				t.Fatal(err)
			}
			stale := filepath.Join(root, "owner", "other", old(decoder.GIWFormatVersion-1))
			newer := filepath.Join(root, "owner", "other", old(decoder.GIWFormatVersion+1))
			sparse(t, stale, tc.size)
			sparse(t, newer, 64<<30)
			if tc.inCache {
				in := filepath.Join(root, "owner", "moe", "moe.gguf")
				if err := os.MkdirAll(filepath.Dir(in), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Rename(src, in); err != nil {
					t.Fatal(err)
				}
				src = in
			}
			load := func() {
				t.Helper()
				res, err := Load(context.Background(), Request{Spec: src, Opts: decoder.Options{Backend: "cpu", Quant: "int4", AcceptSlowMoE: true}})
				if err != nil {
					t.Fatalf("%v\nlog:\n%s", err, rec)
				}
				res.Model.Close()
			}
			load()
			said, ready := rec.index(note), rec.index("sidecar: cache ready")
			if ready < 0 {
				t.Fatalf("the load built no sidecar; log:\n%s", rec)
			}
			if (said >= 0) != tc.want {
				t.Fatalf("notice at message %d, want one: %v; log:\n%s", said, tc.want, rec)
			}
			if tc.want {
				if said < ready {
					t.Errorf("the notice (message %d) came before the sidecar was ready (message %d)", said, ready)
				}
				if msg := rec.evs[said].msg; !strings.Contains(msg, pull.HumanBytes(tc.size)) {
					t.Errorf("the notice does not give the old sidecar's %s: %q", pull.HumanBytes(tc.size), msg)
				}
			}
			rec.reset()
			load()
			if i := rec.index(note); i >= 0 {
				t.Errorf("a load that built nothing gave the notice: %q", rec.evs[i].msg)
			}
			for _, p := range []string{stale, newer} {
				if _, err := os.Stat(p); err != nil {
					t.Errorf("the load removed another build's sidecar: %v", err)
				}
			}
		})
	}
}
