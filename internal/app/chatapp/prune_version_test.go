package chatapp

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/pull"
)

// `cache prune-sidecars` is handed decoder.GIWFormatVersion (main), so a sidecar a v18 build wrote is listed for removal
// and this build's own sidecar is kept.
func TestPruneSidecars_v18IsStaleAtThisFormat(t *testing.T) {
	if decoder.GIWFormatVersion <= 18 {
		t.Fatalf("decoder.GIWFormatVersion is %d; this build should write a format after v18", decoder.GIWFormatVersion)
	}
	root := t.TempDir()
	prev := filepath.Join(root, "m-Q4_K_M.int4.cpu.v18.giw")
	cur := filepath.Join(root, fmt.Sprintf("m-Q4_K_M.int4.cpu.v%d.giw", decoder.GIWFormatVersion))
	for _, p := range []string{prev, cur} {
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	l, err := pull.StaleSidecars(root, decoder.GIWFormatVersion)
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Stale) != 1 || filepath.Base(l.Stale[0].Path) != filepath.Base(prev) {
		var got []string
		for _, s := range l.Stale {
			got = append(got, filepath.Base(s.Path))
		}
		t.Fatalf("stale sidecars %v, want only %s", got, filepath.Base(prev))
	}
}
