//go:build goinfer_testhooks

package pullcmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

// A pulled .gguf whose default load would be refused on this machine before it writes its sidecar (here the .giw guard,
// with 512 MiB available) gets the refusal and the fit command in place of a run command that would fail; with room it
// gets the run command.
func TestRun_pullPointsAtFitWhenTheDefaultLoadIsRefused(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default, which the check before the write belongs to, is darwin and linux only")
	}
	src := filepath.Join(t.TempDir(), "moe.gguf")
	if err := testassets.WriteMoETinyGGUF(src); err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	_, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": {"moe-Q4_K_M.gguf": {body, digest(body)}}}})
	for _, c := range []struct {
		avail   int64
		refused bool
	}{{512 << 20, true}, {64 << 30, false}} {
		restore := decoder.SetHostRAMAvailableForTest(c.avail)
		dir := t.TempDir()
		code, stdout, stderr := run(t, runHub, "o/r:q4_k_m", "-o", dir)
		restore()
		path := filepath.Join(dir, "moe-Q4_K_M.gguf")
		if code != 0 {
			t.Fatalf("avail %d: exit %d; stderr:\n%s", c.avail, code, stderr)
		}
		_, hint, _ := strings.Cut(stdout, path+"\n")
		fitLine := " fit " + path + "\n"
		switch {
		case c.refused && (!strings.Contains(hint, fitLine) || !strings.Contains(hint, "would be refused") ||
			!strings.Contains(hint, "currently-available memory") || strings.Contains(hint, "run it:")):
			t.Errorf("avail %d: the hint after a refused plan does not give the refusal and %q in place of the run command:\n%s", c.avail, fitLine, hint)
		case !c.refused && (!strings.Contains(hint, "run it:") || !strings.Contains(hint, "--model "+path) || strings.Contains(hint, fitLine)):
			t.Errorf("avail %d: the hint for a load that goes on is not the run command:\n%s", c.avail, hint)
		}
		if left, _ := filepath.Glob(filepath.Join(dir, "*.giw")); len(left) > 0 {
			t.Errorf("avail %d: pull wrote %v: the check reads the header and writes nothing", c.avail, left)
		}
	}
}
