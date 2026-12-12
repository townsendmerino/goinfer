package mem

import (
	"strings"
	"testing"
)

// The warning names the model, the sidecar's size and the available memory, and is empty where the weights fit or a figure
// is unknown.
func TestMappedOverMemoryWarning_statesBothFigures(t *testing.T) {
	const sidecar, avail = 12133 << 20, 10547 << 20
	w := MappedOverMemoryWarning("gpt-oss-20b.gguf", sidecar, avail)
	for _, want := range []string{"gpt-oss-20b.gguf", "sidecar .giw of ~" + GiB(int64(sidecar)), GiB(int64(avail)) + " of memory is available"} {
		if !strings.Contains(w, want) {
			t.Errorf("the warning %q does not state %q", w, want)
		}
	}
	if GiB(int64(sidecar)) == GiB(int64(avail)) {
		t.Fatal("the two figures print alike; the test compares nothing")
	}
	for _, c := range [][2]int64{{avail, sidecar}, {avail, avail}, {sidecar, 0}, {0, avail}} {
		if w := MappedOverMemoryWarning("m.gguf", c[0], c[1]); w != "" {
			t.Errorf("sidecar %d, available %d: warned %q, want nothing", c[0], c[1], w)
		}
	}
}
