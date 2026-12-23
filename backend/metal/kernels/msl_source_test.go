package kernels

import (
	"crypto/sha256"
	"encoding/hex"
	"testing"
)

// TestMSLSource_librariesArePinned holds each library joined from the .metal files to its recorded sha256, so a file
// reordered, dropped or joined twice is red. A deliberate edit to any of a library's sources records its new hash here.
func TestMSLSource_librariesArePinned(t *testing.T) {
	for _, c := range []struct{ name, src, want string }{
		{"AllKernels", AllKernels, "2d89eab5eaf5f6cf2ff492935b218d39e3590b9e2a2d3043b92c553236f230b4"},
		{"PrefillKernels", PrefillKernels, "014ae87209001950226cfc64e1495ad15b70e7bd824cb9c2a6f46dd84a1d68f1"},
	} {
		sum := sha256.Sum256([]byte(c.src))
		if got := hex.EncodeToString(sum[:]); got != c.want {
			t.Errorf("%s (%d bytes): sha256 %s, want %s: a source file is reordered, missing or doubled in the join, "+
				"or a kernel was edited and its new hash is not recorded here", c.name, len(c.src), got, c.want)
		}
	}
}
