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
		{"AllKernels", AllKernels, "502cf07ecaa77130f81e30365b636148bcde41242907c3fb548f2fa30a383b47"},
		{"PrefillKernels", PrefillKernels, "a5957cfbec9a9c96451ca69300dd2ab195fe8a6ab4deb62c363bbcaa5db5ae54"},
	} {
		sum := sha256.Sum256([]byte(c.src))
		if got := hex.EncodeToString(sum[:]); got != c.want {
			t.Errorf("%s (%d bytes): sha256 %s, want %s: a source file is reordered, missing or doubled in the join, "+
				"or a kernel was edited and its new hash is not recorded here", c.name, len(c.src), got, c.want)
		}
	}
}
