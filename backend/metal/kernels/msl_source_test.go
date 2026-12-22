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
		{"AllKernels", AllKernels, "5a5fae4cd79dbad92176a0def14c16278c6874fab637c3445fb4448bb8eaba49"},
		{"PrefillKernels", PrefillKernels, "dbe40a335a36af0b8225eb00a78dcef22e1b48ae69cb35ee51cca4ecb6eb0bee"},
	} {
		sum := sha256.Sum256([]byte(c.src))
		if got := hex.EncodeToString(sum[:]); got != c.want {
			t.Errorf("%s (%d bytes): sha256 %s, want %s: a source file is reordered, missing or doubled in the join, "+
				"or a kernel was edited and its new hash is not recorded here", c.name, len(c.src), got, c.want)
		}
	}
}
