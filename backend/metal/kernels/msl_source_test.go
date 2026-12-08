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
		{"AllKernels", AllKernels, "d17bb5f4f3cf28fc71c489cbfcf29a489dee9f647e8964e448b7db92d82e8b24"},
		{"PrefillKernels", PrefillKernels, "a780e3988081a21af416c6f3091bc074b4dad794e2b90bd36b51d8ae8a6e4d52"},
	} {
		sum := sha256.Sum256([]byte(c.src))
		if got := hex.EncodeToString(sum[:]); got != c.want {
			t.Errorf("%s (%d bytes): sha256 %s, want %s: a source file is reordered, missing or doubled in the join, "+
				"or a kernel was edited and its new hash is not recorded here", c.name, len(c.src), got, c.want)
		}
	}
}
