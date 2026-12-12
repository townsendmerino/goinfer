package chatapp

import (
	"bytes"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// The embed build's in-memory load says the load-time swap tripwire is not armed for it, before it reads the model.
// Driven through loadFromBytes, the load that build makes, on bytes that are no GGUF: the line comes first.
func TestLoadFromBytes_saysTheSwapGuardIsNotArmed(t *testing.T) {
	old := os.Stderr
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stderr = w
	_, lerr := loadFromBytes([]byte("not a gguf"), decoder.Options{})
	w.Close()
	os.Stderr = old
	if lerr == nil {
		t.Fatal("bytes that are no GGUF loaded")
	}
	var buf bytes.Buffer
	buf.ReadFrom(r) //nolint:errcheck // a pipe this test wrote
	if out := buf.String(); !strings.Contains(out, "swap guard (load): not armed for the baked-in model") {
		t.Fatalf("the baked-in load printed %q, want the not-armed line", out)
	}
}
