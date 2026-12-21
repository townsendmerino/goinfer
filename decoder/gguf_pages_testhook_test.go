//go:build linux && goinfer_testhooks

package decoder

import (
	"bytes"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
	"github.com/townsendmerino/goinfer/internal/runtime/paging"
)

// TestDropGGUFTensorPages: advising a mapped GGUF's quantized tensors away (paging.DropGGUFTensorPages, which a CUDA
// resident build runs on Weights.GGUF) drops their pages from this process's resident set, leaves the mapping valid
// (every tensor reads back the same bytes, re-faulted from the file) and returns the bytes it advised.
func TestDropGGUFTensorPages(t *testing.T) {
	src := filepath.Join(t.TempDir(), "llama-q4k.gguf")
	if err := WriteLlamaQ4KTinyGGUFForTest(src); err != nil {
		t.Fatal(err)
	}
	g, err := OpenGGUFMmap(src)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	before := map[string][]byte{}
	for _, name := range g.Names() {
		if raw := paging.GGUFTensorRaw(g, name); raw != nil {
			before[name] = bytes.Clone(raw) // reading every byte faults the tensor in
		}
	}
	if len(before) == 0 {
		t.Fatal("fixture has no tensor with a raw accessor")
	}
	faulted, ok := probe.MappedFileRSS(src)
	if !ok {
		t.Fatal("cannot read /proc/self/smaps")
	}
	advised := paging.DropGGUFTensorPages(g)
	dropped, _ := probe.MappedFileRSS(src)
	t.Logf("%d quantized tensors; mapping resident %d KiB -> %d KiB after advising %d KiB", len(before), faulted>>10, dropped>>10, advised>>10)
	if advised <= 0 {
		t.Fatalf("advised %d bytes, want > 0", advised)
	}
	if faulted-dropped < advised {
		t.Fatalf("mapping resident set fell %d bytes, want at least the %d advised", faulted-dropped, advised)
	}
	for name, want := range before {
		if !bytes.Equal(paging.GGUFTensorRaw(g, name), want) {
			t.Fatalf("%s reads different bytes after its pages were dropped", name)
		}
	}
}
