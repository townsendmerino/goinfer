package tokenizer

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
)

// Load on a .gguf takes the tokenizer from the GGUF header (LoadGGUF), and reads only the header: the file here carries a
// 1 GiB sparse tail that a whole-file read would allocate.
func TestLoad_ggufFileUsesItsHeader(t *testing.T) {
	src, err := os.ReadFile("testdata/qwen2-0.5b-coder-meta.gguf")
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, src, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, int64(len(src))+1<<30); err != nil {
		t.Fatal(err)
	}
	want, err := LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	got, err := Load(path)
	runtime.ReadMemStats(&after)
	if err != nil {
		t.Fatalf("Load(%s): %v", path, err)
	}
	if alloc := after.TotalAlloc - before.TotalAlloc; alloc > 256<<20 {
		t.Errorf("Load allocated %d MiB for a GGUF whose header is %d KiB: it read the weights", alloc>>20, len(src)>>10)
	}
	const text = "func main() { println(\"hello\") }"
	g, gerr := got.Encode(text, false)
	w, werr := want.Encode(text, false)
	if gerr != nil || werr != nil || !slices.Equal(g, w) {
		t.Errorf("Load encodes %v (%v), LoadGGUF %v (%v)", g, gerr, w, werr)
	}
}
