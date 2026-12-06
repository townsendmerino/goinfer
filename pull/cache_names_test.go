package pull

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestCacheEntries_splitNameWhoseLowercaseChangesLength: a split set whose name holds a rune that strings.ToLower
// lengthens (U+023A, 2 bytes, lowercases to 3) lists as one complete entry named by its first shard, and a long run of
// such runes does not slice past the name's end.
func TestCacheEntries_splitNameWhoseLowercaseChangesLength(t *testing.T) {
	withCacheRoot(t)
	root, err := CacheRoot()
	if err != nil {
		t.Fatal(err)
	}
	for i, stem := range []string{"Ⱥmodel", strings.Repeat("Ⱥ", 21)} {
		dir := filepath.Join(root, "o", "r"+string(rune('0'+i)))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		for _, s := range []string{"-00001-of-00002.gguf", "-00002-of-00002.gguf"} {
			if err := os.WriteFile(filepath.Join(dir, stem+s), []byte("x"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	ents, err := CacheEntries()
	if err != nil {
		t.Fatal(err)
	}
	var splits int
	for _, e := range ents {
		if e.Kind != "split" {
			continue
		}
		splits++
		if !e.Complete || e.Shards != 2 || !strings.HasSuffix(e.Path, "-00001-of-00002.gguf") {
			t.Errorf("split entry %+v, want a complete two-shard set named by its first shard", e)
		}
		if _, err := os.Stat(e.Path); err != nil {
			t.Errorf("split entry names a file that does not exist: %v", err)
		}
	}
	if splits != 2 {
		t.Errorf("%d split entries, want 2 (one per repo): %+v", splits, ents)
	}
}
