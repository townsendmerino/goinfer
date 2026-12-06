package serveapp

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// TestLoadDecoder_failedLoadClosesModel: a load that fails a check after the weights are loaded (here -require-backend on
// a backend this build has no residency for) closes the model it loaded. An admin or web load answers that failure with
// an error and keeps serving, so an unclosed model would keep its weights mapped for the life of the process. The
// mapping of the checkpoint in /proc/self/maps is the observable.
func TestLoadDecoder_failedLoadClosesModel(t *testing.T) {
	if _, err := os.Stat("/proc/self/maps"); err != nil {
		t.Skipf("no /proc/self/maps here: %v", err)
	}
	dir := t.TempDir()
	for _, f := range []string{"config.json", "generation_config.json", "model.safetensors"} {
		b, err := os.ReadFile(filepath.Join("../../../testdata/gemma1-tiny", f))
		if err != nil {
			t.Skipf("no committed tiny fixture: %v", err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	// The fixture has no tokenizer, which the serve load needs before it loads weights; any BPE tokenizer will do.
	vocab := map[string]int{}
	for i, r := range "abcdefghijklmnopqrstuvwxyz" {
		vocab[string(r)] = i
	}
	raw, _ := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"a b"}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false},
		"decoder":       map[string]any{"type": "ByteLevel"},
	})
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}

	lm, err := loadDecoder(context.Background(), modelSpec{path: dir},
		config{requireBE: true, load: loadflags.Flags{Backend: "cuda", DirectLoad: true}})
	if err == nil || lm != nil {
		t.Skipf("this build has a CUDA residency, so -require-backend passed: %v", err)
	}
	if !strings.Contains(err.Error(), "--require-backend") {
		t.Fatalf("load failed before the post-load check, so this test proves nothing: %v", err)
	}
	maps, _ := os.ReadFile("/proc/self/maps")
	for _, l := range strings.Split(string(maps), "\n") {
		if strings.Contains(l, dir) {
			t.Fatalf("after the failed load the checkpoint is still mapped (the model was never closed): %s", l)
		}
	}
}
