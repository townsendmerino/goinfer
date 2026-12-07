package wbuild_test

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/families"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

// rewriteSafetensorsHeader copies src to dst with edit applied to one tensor's header entry. The payload is unchanged,
// so an edit that keeps the byte count keeps the file well-formed.
func rewriteSafetensorsHeader(t *testing.T, src, dst, tensor string, edit func(entry map[string]any)) {
	t.Helper()
	data, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	hl := binary.LittleEndian.Uint64(data[:8])
	var hdr map[string]any
	if err := json.Unmarshal(data[8:8+hl], &hdr); err != nil {
		t.Fatal(err)
	}
	e, ok := hdr[tensor].(map[string]any)
	if !ok {
		t.Fatalf("no %s in %s", tensor, src)
	}
	edit(e)
	nh, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	for len(nh)%8 != 0 {
		nh = append(nh, ' ')
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(nh)))
	out = append(out, nh...)
	out = append(out, data[8+hl:]...)
	if err := os.WriteFile(dst, out, 0o600); err != nil {
		t.Fatal(err)
	}
}

// TestBuildWeights_unreadableLMHeadIsRefused: an untied checkpoint whose lm_head.weight is present but unreadable (here a
// shape that does not match [vocab, hidden], the same bytes) is refused. The head lookup used to treat every error as
// "absent", and the input embedding silently became the LM head: the model generated from the wrong logits.
func TestBuildWeights_unreadableLMHeadIsRefused(t *testing.T) {
	src := filepath.Join("..", "..", "..", "testdata", "llama-tiny")
	dir := t.TempDir()
	for _, f := range []string{"config.json", "generation_config.json"} {
		b, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	// lm_head is [256, 64] f32: 65536 bytes. [128, 128] is the same byte count, so only the shape check can object.
	rewriteSafetensorsHeader(t, filepath.Join(src, "model.safetensors"), filepath.Join(dir, "model.safetensors"), "lm_head.weight",
		func(e map[string]any) { e["shape"] = []int{128, 128} })

	cfg, err := config.Load(os.DirFS(dir), "config.json")
	if err != nil {
		t.Fatal(err)
	}
	arch, schema, err := families.Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenSafetensorsMmap(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	w, err := wbuild.BuildWeightsFromSafetensorsTo(cfg, arch, schema, st, wbuild.QuantNone, false, true, false, nil, nil, "", nil, wbuild.Hooks{})
	if err == nil {
		t.Fatalf("a present but malformed lm_head.weight loaded (TiedLMHead=%v, LMHead rows=%d), want an error", w.Arch.TiedLMHead, w.LMHead.Rows())
	}
	if !strings.Contains(err.Error(), "lm_head.weight") {
		t.Errorf("the refusal %q does not name lm_head.weight", err)
	}
}
