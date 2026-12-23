package tokenizer

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func testGIWBundle(weights, tok []byte) []byte {
	const (
		magic      = "GINFB"
		version    = 3
		blobOffset = 64
	)
	out := make([]byte, 0, blobOffset+len(weights)+4+len(tok))
	out = append(out, magic...)
	out = binary.LittleEndian.AppendUint32(out, version)
	out = binary.LittleEndian.AppendUint64(out, uint64(len(weights)))
	out = append(out, make([]byte, blobOffset-len(out))...)
	out = append(out, weights...)
	out = binary.LittleEndian.AppendUint32(out, uint32(len(tok)))
	out = append(out, tok...)
	return out
}

func TestLoad_giwBundle(t *testing.T) {
	fakeWeights := []byte("GINFW\x11\x00\x00\x00weights-payload-not-json")

	// GGUF-sourced .giw bundle: tok section holds GGUF metadata.
	ggufRaw, err := os.ReadFile(filepath.Join("testdata", "chatml-tiny.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	wantGGUF, err := LoadGGUFBytes(ggufRaw)
	if err != nil {
		t.Fatal(err)
	}
	ggufGIW := filepath.Join(t.TempDir(), "model.int4.giw")
	if err := os.WriteFile(ggufGIW, testGIWBundle(fakeWeights, ggufRaw), 0o644); err != nil {
		t.Fatal(err)
	}
	gotGGUF, err := Load(ggufGIW)
	if err != nil {
		t.Fatalf("Load(.giw with GGUF tok): %v", err)
	}
	ids1, err := wantGGUF.Encode("hello", true)
	if err != nil {
		t.Fatal(err)
	}
	ids2, err := gotGGUF.Encode("hello", true)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids1, ids2) || gotGGUF.ChatTemplate() != wantGGUF.ChatTemplate() {
		t.Errorf("GGUF .giw mismatch: ids %v vs %v, template %q vs %q", ids2, ids1, gotGGUF.ChatTemplate(), wantGGUF.ChatTemplate())
	}

	// Safetensors-sourced .giw bundle: tok section holds raw tokenizer.json bytes.
	const tokJSON = `{
		"added_tokens":[{"id":0,"content":"<unk>","special":true},{"id":1,"content":"<s>","special":true},{"id":2,"content":"</s>","special":true}],
		"model":{"type":"BPE","vocab":{"<unk>":0,"<s>":1,"</s>":2,"a":3,"b":4,"ab":5},"merges":["a b"]},
		"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
		"decoder":{"type":"ByteLevel"}
	}`
	jsonGIW := filepath.Join(t.TempDir(), "st.int4.giw")
	if err := os.WriteFile(jsonGIW, testGIWBundle(fakeWeights, []byte(tokJSON)), 0o644); err != nil {
		t.Fatal(err)
	}
	gotJSON, err := Load(jsonGIW)
	if err != nil {
		t.Fatalf("Load(.giw with JSON tok): %v", err)
	}
	if ids, err := gotJSON.Encode("ab", false); err != nil || !slices.Equal(ids, []int{5}) {
		t.Errorf("JSON .giw Encode(\"ab\") = %v, %v; want [5]", ids, err)
	}

	// Hostile tokLen exceeding remaining file bytes must fail bounds check without a multi-GB allocation.
	bad := testGIWBundle(fakeWeights, []byte("abcd"))
	binary.LittleEndian.PutUint32(bad[64+len(fakeWeights):], 0xFFFFFFFF)
	badGIW := filepath.Join(t.TempDir(), "bad.giw")
	if err := os.WriteFile(badGIW, bad, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(badGIW); err == nil {
		t.Error("Load accepted a .giw whose tokLen exceeds the file size")
	}

	// Weights-only .giw bundle (tokLen == 0) must return an actionable error.
	emptyGIW := filepath.Join(t.TempDir(), "weights-only.giw")
	if err := os.WriteFile(emptyGIW, testGIWBundle(fakeWeights, nil), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(emptyGIW); err == nil || !strings.Contains(err.Error(), "no") {
		t.Errorf("Load(weights-only .giw) = %v, want an error reporting no bundled tokenizer", err)
	}
}
