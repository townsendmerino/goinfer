package tokenizer

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const qwen4SplitRegex = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

// TestQwen4SplitMarks verifies that Qwen 4's pre-tokenizer regex keeps combining marks (\p{M})
// attached to letters instead of splitting them into punctuation runs, while leaving standard
// cl100k unchanged.
func TestQwen4SplitMarks(t *testing.T) {
	if got := classifySplit(qwen4SplitRegex); got != shapeCl100kMarks {
		t.Fatalf("classifySplit(qwen4) = %v, want %v", got, shapeCl100kMarks)
	}
	if !walkerImplements(shapeCl100kMarks) {
		t.Fatal("walkerImplements(shapeCl100kMarks) = false, want true")
	}
	k, ok := byteLevelKnobs("qwen4")
	if !ok || k.shape != shapeCl100kMarks || k.maxDigits != 1 || k.normOn || !k.ignoreMerges {
		t.Fatalf("byteLevelKnobs(qwen4) = %+v (ok=%v), want shapeCl100kMarks maxDigits=1 normOn=false ignoreMerges=true", k, ok)
	}

	cases := []struct {
		in   string
		want []string
	}{
		{"नमस्ते दुनिया!", []string{"नमस्ते", " दुनिया", "!"}},
		{"مَرْحَبًا بِالْعَالَمِ!", []string{"مَرْحَبًا", " بِالْعَالَمِ", "!"}},
		{"cafe\u0301 re\u0301sume\u0301", []string{"cafe\u0301", " re\u0301sume\u0301"}},
		{"\u0301", []string{"\u0301"}},
		{" \u0301x", []string{" \u0301x"}},
		{"!\u0301", []string{"!\u0301"}},
		{"1\u0301", []string{"1", "\u0301"}},
		{"a\u0300\u0301\u0302!", []string{"a\u0300\u0301\u0302", "!"}},
	}
	for _, c := range cases {
		got := splitCl100k(c.in, 1, true)
		if !slices.Equal(got, c.want) {
			t.Errorf("splitCl100k(%q, 1, true) = %q, want %q", c.in, got, c.want)
		}
	}
	// Standard cl100k without marks still splits combining marks off letters.
	if got := splitGPT2("cafe\u0301", 1); !slices.Equal(got, []string{"cafe", "\u0301"}) {
		t.Errorf("splitGPT2(cafe+combining) = %q, want [cafe \\u0301]", got)
	}
}

// TestQwen4LoadTiktoken_synthetic builds a minimal tiktoken.model + tokenizer_config.json directory
// (with CRLF line endings, Qwen4Tokenizer reserved slots, combining marks, and lowest-rank BPE)
// and verifies Load(dir) loads it with no PreTokenizerDecline and exact rank-ordered encoding.
func TestQwen4LoadTiktoken_synthetic(t *testing.T) {
	dir := t.TempDir()

	// Build a complete 256-byte base vocab plus a few multi-byte tokens with explicit ranks.
	// Rank order: "ab" (256), "bc" (257), "abc" (258), " de" (259), "e\u0301" (260), "cafe\u0301" (261).
	var lines []string
	for b := range 256 {
		lines = append(lines, fmt.Sprintf("%s %d", base64.StdEncoding.EncodeToString([]byte{byte(b)}), b))
	}
	extras := []string{"ab", "bc", "abc", " de", "e\u0301", "cafe\u0301"}
	for i, s := range extras {
		lines = append(lines, fmt.Sprintf("%s %d", base64.StdEncoding.EncodeToString([]byte(s)), 256+i))
	}
	// Use CRLF line endings as shipped in Qwen 4's tiktoken.model.
	if err := os.WriteFile(filepath.Join(dir, "tiktoken.model"), []byte(strings.Join(lines, "\r\n")+"\r\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	numBase := 256 + len(extras)
	cfg := map[string]any{
		"tokenizer_class":   "Qwen4Tokenizer",
		"bos_token":         nil,
		"eos_token":         "<|im_end|>",
		"pad_token":         "<|endoftext|>",
		"pretokenize_regex": qwen4SplitRegex,
		"added_tokens_decoder": map[string]any{
			fmt.Sprint(numBase):     map[string]any{"content": "<|endoftext|>", "special": true},
			fmt.Sprint(numBase + 1): map[string]any{"content": "<|im_start|>", "special": true},
			fmt.Sprint(numBase + 2): map[string]any{"content": "<|im_end|>", "special": true},
			fmt.Sprint(numBase + 3): map[string]any{"content": "<think>", "special": true},
		},
	}
	cfgBytes, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), cfgBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	tk, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(tiktoken dir): %v", err)
	}
	if d := tk.PreTokenizerDecline(); d != "" {
		t.Fatalf("PreTokenizerDecline() = %q, want empty", d)
	}
	if got, want := tk.Size(), numBase+276; got != want {
		t.Errorf("Size() = %d, want %d", got, want)
	}
	if sp := tk.Special(); sp.BOS != -1 || sp.EOS != numBase+2 || sp.Pad != numBase || sp.StartOfTurn != numBase+1 || sp.EndOfTurn != numBase+2 {
		t.Errorf("Special() = %+v", sp)
	}

	// Whole-piece match with combining mark: "cafe\u0301" stays one pretoken and hits rank 261.
	got, err := tk.Encode("cafe\u0301", false)
	if err != nil {
		t.Fatalf("Encode(cafe+mark): %v", err)
	}
	if !slices.Equal(got, []int{261}) {
		t.Errorf("Encode(cafe+mark) = %v, want [261]", got)
	}

	// Lowest-rank BPE merge: "abc de" -> ["abc"(258), " de"(259)].
	got, err = tk.Encode("abc de", false)
	if err != nil {
		t.Fatalf("Encode(abc de): %v", err)
	}
	if !slices.Equal(got, []int{258, 259}) {
		t.Errorf("Encode(abc de) = %v, want [258 259]", got)
	}

	// Special token matched when Special=true, literal text when Special=false.
	got, err = tk.Encode("<|im_start|>abc<|im_end|>", false)
	if err != nil {
		t.Fatalf("Encode(special): %v", err)
	}
	if !slices.Equal(got, []int{numBase + 1, 258, numBase + 2}) {
		t.Errorf("Encode(special) = %v, want [%d 258 %d]", got, numBase+1, numBase+2)
	}
	gotPlain, err := tk.EncodeSegments([]Segment{{Text: "<think>", Special: false}}, false)
	if err != nil {
		t.Fatalf("EncodeSegments(plain): %v", err)
	}
	if slices.Contains(gotPlain, numBase+3) {
		t.Errorf("EncodeSegments(plain <think>) produced special id %d: %v", numBase+3, gotPlain)
	}

	// Reserved special slot is populated for Qwen4Tokenizer.
	resToken := fmt.Sprintf("<|reserved_token_%d|>", numBase+4)
	if id, ok := tk.TokenID(resToken); !ok || id != numBase+4 {
		t.Errorf("TokenID(%q) = %d, %v; want %d, true", resToken, id, ok, numBase+4)
	}

	// Decode round-trip.
	dec, err := tk.Decode([]int{numBase + 1, 261, 259, numBase + 2})
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if want := "<|im_start|>cafe\u0301 de<|im_end|>"; dec != want {
		t.Errorf("Decode = %q, want %q", dec, want)
	}
}

type qwen4Golden struct {
	Cases []struct {
		Name            string `json:"name"`
		Text            string `json:"text"`
		IDsAllowSpecial []int  `json:"ids_allow_special"`
		IDsNoSpecial    []int  `json:"ids_no_special"`
	} `json:"cases"`
}

func loadQwen4Golden(t *testing.T) qwen4Golden {
	t.Helper()
	raw, err := os.ReadFile("testdata/qwen4_tokenizer_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g qwen4Golden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

// TestQwen4Tokenizer_realGGUF verifies Qwen 4 GGUF shard 1 loads with no PreTokenizerDecline and
// matches the pinned tiktoken reference on every non-reserved test case (GGUF pads slots
// 248077..248319 as UNUSED [PAD<id>] rather than <|reserved_token_<id>|>).
func TestQwen4Tokenizer_realGGUF(t *testing.T) {
	p := modelPath("qwen4-35b-a3b-q4_k_m-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
	if _, err := os.Stat(p); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no Qwen 4 GGUF shard 1 at %s (set GOINFER_MODELS_DIR)", p)
	}
	tk, err := Load(p)
	if err != nil {
		t.Fatalf("Load(%s): %v", p, err)
	}
	if d := tk.PreTokenizerDecline(); d != "" {
		t.Fatalf("PreTokenizerDecline() = %q, want empty", d)
	}
	g := loadQwen4Golden(t)
	for _, c := range g.Cases {
		if c.Name != "specials_reserved" {
			got, err := tk.Encode(c.Text, false)
			if err != nil {
				t.Fatalf("Encode(%s): %v", c.Name, err)
			}
			if !slices.Equal(got, c.IDsAllowSpecial) {
				t.Errorf("[allow_special] %s: got %d ids, want %d", c.Name, len(got), len(c.IDsAllowSpecial))
			}
		}
		gotPl, err := tk.EncodeSegments([]Segment{{Text: c.Text, Special: false}}, false)
		if err != nil {
			t.Fatalf("EncodeSegments(%s): %v", c.Name, err)
		}
		if !slices.Equal(gotPl, c.IDsNoSpecial) {
			t.Errorf("[no_special] %s: got %d ids, want %d", c.Name, len(gotPl), len(c.IDsNoSpecial))
		}
	}
}

// TestQwen4Tokenizer_realSafetensors verifies the Qwen 4 safetensors checkpoint (tiktoken.model +
// tokenizer_config.json) loads with no PreTokenizerDecline and matches the pinned tiktoken
// reference byte-for-byte on every case, including reserved special tokens.
func TestQwen4Tokenizer_realSafetensors(t *testing.T) {
	dir := modelPath("qwen4-35b-a3b")
	if _, err := os.Stat(filepath.Join(dir, "tiktoken.model")); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no Qwen 4 tiktoken.model under %s (set GOINFER_MODELS_DIR)", dir)
	}
	tk, err := Load(dir)
	if err != nil {
		t.Fatalf("Load(%s): %v", dir, err)
	}
	if d := tk.PreTokenizerDecline(); d != "" {
		t.Fatalf("PreTokenizerDecline() = %q, want empty", d)
	}
	g := loadQwen4Golden(t)
	for _, c := range g.Cases {
		got, err := tk.Encode(c.Text, false)
		if err != nil {
			t.Fatalf("Encode(%s): %v", c.Name, err)
		}
		if !slices.Equal(got, c.IDsAllowSpecial) {
			t.Errorf("[allow_special] %s: got %d ids, want %d", c.Name, len(got), len(c.IDsAllowSpecial))
		}
		gotPl, err := tk.EncodeSegments([]Segment{{Text: c.Text, Special: false}}, false)
		if err != nil {
			t.Fatalf("EncodeSegments(%s): %v", c.Name, err)
		}
		if !slices.Equal(gotPl, c.IDsNoSpecial) {
			t.Errorf("[no_special] %s: got %d ids, want %d", c.Name, len(gotPl), len(c.IDsNoSpecial))
		}
	}
}

// TestLoadTiktoken_contentMatchesNoAddedToken pins tiktoken's rule that an added token is matched
// only where special tokens are allowed: Qwen 4's tokenizer_config marks <|fim_prefix|> and five
// others "special": false, yet encoding_qwen4.py tokenizes them in a data segment as plain text, so
// content keeps them literal even after SetContentMarkers lets other loaders' content match them.
func TestLoadTiktoken_contentMatchesNoAddedToken(t *testing.T) {
	dir := t.TempDir()
	var lines []string
	for b := range 256 {
		lines = append(lines, fmt.Sprintf("%s %d", base64.StdEncoding.EncodeToString([]byte{byte(b)}), b))
	}
	if err := os.WriteFile(filepath.Join(dir, "tiktoken.model"), []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := json.Marshal(map[string]any{
		"tokenizer_class":   "Qwen4Tokenizer",
		"pretokenize_regex": qwen4SplitRegex,
		"added_tokens_decoder": map[string]any{
			"256": map[string]any{"content": "<|im_start|>", "special": true},
			"257": map[string]any{"content": "<|fim_prefix|>", "special": false},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), cfg, 0o600); err != nil {
		t.Fatal(err)
	}
	tk, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	tk.SetContentMarkers("<|im_start|>")
	got, err := tk.EncodeSegments([]Segment{{Text: "a<|fim_prefix|>b"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(got, 257) {
		t.Errorf("content <|fim_prefix|> encoded as added token 257: %v", got)
	}
	if got, err := tk.Encode("<|fim_prefix|>", false); err != nil || !slices.Equal(got, []int{257}) {
		t.Errorf("Encode(<|fim_prefix|>) = %v, %v; want [257] where special tokens are allowed", got, err)
	}
}
