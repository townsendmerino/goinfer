package embeddinggemma2

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestFitIDs: an input within the limit is wrapped in <bos> and <eos> unchanged; over it, it is refused naming the
// limit, or with truncate cut to exactly the limit, the first ids kept and <eos> last. A cut that would keep only the
// task prompt is refused.
func TestFitIDs(t *testing.T) {
	const bos, eos = 2, 1
	ids := []int{10, 11, 12, 13, 14}
	got, err := fitIDs(ids, 0, bos, eos, 7, false)
	if err != nil || !slices.Equal(got, []int{2, 10, 11, 12, 13, 14, 1}) {
		t.Errorf("at the limit: %v, %v", got, err)
	}
	if _, err := fitIDs(ids, 0, bos, eos, 6, false); err == nil || !strings.Contains(err.Error(), "7 tokens, over this encoder's 6-token limit") {
		t.Errorf("over a lowered limit: %v", err)
	}
	long := make([]int, MaxTokens)
	if _, err := fitIDs(long, 0, bos, eos, MaxTokens, false); err == nil || !strings.Contains(err.Error(), "over the model's 8192-token context") {
		t.Errorf("over the model's context: %v", err)
	}
	got, err = fitIDs(ids, 0, bos, eos, 4, true)
	if err != nil || !slices.Equal(got, []int{2, 10, 11, 1}) {
		t.Errorf("cut to 4: %v, %v", got, err)
	}
	got, err = fitIDs(long, 0, bos, eos, MaxTokens, true)
	if err != nil || len(got) != MaxTokens || got[0] != bos || got[len(got)-1] != eos {
		t.Errorf("cut to the model's context: %d ids, %v", len(got), err)
	}
	if got, err := fitIDs(ids, 0, bos, eos, 100, true); err != nil || len(got) != 7 {
		t.Errorf("truncate within the limit cuts nothing: %v, %v", got, err)
	}
	// ids 10 and 11 are the prompt: a limit of 5 keeps them and one id of the text, a limit of 4 none.
	got, err = fitIDs(ids, 2, bos, eos, 5, true)
	if err != nil || !slices.Equal(got, []int{2, 10, 11, 12, 1}) {
		t.Errorf("cut to the prompt and one text id: %v, %v", got, err)
	}
	if got, err := fitIDs(ids, 2, bos, eos, 4, true); err == nil || !strings.Contains(err.Error(), "keep none of the text after the 2-token task prompt") {
		t.Errorf("a cut to the prompt alone: %v, %v", got, err)
	}
}

// TestSetMaxTokens: the limit defaults to the model's context and takes 3 to MaxTokens.
func TestSetMaxTokens(t *testing.T) {
	e := &Encoder{}
	if e.TokenLimit() != MaxTokens {
		t.Errorf("default limit %d", e.TokenLimit())
	}
	for _, n := range []int{0, 2, -1, MaxTokens + 1} {
		if err := e.SetMaxTokens(n); err == nil {
			t.Errorf("SetMaxTokens(%d) took it", n)
		}
	}
	if err := e.SetMaxTokens(513); err != nil || e.TokenLimit() != 513 {
		t.Errorf("SetMaxTokens(513): %v, limit %d", err, e.TokenLimit())
	}
}

// TestPromptPrefix: the prompt's share of a joint encoding is the ids it has in common with the prompt encoded alone, so a
// trailing space merged into the text's first word counts as the text's.
func TestPromptPrefix(t *testing.T) {
	for _, c := range []struct {
		joint, alone []int
		want         int
	}{
		{[]int{5, 6, 7, 8}, []int{5, 6}, 2},     // the prompt's ids, then the text's
		{[]int{5, 6, 70, 8}, []int{5, 6, 7}, 2}, // the prompt's last id (a lone space) merged into the text's first word
		{[]int{5, 6}, []int{5, 6, 7}, 2},        // a text that merged entirely into the prompt's tail
		{[]int{9, 6, 7}, []int{5, 6}, 0},        // nothing shared
		{[]int{5, 6, 7}, nil, 0},                // no prompt
	} {
		if got := promptPrefix(c.joint, c.alone); got != c.want {
			t.Errorf("promptPrefix(%v, %v) = %d, want %d", c.joint, c.alone, got, c.want)
		}
	}
}

// mergingTokenizer is a Gemma-style tokenizer (spaces as "▁", no dummy prefix) small enough to write here: "q: " encodes alone
// as q : ▁, but "q: Hi" as q : ▁Hi, the prompt's trailing space merged into the text's first word as the real tokenizer does.
func mergingTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	var bytes []string
	for b := range 256 {
		bytes = append(bytes, fmt.Sprintf(`"<0x%02X>":%d`, b, 20+b))
	}
	blob := `{"added_tokens":[{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<bos>","special":true}],` +
		`"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},` +
		`"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]},` +
		`"model":{"type":"BPE","byte_fallback":true,"unk_token":"<unk>",` +
		`"vocab":{"<unk>":0,"<eos>":1,"<bos>":2,"q":3,":":4,"▁":5,"H":6,"i":7,"▁H":8,"▁Hi":9,` + strings.Join(bytes, ",") + `},` +
		`"merges":["▁ H","▁H i"]}}`
	tk, err := tokenizer.LoadJSONBytes([]byte(blob))
	if err != nil {
		t.Fatalf("LoadJSONBytes: %v", err)
	}
	return tk
}

// TestTokenizeTruncated_promptShareFromTheJointEncoding: TokenizeTruncated counts as the prompt's only the ids the joint encoding
// shares with it. "q: Hi Hi Hi" is q : ▁Hi ▁Hi ▁Hi, and the prompt alone q : ▁, so the prompt's share is 2: a limit of 5 keeps
// the prompt and the first ▁Hi. Counting the prompt alone (3 ids) would refuse that limit as keeping no text.
func TestTokenizeTruncated_promptShareFromTheJointEncoding(t *testing.T) {
	tk := mergingTokenizer(t)
	if alone, _ := tk.Encode("q: ", false); !slices.Equal(alone, []int{3, 4, 5}) {
		t.Fatalf("the prompt alone encodes as %v, want [3 4 5]: the fixture no longer shows the merge", alone)
	}
	e := &Encoder{tok: tk, prompts: map[string]string{"query": "q: "}, bos: 2, eos: 1}
	if err := e.SetMaxTokens(5); err != nil {
		t.Fatal(err)
	}
	got, err := e.TokenizeTruncated("Hi Hi Hi", "query")
	if err != nil || !slices.Equal(got, []int{2, 3, 4, 9, 1}) {
		t.Errorf("a limit of 5: %v, %v; want <bos> q : ▁Hi <eos>", got, err)
	}
	if err := e.SetMaxTokens(4); err != nil {
		t.Fatal(err)
	}
	if got, err := e.TokenizeTruncated("Hi Hi Hi", "query"); err == nil || !strings.Contains(err.Error(), "after the 2-token task prompt") {
		t.Errorf("a limit of 4 keeps no text: %v, %v; want a refusal naming the 2-token prompt", got, err)
	}
}
