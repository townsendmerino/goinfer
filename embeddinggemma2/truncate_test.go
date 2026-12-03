package embeddinggemma2

import (
	"slices"
	"strings"
	"testing"
)

// TestFitIDs: an input within the limit is wrapped in <bos> and <eos> unchanged; over it, it is refused naming the
// limit, or with truncate cut to exactly the limit, the first ids kept and <eos> last.
func TestFitIDs(t *testing.T) {
	const bos, eos = 2, 1
	ids := []int{10, 11, 12, 13, 14}
	got, err := fitIDs(ids, bos, eos, 7, false)
	if err != nil || !slices.Equal(got, []int{2, 10, 11, 12, 13, 14, 1}) {
		t.Errorf("at the limit: %v, %v", got, err)
	}
	if _, err := fitIDs(ids, bos, eos, 6, false); err == nil || !strings.Contains(err.Error(), "7 tokens, over this encoder's 6-token limit") {
		t.Errorf("over a lowered limit: %v", err)
	}
	long := make([]int, MaxTokens)
	if _, err := fitIDs(long, bos, eos, MaxTokens, false); err == nil || !strings.Contains(err.Error(), "over the model's 8192-token context") {
		t.Errorf("over the model's context: %v", err)
	}
	got, err = fitIDs(ids, bos, eos, 4, true)
	if err != nil || !slices.Equal(got, []int{2, 10, 11, 1}) {
		t.Errorf("cut to 4: %v, %v", got, err)
	}
	got, err = fitIDs(long, bos, eos, MaxTokens, true)
	if err != nil || len(got) != MaxTokens || got[0] != bos || got[len(got)-1] != eos {
		t.Errorf("cut to the model's context: %d ids, %v", len(got), err)
	}
	if got, err := fitIDs(ids, bos, eos, 100, true); err != nil || len(got) != 7 {
		t.Errorf("truncate within the limit cuts nothing: %v, %v", got, err)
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
