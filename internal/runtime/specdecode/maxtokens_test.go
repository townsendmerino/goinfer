package specdecode

import (
	"context"
	"testing"

	"github.com/townsendmerino/goinfer/constrain"
)

// argmaxOneRow is a logits row whose maximum is token 1.
func argmaxOneRow() []float32 { return []float32{0, 1, 0, 0} }

// fakeForward is a Forward whose every logits row has its maximum at token 1.
type fakeForward struct{ pos int }

func (f *fakeForward) Prefill(_ context.Context, ids []int) ([]float32, error) {
	f.pos = len(ids)
	return argmaxOneRow(), nil
}
func (f *fakeForward) Verify(_ context.Context, ids []int) ([][]float32, error) {
	rows := make([][]float32, len(ids))
	for i := range rows {
		rows[i] = argmaxOneRow()
	}
	f.pos += len(ids)
	return rows, nil
}
func (f *fakeForward) Step(_ context.Context, _ int) ([]float32, error) {
	f.pos++
	return argmaxOneRow(), nil
}
func (f *fakeForward) TruncateTo(pos int) { f.pos = pos }

// drain closes out and returns what was sent on it.
func drain(out chan int) []int {
	close(out)
	var got []int
	for tok := range out {
		got = append(got, tok)
	}
	return got
}

// Plain decoding with maxTokens <= 0 emits nothing (plainDecodeLoop runs `for range maxTokens`); the speculative loops
// emit the same nothing rather than the seed token, and a positive budget is still honoured exactly.
func TestSpecLoops_maxTokensBudget(t *testing.T) {
	never := func(int) bool { return false }
	draft := func(maxTokens int) []int {
		out := make(chan int, 64)
		var err error
		var stats SpecStats
		DraftSpecLoop(context.Background(), &fakeForward{}, &fakeForward{}, never, func() int { return 1 << 20 },
			out, &err, &stats, []int{0, 2, 3}, maxTokens, 4)
		if err != nil {
			t.Fatalf("DraftSpecLoop maxTokens=%d: %v", maxTokens, err)
		}
		return drain(out)
	}
	ngram := func(maxTokens int) []int {
		out := make(chan int, 64)
		var err error
		var stats SpecStats
		var committed []int
		tg := NgramTarget{
			Verify: func(seq []int, _ int) ([][]float32, error) {
				rows := make([][]float32, len(seq))
				for i := range rows {
					rows[i] = argmaxOneRow()
				}
				return rows, nil
			},
			Truncate:       func(int) {},
			CommitResident: func(g []int) { committed = append(committed, g...) },
			IsStop:         never,
			CtxCap:         func() int { return 1 << 20 },
		}
		NgramSpecLoop(context.Background(), tg, argmaxOneRow(), out, &err, &stats, &NgramDrafter{}, []int{0, 2, 3},
			maxTokens, 4, nil, false, nil, nil, nil)
		if err != nil {
			t.Fatalf("NgramSpecLoop maxTokens=%d: %v", maxTokens, err)
		}
		if maxTokens <= 0 && len(committed) != 0 {
			t.Errorf("NgramSpecLoop maxTokens=%d committed %v", maxTokens, committed)
		}
		return drain(out)
	}
	for name, loop := range map[string]func(int) []int{"draft": draft, "ngram": ngram} {
		for _, maxTokens := range []int{0, -1} {
			if got := loop(maxTokens); len(got) != 0 {
				t.Errorf("%s maxTokens=%d emitted %v; plain decoding emits none", name, maxTokens, got)
			}
		}
		for _, maxTokens := range []int{1, 5} {
			if got := loop(maxTokens); len(got) != maxTokens {
				t.Errorf("%s maxTokens=%d emitted %d tokens %v", name, maxTokens, len(got), got)
			}
		}
	}
}

// GrammarSpecLoop with maxTokens <= 0 emits nothing either, and a positive budget is honoured exactly. The vocabulary is
// `"`, `a`, `b` and an empty EOS token under a JSON-string schema, so the masked argmax opens the string and then repeats a.
func TestGrammarSpecLoop_maxTokensBudget(t *testing.T) {
	g, err := constrain.JSONSchema([]byte(`{"type":"string"}`))
	if err != nil {
		t.Fatal(err)
	}
	run := func(maxTokens int) []int {
		out := make(chan int, 64)
		var err error
		var stats SpecStats
		var committed []int
		mask := constrain.NewMasker(g, [][]byte{[]byte(`"`), []byte("a"), []byte("b"), nil}, []int{3})
		GrammarSpecLoop(context.Background(), &fakeForward{}, func(int) bool { return false }, out, &err, &stats, mask,
			&NgramDrafter{}, []int{0, 1}, 0, maxTokens, 4, nil, func(tok int) { committed = append(committed, tok) })
		if err != nil {
			t.Fatalf("GrammarSpecLoop maxTokens=%d: %v", maxTokens, err)
		}
		if maxTokens <= 0 && len(committed) != 0 {
			t.Errorf("GrammarSpecLoop maxTokens=%d committed %v", maxTokens, committed)
		}
		return drain(out)
	}
	for _, maxTokens := range []int{0, -1} {
		if got := run(maxTokens); len(got) != 0 {
			t.Errorf("maxTokens=%d emitted %v; plain decoding emits none", maxTokens, got)
		}
	}
	for _, maxTokens := range []int{1, 5} {
		if got := run(maxTokens); len(got) != maxTokens {
			t.Errorf("maxTokens=%d emitted %d tokens %v", maxTokens, len(got), got)
		}
	}
}
