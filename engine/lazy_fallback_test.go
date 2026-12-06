package engine

import (
	"context"
	"errors"
	"testing"

	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/decoder"
)

func TestLazyTurn_phase1StartupErrorDoesNotSetLazyArmed(t *testing.T) {
	lazy := &constrain.LazyMasker{}
	req := Request{PromptIDs: []int{1, 2}, MaxTokens: 4}

	free := func(context.Context, []int, int, decoder.SamplingParams) (<-chan int, *decoder.Generation, func(), error) {
		return nil, nil, nil, errors.New("phase 1 unsupported")
	}
	constrained := func(context.Context, []int, int, decoder.SamplingParams) (<-chan int, *decoder.Generation, func(), error) {
		ch := make(chan int, 1)
		ch <- 42
		close(ch)
		return ch, &decoder.Generation{}, nil, nil
	}

	st := lazyTurn(context.Background(), req, lazy, free, constrained)
	for range st.Tokens() {
	}
	rep := st.Report()
	if rep == nil {
		t.Fatal("expected non-nil Report")
	}
	if rep.LazyArmed {
		t.Fatalf("Report.LazyArmed = true after phase-1 startup fallback, want false")
	}
}
