package decoder

import (
	"context"
	"testing"
)

// TestSpecDecline_matchesTheEntryPoints holds NgramSpecDecline and DraftSpecDecline to what the speculative entry points do with the
// same load: a reason when every call errors or comes back with no speculation, "" when the call speculates.
func TestSpecDecline_matchesTheEntryPoints(t *testing.T) {
	load := func(t *testing.T, fixture string) *Model {
		t.Helper()
		m, err := Load("../testdata/"+fixture, Options{Backend: "cpu", Quant: "int8int8"})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = m.Close() })
		return m
	}
	const (
		window    = "a sliding attention window cannot be rolled back"
		recurrent = "recurrent state cannot be rolled back"
		cost      = "checking a draft costs as much as decoding it on this backend"
		kernels   = "decoding and checking a draft run different kernels on this backend"
	)
	withVerify := func(batched bool) func(*testing.T) *Model {
		return func(t *testing.T) *Model {
			m, _ := loadWithFakeResident(t)
			rf := &fakeVerifyResident{batched: batched}
			rf.vocab = m.w.Arch.VocabSize
			m.resident, m.be = rf, fakeNamedBackend("metal")
			return m
		}
	}
	for _, tc := range []struct {
		name         string
		model        func(*testing.T) *Model
		ngram, draft string
		session      bool // also drive a Session, which verifies on the CPU and so does not consult the resident's divergence
	}{
		{"full attention", func(t *testing.T) *Model { return load(t, "llama-tiny") }, "", "", true},
		{"sliding window", func(t *testing.T) *Model { return load(t, "cohere2-tiny") }, window, window, true},
		{"recurrent", func(t *testing.T) *Model { return load(t, "lfm2-tiny") }, recurrent, recurrent, true},
		{"resident, batched verify", withVerify(true), "", "", true},
		{"resident, sequential verify", withVerify(false), cost, "", true},
		{"resident, diverging verify", func(t *testing.T) *Model {
			m, rf := loadWithDivergingResident(t)
			rf.diverge = true
			return m
		}, kernels, kernels, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := tc.model(t)
			ngram, draft := m.NgramSpecDecline(), m.DraftSpecDecline()
			if ngram != tc.ngram || draft != tc.draft {
				t.Errorf("NgramSpecDecline %q, DraftSpecDecline %q; want %q, %q", ngram, draft, tc.ngram, tc.draft)
			}
			ctx, prompt := context.Background(), []int{5, 6, 7, 8, 5, 6, 7, 8}
			check := func(entry, decline string, ch <-chan int, g *Generation, err error) {
				t.Helper()
				drain(ch)
				if speculates := err == nil && g.Spec != nil; speculates != (decline == "") {
					t.Errorf("%s speculates=%v (err %v), but the decline is %q", entry, speculates, err, decline)
				}
			}
			ch, g, err := m.GenerateNgramSpeculativeAdaptive(ctx, prompt, 4, &NgramDrafter{}, nil, SamplingParams{})
			check("Model n-gram", ngram, ch, g, err)
			ch, g, err = m.GenerateSpeculative(ctx, prompt, 4, m, 4, SamplingParams{})
			check("draft model", draft, ch, g, err)
			if tc.session {
				ch, g, err = m.NewSession(0).GenerateNgramSpeculativeAdaptive(ctx, prompt, 4, &NgramDrafter{}, nil, SamplingParams{})
				check("Session n-gram", ngram, ch, g, err)
			}
		})
	}
}
