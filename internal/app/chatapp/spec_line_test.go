package chatapp

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestConfigureSpeculation_saysWhatTurnsDo holds chat's startup line for --spec ngram and --draft to what startGen then does: a model
// that rolls back speculates, and a windowed one says the flag is not used and decodes plainly.
func TestConfigureSpeculation_saysWhatTurnsDo(t *testing.T) {
	fixture := func(name string) string { return filepath.Join("..", "..", "..", "testdata", name) }
	const window = "not used (a sliding attention window cannot be rolled back)"
	for _, tc := range []struct {
		model, spec, draft string
		speculates         bool
		want               string
	}{
		{"llama-tiny", "ngram", "", true, "speculative decoding on (n-gram"},
		{"cohere2-tiny", "ngram", "", false, "n-gram asked for, " + window},
		{"llama-tiny", "", fixture("llama-tiny"), true, "speculative decoding on (draft="},
		{"cohere2-tiny", "", fixture("llama-tiny"), false, "--draft asked for, " + window},
	} {
		t.Run(tc.model+" spec="+tc.spec+" draft="+filepath.Base(tc.draft), func(t *testing.T) {
			opts := decoder.Options{Backend: "cpu", Quant: "int8int8"}
			m, err := decoder.Load(fixture(tc.model), opts)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			s, k, temp := &session{model: m}, 4, 0.0

			r, w, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			old := os.Stderr
			os.Stderr = w
			configureSpeculation(s, &chatFlags{spec: &tc.spec, draft: &tc.draft, specK: &k, temp: &temp}, opts)
			stream, gen := s.startGen(context.Background(), []int{5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8}, 16, decoder.SamplingParams{})
			os.Stderr = old
			w.Close()
			out, _ := io.ReadAll(r)
			if s.draft != nil {
				defer s.draft.Close()
			}
			for range stream {
			}
			if gen.Err() != nil {
				t.Fatal(gen.Err())
			}

			if !strings.Contains(string(out), tc.want) || strings.Contains(string(out), "decoding on") != tc.speculates {
				t.Errorf("startup said %q, want it to contain %q", out, tc.want)
			}
			// The reasoning budget gives way to --spec ngram only where a turn speculates. --draft turns it off either way.
			tk, _ := thinkTokenizer(t, thinkAlphabet)
			s.tk, s.maxTok = tk, 160
			var sp decoder.SamplingParams
			s.applyBudget(&sp, goldenTemplate(t, "qwen3.5-9b").WithThinking(chat.ThinkTemplate), nil)
			if got, want := sp.LogitProcessor != nil, tc.spec != "" && !tc.speculates; got != want {
				t.Errorf("the reasoning budget applies=%v, want %v", got, want)
			}
			if got := gen.Spec != nil && gen.Spec.Drafted > 0; got != tc.speculates {
				t.Errorf("the turn speculated=%v, want %v", got, tc.speculates)
			}
		})
	}
}
