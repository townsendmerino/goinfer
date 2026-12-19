//go:build realckpt

package decoder

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestPhi3GGUFWindow_real: past its 2,047-token window the Phi-3-mini-4k GGUF, which lost the window's key, continues a prompt as an
// engine that applies the window does on the same file. The reference is llama.cpp at 7eb23840e, the commit that gave such a file the
// window; later releases dropped it, and break down on these prompts as full attention does here. Agreement is teacher-forced on the
// reference's 48 greedy tokens: at least three quarters must match, and any other must be a near-tie. The asset may be the file's .giw sidecar, which loads where
// the fit guard refuses the .gguf build beside it.
func TestPhi3GGUFWindow_real(t *testing.T) {
	testgate.RequireHeavy(t)
	gguf := assetPath(t, "GOINFER_PHI3_GGUF")
	raw, err := os.ReadFile("../testdata/phi3_mini_window_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Cases []struct {
			PromptIDs       []int `json:"prompt_ids"`
			ContinuationIDs []int `json:"continuation_ids"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.Cases) == 0 {
		t.Fatal("the golden has no cases")
	}
	m, err := Load(gguf, Options{Quant: "q4k"})
	if err != nil {
		t.Fatalf("Load(%s): %v", gguf, err)
	}
	defer m.Close()
	for _, c := range g.Cases {
		cache := m.NewCache(len(c.PromptIDs) + len(c.ContinuationIDs))
		logits, err := m.prefillLogits(t.Context(), c.PromptIDs, cache)
		if err != nil {
			t.Fatal(err)
		}
		same := 0
		for i, want := range c.ContinuationIDs {
			got := sampling.Argmax(logits)
			if got == want {
				same++
			} else if gap := logits[got] - logits[want]; gap > 0.5 {
				t.Errorf("%d prompt tokens: greedy token %d is %d, the reference's is %d, %.3f below it: not a near-tie", len(c.PromptIDs), i, got, want, gap)
			} else {
				t.Logf("%d prompt tokens: greedy token %d is %d, the reference's is %d, %.3f below it", len(c.PromptIDs), i, got, want, gap)
			}
			if logits, err = m.forward(want, cache); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("%d prompt tokens: %d of %d next tokens agree with the reference", len(c.PromptIDs), same, len(c.ContinuationIDs))
		if same < len(c.ContinuationIDs)*3/4 {
			t.Errorf("%d prompt tokens: %d of %d next tokens agree with the reference, want at least three quarters", len(c.PromptIDs), same, len(c.ContinuationIDs))
		}
	}
}
