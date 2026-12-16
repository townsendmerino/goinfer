package whisper

import (
	"encoding/json"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// promptGolden is transformers' generate with prompt_ids on the tiny Whisper (docs/measurements/s14-whisper/prompt_ref.py).
type promptGolden struct {
	Cases map[string]struct {
		Samples int
		A, B    int
		Results map[string]struct {
			Prompt    []int
			Condition bool
			Segments  []struct {
				Start, End float64
				Tokens     []int
			}
		}
	}
}

// promptDiffs runs every case and names those whose segments are not transformers'.
func promptDiffs(t *testing.T, tr *Transcriber) (diffs []string) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(tsDir(), "prompt_golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g promptGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	for _, cname := range slices.Sorted(maps.Keys(g.Cases)) {
		c := g.Cases[cname]
		x := tsClip(c.Samples, c.A, c.B)
		for _, rname := range slices.Sorted(maps.Keys(c.Results)) {
			want := c.Results[rname]
			r, err := tr.TranscribeWith(x, TranscribeOptions{Prompt: want.Prompt, ConditionOnPrev: want.Condition})
			if err != nil {
				t.Fatalf("%s/%s: %v", cname, rname, err)
			}
			same := len(r.Segments) == len(want.Segments)
			for i := 0; same && i < len(r.Segments); i++ {
				a, w := r.Segments[i], want.Segments[i]
				same = math.Abs(a.Start-w.Start) < 1e-9 && math.Abs(a.End-w.End) < 1e-9 && slices.Equal(a.Tokens, w.Tokens)
			}
			if !same {
				diffs = append(diffs, cname+"/"+rname)
			}
		}
	}
	return diffs
}

// TestPrompt_matchesTransformers: a short prompt, one without conditioning on earlier windows, and one over the length a window takes. The defects show the
// cases see the cut and <|startofprev|>.
func TestPrompt_matchesTransformers(t *testing.T) {
	tr, _ := tinyTS(t)
	defer func() { tr.Dec.condDefect = condNone }()
	if d := promptDiffs(t, tr); len(d) != 0 {
		t.Errorf("differs from transformers in: %v", d)
	}
	for name, defect := range map[string]int{"prompt uncut": condNoCut, "no startofprev": condNoStartOfPrev} {
		tr.Dec.condDefect = defect
		if len(promptDiffs(t, tr)) == 0 {
			t.Errorf("defect %q left every result equal to transformers'", name)
		}
	}
}

// TestPrompt_needsStartOfPrev: a checkpoint that names no <|startofprev|> refuses a prompt rather than dropping it.
func TestPrompt_needsStartOfPrev(t *testing.T) {
	tr, _ := tinyTS(t)
	tr.Gen.PrevSOT, tr.Gen.Suppress = nil, nil
	if _, err := tr.TranscribeWith(tsClip(16000, 5, 2), TranscribeOptions{Prompt: []int{300}}); err == nil {
		t.Error("no error")
	}
}
