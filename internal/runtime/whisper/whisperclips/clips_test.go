package whisperclips

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The normaliser is G-S14f3's (docs/measurements/s14-whisper/s14f_grade.py): its outputs here are that script's on the same inputs.
func TestNorm_matchesTheGrader(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{" Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.", "mister quilter is the apostle of the middle classes and we are glad to welcome his gospel"},
		{"MISTER QUILTER'S MANNER", "mister quilter's manner"},
		{" Mrs. Dr. Up-Guards, 1890!", "missus doctor up guards 1890"},
		{" Dr Who", "dr who"}, // no full stop: not a title
		{"  ", ""},
	} {
		if got := strings.Join(norm(c.in), " "); got != c.want {
			t.Errorf("norm(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestWER_isCorpusLevel(t *testing.T) {
	refs := map[string]string{"a": "one two three four", "b": "five six"}
	arm := map[string]Clip{"a": {Text: "one two tree four five"}, "b": {Text: "six"}}
	// a: one substitution and one insertion; b: one deletion. 3 edits over 6 reference words.
	if got := wer(refs, arm, []string{"a", "b"}); math.Abs(got-50) > 1e-9 {
		t.Fatalf("WER %.4f, want 50", got)
	}
}

func clips(n int, text func(i int) string) map[string]Clip {
	m := map[string]Clip{}
	for i := range n {
		m[fmt.Sprintf("c%02d", i)] = Clip{Text: text(i), Lang: "<|en|>", IDs: []int{i, 50257}}
	}
	return m
}

// The bars are G-S14f3's: byte-equal on at least 70 of 73 (scaled to the clip count) and |WER difference| <= 0.30 points.
func TestCompare_bars(t *testing.T) {
	refs := map[string]string{}
	for i := range 73 {
		refs[fmt.Sprintf("c%02d", i)] = strings.Repeat("word ", 20) + fmt.Sprint(i)
	}
	ref := clips(73, func(i int) string { return refs[fmt.Sprintf("c%02d", i)] })
	same := Compare(refs, ref, ref)
	if !same.Pass() || same.TextEqual != 73 || same.IDsEqual != 73 || same.IDsKept != 73 || same.N != 73 {
		t.Fatalf("an arm against itself: %s", same)
	}
	// a reference without ids (an arm that kept only texts) compares no ids and says so
	noIDs := clips(73, func(i int) string { return refs[fmt.Sprintf("c%02d", i)] })
	for id, c := range noIDs {
		c.IDs = nil
		noIDs[id] = c
	}
	if g := Compare(refs, noIDs, ref); !g.Pass() || g.IDsKept != 0 || !strings.Contains(g.String(), "ids equal 0/0") {
		t.Fatalf("a reference without ids: %s", g)
	}
	// three clips differ in punctuation only: byte-unequal, WER unchanged; 70 of 73 is the bar, so it passes
	three := clips(73, func(i int) string {
		s := refs[fmt.Sprintf("c%02d", i)]
		if i < 3 {
			s += "."
		}
		return s
	})
	if g := Compare(refs, ref, three); !g.Pass() || g.TextEqual != 70 || len(g.Diffs) != 3 {
		t.Fatalf("three unequal clips: %s", g)
	}
	// a fourth is one clip too many
	four := clips(73, func(i int) string {
		s := refs[fmt.Sprintf("c%02d", i)]
		if i < 4 {
			s += "."
		}
		return s
	})
	if g := Compare(refs, ref, four); g.Pass() {
		t.Fatalf("four unequal clips passed: %s", g)
	}
	// one clip losing 4 of its 21 words: 4 edits over 1,533 words is 0.26 points (passes); losing 5 is 0.33 (fails), with every other clip equal
	for _, c := range []struct {
		drop int
		pass bool
	}{{4, true}, {5, false}} {
		got := clips(73, func(i int) string {
			s := refs[fmt.Sprintf("c%02d", i)]
			if i == 0 {
				s = strings.Join(strings.Fields(s)[c.drop:], " ")
			}
			return s
		})
		if g := Compare(refs, ref, got); g.Pass() != c.pass {
			t.Errorf("dropping %d words: %s, want pass %v", c.drop, g, c.pass)
		}
	}
	// a clip the arm did not transcribe fails, whatever the rest
	short := clips(73, func(i int) string { return refs[fmt.Sprintf("c%02d", i)] })
	delete(short, "c00")
	if g := Compare(refs, ref, short); g.Pass() {
		t.Fatalf("a missing clip passed: %s", g)
	}
}

// Every committed golden is a whole reference arm: the 73 clips, each with a language and (where the arm kept them) ids that end on the stop token.
func TestGoldens_areWhole(t *testing.T) {
	paths, _ := filepath.Glob("testdata/*.json")
	if len(paths) == 0 {
		t.Fatal("no goldens under testdata")
	}
	for _, p := range paths {
		g, err := Load(p)
		if err != nil {
			t.Fatal(err)
		}
		if len(g) != 73 {
			t.Errorf("%s: %d clips, want 73", p, len(g))
		}
		for id, c := range g {
			if c.Text == "" || c.Lang == "" {
				t.Errorf("%s %s: empty text or language", p, id)
			}
			if len(c.IDs) > 0 && c.IDs[len(c.IDs)-1] != 50257 {
				t.Errorf("%s %s: ids end on %d, not the stop token", p, id, c.IDs[len(c.IDs)-1])
			}
		}
	}
	if _, err := os.Stat(filepath.Join("testdata", "whisper-large-v3-turbo.json")); err != nil {
		t.Error(err)
	}
}
