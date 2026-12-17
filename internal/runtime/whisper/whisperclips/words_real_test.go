//go:build realckpt

package whisperclips

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

// wordsRef is words_ref.py's output: per clip, the pipeline's words as [text, start, end].
type wordsRef struct {
	Clips map[string]struct {
		Words [][3]any `json:"words"`
	} `json:"clips"`
}

// wordsGrade is one case's comparison: whether the word texts are identical and, when they are, each boundary's difference.
type wordsGrade struct {
	identical bool
	diffs     []float64 // |start - ref| and |end - ref| of every word
	first     string    // the first differing word, when not identical
}

func gradeWords(got []whisper.Word, ref [][3]any) wordsGrade {
	n := min(len(got), len(ref))
	for i := range n {
		if got[i].Text != ref[i][0].(string) {
			return wordsGrade{first: fmt.Sprintf("word %d: goinfer %q, transformers %q", i, got[i].Text, ref[i][0])}
		}
	}
	if len(got) != len(ref) {
		return wordsGrade{first: fmt.Sprintf("%d words, transformers %d", len(got), len(ref))}
	}
	g := wordsGrade{identical: true}
	for i, w := range got {
		g.diffs = append(g.diffs, math.Abs(w.Start-ref[i][1].(float64)), math.Abs(w.End-ref[i][2].(float64)))
	}
	return g
}

// TestWhisperSmall_words is G-C1w and G-C1w-long (docs/measurements/is-c1-whisper-words-2026-12/REGISTRATION.md):
// whisper-small's word timestamps on the CPU against transformers' pipeline(return_timestamps="word") on the 73 LibriSpeech
// clips (PASS: words identical on at least 70, and at least 95% of boundaries within 0.02 s on those) and on a composite of
// the clips over 60 s (words identical, 95% within 0.02 s). About a minute a clip on a laptop CPU.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./internal/runtime/whisper/whisperclips/ -run TestWhisperSmall_words -v -timeout 120m
func TestWhisperSmall_words(t *testing.T) {
	testgate.RequireHeavy(t)
	raw, err := os.ReadFile("testdata/words/whisper-small.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref wordsRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	dir := asset(t, "GOINFER_WHISPER_SMALL")
	data := asset(t, "GOINFER_WHISPER_CLIPS")
	refs, err := Refs(data)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := whisper.LoadTranscriber(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	ids := slices.Sorted(maps.Keys(refs))
	var composite []float32
	read := func(id string) []float32 {
		wav, err := os.ReadFile(filepath.Join(data, id+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		x, err := multimodal.DecodeWAVAnyRate(wav)
		if err != nil {
			t.Fatalf("%s: %v", id, err)
		}
		return x
	}
	for _, id := range ids {
		composite = append(composite, read(id)...)
		if len(composite) >= 60*whisper.SampleRate {
			break
		}
	}
	words := func(x []float32) []whisper.Word {
		r, err := tr.TranscribeWith(x, whisper.TranscribeOptions{Task: "transcribe", Words: true})
		if err != nil {
			t.Fatal(err)
		}
		var w []whisper.Word
		for _, s := range r.Segments {
			w = append(w, s.Words...)
		}
		return w
	}
	within := func(d []float64) (in, exact int, worst float64) {
		for _, v := range d {
			if v <= 0.02+1e-9 {
				in++
			}
			if v <= 0.005 {
				exact++
			}
			worst = max(worst, v)
		}
		return in, exact, worst
	}
	t0 := time.Now()
	identical := 0
	var diffs []float64
	for i, id := range ids {
		g := gradeWords(words(read(id)), ref.Clips[id].Words)
		if g.identical {
			identical++
			diffs = append(diffs, g.diffs...)
		} else {
			t.Logf("%s: words differ: %s", id, g.first)
		}
		fmt.Fprintf(os.Stderr, "[words %4.0fs] %d/%d %s identical=%v\n", time.Since(t0).Seconds(), i+1, len(ids), id, g.identical)
	}
	in, exact, worst := within(diffs)
	frac := float64(in) / float64(max(1, len(diffs)))
	verdict := "PASS"
	switch {
	case identical < 66 || frac < 0.90:
		verdict = "FAIL"
	case identical < 70 || frac < 0.95:
		verdict = "AMBIGUOUS"
	}
	t.Logf("G-C1w: words identical %d/%d (bar >= 70); boundaries within 0.02 s %d/%d = %.4f (bar >= 0.95); exactly equal %d (%.4f); worst %.3f s: %s",
		identical, len(ids), in, len(diffs), frac, exact, float64(exact)/float64(max(1, len(diffs))), worst, verdict)
	if verdict != "PASS" {
		t.Errorf("G-C1w: %s", verdict)
	}
	g := gradeWords(words(composite), ref.Clips["composite"].Words)
	in, exact, worst = within(g.diffs)
	frac = float64(in) / float64(max(1, len(g.diffs)))
	verdict = "PASS"
	switch {
	case !g.identical || frac < 0.90:
		verdict = "FAIL"
	case frac < 0.95:
		verdict = "AMBIGUOUS"
	}
	t.Logf("G-C1w-long (%.1f s): words identical %v %s; boundaries within 0.02 s %d/%d = %.4f; exactly equal %d; worst %.3f s: %s",
		float64(len(composite))/whisper.SampleRate, g.identical, g.first, in, len(g.diffs), frac, exact, worst, verdict)
	if verdict != "PASS" {
		t.Errorf("G-C1w-long: %s", verdict)
	}
}
