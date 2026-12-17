// Package whisperclips is G-S14f3's 73-clip LibriSpeech gate for a Whisper checkpoint, shared by the CPU and the device tests:
// a committed reference arm (transformers' greedy transcription of every clip, testdata/<checkpoint>.json), the run of goinfer's
// Transcriber over the same WAVs, and the grade. Only tests import it.
//
// The bars, the normaliser and the WER are docs/measurements/s14-whisper/s14f_grade.py's; the goldens' provenance is
// docs/measurements/is-b3-whisper-2026-12/.
package whisperclips

import (
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/multimodal"
)

// Clip is one clip's transcription: the decoded text (special tokens skipped), the language token, and the generated ids with
// the stop token (empty in a golden whose arm did not keep them).
type Clip struct {
	Text string `json:"text"`
	Lang string `json:"lang"`
	IDs  []int  `json:"ids,omitempty"`
}

// Load reads a reference arm: {clip id: Clip}.
func Load(path string) (map[string]Clip, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m map[string]Clip
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}

// Refs reads the clip directory's refs.json: {clip id: the LibriSpeech transcript}.
func Refs(dir string) (map[string]string, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "refs.json"))
	if err != nil {
		return nil, err
	}
	var m map[string]string
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("%s/refs.json: %w", dir, err)
	}
	return m, nil
}

// Transcribe runs every clip of refs through tr from dir/<id>.wav, short-form greedy with the language detected, and writes a
// line a clip to progress (label first), so a test passing os.Stderr shows a long run's progress under go test -v as it happens.
func Transcribe(tr *whisper.Transcriber, dir string, refs map[string]string, label string, progress io.Writer) (map[string]Clip, error) {
	ids := slices.Sorted(maps.Keys(refs))
	out := make(map[string]Clip, len(ids))
	t0 := time.Now()
	for i, id := range ids {
		wav, err := os.ReadFile(filepath.Join(dir, id+".wav"))
		if err != nil {
			return out, err
		}
		samples, err := multimodal.DecodeWAVAnyRate(wav)
		if err != nil {
			return out, fmt.Errorf("%s: %w", id, err)
		}
		text, r, err := tr.Transcribe(samples, "", "transcribe")
		if err != nil {
			return out, fmt.Errorf("%s: %w", id, err)
		}
		out[id] = Clip{Text: text, Lang: r.Language, IDs: r.IDs}
		el := time.Since(t0)
		fmt.Fprintf(progress, "[%s %5.0fs, ~%.0fs left] %d/%d %s: %s %q\n", label, el.Seconds(),
			el.Seconds()/float64(i+1)*float64(len(ids)-i-1), i+1, len(ids), id, r.Language, text)
	}
	return out, nil
}

// Grade is one arm read against the reference arm.
type Grade struct {
	N          int     // clips in refs
	TextEqual  int     // texts byte-equal to the reference's
	IDsKept    int     // clips whose reference kept its generated ids
	IDsEqual   int     // of those, the clips whose generated ids equal the reference's
	LangDiffer int     // clips where the detected language differs
	WERRef     float64 // corpus WER of the reference arm, in percent
	WERGot     float64 // corpus WER of the arm under test, in percent
	Missing    []string
	Diffs      []string // each unequal clip with its first differing normalised word
}

// Pass is G-S14f3's rule: texts byte-equal on at least 70 of 73 clips (scaled to the clip count), |WER difference| <= 0.30
// points, and every clip transcribed.
func (g Grade) Pass() bool {
	return len(g.Missing) == 0 && float64(g.TextEqual) >= 70*float64(g.N)/73 && math.Abs(g.WERGot-g.WERRef) <= 0.30
}

func (g Grade) String() string {
	v := "FAIL"
	if g.Pass() {
		v = "PASS"
	}
	s := fmt.Sprintf("byte-equal texts %d/%d (bar >= %.1f), |WER diff| %.2f pts (transformers %.2f%%, goinfer %.2f%%; bar <= 0.30), ids equal %d/%d, language differs %d/%d: %s",
		g.TextEqual, g.N, 70*float64(g.N)/73, math.Abs(g.WERGot-g.WERRef), g.WERRef, g.WERGot, g.IDsEqual, g.IDsKept, g.LangDiffer, g.N, v)
	if len(g.Missing) > 0 {
		s += fmt.Sprintf("; not transcribed: %v", g.Missing)
	}
	for _, d := range g.Diffs {
		s += "\n    " + d
	}
	return s
}

// Compare grades got against ref over the clips of refs.
func Compare(refs map[string]string, ref, got map[string]Clip) Grade {
	ids := slices.Sorted(maps.Keys(refs))
	g := Grade{N: len(ids)}
	var present []string
	for _, id := range ids {
		r, ok1 := ref[id]
		o, ok2 := got[id]
		if !ok1 || !ok2 {
			g.Missing = append(g.Missing, id)
			continue
		}
		present = append(present, id)
		if r.Text == o.Text {
			g.TextEqual++
		} else {
			a, b := norm(r.Text), norm(o.Text)
			k := 0
			for k < min(len(a), len(b)) && a[k] == b[k] {
				k++
			}
			g.Diffs = append(g.Diffs, fmt.Sprintf("%s: first differing word %d: transformers %v goinfer %v", id, k, a[k:min(k+3, len(a))], b[k:min(k+3, len(b))]))
		}
		if len(r.IDs) > 0 {
			g.IDsKept++
			if slices.Equal(r.IDs, o.IDs) {
				g.IDsEqual++
			}
		}
		if r.Lang != o.Lang {
			g.LangDiffer++
		}
	}
	g.WERRef, g.WERGot = wer(refs, ref, present), wer(refs, got, present)
	return g
}

var (
	titleRe = regexp.MustCompile(`\b(mr|mrs|dr)\.`)
	otherRe = regexp.MustCompile(`[^a-z0-9' ]`)
	titles  = map[string]string{"mr.": "mister", "mrs.": "missus", "dr.": "doctor"}
)

// norm is the grader's normaliser: lower case, hyphens as spaces, Mr./Mrs./Dr. as LibriSpeech's words, everything but
// letters, digits and apostrophes dropped.
func norm(t string) []string {
	t = strings.ReplaceAll(strings.ToLower(t), "-", " ")
	t = titleRe.ReplaceAllStringFunc(t, func(m string) string { return titles[m] })
	return strings.Fields(otherRe.ReplaceAllString(t, " "))
}

func dist(a, b []string) int {
	d := make([]int, len(b)+1)
	for j := range d {
		d[j] = j
	}
	for i := 1; i <= len(a); i++ {
		prev := d[0]
		d[0] = i
		for j := 1; j <= len(b); j++ {
			cur := d[j]
			sub := prev
			if a[i-1] != b[j-1] {
				sub++
			}
			d[j] = min(d[j]+1, d[j-1]+1, sub)
			prev = cur
		}
	}
	return d[len(b)]
}

// wer is the corpus word error rate in percent: word edits summed over the clips, over the reference words.
func wer(refs map[string]string, arm map[string]Clip, ids []string) float64 {
	edits, words := 0, 0
	for _, id := range ids {
		r := norm(refs[id])
		edits += dist(r, norm(arm[id].Text))
		words += len(r)
	}
	if words == 0 {
		return 0
	}
	return 100 * float64(edits) / float64(words)
}
