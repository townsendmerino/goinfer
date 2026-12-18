//go:build realckpt

package vad_test

import (
	"encoding/json"
	"flag"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/vad"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

var (
	defaultOut = flag.String("vaddefault.out", "", "file TestVAD_defaultArms writes both arms' transcripts to (JSON)")
	defaultPad = flag.Int("vaddefault.pad", 0, "the VAD arm's padding on each side of a span, ms (0: Silero's default)")
	defaultGap = flag.Int("vaddefault.gap", 0, "the VAD arm's silence between two spans, ms")
)

// defaultSeg is one segment of an arm's transcript.
type defaultSeg struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

// defaultClip is one input transcribed by one arm: the route's text (the result's tokens, trimmed) and its segments.
type defaultClip struct {
	Text     string       `json:"text"`
	Segments []defaultSeg `json:"segments"`
	Spans    []vad.Span   `json:"spans,omitempty"` // the VAD's, in samples
}

// quietClip is one input of the quiet set: its samples and its reference text (its LibriSpeech transcripts, joined).
type quietClip struct {
	name    string
	ref     string
	samples []float32
}

// quietSet builds the quiet set of docs/measurements/is-c1-vad-default-2026-12/REGISTRATION.md: cell k = rep*12 + len*4 +
// fill over gaps {30, 60, 120} s and fills {zeros, noise 0.003, 0.01, 0.03}; rep 0 is clip ids[2k], the gap, ids[2k+1],
// rep 1 is ids[2k] then the gap. Noise is uniform in [-a, a] from the LCG x = x*1664525 + 1013904223 seeded 1000+k.
func quietSet(ids []string, refs map[string]string, read func(string) []float32) []quietClip {
	var out []quietClip
	gaps := []int{30, 60, 120}
	fills := []float32{0, 0.003, 0.01, 0.03}
	for rep := range 2 {
		for li, g := range gaps {
			for fi, a := range fills {
				k := rep*12 + li*4 + fi
				gap := make([]float32, g*whisper.SampleRate)
				x := uint32(1000 + k)
				for i := range gap {
					x = x*1664525 + 1013904223
					gap[i] = (float32(x>>8)/float32(1<<24)*2 - 1) * a
				}
				first, second := ids[(2*k)%len(ids)], ids[(2*k+1)%len(ids)]
				fill := "zeros"
				if a > 0 {
					fill = fmt.Sprintf("noise%g", a)
				}
				c := quietClip{name: fmt.Sprintf("q%02d-%s-%ds-%s", k, first, g, fill), ref: refs[first], samples: slices.Concat(read(first), gap)}
				if rep == 0 {
					c.name = fmt.Sprintf("q%02d-%s+%s-%ds-%s", k, first, second, g, fill)
					c.ref += " " + refs[second]
					c.samples = append(c.samples, read(second)...)
				}
				out = append(out, c)
			}
		}
	}
	return out
}

// TestVAD_defaultArms runs the two arms of docs/measurements/is-c1-vad-default-2026-12/REGISTRATION.md (the serve route's
// policy with the language detected, VAD off and VAD on at its defaults) over the 73 clips and the quiet set, and writes
// every transcript to -vaddefault.out for grade.py there. It grades nothing itself. -vaddefault.pad and -vaddefault.gap
// change the VAD arm (docs/measurements/is-c1-vad-pad-2026-12/REGISTRATION.md).
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./internal/runtime/vad/ -run TestVAD_defaultArms -v -timeout 300m -args -vaddefault.out=<file>
func TestVAD_defaultArms(t *testing.T) {
	testgate.RequireHeavy(t)
	tr, err := whisper.LoadTranscriber(asset(t, "GOINFER_WHISPER_SMALL"))
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	data := asset(t, "GOINFER_WHISPER_CLIPS")
	raw, err := os.ReadFile(filepath.Join(data, "refs.json"))
	if err != nil {
		t.Fatal(err)
	}
	var refs map[string]string
	if err := json.Unmarshal(raw, &refs); err != nil {
		t.Fatal(err)
	}
	read := func(id string) []float32 {
		b, err := os.ReadFile(filepath.Join(data, id+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		x, err := multimodal.DecodeWAVAnyRate(b)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	m, err := vad.Load()
	if err != nil {
		t.Fatal(err)
	}
	ids := slices.Sorted(maps.Keys(refs))
	if len(ids) != 73 {
		t.Fatalf("%d clips in refs.json, want 73", len(ids))
	}
	one := func(v float64) *float64 { return &v }
	run := func(samples []float32, on bool) defaultClip {
		o := whisper.TranscribeOptions{Task: "transcribe", ConditionOnPrev: true, SkipSilence: true, Temperatures: []float64{0, 0.2, 0.4, 0.6, 0.8, 1.0},
			CompressionRatioThreshold: one(2.4), LogprobThreshold: one(-1), NoSpeechThreshold: one(0.6)}
		var spans []vad.Span
		if on {
			o.Speech, o.SpeechGap = []whisper.Span{}, *defaultGap*whisper.SampleRate/1000
			spans = vad.Segments(m.Probs(samples), len(samples), vad.Params{SpeechPadMs: *defaultPad})
			for _, s := range spans {
				o.Speech = append(o.Speech, whisper.Span{Start: s.Start, End: s.End})
			}
		}
		r, err := tr.TranscribeWith(samples, o)
		if err != nil {
			t.Fatal(err)
		}
		c := defaultClip{Text: strings.TrimSpace(tr.Text(r.Tokens)), Segments: []defaultSeg{}, Spans: spans}
		for _, s := range r.Segments {
			c.Segments = append(c.Segments, defaultSeg{s.Start, s.End, strings.TrimSpace(tr.Text(s.Tokens))})
		}
		return c
	}
	out := map[string]any{"refs": refs}
	arms := map[string]map[string]defaultClip{}
	t0 := time.Now()
	for _, arm := range []string{"off", "on"} {
		arms["clean-"+arm] = map[string]defaultClip{}
		for i, id := range ids {
			arms["clean-"+arm][id] = run(read(id), arm == "on")
			fmt.Fprintf(os.Stderr, "[clean %s %4.0fs] %d/73 %s\n", arm, time.Since(t0).Seconds(), i+1, id)
		}
	}
	quiet := quietSet(ids, refs, read)
	qrefs := map[string]string{}
	for _, c := range quiet {
		qrefs[c.name] = c.ref
	}
	out["quiet_refs"] = qrefs
	for _, arm := range []string{"off", "on"} {
		arms["quiet-"+arm] = map[string]defaultClip{}
		for i, c := range quiet {
			arms["quiet-"+arm][c.name] = run(c.samples, arm == "on")
			fmt.Fprintf(os.Stderr, "[quiet %s %4.0fs] %d/%d %s: %q\n", arm, time.Since(t0).Seconds(), i+1, len(quiet), c.name, arms["quiet-"+arm][c.name].Text)
		}
	}
	out["arms"] = arms
	b, err := json.MarshalIndent(out, "", " ")
	if err != nil {
		t.Fatal(err)
	}
	path := *defaultOut
	if path == "" {
		path = filepath.Join(t.TempDir(), "arms.json")
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %s (%d clean clips, %d quiet clips, both arms) in %.0f s", path, len(ids), len(quiet), time.Since(t0).Seconds())
}
