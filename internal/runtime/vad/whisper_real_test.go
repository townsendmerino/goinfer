//go:build realckpt

package vad_test

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/vad"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

func asset(t *testing.T, env string) string {
	t.Helper()
	p, err := testassets.Lookup(env)
	if errors.Is(err, testassets.ErrRegistryUnreadable) {
		t.Fatal(err)
	}
	if err != nil {
		t.Skipf("%s asset %s: %v: nothing was compared (a skip, not a pass)", testgate.SkipAsset, env, err)
	}
	return p
}

// TestVAD_whisperOnLongQuiet is IS-C1's evidence on what the VAD opt-in does to Whisper (not a gate:
// docs/measurements/is-c1-silero-vad-2026-12/REGISTRATION.md, "Not gated, shown"). Four clips: speech, 40 s of digital
// zeros, speech; the same with low white noise (amplitude 0.005); 60 s of louder noise (0.03) alone; speech then 60 s of
// that noise. Each is transcribed under the serve route's policy three ways: no silence guard, the energy guard serve runs
// today, and the guard after the VAD. It logs every segment with its times.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./internal/runtime/vad/ -run TestVAD_whisperOnLongQuiet -v -timeout 60m
func TestVAD_whisperOnLongQuiet(t *testing.T) {
	testgate.RequireHeavy(t)
	tr, err := whisper.LoadTranscriber(asset(t, "GOINFER_WHISPER_SMALL"))
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	data := asset(t, "GOINFER_WHISPER_CLIPS")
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
	a, b := read("1272-128104-0000"), read("1272-128104-0001")
	noise := make([]float32, 40*whisper.SampleRate)
	x := uint32(12345)
	for i := range noise {
		x = x*1664525 + 1013904223
		noise[i] = (float32(x>>8)/float32(1<<24)*2 - 1) * 0.005
	}
	one := func(v float64) *float64 { return &v }
	loud := make([]float32, 60*whisper.SampleRate)
	for i := range loud {
		x = x*1664525 + 1013904223
		loud[i] = (float32(x>>8)/float32(1<<24)*2 - 1) * 0.03
	}
	for _, c := range []struct {
		name string
		clip []float32
	}{
		{"zeros", slices.Concat(a, make([]float32, 40*whisper.SampleRate), b)},
		{"noise", slices.Concat(a, noise, b)},
		{"noise only (60 s, amplitude 0.03)", loud},
		{"speech then 60 s of noise (amplitude 0.03)", slices.Concat(a, loud)},
	} {
		clip := c.clip
		quietFrom, quietTo := float64(len(a))/whisper.SampleRate, float64(len(a)+40*whisper.SampleRate)/whisper.SampleRate
		switch {
		case strings.HasPrefix(c.name, "noise only"):
			quietFrom, quietTo = 0, 60
		case strings.HasPrefix(c.name, "speech then"):
			quietTo = quietFrom + 60
		}
		for _, arm := range []string{"no guard", "energy guard", "energy guard + VAD"} {
			o := whisper.TranscribeOptions{Task: "transcribe", Language: "en", ConditionOnPrev: true, Temperatures: []float64{0, 0.2, 0.4, 0.6, 0.8, 1.0},
				CompressionRatioThreshold: one(2.4), LogprobThreshold: one(-1), NoSpeechThreshold: one(0.6), SkipSilence: arm != "no guard"}
			if strings.HasSuffix(arm, "VAD") {
				o.Speech = []whisper.Span{}
				for _, s := range vad.Segments(m.Probs(clip), len(clip), vad.Params{}) {
					o.Speech = append(o.Speech, whisper.Span{Start: s.Start, End: s.End})
				}
			}
			t0 := time.Now()
			r, err := tr.TranscribeWith(clip, o)
			if err != nil {
				t.Fatal(err)
			}
			var segs []string
			for _, s := range r.Segments {
				segs = append(segs, fmt.Sprintf("[%.2f-%.2f] %s", s.Start, s.End, strings.TrimSpace(tr.Text(s.Tokens))))
			}
			t.Logf("%s, %s (%.0f s; quiet %.1f-%.1f s): %q", c.name, arm, time.Since(t0).Seconds(), quietFrom, quietTo, segs)
		}
	}
}
