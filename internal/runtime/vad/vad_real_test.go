package vad

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

// lcgNoise is silero_ref.py's lcg_noise: x = x*1664525 + 1013904223 mod 2^32, sample ((x>>8)/2^24*2 - 1)*amp in float32.
func lcgNoise(n int, amp float32) []float32 {
	out := make([]float32, n)
	x := uint32(12345)
	for i := range out {
		x = x*1664525 + 1013904223
		out[i] = (float32(x>>8)/float32(1<<24)*2 - 1) * amp
	}
	return out
}

// TestSilero_matchesONNX is G-C1v (docs/measurements/is-c1-silero-vad-2026-12/REGISTRATION.md): per-frame probabilities
// within 1e-4 of the official ONNX model's under onnxruntime, and identical speech segments, on the 73 LibriSpeech clips
// and a clip built here with silence and noise.
//
//	GOINFER_HEAVY_TESTS=1 go test ./internal/runtime/vad/ -run TestSilero_matchesONNX -v
func TestSilero_matchesONNX(t *testing.T) {
	testgate.RequireHeavy(t)
	dir, err := testassets.Lookup("GOINFER_WHISPER_CLIPS")
	if errors.Is(err, testassets.ErrRegistryUnreadable) {
		t.Fatal(err)
	}
	if err != nil {
		t.Skipf("%s asset GOINFER_WHISPER_CLIPS: %v: nothing was compared (a skip, not a pass)", testgate.SkipAsset, err)
	}
	raw, err := os.ReadFile("testdata/silero-ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Inputs map[string]struct {
			Samples  int       `json:"samples"`
			Probs    []float64 `json:"probs"`
			Segments [][2]int  `json:"segments"`
		} `json:"inputs"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	m, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	read := func(id string) []float32 {
		b, err := os.ReadFile(filepath.Join(dir, id+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		x, err := multimodal.DecodeWAVAnyRate(b)
		if err != nil {
			t.Fatalf("%s: %v", id, err)
		}
		return x
	}
	zeros := make([]float32, 2*SampleRate)
	built := slices.Concat(zeros, read("1272-128104-0000"), lcgNoise(3*SampleRate, 0.01), read("1272-128104-0001"), zeros)
	worst, frames, nearThreshold, segsEqual := 0.0, 0, 0, 0
	for _, id := range slices.Sorted(func(yield func(string) bool) {
		for k := range ref.Inputs {
			if !yield(k) {
				return
			}
		}
	}) {
		r := ref.Inputs[id]
		x := built
		if id != "built" {
			x = read(id)
		}
		if len(x) != r.Samples {
			t.Fatalf("%s: %d samples, reference %d", id, len(x), r.Samples)
		}
		p := m.Probs(x)
		if len(p) != len(r.Probs) {
			t.Fatalf("%s: %d frames, reference %d", id, len(p), len(r.Probs))
		}
		w := 0.0
		for i, v := range p {
			d := math.Abs(float64(v) - r.Probs[i])
			w = max(w, d)
			if math.Abs(r.Probs[i]-0.5) <= 1e-4 || math.Abs(r.Probs[i]-0.35) <= 1e-4 {
				nearThreshold++
			}
		}
		frames += len(p)
		worst = max(worst, w)
		got := Segments(p, len(x), Params{})
		want := make([]Span, len(r.Segments))
		for i, s := range r.Segments {
			want[i] = Span{s[0], s[1]}
		}
		if slices.Equal(got, want) {
			segsEqual++
		} else {
			t.Errorf("%s: segments %v, reference %v", id, got, want)
		}
		if w > 1e-4 {
			t.Errorf("%s: max |p - p_onnx| %.3g over the 1e-4 bar", id, w)
		}
	}
	verdict := "PASS"
	if worst > 1e-4 || segsEqual != len(ref.Inputs) {
		verdict = "FAIL"
	}
	t.Logf("G-C1v: %d inputs, %d frames, max |p - p_onnx| %.3g (bar <= 1e-4), segments identical %d/%d, frames within 1e-4 of a threshold %d: %s",
		len(ref.Inputs), frames, worst, segsEqual, len(ref.Inputs), nearThreshold, verdict)
}
