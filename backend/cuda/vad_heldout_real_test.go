//go:build cuda && realckpt

package cuda

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/vad"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

var (
	heldoutModel    = flag.String("vadheldout.model", "", "TestVAD_heldoutArms: the Whisper checkpoint directory")
	heldoutManifest = flag.String("vadheldout.manifest", "", "TestVAD_heldoutArms: the inputs, one JSON object a line (build_sets.py)")
	heldoutOut      = flag.String("vadheldout.out", "", "TestVAD_heldoutArms: the transcripts, one JSON object a line")
)

// heldoutItem is one input: one clip, then GapS seconds of zeros or of white noise at amplitude Amp, then the second clip if
// there is one.
type heldoutItem struct {
	Name string   `json:"name"`
	Wavs []string `json:"wavs"`
	GapS int      `json:"gap_s"`
	Amp  float32  `json:"amp"`
	Seed uint32   `json:"seed"`
}

type heldoutSeg struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

// heldoutRow is one arm's transcript of one input.
type heldoutRow struct {
	Name     string       `json:"name"`
	Arm      string       `json:"arm"`
	Text     string       `json:"text"`
	Segments []heldoutSeg `json:"segments"`
	Spans    []vad.Span   `json:"spans,omitempty"`
}

// samples builds it's audio. The noise is uniform in [-Amp, Amp] from the LCG x = x*1664525 + 1013904223.
func (it heldoutItem) samples(t *testing.T) []float32 {
	var out []float32
	for i, p := range it.Wavs {
		if i == 1 {
			out = append(out, it.gap()...)
		}
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		x, err := multimodal.DecodeWAVAnyRate(b)
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		out = append(out, x...)
	}
	if len(it.Wavs) == 1 {
		out = append(out, it.gap()...)
	}
	return out
}

func (it heldoutItem) gap() []float32 {
	g := make([]float32, it.GapS*whisper.SampleRate)
	x := it.Seed
	for i := range g {
		x = x*1664525 + 1013904223
		g[i] = (float32(x>>8)/float32(1<<24)*2 - 1) * it.Amp
	}
	return g
}

// TestVAD_heldoutArms runs the two arms of docs/measurements/is-c1-vad-heldout-2026-12/REGISTRATION.md over a manifest's
// inputs, with Whisper's encoder and decoder both on the device, and writes every transcript for grade.py there. It grades
// nothing. A device that declines fails the test: no input is ever transcribed on the CPU. run.sh there is the caller.
func TestVAD_heldoutArms(t *testing.T) {
	testgate.RequireHeavy(t)
	if *heldoutModel == "" || *heldoutManifest == "" || *heldoutOut == "" {
		t.Skipf("%s -vadheldout.model, .manifest and .out are needed: nothing was run (a skip, not a pass)", testgate.SkipAsset)
	}
	tr, err := whisper.LoadTranscriber(*heldoutModel)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	enc, err := multimodal.UseWhisperDevice("cuda", tr.Enc)
	if err != nil {
		t.Fatalf("DEVICE DECLINED, encoder: %v", err)
	}
	defer enc.Close()
	if ok, err := tr.Dec.UseDevice("cuda"); !ok || err != nil {
		t.Fatalf("DEVICE DECLINED, decoder (registered %v): %v", ok, err)
	}
	encOn := "cuda"
	if p, ok := enc.(interface{ Placement() string }); ok {
		encOn = p.Placement()
	}
	t.Logf("%s: encoder on cuda (%s), decoder on cuda (%s)", filepath.Base(*heldoutModel), encOn, tr.Dec.DevicePlacement())

	m, err := vad.Load()
	if err != nil {
		t.Fatal(err)
	}
	in, err := os.Open(*heldoutManifest)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(*heldoutOut)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	rows := json.NewEncoder(out)
	one := func(v float64) *float64 { return &v }
	n, audio, t0 := 0, 0.0, time.Now()
	sc := bufio.NewScanner(in)
	for sc.Scan() {
		var it heldoutItem
		if err := json.Unmarshal(sc.Bytes(), &it); err != nil {
			t.Fatal(err)
		}
		x := it.samples(t)
		for _, arm := range []string{"off", "on"} {
			o := whisper.TranscribeOptions{Task: "transcribe", ConditionOnPrev: true, SkipSilence: true, Temperatures: []float64{0, 0.2, 0.4, 0.6, 0.8, 1.0},
				CompressionRatioThreshold: one(2.4), LogprobThreshold: one(-1), NoSpeechThreshold: one(0.6)}
			row := heldoutRow{Name: it.Name, Arm: arm, Segments: []heldoutSeg{}}
			if arm == "on" {
				o.Speech, o.SpeechGap = []whisper.Span{}, whisper.SampleRate
				row.Spans = vad.Segments(m.Probs(x), len(x), vad.Params{SpeechPadMs: 300})
				for _, s := range row.Spans {
					o.Speech = append(o.Speech, whisper.Span{Start: s.Start, End: s.End})
				}
			}
			r, err := tr.TranscribeWith(x, o)
			if err != nil {
				t.Fatalf("%s, %s: %v", it.Name, arm, err)
			}
			row.Text = strings.TrimSpace(tr.Text(r.Tokens))
			for _, s := range r.Segments {
				row.Segments = append(row.Segments, heldoutSeg{s.Start, s.End, strings.TrimSpace(tr.Text(s.Tokens))})
			}
			if err := rows.Encode(row); err != nil {
				t.Fatal(err)
			}
		}
		n, audio = n+1, audio+float64(len(x))/whisper.SampleRate
		if n%20 == 0 {
			fmt.Fprintf(os.Stderr, "[%6.0fs] %d inputs, %.0f s of audio, both arms\n", time.Since(t0).Seconds(), n, audio)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	t.Logf("%d inputs, %.0f s of audio, both arms, in %.0f s", n, audio, time.Since(t0).Seconds())
}
