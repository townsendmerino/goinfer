package vad

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"slices"
	"testing"
)

// The expected spans are what silero_ref.py's get_speech_timestamps (the project's, copied) returns on the same
// probabilities.
func TestSegments_matchesTheProject(t *testing.T) {
	var probs []float32
	for _, run := range []struct {
		p float32
		n int
	}{{0.1, 5}, {0.9, 20}, {0.2, 2}, {0.8, 10}, {0.1, 10}, {0.6, 3}, {0.1, 30}, {0.7, 12}} {
		for range run.n {
			probs = append(probs, run.p)
		}
	}
	n := len(probs)*frame - 100
	for _, c := range []struct {
		p    Params
		want []Span
	}{
		{Params{}, []Span{{2080, 19424}, {40480, 47004}}},
		{Params{MaxSpeechS: 0.5}, []Span{{2080, 9472}, {9472, 16864}, {40480, 47004}}},
	} {
		if got := Segments(probs, n, c.p); !slices.Equal(got, c.want) {
			t.Errorf("%+v: %v, want %v", c.p, got, c.want)
		}
	}
}

// TestLoad_weights checks the embedded weights parse and are silero_extract.py's output (the sha256 it prints).
func TestLoad_weights(t *testing.T) {
	m, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	h := sha256.New()
	for _, v := range [][]float32{m.enc[0].w, m.enc[0].b, m.enc[1].w, m.enc[1].b, m.enc[2].w, m.enc[2].b, m.enc[3].w, m.enc[3].b, m.wih, m.whh, m.bih, m.bhh, m.decW, {m.decB}} {
		for _, f := range v {
			b := [4]byte{}
			u := math.Float32bits(f)
			b[0], b[1], b[2], b[3] = byte(u), byte(u>>8), byte(u>>16), byte(u>>24)
			h.Write(b[:])
		}
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != "2143bae702ab1fd89536e8d7bdd94283d35e3f1f97f98c860701e4275924ad7e" {
		t.Errorf("weights sha256 %s", got)
	}
}

// TestProbs_silenceIsNotSpeech is a seconds-tier check that needs no asset: digital silence scores far under the
// threshold on every frame, and a frame count is the samples over 512, rounded up.
func TestProbs_silenceIsNotSpeech(t *testing.T) {
	m, err := Load()
	if err != nil {
		t.Fatal(err)
	}
	p := m.Probs(make([]float32, 3*SampleRate+1))
	if len(p) != 3*SampleRate/frame+1 {
		t.Fatalf("%d frames", len(p))
	}
	for i, v := range p {
		if v > 0.1 {
			t.Errorf("frame %d of silence: %v", i, v)
		}
	}
}

// The VAD's cost on a clip, spans included; what the clip holds does not change it.
func BenchmarkVAD(b *testing.B) {
	m, err := Load()
	if err != nil {
		b.Fatal(err)
	}
	for _, min := range []int{1, 30} {
		x := make([]float32, min*60*16000)
		for i := range x {
			x[i] = float32(i%160)/800 - 0.1
		}
		b.Run(fmt.Sprintf("%dmin", min), func(b *testing.B) {
			for b.Loop() {
				Segments(m.Probs(x), len(x), Defaults)
			}
		})
	}
}
