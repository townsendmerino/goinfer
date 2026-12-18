//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestQwenASR_metalLayersMatchTheCPU holds Qwen3-ASR-0.6B's encoder (~/models/qwen3-asr-0.6b; never the archive) with its layer
// stack on Metal to the CPU encoder, at the Gemma 4 audio tower's bar: every audio token at cosine >= 0.9999 (0.999-0.9999
// parked), on the three EmbeddingGemma 2 clips, the LibriSpeech clip and the three spliced into one 16 s clip so the attention
// windows bind. Then the LibriSpeech clip's greedy transcription through the decoder is the same token for token with either
// encoder, and transcribes the clip. Times are exploratory. Heavy (testgate.RequireHeavy).
func TestQwenASR_metalLayersMatchTheCPU(t *testing.T) {
	testgate.RequireHeavy(t)
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, "models", "qwen3-asr-0.6b")
	enc, err := audio.LoadQwenASREncoder(dir)
	if err != nil {
		t.Skipf("no Qwen3-ASR checkpoint: %v", err)
	}
	defer enc.Close()
	wav := func(name string) []float32 {
		raw, err := os.ReadFile(filepath.Join("../../testdata", name))
		if err != nil {
			t.Fatal(err)
		}
		s, err := multimodal.DecodeWAV(raw)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	names := []string{"embeddinggemma2-audio/short.wav", "embeddinggemma2-audio/mid.wav", "embeddinggemma2-audio/long.wav", "speech/librispeech-1272-128104-0000.wav"}
	clips := map[string][]float32{}
	for _, n := range names {
		clips[n] = wav(n)
	}
	const spliced = "long + librispeech + mid, spliced"
	clips[spliced] = slices.Concat(clips[names[2]], clips[names[3]], clips[names[1]])
	names = append(names, spliced)
	type run struct {
		emb []float32
		n   int
		dt  time.Duration
	}
	forward := func(s []float32) run {
		f, err := audio.QwenASRFeatures(s)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		emb, n, err := enc.Forward(f.Data, f.T, f.Valid)
		if err != nil {
			t.Fatal(err)
		}
		return run{emb, n, time.Since(t0)}
	}
	cpu := map[string]run{}
	for _, n := range names {
		cpu[n] = forward(clips[n])
	}
	dev, err := multimodal.UseQwenASRDevice("metal", enc)
	if err != nil {
		t.Fatalf("the Metal layers: %v", err)
	}
	defer dev.Close()
	fmt.Fprintf(os.Stderr, "[IS-B5] qwen3-asr-0.6b: layer weights on the device %d bytes\n", dev.(interface{ WeightBytes() int64 }).WeightBytes())
	gpuRuns := map[string]run{}
	for _, n := range names {
		g, c := forward(clips[n]), cpu[n]
		gpuRuns[n] = g
		if g.n != c.n {
			t.Fatalf("%s: %d audio tokens on the device, %d on the CPU", n, g.n, c.n)
		}
		d := enc.Cfg.OutputDim
		worst := 1.0
		for r := range c.n {
			a, b := g.emb[r*d:(r+1)*d], c.emb[r*d:(r+1)*d]
			var dot, na, nb float64
			for i := range a {
				dot += float64(a[i]) * float64(b[i])
				na += float64(a[i]) * float64(a[i])
				nb += float64(b[i]) * float64(b[i])
			}
			worst = min(worst, dot/math.Sqrt(na*nb))
		}
		fmt.Fprintf(os.Stderr, "[IS-B5] qwen3-asr-0.6b %-42s %3d audio tokens: worst cosine %.9f; encoder with Metal layers %s, CPU %s (exploratory)\n",
			n, c.n, worst, g.dt.Round(time.Millisecond), c.dt.Round(time.Millisecond))
		switch {
		case worst < 0.999:
			t.Errorf("%s: worst cosine %.9f under 0.999 (FAIL)", n, worst)
		case worst < 0.9999:
			t.Errorf("%s: worst cosine %.9f in 0.999-0.9999 (parked)", n, worst)
		}
	}

	m, err := decoder.Load(dir, decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.ResidentForwardForTest() == nil {
		t.Fatal("the int4 decoder did not go resident on Metal: the transcriptions below would compare the CPU decoder")
	}
	tk, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	transcribe := func(r run) ([]int, string) {
		ids, pos, err := multimodal.QwenASRPrompt(tk, "", r.n, "")
		if err != nil {
			t.Fatal(err)
		}
		ch, g := m.GenerateAudio(context.Background(), ids, pos, r.n, func() ([]float32, error) { return r.emb, nil }, 64, decoder.SamplingParams{})
		var got []int
		for id := range ch {
			got = append(got, id)
		}
		if err := g.Err(); err != nil {
			t.Fatal(err)
		}
		text, _ := tk.Decode(got)
		return got, text
	}
	libri := names[3]
	ci, ct := transcribe(cpu[libri])
	gi, gt := transcribe(gpuRuns[libri])
	fmt.Fprintf(os.Stderr, "[IS-B5] qwen3-asr-0.6b transcription, CPU encoder  (%d tokens): %q\n", len(ci), ct)
	fmt.Fprintf(os.Stderr, "[IS-B5] qwen3-asr-0.6b transcription, Metal layers (%d tokens): %q\n", len(gi), gt)
	if !slices.Equal(gi, ci) {
		t.Errorf("the transcription with the Metal layers differs from the CPU encoder's")
	}
	if l := strings.ToLower(gt); !strings.Contains(l, "quilter") || !strings.Contains(l, "apostle") {
		t.Errorf("the transcription %q does not transcribe the clip", gt)
	}
}
