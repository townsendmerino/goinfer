//go:build cuda

package towers

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestG4ATower_realTowers is the Metal tower's G-S5d bar on CUDA: Gemma 4 E2B's and E4B's audio towers
// (~/models/gemma-4-E2B-unq, gemma-4-E4B-unq; never the archive) with their conformer blocks on CUDA, the subsampler before
// and FinishBlocks after on the host, against the CPU Forward: every soft token at cosine >= 0.9999 (0.999-0.9999 parked), on
// the three EmbeddingGemma 2 clips and the LibriSpeech clip. A checkpoint that is absent is skipped by name. Times are
// exploratory. Heavy: GOINFER_HEAVY_TESTS=1.
func TestG4ATower_realTowers(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") != "1" {
		t.Skip("heavy: set GOINFER_HEAVY_TESTS=1")
	}
	home, _ := os.UserHomeDir()
	ran := 0
	for _, m := range []string{"gemma-4-E2B-unq", "gemma-4-E4B-unq"} {
		dir := filepath.Join(home, "models", m)
		if strings.HasPrefix(dir, "/Volumes/") || strings.HasPrefix(dir, "/srv/models") {
			t.Fatalf("%s is the archive", dir)
		}
		enc, err := audio.LoadGemma4AudioEncoder(dir)
		if err != nil {
			t.Logf("%s: no audio tower: %v", m, err)
			continue
		}
		a, err := NewG4ATower(enc, testPTX())
		if err != nil {
			t.Fatalf("%s: %v", m, err)
		}
		fmt.Fprintf(os.Stderr, "[IS-B5] %s: tower weights on the device %d bytes\n", m, a.WeightBytes())
		for _, clip := range []string{"embeddinggemma2-audio/short.wav", "embeddinggemma2-audio/mid.wav", "embeddinggemma2-audio/long.wav", "speech/librispeech-1272-128104-0000.wav"} {
			raw, err := os.ReadFile(filepath.Join("../../../../testdata", clip))
			if err != nil {
				t.Fatal(err)
			}
			samples, err := multimodal.DecodeWAV(raw)
			if err != nil {
				t.Fatal(err)
			}
			mel, T, err := audio.Gemma4Features(samples)
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			want, err := enc.Forward(mel, T)
			tc := time.Since(t0)
			if err != nil {
				t.Fatal(err)
			}
			t0 = time.Now()
			h, n, err := enc.Subsample(mel, T)
			if err != nil {
				t.Fatal(err)
			}
			hb, err := a.Blocks(h, n)
			if err != nil {
				t.Fatal(err)
			}
			got, err := enc.FinishBlocks(hb, n)
			tg := time.Since(t0)
			if err != nil {
				t.Fatal(err)
			}
			w := g4Worst(got, want, enc.TextHiddenSize)
			fmt.Fprintf(os.Stderr, "[IS-B5] %s %-42s %3d soft tokens: worst cosine %.9f; tower CUDA %s, CPU %s (exploratory)\n", m, clip, n, w,
				tg.Round(time.Millisecond), tc.Round(time.Millisecond))
			switch {
			case w < 0.999:
				t.Errorf("%s %s: worst cosine %.9f under 0.999 (FAIL)", m, clip, w)
			case w < 0.9999:
				t.Errorf("%s %s: worst cosine %.9f in 0.999-0.9999 (ambiguous, parked)", m, clip, w)
			}
			ran++
		}
		if err := a.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if ran == 0 {
		t.Skip("neither checkpoint has an audio tower here")
	}
}
