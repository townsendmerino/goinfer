package whisper

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"sync"
	"testing"

	"github.com/townsendmerino/goinfer/internal/audio"
)

// TestEncoders_concurrentForwardsMatchAlone runs the whole Whisper and Qwen3-ASR encoders, from their tiny checkpoints, for several requests at once and holds
// each output to the bits of the same features run alone.
func TestEncoders_concurrentForwardsMatchAlone(t *testing.T) {
	const calls, rounds = 6, 3
	w, err := audio.LoadWhisperEncoder(tinyDir())
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	q, err := audio.LoadQwenASREncoder(filepath.Join(tinyDir(), "..", "qwen3asr-tiny"))
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	T := 4 * q.Cfg.NWindow
	r := rand.New(rand.NewPCG(51, 6))
	for _, enc := range []struct {
		name    string
		feats   int
		forward func([]float32) ([]float32, error)
	}{
		{"Whisper", w.Cfg.MelBins * audio.WhisperFrames, w.Forward},
		{"Qwen3-ASR", q.Cfg.MelBins * T, func(f []float32) ([]float32, error) {
			h, _, err := q.Forward(f, T, T)
			return h, err
		}},
	} {
		in, want := make([][]float32, calls), make([][]float32, calls)
		for c := range calls {
			in[c] = make([]float32, enc.feats)
			for i := range in[c] {
				in[c][i] = r.Float32()*2 - 1
			}
			if want[c], err = enc.forward(in[c]); err != nil {
				t.Fatal(err)
			}
		}
		var wg sync.WaitGroup
		for c := range calls {
			wg.Go(func() {
				for range rounds {
					got, err := enc.forward(in[c])
					if err != nil {
						t.Error(err)
						return
					}
					for i, v := range got {
						if math.Float32bits(v) != math.Float32bits(want[c][i]) {
							t.Errorf("%s, request %d: value %d: %v beside the others, %v alone", enc.name, c, i, v, want[c][i])
							return
						}
					}
				}
			})
		}
		wg.Wait()
	}
}
