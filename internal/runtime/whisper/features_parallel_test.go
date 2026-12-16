package whisper

import (
	"math/rand"
	"runtime"
	"slices"
	"testing"
)

// TestLogMel_sameOnOneWorker: the frames come out the same bits whichever worker computes them.
func TestLogMel_sameOnOneWorker(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	rng := rand.New(rand.NewSource(1))
	x := make([]float64, nfft+hop*37+11)
	for i := range x {
		x[i] = rng.NormFloat64() / 4
	}
	got, frames := logMel(x, 80)
	if frames != 38 {
		t.Fatalf("%d frames, want 38", frames)
	}
	want := make([]float32, 80*frames)
	logMelFrames(x, hann(), melBank(80), 80, frames, 0, frames, want)
	if !slices.Equal(got, want) {
		t.Error("the frames differ from one worker's")
	}
}
