package audio

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"
)

// TestWhisperLogMel_splitKeepsTheBits: the log-mel split over goroutines has the bits of the same frames computed in one pass, at frame counts below,
// at and not a multiple of the worker count.
func TestWhisperLogMel_splitKeepsTheBits(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for _, mels := range []int{80, 128} {
		for _, frames := range []int{1, 2, 7, 8, 301} {
			x := make([]float64, whisperNFFT+(frames-1)*whisperHop+13)
			for i := range x {
				x[i] = float64(float32(rng.Float64()*2 - 1))
			}
			want := make([]float32, mels*frames)
			whisperLogMelFrames(x, whisperHann(false), whisperMelBank(mels, false), mels, frames, 0, frames, whisperDefectNone, want)
			for _, procs := range []int{1, 3, 8} {
				runtime.GOMAXPROCS(procs)
				got, n := whisperLogMel(x, mels, whisperDefectNone)
				if n != frames || len(got) != len(want) {
					t.Fatalf("%d mels, %d frames, %d workers: got %d frames, %d values", mels, frames, procs, n, len(got))
				}
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						t.Fatalf("%d mels, %d frames, %d workers: mel %d frame %d is %v, one pass gives %v", mels, frames, procs, i/frames, i%frames, got[i], want[i])
					}
				}
			}
		}
	}
}
