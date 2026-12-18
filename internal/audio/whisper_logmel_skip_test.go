package audio

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"
)

// denseLogMel is whisperLogMel with nothing skipped: every frame transformed, every mel summed over all 201 bins.
func denseLogMel(x []float64, mels, defect int) ([]float32, int) {
	window, bank := whisperHann(false), whisperMelBank(mels, defect == whisperDefectHTK)
	frames := 1 + (len(x)-whisperNFFT)/whisperHop
	logmel := make([]float32, mels*frames)
	buf, out, tmp := make([]complex128, whisperNFFT), make([]complex128, whisperNFFT), make([]complex128, whisperNFFT)
	for f := range frames {
		for i := range buf {
			buf[i] = complex(x[f*whisperHop+i]*window[i], 0)
		}
		whisperFFT(buf, out, tmp)
		for m := range mels {
			var s float64
			for k := range whisperBins {
				h := math.Hypot(float64(float32(real(out[k]))), float64(float32(imag(out[k]))))
				s += bank[m*whisperBins+k] * (h * h)
			}
			logmel[m*frames+f] = float32(math.Log10(max(s, whisperMelFloor)))
		}
	}
	return logmel, frames
}

// TestWhisperLogMel_skipsKeepTheBits: whisperLogMel has denseLogMel's bits on sound, on silence, and on frames that hold a single nonzero sample at
// either end or in the middle, which only a check of the whole frame tells from silence; on one worker and on several.
func TestWhisperLogMel_skipsKeepTheBits(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	const frames = 137 // several blocks, the last one short
	n := whisperNFFT + (frames-1)*whisperHop + 13
	rng := rand.New(rand.NewPCG(1, 2))
	noise := func(from, to int) []float64 {
		x := make([]float64, n)
		for i := from; i < to; i++ {
			x[i] = float64(float32(rng.Float64()*2 - 1))
		}
		return x
	}
	one := func(at int) []float64 {
		x := make([]float64, n)
		x[at] = 1000 // loud enough that the window's taper at a frame's ends leaves it above the mel floor
		return x
	}
	negZero := make([]float64, n)
	for i := range negZero {
		negZero[i] = math.Copysign(0, -1)
	}
	const f = 20 * whisperHop
	for name, x := range map[string][]float64{
		"sound throughout": noise(0, n), "sound then silence": noise(0, n/4+37), "silence then sound": noise(n/2+5, n), "silence": make([]float64, n), "negative zeros": negZero,
		"one sample, frame 20's second": one(f + 1), "one sample, frame 20's last": one(f + whisperNFFT - 1), "one sample, frame 20's middle": one(f + whisperNFFT/2),
	} {
		for _, mels := range []int{80, 128} {
			for _, bank := range []int{whisperDefectNone, whisperDefectHTK} {
				want, wf := denseLogMel(x, mels, bank)
				for _, procs := range []int{1, 16} {
					runtime.GOMAXPROCS(procs)
					got, gf := whisperLogMel(x, mels, bank)
					if gf != wf || gf != frames || len(got) != len(want) {
						t.Fatalf("%s, %d mels: %d frames, want %d", name, mels, gf, wf)
					}
					for i := range want {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("%s, %d mels, bank %d, %d procs: mel %d frame %d is %v, the dense sum gives %v", name, mels, bank, procs, i/frames, i%frames, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

func TestWhisperMelWorkers(t *testing.T) {
	for procs, want := range map[int]int{1: 1, 2: 1, 4: 2, 8: 4, 16: 8, 64: 8} {
		if got := whisperMelWorkers(procs); got != want {
			t.Errorf("%d processors: %d workers, want %d", procs, got, want)
		}
	}
}
