package audio

import (
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg/elem"

	"github.com/townsendmerino/goinfer/internal/testpath"
)

// parallelRows must hand every index to exactly one block, whatever the core count or n.
func TestParallelRows_coversEveryIndexOnce(t *testing.T) {
	for _, n := range []int{0, 1, 2, 3, 7, 64, 1500, 10001} {
		hits := make([]atomic.Int32, n)
		parallelRows(n, func(lo, hi int) {
			if lo < 0 || hi > n || lo > hi {
				t.Errorf("n=%d: block [%d,%d) is out of range", n, lo, hi)
				return
			}
			for i := lo; i < hi; i++ {
				hits[i].Add(1)
			}
		})
		for i := range hits {
			if hits[i].Load() != 1 {
				t.Fatalf("n=%d: index %d was handed out %d times", n, i, hits[i].Load())
			}
		}
	}
}

// geluInto is the exact-GELU contract kernel over the whole buffer (the chunking and the fan-out change nothing), and the planted tanh defect keeps its scalar form.
func TestWhisperGeluInto_isTheKernelAndKeepsTheDefect(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 0))
	src := make([]float32, 3*(1<<14)+123) // several chunks and a ragged tail
	for i := range src {
		src[i] = float32(rng.NormFloat64()) * 3
	}
	want := make([]float32, len(src))
	elem.GELUContractInto(want, src)
	e := &WhisperEncoder{}
	got := slices.Clone(src)
	e.geluInto(got)
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("element %d: %v, the kernel's %v", i, got[i], want[i])
		}
	}
	e.defect = whisperEncDefectTanhGELU
	got = append(got[:0], src...)
	e.geluInto(got)
	for i := range got {
		if got[i] != e.gelu(src[i]) {
			t.Fatalf("tanh defect, element %d: %v, the scalar's %v", i, got[i], e.gelu(src[i]))
		}
	}
}

// TestWhisperWalkBlock_coresKeepTheBits holds a layer of the Whisper encoder (the norms, the projections with their biases, the attention's
// head copies and the residual adds) to the same bits on one core and on several, for more and fewer rows than cores and for an attention
// window that does not divide them.
func TestWhisperWalkBlock_coresKeepTheBits(t *testing.T) {
	const D, F, heads = 24, 96, 3
	r := rand.New(rand.NewPCG(51, 2))
	rnd := func(k int) []float32 {
		v := make([]float32, k)
		for i := range v {
			v[i] = r.Float32()*2 - 1
		}
		return v
	}
	e := &WhisperEncoder{Cfg: WhisperEncoderConfig{DModel: D, FFN: F, Heads: heads}}
	ly := &whisperLayer{ln1W: rnd(D), ln1B: rnd(D), ln2W: rnd(D), ln2B: rnd(D), qW: rnd(D * D), qB: rnd(D), kW: rnd(D * D), vW: rnd(D * D), vB: rnd(D),
		oW: rnd(D * D), oB: rnd(D), fc1W: rnd(F * D), fc1B: rnd(F), fc2W: rnd(D * F), fc2B: rnd(D)}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	for _, n := range []int{1, 2, 5, 50, 131} {
		for _, window := range []int{n, 13} {
			h := rnd(n * D)
			walk := func(procs int) []float32 {
				runtime.GOMAXPROCS(procs)
				got := slices.Clone(h)
				if err := e.walkBlock(WhisperProgram(e.Cfg), ly, got, n, window, new(whisperBuffers)); err != nil {
					t.Fatal(err)
				}
				return got
			}
			want := walk(1)
			for _, procs := range []int{2, 3, 7, 32} {
				for i, v := range walk(procs) {
					if math.Float32bits(v) != math.Float32bits(want[i]) {
						t.Fatalf("%d rows, window %d, %d cores: value %d: %v, on one core %v", n, window, procs, i, v, want[i])
					}
				}
			}
		}
	}
}

// TestWhisperWalkBlock_concurrentCallsShareNothing runs one encoder layer for several requests at once, each over its own input, as the server does when it
// transcribes more than one clip at a time, and holds each result to the bits of the same input run alone.
func TestWhisperWalkBlock_concurrentCallsShareNothing(t *testing.T) {
	const D, F, heads, n, calls, rounds = 24, 96, 3, 131, 8, 20
	r := rand.New(rand.NewPCG(51, 3))
	rnd := func(k int) []float32 {
		v := make([]float32, k)
		for i := range v {
			v[i] = r.Float32()*2 - 1
		}
		return v
	}
	e := &WhisperEncoder{Cfg: WhisperEncoderConfig{DModel: D, FFN: F, Heads: heads}}
	ly := &whisperLayer{ln1W: rnd(D), ln1B: rnd(D), ln2W: rnd(D), ln2B: rnd(D), qW: rnd(D * D), qB: rnd(D), kW: rnd(D * D), vW: rnd(D * D), vB: rnd(D),
		oW: rnd(D * D), oB: rnd(D), fc1W: rnd(F * D), fc1B: rnd(F), fc2W: rnd(D * F), fc2B: rnd(D)}
	for _, window := range []int{n, 13} {
		in, want := make([][]float32, calls), make([][]float32, calls)
		for c := range calls {
			in[c] = rnd(n * D)
			want[c] = slices.Clone(in[c])
			if err := e.walkBlock(WhisperProgram(e.Cfg), ly, want[c], n, window, new(whisperBuffers)); err != nil {
				t.Fatal(err)
			}
		}
		var wg sync.WaitGroup
		for c := range calls {
			wg.Go(func() {
				for range rounds {
					got := slices.Clone(in[c])
					if err := e.walkBlock(WhisperProgram(e.Cfg), ly, got, n, window, new(whisperBuffers)); err != nil {
						t.Error(err)
						return
					}
					for i, v := range got {
						if math.Float32bits(v) != math.Float32bits(want[c][i]) {
							t.Errorf("window %d, request %d: value %d: %v beside the others, %v alone", window, c, i, v, want[c][i])
							return
						}
					}
				}
			})
		}
		wg.Wait()
	}
}

// TestEncoders_concurrentForwardsMatchAlone runs the whole Whisper and Qwen3-ASR encoders, from their tiny checkpoints, for several requests at once and holds
// each output to the bits of the same features run alone.
func TestEncoders_concurrentForwardsMatchAlone(t *testing.T) {
	const calls, rounds = 6, 3
	w, err := LoadWhisperEncoder(testpath.Testdata(t, "whisper-tiny-rand"))
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	q, err := LoadQwenASREncoder(testpath.Testdata(t, "qwen3asr-tiny"))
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
		{"Whisper", w.Cfg.MelBins * WhisperFrames, w.Forward},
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
