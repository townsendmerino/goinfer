// Package vad is Silero VAD v5 (snakers4/silero-vad, MIT) in pure Go, 16 kHz only: a speech probability for each
// 32 ms frame of audio, and the official speech segments from them. The weights are embedded (silero_vad_v5_16k.f32.gz,
// written by docs/measurements/is-c1-silero-vad-2026-12/silero_extract.py from the project's v5.1.2 ONNX file).
package vad

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"sync"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// SampleRate is the only rate the model takes.
const SampleRate = 16000

const (
	frame   = 512 // samples a probability
	context = 64  // samples of the previous frame the model sees first
	nfft    = 256 // the STFT's window
	stftHop = 128
	bins    = nfft/2 + 1
	hidden  = 128
)

//go:embed silero_vad_v5_16k.f32.gz
var weightsGz []byte

// conv is a 1-D convolution's weights: out channels, in channels, kernel 3, padding 1.
type conv struct {
	w       []float32 // [out][in][3]
	b       []float32
	in, out int
	stride  int
}

// Model is the loaded network. It is immutable; Probs keeps its own state, so one Model serves concurrent callers.
type Model struct {
	basis    []float32 // [2*bins][nfft]: the real rows, then the imaginary
	enc      [4]conv
	wih, whh []float32 // [4*hidden][hidden], gates in torch's order i, f, g, o
	bih, bhh []float32
	decW     []float32 // [hidden]
	decB     float32
}

var (
	loadOnce sync.Once
	loaded   *Model
	loadErr  error
)

// Load returns the embedded model, read once.
func Load() (*Model, error) {
	loadOnce.Do(func() { loaded, loadErr = parse(weightsGz) })
	return loaded, loadErr
}

// parse reads the gzip-compressed float32 tensors in silero_extract.py's order.
func parse(gz []byte) (*Model, error) {
	zr, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		return nil, fmt.Errorf("vad: weights: %w", err)
	}
	raw, err := io.ReadAll(zr)
	if err != nil {
		return nil, fmt.Errorf("vad: weights: %w", err)
	}
	m := &Model{basis: stftBasis()}
	shapes := [4][3]int{{bins, 128, 1}, {128, 64, 2}, {64, 64, 2}, {64, 128, 1}} // in, out, stride
	need := 0
	for _, s := range shapes {
		need += s[1]*s[0]*3 + s[1]
	}
	need += 2*4*hidden*hidden + 2*4*hidden + hidden + 1
	if len(raw) != 4*need {
		return nil, fmt.Errorf("vad: weights hold %d bytes, want %d", len(raw), 4*need)
	}
	off := 0
	take := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*(off+i):]))
		}
		off += n
		return v
	}
	for i, s := range shapes {
		m.enc[i] = conv{w: take(s[1] * s[0] * 3), b: take(s[1]), in: s[0], out: s[1], stride: s[2]}
	}
	m.wih, m.whh = take(4*hidden*hidden), take(4*hidden*hidden)
	m.bih, m.bhh = take(4*hidden), take(4*hidden)
	m.decW, m.decB = take(hidden), take(1)[0]
	return m, nil
}

// stftBasis is the model's STFT filter bank: a periodic Hann window times the DFT's cosines (real rows) and negated
// sines (imaginary rows), as the ONNX file stores it to float32 rounding.
func stftBasis() []float32 {
	b := make([]float32, 2*bins*nfft)
	for k := range bins {
		for n := range nfft {
			win := 0.5 - 0.5*math.Cos(2*math.Pi*float64(n)/nfft)
			a := 2 * math.Pi * float64(k*n) / nfft
			b[k*nfft+n] = float32(math.Cos(a) * win)
			b[(bins+k)*nfft+n] = float32(-math.Sin(a) * win)
		}
	}
	return b
}

// Probs is the speech probability of each 512-sample frame of samples (16 kHz mono), as the project's streaming wrapper
// computes it: the frames in order with the LSTM state carried, each preceded by the last 64 samples of the one before
// (zeros before the first), and the last partial frame padded with zeros.
func (m *Model) Probs(samples []float32) []float32 {
	h, c := make([]float32, hidden), make([]float32, hidden)
	x := make([]float32, context+frame)
	var out []float32
	for start := 0; start < len(samples); start += frame {
		copy(x, x[frame:]) // the previous frame's last 64 samples
		clear(x[context:])
		copy(x[context:], samples[start:min(start+frame, len(samples))])
		out = append(out, m.step(x, h, c))
	}
	return out
}

// step runs one frame (576 samples: the context, then the frame) and updates the LSTM state h, c in place.
func (m *Model) step(x, h, c []float32) float32 {
	// reflect-pad 64 samples on the right, then the STFT magnitude: 4 columns of 129 bins, as [bins][cols]
	n := len(x) + context
	p := make([]float32, n)
	copy(p, x)
	for i := 1; i <= context; i++ {
		p[len(x)-1+i] = x[len(x)-1-i]
	}
	cols := (n-nfft)/stftHop + 1
	fr := make([]float32, cols*nfft)
	for t := range cols {
		copy(fr[t*nfft:(t+1)*nfft], p[t*stftHop:])
	}
	spec := make([]float32, cols*2*bins)
	linalg.MatmulBT(fr, m.basis, spec, cols, nfft, 2*bins)
	mag := make([]float32, bins*cols)
	for t := range cols {
		row := spec[t*2*bins:]
		for k := range bins {
			re, im := row[k], row[bins+k]
			mag[k*cols+t] = float32(math.Sqrt(float64(re*re + im*im)))
		}
	}
	e, T := mag, cols
	for i := range m.enc {
		e, T = m.enc[i].apply(e, T)
	}
	// T is 1: e is the encoder's 128 features; one LSTM cell step
	g, gh := make([]float32, 4*hidden), make([]float32, 4*hidden)
	linalg.MatmulBT(e, m.wih, g, 1, hidden, 4*hidden)
	linalg.MatmulBT(h, m.whh, gh, 1, hidden, 4*hidden)
	for r := range g {
		g[r] = g[r] + m.bih[r] + gh[r] + m.bhh[r]
	}
	for j := range hidden {
		ig, fg, gg, og := sigmoid(g[j]), sigmoid(g[hidden+j]), tanh(g[2*hidden+j]), sigmoid(g[3*hidden+j])
		c[j] = fg*c[j] + ig*gg
		h[j] = og * tanh(c[j])
	}
	var s float32
	for j, v := range h {
		s += m.decW[j] * max(v, 0)
	}
	return sigmoid(s + m.decB)
}

// apply is the convolution and its ReLU over x [in][T]; it returns [out][T'] and T'. The windows are laid out as rows
// [T'][in*3] (zeros past either edge) so the convolution is one product with the weights [out][in*3].
func (cv *conv) apply(x []float32, T int) ([]float32, int) {
	To := (T+2-3)/cv.stride + 1
	K := cv.in * 3
	win := make([]float32, To*K)
	for t := range To {
		row := win[t*K : (t+1)*K]
		for i := range cv.in {
			for k := range 3 {
				if src := t*cv.stride + k - 1; src >= 0 && src < T {
					row[i*3+k] = x[i*T+src]
				}
			}
		}
	}
	yt := make([]float32, To*cv.out)
	linalg.MatmulBT(win, cv.w, yt, To, K, cv.out)
	y := make([]float32, cv.out*To)
	for o := range cv.out {
		for t := range To {
			y[o*To+t] = max(yt[t*cv.out+o]+cv.b[o], 0)
		}
	}
	return y, To
}

func sigmoid(v float32) float32 { return float32(1 / (1 + math.Exp(-float64(v)))) }
func tanh(v float32) float32    { return float32(math.Tanh(float64(v))) }
