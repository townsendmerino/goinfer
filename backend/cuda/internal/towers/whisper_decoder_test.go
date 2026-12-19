//go:build cuda

package towers

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// The device Whisper decoder against the CPU decoder on the tiny fixture: every step's logits, the request handover, and a source length at each edge of
// the attention kernel's tiling. The real checkpoint is whisper_decoder_real_test.go. Needs a CUDA device; skips without one.

const tinyWhisperDir = "../../../../testdata/whisper-tiny-rand"

// whisperDecTinyBar is on logits that reach 6: rounding moves them by under 2e-4 (RTX 3050), one source position dropped from 255 or fewer by over 1.
const whisperDecTinyBar = 1e-3

// whisperDecoderPair loads the fixture twice: on the CPU, and on the device.
func whisperDecoderPair(t *testing.T, dir string) (cpu, dev *whisper.Decoder) {
	t.Helper()
	load := func() *whisper.Decoder {
		d, err := whisper.Load(dir)
		if err != nil {
			t.Skipf("no Whisper checkpoint at %s: %v", dir, err)
		}
		t.Cleanup(func() { _ = d.Close() })
		return d
	}
	cpu, dev = load(), load()
	newTestTower(t, 16) // skips without a device; past it, a decoder that does not start is a failure
	dd, err := NewWhisperDecoder(dev, testPTX())
	if err != nil {
		t.Fatalf("the Whisper decoder on this device: %v", err)
	}
	if err := dev.SetDevice(dd); err != nil {
		t.Fatal(err)
	}
	return cpu, dev
}

func randEnc(n int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	return x
}

// whisperMaxDiff is the largest difference between two sets of logits rows.
func whisperMaxDiff(a, b [][]float32) float64 {
	worst := 0.0
	if len(a) != len(b) {
		return math.Inf(1)
	}
	for i := range a {
		for j := range a[i] {
			if d := math.Abs(float64(a[i][j] - b[i][j])); d > worst || math.IsNaN(d) {
				worst = d
			}
		}
	}
	return worst
}

// TestWhisperDecoder_tinyMatchesCPU steps both decoders through a prompt wide enough for the tiled GEMM, a short one, and single tokens, over source lengths
// around the attention kernel's warp and block counts.
func TestWhisperDecoder_tinyMatchesCPU(t *testing.T) {
	cpu, dev := whisperDecoderPair(t, tinyWhisperDir)
	c := cpu.Cfg
	rng := rand.New(rand.NewSource(11))
	for _, nSrc := range []int{1, 7, 8, 9, 255, 256, 257, c.MaxSource} {
		if nSrc > c.MaxSource {
			continue
		}
		enc := randEnc(nSrc*c.D, int64(nSrc))
		sc, err := cpu.NewState(enc)
		if err != nil {
			t.Fatal(err)
		}
		sd, err := dev.NewState(enc)
		if err != nil {
			t.Fatal(err)
		}
		worst := 0.0
		for _, m := range []int{3, 1, 1, whisperDecGEMMRows, 2, 1} {
			if sc.Pos()+m > c.MaxTarget {
				break
			}
			ids := make([]int, m)
			for i := range ids {
				ids[i] = rng.Intn(c.Vocab)
			}
			want, err := sc.Forward(ids, true)
			if err != nil {
				t.Fatal(err)
			}
			got, err := sd.Forward(ids, true)
			if err != nil {
				t.Fatal(err)
			}
			worst = math.Max(worst, whisperMaxDiff(got, want))
		}
		if sc.Pos() != sd.Pos() {
			t.Fatalf("%d source positions: the device state is at %d, the CPU's at %d", nSrc, sd.Pos(), sc.Pos())
		}
		if !(worst <= whisperDecTinyBar) { // NaN fails
			t.Errorf("%d source positions: the logits differ by up to %g", nSrc, worst)
		}
		t.Logf("%d source positions: max difference %.2g over %d tokens", nSrc, worst, sc.Pos())
	}
}

// TestWhisperDecoder_lastRowOnly: a step that asks for the last row gets the row a step that asks for all ends with.
func TestWhisperDecoder_lastRowOnly(t *testing.T) {
	_, dev := whisperDecoderPair(t, tinyWhisperDir)
	enc := randEnc(40*dev.Cfg.D, 4)
	step := func(all bool) [][]float32 {
		s, err := dev.NewState(enc)
		if err != nil {
			t.Fatal(err)
		}
		l, err := s.Forward([]int{1, 2, 3}, all)
		if err != nil {
			t.Fatal(err)
		}
		return l
	}
	last, every := step(false), step(true)
	if len(last) != 1 || len(every) != 3 || !slices.Equal(last[0], every[2]) {
		t.Fatalf("%d and %d rows, the last ones equal: %v", len(last), len(every), len(every) == 3 && slices.Equal(last[0], every[2]))
	}
}

// TestWhisperAttn_matchesHostLoop holds the attention kernel to a host loop at every edge of its key tiling, unmasked and causal. The scores are nearly flat
// and the last visible key's value is large, so a key too few or too many moves every output by far more than the bar; the fixture's own attention is too
// sharp to show that past 255 keys.
func TestWhisperAttn_matchesHostLoop(t *testing.T) {
	_, dev := whisperDecoderPair(t, tinyWhisperDir)
	wd, err := NewWhisperDecoder(dev, testPTX())
	if err != nil {
		t.Fatal(err)
	}
	defer wd.Close()
	H := wd.cfg.Heads
	D := wd.cfg.D
	hd := D / H
	scale := 1 / math.Sqrt(float64(hd))
	const m = 3
	// host is one query row over the first lim keys
	host := func(q, k, v []float32, row, lim int) []float64 {
		out := make([]float64, D)
		for h := range H {
			p, sum := make([]float64, lim), 0.0
			for j := range lim {
				for c := h * hd; c < (h+1)*hd; c++ {
					p[j] += float64(q[row*D+c]) * float64(k[j*D+c])
				}
				p[j] = math.Exp(p[j] * scale)
				sum += p[j]
			}
			for j := range lim {
				for c := h * hd; c < (h+1)*hd; c++ {
					out[c] += p[j] / sum * float64(v[j*D+c])
				}
			}
		}
		return out
	}
	for _, n := range []int{3, 4, 7, 8, 9, 31, 32, 33, 255, 256, 257, 511, 512, 513, 1499, 1500, whisperDecMaxKeys} {
		for _, causal := range []bool{false, true} {
			q, k, v := randEnc(m*D, 1), randEnc((n+1)*D, 2), randEnc((n+1)*D, 3) // one key past the end, which no query may see
			for i := range k {
				k[i] *= 0.1
			}
			for j := n - m; j <= n; j++ {
				for c := range D {
					v[j*D+c] = float32(100 * (j - n + m + 1))
				}
			}
			base := -1
			if causal {
				base = n - m
			}
			got := make([]float32, m*D)
			if err := wd.g.ops.do(func() error {
				o := wd.g.ops
				defer o.releaseScratch()
				qb, kb, vb, ob := o.af(len(q)), o.af(len(k)), o.af(len(v)), o.af(len(got))
				for _, u := range []struct {
					b Buffer
					x []float32
				}{{qb, q}, {kb, k}, {vb, v}} {
					if e := gpu.Upload(u.b, u.x); e != nil {
						return e
					}
				}
				wd.attend(qb, kb, vb, ob, m, n, base)
				if e := o.finish(); e != nil {
					return e
				}
				return gpu.Download(ob, got)
			}); err != nil {
				t.Fatal(err)
			}
			worst, slip := 0.0, math.Inf(1)
			for row := range m {
				lim := n
				if causal {
					lim = base + row + 1
				}
				want, more := host(q, k, v, row, lim), host(q, k, v, row, lim+1)
				for c := range D {
					worst = math.Max(worst, math.Abs(float64(got[row*D+c])-want[c]))
					slip = math.Min(slip, math.Abs(more[c]-want[c]))
				}
			}
			if bar := slip / 20; !(worst <= bar) {
				t.Errorf("%d keys, causal %v: off by up to %.3g, where one key too many moves an output by at least %.3g", n, causal, worst, slip)
			}
			if n == whisperDecMaxKeys {
				t.Logf("%d keys, causal %v: off by up to %.3g; one key too many moves every output by at least %.3g", n, causal, worst, slip)
			}
		}
	}
}

// TestWhisperDecoder_halfSameBits: weights f16 holds make the decoder keep them as f16 by itself, and steps that run one row a block give the f32 decoder's
// logits to the bit. The cross keys of a long source and a wide prompt go through the f16 GEMM, which rounds its activations: those
// may move the logits by three times what the f32 decoder's move when its own inputs change by f16's rounding step.
func TestWhisperDecoder_halfSameBits(t *testing.T) {
	dec, err := whisper.Load(tinyWhisperDir)
	if err != nil {
		t.Skipf("no tiny Whisper fixture: %v", err)
	}
	defer dec.Close()
	halfTestOps(t)
	w := dec.Weights()
	if whisperDecHalfHolds(w) {
		t.Fatal("f16 is said to hold the fixture's f32 weights exactly")
	}
	w.Embed = halfRounded(w.Embed)
	w.Layers = slices.Clone(w.Layers)
	for i := range w.Layers {
		l := &w.Layers[i]
		for _, p := range []*[]float32{&l.QW, &l.KW, &l.VW, &l.OW, &l.CrossQW, &l.CrossKW, &l.CrossVW, &l.CrossOW, &l.FC1W, &l.FC2W} {
			*p = halfRounded(*p)
		}
	}
	if w.StoredF16 {
		t.Fatal("the fixture's F32 file is said to store F16")
	}
	f32only := testPTX()
	f32only.GemmF16TC80, f32only.GemmF16SM75 = nil, nil
	sm75only := testPTX()
	sm75only.GemmF16TC80 = nil
	if d, err := whisperDecoderFrom(w, sm75only); err != nil {
		t.Fatal(err)
	} else if d.Close(); d.half {
		t.Error("the compute_75 build took a checkpoint not stored as F16")
	}
	w.StoredF16 = true
	var devs []*WhisperDecoder
	for i, ptx := range []PTX{f32only, testPTX()} {
		d, err := whisperDecoderFrom(w, ptx)
		if err != nil {
			t.Fatal(err)
		}
		defer d.Close()
		if d.half != (i == 1) {
			t.Fatalf("decoder %d: f16 weights %v", i, d.half)
		}
		devs = append(devs, d)
	}
	D := w.Cfg.D
	for _, c := range []struct {
		nSrc  int
		steps []int
		exact bool
	}{{9, []int{3, 1, 1, whisperDecGEMMRows - 1, 1}, true}, {w.Cfg.MaxSource, []int{3, 1, whisperDecGEMMRows, 1}, false}} {
		var out [3][][]float32 // f32, f16, and f32 on nudged inputs
		for i, d := range []*WhisperDecoder{devs[0], devs[1], devs[0]} {
			in := func(n int, seed int64) []float32 {
				x := randEnc(n, seed)
				for j := range x {
					if i == 2 {
						x[j] *= 1 + float32((j*7919)%3-1)/2048
					}
				}
				return x
			}
			if err := d.Begin(in(c.nSrc*D, 5)); err != nil {
				t.Fatal(err)
			}
			pos := 0
			for _, m := range c.steps {
				l, err := d.Forward(in(m*D, int64(100+pos)), pos, true)
				if err != nil {
					t.Fatal(err)
				}
				out[i] = append(out[i], l)
				pos += m
			}
		}
		worst, nudged := whisperMaxDiff(out[1], out[0]), whisperMaxDiff(out[2], out[0])
		t.Logf("%d source positions: the logits differ by up to %.2g, on nudged inputs by %.2g", c.nSrc, worst, nudged)
		if c.exact && worst != 0 {
			t.Errorf("%d source positions: the f16 decoder's logits differ from the f32 one's by up to %g, want the same bits", c.nSrc, worst)
		}
		if !(worst <= 3*nudged) {
			t.Errorf("%d source positions: the logits differ by up to %g, over three times the %g a nudged input moves them", c.nSrc, worst, nudged)
		}
	}
}
