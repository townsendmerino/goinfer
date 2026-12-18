//go:build darwin

package towers

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// The device Whisper decoder against the CPU decoder on the tiny fixture: every step's logits, the request handover, and a source length at each edge of
// the attention kernel's tiling. The real checkpoint
// is in backend/metal/towers_real_test.go.

const tinyWhisperDir = "../../../../testdata/whisper-tiny-rand"

// whisperDecTinyBar is on logits that reach 6: one source position dropped from 255 or fewer moves them by over 1.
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
	if _, err := gpu.CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	dd, err := NewWhisperDecoder(dev)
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
	wd, err := NewWhisperDecoder(dev)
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
			d := wd.g.d
			up := func(x []float32) Buffer { return gpu.NewBufferOfOn(d, mem.LineTest, x) }
			qb, kb, vb, ob := up(q), up(k), up(v), d.NewBufferLenOn(mem.LineTest, len(got))
			if err := wd.submit(func(e *Encoder) { wd.attend(e, qb, kb, vb, ob, m, n, base) }); err != nil {
				t.Fatal(err)
			}
			copy(got, ob.Floats())
			for _, b := range []Buffer{qb, kb, vb, ob} {
				d.ReleaseBuf(b)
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

// TestWhisperLinear_matchesHostLoop holds the one-row projection to a host loop at the edges of its 128-value stride and of
// its eight outputs a threadgroup, with a bias and without.
func TestWhisperLinear_matchesHostLoop(t *testing.T) {
	_, dev := whisperDecoderPair(t, tinyWhisperDir)
	wd, err := NewWhisperDecoder(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer wd.Close()
	const m = 3
	for _, K := range []int{1, 3, 5, 127, 128, 130, 384} {
		for _, N := range []int{1, 8, 9, 33} {
			for _, bias := range []bool{false, true} {
				a, w, b := randEnc(m*K, 1), randEnc(N*K, 2), randEnc(N, 3)
				d := wd.g.d
				up := func(x []float32) Buffer { return gpu.NewBufferOfOn(d, mem.LineTest, x) }
				ab, out := up(a), d.NewBufferLenOn(mem.LineTest, m*N)
				p := gvProj{w: up(w), out: N, in: K}
				if bias {
					p.b = up(b)
				}
				if err := wd.submit(func(e *Encoder) { wd.rowsLinear(e, ab, &p, out, m) }); err != nil {
					t.Fatal(err)
				}
				for i, got := range out.Floats()[:m*N] {
					want := 0.0
					for c := range K {
						want += float64(a[i/N*K+c]) * float64(w[i%N*K+c])
					}
					if bias {
						want += float64(b[i%N])
					}
					if !(math.Abs(float64(got)-want) <= 1e-4) {
						t.Fatalf("K %d, N %d, bias %v: output %d is %g, want %g", K, N, bias, i, got, want)
					}
				}
			}
		}
	}
}

// TestWhisperDecoder_defectsAreRed plants each defect in the device's walk: the logits must leave tinyMatchesCPU's bar.
func TestWhisperDecoder_defectsAreRed(t *testing.T) {
	cpu, dev := whisperDecoderPair(t, tinyWhisperDir)
	wd, err := NewWhisperDecoder(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer wd.Close()
	D := cpu.Cfg.D
	enc, x := randEnc(9*D, 1), randEnc(4*D, 2)
	run := func(p whisperDecDefect) [][]float32 {
		wd.planted = p
		defer func() { wd.planted = whisperDecDefect{} }()
		if err := wd.Begin(enc); err != nil {
			t.Fatal(err)
		}
		l, err := wd.Forward(x, 0, true)
		if err != nil {
			t.Fatal(err)
		}
		return [][]float32{l}
	}
	clean := run(whisperDecDefect{})
	if d := whisperMaxDiff(run(whisperDecDefect{}), clean); d != 0 {
		t.Fatalf("two clean runs differ by %g", d)
	}
	for _, c := range []struct {
		name string
		p    whisperDecDefect
	}{{"no causal mask", whisperDecDefect{noCausal: true}}, {"the last source position dropped", whisperDecDefect{dropSource: true}},
		{"attention unscaled", whisperDecDefect{noScale: true}}} {
		d := whisperMaxDiff(run(c.p), clean)
		t.Logf("%s: the logits move by up to %.3g", c.name, d)
		if d <= whisperDecTinyBar {
			t.Errorf("%s stayed green: %g", c.name, d)
		}
	}
}

// TestWhisperDecoder_bytesAndClose: WhisperDecoderBytes is what the decoder holds, and a step after Close is an error.
func TestWhisperDecoder_bytesAndClose(t *testing.T) {
	_, dev := whisperDecoderPair(t, tinyWhisperDir)
	wd, err := NewWhisperDecoder(dev)
	if err != nil {
		t.Fatal(err)
	}
	held := 0
	for _, b := range []Buffer{wd.lnW, wd.lnB, wd.head.w, wd.src, wd.x, wd.h, wd.qr, wd.ctx, wd.f, wd.logits} {
		held += b.Len()
	}
	for _, l := range wd.layers {
		for _, b := range []Buffer{l.saLnW, l.saLnB, l.caLnW, l.caLnB, l.fLnW, l.fLnB, l.selfK, l.selfV, l.crossK, l.crossV} {
			held += b.Len()
		}
		for _, p := range []gvProj{l.q, l.k, l.v, l.o, l.cq, l.ck, l.cv, l.co, l.fc1, l.fc2} {
			held += p.w.Len()
			if p.b != (Buffer{}) {
				held += p.b.Len()
			}
		}
	}
	if n := WhisperDecoderBytes(dev); n != 4*int64(held) {
		t.Errorf("WhisperDecoderBytes %d, the decoder holds %d", n, 4*held)
	}
	D := dev.Cfg.D
	if err := wd.Begin(randEnc(3*D, 1)); err != nil {
		t.Fatal(err)
	}
	if err := wd.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := wd.Forward(randEnc(D, 2), 0, false); err == nil {
		t.Error("a Forward after Close succeeded")
	}
	if err := wd.Begin(randEnc(3*D, 1)); err == nil {
		t.Error("a Begin after Close succeeded")
	}
}
