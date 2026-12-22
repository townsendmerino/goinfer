package decoder

import (
	"fmt"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// Audit R-12. K=1 decode on an f32 sliding-window ring used to copy every resident row into scratch each token. It now
// writes the new row first and reads the window in place, from a ring that keeps a MIRROR of its slots ([w, 2w) equal [0, w)) so any window is one contiguous
// slice. Two gates: (1) the ring invariant under every kind of mutation, model-free; (2) the whole decode, bit for bit against the copy path, on real tiny
// sliding-window checkpoints across several wraps.

// mirrorEqual reports whether the mirror half equals the canonical half (true when there is no mirror).
func mirrorEqual(r *ring) (bool, string) {
	if !r.Mirrored() {
		return true, ""
	}
	ws := r.W * r.Stride
	for i := range ws {
		if math.Float32bits(r.K[i]) != math.Float32bits(r.K[ws+i]) {
			return false, fmt.Sprintf("k slot %d differs from its mirror", i/r.Stride)
		}
		if math.Float32bits(r.V[i]) != math.Float32bits(r.V[ws+i]) {
			return false, fmt.Sprintf("v slot %d differs from its mirror", i/r.Stride)
		}
	}
	return true, ""
}

// TestRingMirror_invariantAndWindow drives one f32 ring through random writes, batched commits (K from 1 to 2w, the wrap-crossing and the longer-than-the-window
// cases), truncations, a snapshot-style rebuild of k/v at w slots, and decode window reads. After every operation the mirror must equal the canonical half, and
// every window read must equal the rows the copy path (batchReadLocal) assembles for the same positions.
func TestRingMirror_invariantAndWindow(t *testing.T) {
	for _, W := range []int{1, 3, 4, 7} {
		const nKV, hd = 1, 3
		const stride = nKV * hd
		rng := rand.New(rand.NewSource(int64(W) * 17))
		c := NewKVCache(1, nKV, hd, W, 64, nil)
		c.c.EnableRings(W, func(int) bool { return false })
		r := c.c.Rings[0]
		pos := 0
		sawMirror := false
		check := func(op string) {
			t.Helper()
			if ok, why := mirrorEqual(r); !ok {
				t.Fatalf("W=%d after %s (pos %d, count %d): %s", W, op, pos, r.Count, why)
			}
		}
		readWindow := func() {
			t.Helper()
			if r.Count == 0 {
				return
			}
			p := r.Count - 1 // the newest resident position: the one a decode just wrote
			base := max(p-W+1, 0)
			n := p - base + 1
			wk, wv := r.Window(base, n)
			// reference: the copy path over the same live rows, assembled the way batchReadLocal does for startPos=p with the newest row as "new"
			dk, dv := make([]float32, n*stride), make([]float32, n*stride)
			newK := slices.Clone(r.K[(p%W)*stride : (p%W+1)*stride])
			newV := slices.Clone(r.V[(p%W)*stride : (p%W+1)*stride])
			// history = rows [base, p) read from the ring; batchReadLocal reads them from slots, which the newest row's slot may alias only when n == W+1, never here
			c.c.Rings[0].Count-- // batchReadLocal's contract: the new row is NOT yet in the ring
			c.c.BatchReadLocal(0, p, 1, newK, newV, dk, dv)
			c.c.Rings[0].Count++
			for i := range wk {
				if math.Float32bits(wk[i]) != math.Float32bits(dk[i]) || math.Float32bits(wv[i]) != math.Float32bits(dv[i]) {
					t.Fatalf("W=%d window [%d,%d) differs from the copy path at float %d", W, base, base+n, i)
				}
			}
			if r.Mirrored() {
				sawMirror = true
			}
		}
		vec := func() []float32 { return randVec(rng, stride) }
		for range 400 {
			switch op := rng.Intn(10); {
			case op < 5: // a decode token: write the next position
				r.Write(pos, vec(), vec())
				pos++
				check("write")
				readWindow()
			case op < 7: // a batched commit of K rows at the current position
				K := 1 + rng.Intn(2*W)
				nk, nv := make([]float32, K*stride), make([]float32, K*stride)
				for i := range nk {
					nk[i], nv[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64())
				}
				c.c.CommitBatch(0, pos, K, nk, nv)
				pos += K
				check("commitBatch")
				readWindow()
			case op < 8 && pos > 0: // truncate to a random earlier position, then keep writing from there
				p := rng.Intn(pos + 1)
				r.Truncate(p)
				pos = p
				check("truncate")
			case op < 9 && r.Mirrored(): // a snapshot restore rebuilds k/v at w slots: the mirror is gone and must come back coherent
				ws := r.W * r.Stride
				r.K, r.V = slices.Clone(r.K[:ws]), slices.Clone(r.V[:ws])
				if r.Mirrored() {
					t.Fatalf("W=%d: a w-slot ring reports mirrored", W)
				}
				readWindow() // ensureMirror inside window() when the run wraps
				check("rebuild + read")
			default:
				readWindow()
			}
		}
		if W > 1 && !sawMirror {
			t.Fatalf("W=%d: the run never wrapped a window, so the mirror path was never exercised", W)
		}
	}
}

// TestRingMirror_decodeBitIdenticalToTheCopyPath runs real tiny sliding-window checkpoints token by token across several wraps, once with the old copy path
// (ringDirectDecode=false) and once with the in-place window, and requires every logit of every step to match bit for bit. Non-vacuity: after the run some
// local layer must hold a mirror (the in-place read took a wrapped window), and the copy-path run must hold none.
func TestRingMirror_decodeBitIdenticalToTheCopyPath(t *testing.T) {
	for _, fx := range []string{"gemma2-tiny", "gemma2-hd-tiny", "cohere2-tiny"} {
		t.Run(fx, func(t *testing.T) {
			dir := "../testdata/" + fx
			if _, err := os.Stat(dir); err != nil {
				t.Skipf("no fixture %s", dir)
			}
			m, err := Load(dir, Options{Backend: "cpu"})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			prev := cpuengine.RingDirectDecode
			defer func() { cpuengine.RingDirectDecode = prev }()
			vocab := m.w.Arch.VocabSize
			if vocab <= 8 {
				t.Fatalf("vocab %d", vocab)
			}
			const N = 52 // 6 to 13 windows deep at W=8..4, past every wrap
			toks := make([]int, N)
			rng := rand.New(rand.NewSource(5))
			for i := range toks {
				toks[i] = 1 + rng.Intn(vocab-1)
			}
			run := func(direct bool) ([][]float32, *KVCache) {
				cpuengine.RingDirectDecode = direct
				cache := m.NewCache(N + 2)
				var all [][]float32
				for i, tok := range toks {
					lg, err := m.forward(tok, cache)
					if err != nil {
						t.Fatalf("direct=%v step %d: %v", direct, i, err)
					}
					all = append(all, slices.Clone(lg))
				}
				return all, cache
			}
			ref, refC := run(false)
			got, gotC := run(true)
			for i := range ref {
				for j := range ref[i] {
					if math.Float32bits(ref[i][j]) != math.Float32bits(got[i][j]) {
						t.Fatalf("step %d logit %d: in-place %v != copy path %v (NOT bit-identical)", i, j, got[i][j], ref[i][j])
					}
				}
			}
			mirrors := func(c *KVCache) int {
				n := 0
				for _, r := range c.c.Rings {
					if r != nil && r.Mirrored() {
						n++
					}
				}
				return n
			}
			if mirrors(gotC) == 0 {
				t.Fatal("no local layer holds a mirror after the in-place run: the wrapped-window read never happened, so this proved nothing")
			}
			if mirrors(refC) != 0 {
				t.Fatal("the copy-path run allocated a mirror: ringDirectDecode=false must leave rings exactly as before")
			}
			for l, r := range gotC.c.Rings {
				if r != nil {
					if ok, why := mirrorEqual(r); !ok {
						t.Fatalf("layer %d: %s", l, why)
					}
				}
			}
		})
	}
}

// TestRingF16_decodeReadsStoredPrecision is the f16 half: decode reads an f16 ring at its stored precision, in place until the
// window wraps and through an f16 copy after, with every logit equal to the hand-rounded f32 reference's. F16InPlaceReads counts
// every layer of every token, and the ring gains no second copy.
func TestRingF16_decodeReadsStoredPrecision(t *testing.T) {
	for _, dir := range []string{"../testdata/gemma2-tiny", "testdata/laguna-xs2-tiny", "../testdata/flint-tiny"} {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			f16, ref := f1Arms(f1Load(t, dir))
			_, _, _, _, _, _, vocab := f16.Dims()
			ids := f1IDs(52, vocab)
			c := f16.NewCache(len(ids))
			var got [][]float32
			for _, id := range ids {
				lg, err := f16.forward(id, c)
				if err != nil {
					t.Fatal(err)
				}
				got = append(got, slices.Clone(lg))
			}
			if d := f1Diff(got, f1Decode(t, ref, ids)); d != 0 {
				t.Errorf("reading the f16 ring at its stored precision changes %d logits", d)
			}
			rings := 0
			for l, r := range c.c.Rings {
				if r == nil {
					continue
				}
				rings++
				if r.Count <= r.W {
					t.Fatalf("layer %d never wrapped (count %d, window %d), so the wrapped read was not exercised", l, r.Count, r.W)
				}
				if len(r.KH) != r.W*r.Stride {
					t.Errorf("layer %d holds %d f16 elements, want one window's %d", l, len(r.KH), r.W*r.Stride)
				}
			}
			if rings == 0 {
				t.Fatal("no ring layer, so this proved nothing")
			}
			if want := int64(len(ids) * c.c.NumLayers); c.c.F16InPlaceReads != want {
				t.Errorf("decode read f16 rows without widening %d times, want %d (every layer of every token)", c.c.F16InPlaceReads, want)
			}
		})
	}
}

// TestKvBytesForCtx_countsTheRingMirror pins the fit guard to what the ring really holds: a local layer holds its window's W rows from
// its first write, an f32 one twice that once past its window (the window and its mirror), an int8 ring W rows of one byte an element
// and one f32 scale a KV head; a global layer holds ctx rows.
func TestKvBytesForCtx_countsTheRingMirror(t *testing.T) {
	const nLayers, nH, nKV, hd, W = 2, 4, 2, 8, 16
	arch := ringTestArch(nH, nKV, hd, W, func(l int) bool { return l == 1 }) // layer 0 local, layer 1 global
	arch.NumLayers = nLayers
	dim := arch.KVDimAt(0)
	if dim != nKV*hd {
		t.Fatalf("kvDimAt = %d, want %d: the test arch does not price layers the way the model does", dim, nKV*hd)
	}
	if !arch.RingLayerAt(0) || arch.RingLayerAt(1) {
		t.Fatal("VOID: the test arch's local layer is not a ring, or its global layer is")
	}
	f32Row, i8Row := 4*dim, dim+4*nKV // one position's K (or V) row
	cases := []struct {
		name        string
		ctx         int
		kvI8        bool
		local, glob int // rows held by the local and the global layer
		row         int
	}{
		{"short of the window: the ring's W rows", W - 3, false, W, W - 3, f32Row},
		{"past the window, f32: window plus mirror", 3 * W, false, 2 * W, 3 * W, f32Row},
		{"past the window, int8: no mirror, a scale a head", 3 * W, true, W, 3 * W, i8Row},
	}
	for _, c := range cases {
		want := int64(2 * c.row * (c.local + c.glob)) // K and V
		if got := memprice.CPUKVBytesForCtx(arch, c.ctx, false, c.kvI8); got != want {
			t.Errorf("%s: CPUKVBytesForCtx = %d, want %d (local %d rows + global %d)", c.name, got, want, c.local, c.glob)
		}
	}
}
