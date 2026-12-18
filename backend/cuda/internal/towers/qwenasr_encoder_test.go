//go:build cuda

package towers

import (
	"errors"
	"math/rand/v2"
	"strings"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// qwenASRTestClips are clips [T, valid] of the tiny encoder: two full chunks and a partial one (the windows and the packing both bind), more chunks than the
// front end takes at once, exactly two of its batches, a few frames, and trailing chunks with no real frame.
var qwenASRTestClips = [][2]int{{300, 250}, {900, 850}, {2 * qwenASRFrontChunks * 100, 2 * qwenASRFrontChunks * 100}, {100, 7}, {400, 150}}

func tinyQwenASR(t *testing.T) *audio.QwenASREncoder {
	t.Helper()
	enc, err := audio.LoadQwenASREncoder("../../../../testdata/qwen3asr-tiny")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { enc.Close() })
	return enc
}

// holdQwenASR runs every clip of qwenASRTestClips through enc on the CPU and on d, and holds the embeddings to worst row cosine 0.9999.
func holdQwenASR(t *testing.T, enc *audio.QwenASREncoder, d *QwenASRTower) {
	t.Helper()
	for _, c := range qwenASRTestClips {
		T, valid := c[0], c[1]
		r := rand.New(rand.NewPCG(7, uint64(T)))
		feats := make([]float32, enc.Cfg.MelBins*T)
		for i := range feats {
			feats[i] = float32(r.NormFloat64())
		}
		enc.SetDevice(nil)
		want, n, err := enc.Forward(feats, T, valid)
		if err != nil {
			t.Fatal(err)
		}
		enc.SetDevice(d)
		got, gn, err := enc.Forward(feats, T, valid)
		if err != nil {
			t.Fatal(err)
		}
		if gn != n || len(got) != len(want) {
			t.Fatalf("%d frames, %d real: %d rows (%d values) on the device, %d (%d) on the CPU", T, valid, gn, len(got), n, len(want))
		}
		wc := g4Worst(got, want, enc.Cfg.OutputDim)
		t.Logf("%d frames, %d real, %d rows: worst row cosine %.9f against the CPU", T, valid, n, wc)
		if wc < 0.9999 {
			t.Errorf("%d frames, %d real: worst row cosine %.9f, under 0.9999", T, valid, wc)
		}
	}
}

// TestQwenASRTower_matchesCPU holds the whole encoder on CUDA to the CPU encoder on the committed tiny random encoder (testdata/qwen3asr-tiny), and checks
// that the layers' weight bytes are the float32 sum of what they upload and that a closed tower refuses a clip.
func TestQwenASRTower_matchesCPU(t *testing.T) {
	enc := tinyQwenASR(t)
	d, err := NewQwenASRTower(enc, testPTX())
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	if !d.WholeClip() || d.FrontBytes() == 0 {
		t.Fatalf("the front end and projector are not on the device (%d bytes)", d.FrontBytes())
	}
	w := enc.Weights()
	var wb int64
	for _, l := range w.Layers {
		for _, x := range [][]float32{l.LN1W, l.LN1B, l.LN2W, l.LN2B, l.QW, l.QB, l.KW, l.KB, l.VW, l.VB, l.OW, l.OB, l.FC1W, l.FC1B, l.FC2W, l.FC2B} {
			wb += 4 * int64(len(x))
		}
	}
	wb += 4 * int64(len(w.LNPostW)+len(w.LNPostB))
	if d.WeightBytes() != wb {
		t.Errorf("weight bytes %d, want %d", d.WeightBytes(), wb)
	}
	holdQwenASR(t, enc, d)
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	if _, _, err := enc.Forward(make([]float32, enc.Cfg.MelBins*100), 100, 100); err == nil {
		t.Error("a clip on a closed device: no error")
	}
}

// TestQwenASRTower_frontDoesNotFit: when the card has no room left for the front end, the tower releases what it took for it and still runs the layers, with
// the front end and projector on the host, to the same bar. The failure is planted on each of the front end's allocations in turn.
func TestQwenASRTower_frontDoesNotFit(t *testing.T) {
	enc := tinyQwenASR(t)
	build := func(failAt int) (d *QwenASRTower, live map[uint64]int, allocs int) {
		live = map[uint64]int{}
		testgate.SetForTest(t, &gpu.TraceForTest, func(e gpu.TraceEvent) {
			switch e.Op {
			case gpu.TraceAlloc:
				if allocs == failAt { // the traced buffer exists already; a real failure returns none, so it is not counted
					allocs++
					panic(gpu.AllocFailedPanic("planted", e.Bytes, errors.New("out of memory")))
				}
				allocs++
				live[e.Dst] = e.Bytes
			case gpu.TraceFree:
				delete(live, e.Dst)
			}
		})
		d, err := NewQwenASRTower(enc, testPTX())
		if err != nil {
			t.Skipf("no CUDA device: %v", err)
		}
		return d, live, allocs
	}
	ptx := testPTX()
	ptx.QwenASRFront = nil
	bare, err := NewQwenASRTower(enc, ptx)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	if bare.WholeClip() || bare.FrontBytes() != 0 {
		t.Fatal("a front end without its kernels")
	}
	holdQwenASR(t, enc, bare)
	if err := bare.Close(); err != nil {
		t.Fatal(err)
	}

	d, _, n := build(-1)
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	first := 1 + 16*enc.Cfg.Layers + 2 // the zero bias, the layers' tensors, ln_post
	if n <= first {
		t.Fatalf("%d allocations, %d of them before the front end's", n, first)
	}
	for k := first; k < n; k++ {
		d, live, _ := build(k)
		if d.WholeClip() {
			t.Fatalf("allocation %d failed and the tower still says it runs the whole clip", k)
		}
		if p := d.Placement(); !strings.Contains(p, "on the CPU: ") || !strings.Contains(p, "out of memory") || strings.Contains(p, "\n") {
			t.Errorf("allocation %d failed: the placement line is %q", k, p)
		}
		if len(live) != first {
			t.Errorf("allocation %d failed: %d buffers held, want the %d from before the front end", k, len(live), first)
		}
		if k == n-1 {
			testgate.SetForTest(t, &gpu.TraceForTest, nil)
			holdQwenASR(t, enc, d)
		}
		if err := d.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// TestQwenASRTower_clipDoesNotFitBesideTheFront: a clip whose activations do not fit while the front end holds its memory is not refused. The tower lets the
// front end go, the clip runs with it on the host, and so do the later ones.
func TestQwenASRTower_clipDoesNotFitBesideTheFront(t *testing.T) {
	enc := tinyQwenASR(t)
	d, err := NewQwenASRTower(enc, testPTX())
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	defer d.Close()
	failed, freed := 0, 0
	testgate.SetForTest(t, &gpu.TraceForTest, func(e gpu.TraceEvent) {
		switch {
		case e.Op == gpu.TraceAlloc && failed == 0:
			failed++
			panic(gpu.AllocFailedPanic("planted", e.Bytes, errors.New("out of memory")))
		case e.Op == gpu.TraceFree:
			freed++
		}
	})
	held := len(d.front.held)
	enc.SetDevice(d)
	T := 100
	feats := make([]float32, enc.Cfg.MelBins*T)
	if _, n, err := enc.Forward(feats, T, T); err != nil || n != 13 {
		t.Fatalf("the clip after the failed allocation: %d rows, %v", n, err)
	}
	if p := d.Placement(); !strings.Contains(p, "on the CPU") || !strings.Contains(p, "planted") {
		t.Fatalf("the placement after the fallback does not say why: %q", p)
	}
	if failed != 1 || d.WholeClip() || freed < held {
		t.Fatalf("%d failures, whole clip %v, %d buffers freed of the front end's %d", failed, d.WholeClip(), freed, held)
	}
	holdQwenASR(t, enc, d)
}
