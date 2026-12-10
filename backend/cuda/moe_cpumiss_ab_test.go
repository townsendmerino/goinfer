//go:build cuda && goinfer_testhooks

package cuda

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
)

// The registered gates for the CPU computing a MoE layer's missed experts, on Qwen3.6-35B-A3B int4 with one loaded model.
//
// The CPU path rounds its float sums differently from the card, and the int8 activation quantization turns any rounding
// difference into a large one: the first code that crosses a rounding boundary moves the logits by several percent, as
// does moving each input element of the card's own path by one unit in the last place. So the outputs are graded two
// ways: against that null arm (TestMoECPUMissesAB), and one step at a time from the same state, where no layer may part
// from the card unless its quantized MoE input does (TestMoECPUMissesStep).
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' ./backend/cuda/ -run 'TestMoECPUMisses(AB|Step)' -v -timeout 30m

type cpuMissRig struct {
	*mxRig
	prompt []int
}

func loadCPUMissRig(t *testing.T) cpuMissRig {
	g := mxLoad(t)
	rig := cpuMissRig{mxRig: g, prompt: g.encode(t, "Write a detailed, numbered explanation of how an operating system schedules threads across processor cores, and the trade-offs a scheduler makes.")}
	rig.set(t, true) // fails here, before any decode, on a load the path cannot serve
	rig.set(t, false)
	return rig
}

func (g cpuMissRig) set(t *testing.T, on bool) {
	t.Helper()
	if !g.r.SetCPUMissesForTest(on) {
		t.Fatal("SetCPUMissesForTest refused the load")
	}
}

// start gives every arm the same sequence state: reset, then the prompt prefilled with the CPU path off.
func (g cpuMissRig) start(t *testing.T) int {
	t.Helper()
	g.set(t, false)
	g.r.Reset()
	return g.prefill(t, g.prompt)
}

func (g cpuMissRig) token(id int) []float32 { return slices.Clone(g.mc.EmbedResidentForTest(id)) }

// greedy is the card's first n greedy tokens after the prompt, which every arm is then fed.
func (g cpuMissRig) greedy(t *testing.T, n int) []int {
	t.Helper()
	ids := make([]int, 0, n)
	for tok := g.start(t); len(ids) < n; {
		ids = append(ids, tok)
		next, err := g.r.ForwardArgmax(g.token(tok), len(g.prompt)+len(ids)-1)
		if err != nil {
			t.Fatalf("record %d: %v", len(ids), err)
		}
		tok = next
	}
	return ids
}

// TestMoECPUMissesAB times both arms over the same token ids, 10 pairs of 128 tokens in ABBA order after one discarded
// warm-up each, then compares their logits over 256 positions with the null arm's. The speed verdict is logged against
// the merge bar, not asserted; fidelity is asserted.
func TestMoECPUMissesAB(t *testing.T) {
	g := loadCPUMissRig(t)
	r := g.r
	const nFid, nTok, pairs = 256, 128, 10
	ids := g.greedy(t, nFid)

	run := func(on bool) (msPerTok, missesPerTok, cpuPerTok float64) {
		g.start(t)
		g.set(t, on)
		_, m0 := r.CacheStatsForTest()
		c0 := r.cpu.experts
		t0 := time.Now()
		for i, id := range ids[:nTok] {
			if _, err := r.ForwardArgmax(g.token(id), len(g.prompt)+i); err != nil {
				t.Fatalf("cpu=%v token %d: %v", on, i, err)
			}
		}
		wall := time.Since(t0)
		_, m1 := r.CacheStatsForTest()
		return float64(wall.Microseconds()) / 1e3 / nTok, float64(m1-m0) / nTok, float64(r.cpu.experts-c0) / nTok
	}
	run(false) // warm-up, discarded
	run(true)
	var ratios []float64
	var sumOff, sumOn float64
	faster := 0
	for p := range pairs {
		var off, on float64
		for _, arm := range []bool{p%2 == 1, p%2 == 0} { // off first in even pairs, on first in odd ones
			box := boxState()
			ms, misses, onCPU := run(arm)
			fmt.Fprintf(os.Stderr, "[cpumiss] pair %2d cpu=%-5v %.3f ms/tok, %.1f misses/tok, %.1f experts/tok on the CPU (%s)\n",
				p+1, arm, ms, misses, onCPU, box)
			if arm {
				on = ms
			} else {
				off = ms
			}
		}
		ratios = append(ratios, off/on)
		sumOff, sumOn = sumOff+off, sumOn+on
		if on < off {
			faster++
		}
	}
	slices.Sort(ratios)
	median := (ratios[pairs/2-1] + ratios[pairs/2]) / 2
	verdict := "NOT met"
	if median >= 1.05 && faster >= 9 {
		verdict = "met"
	}
	fmt.Fprintf(os.Stderr, "[cpumiss] mean ms/tok: card %.3f, CPU misses %.3f; ratios %.3f\n", sumOff/pairs, sumOn/pairs, ratios)
	fmt.Fprintf(os.Stderr, "[cpumiss] median %.3fx, CPU arm faster in %d of %d pairs: merge bar (median >= 1.05, >= 9 pairs) %s\n",
		median, faster, pairs, verdict)

	// Fidelity: the same ids through the card, the null arm and the CPU arm, full logits.
	logits := func(on bool, in func(int) []float32, see func(i int, l []float32)) {
		g.start(t)
		g.set(t, on)
		for i, id := range ids {
			l, err := r.Forward(in(id), len(g.prompt)+i)
			if err != nil {
				t.Fatalf("cpu=%v position %d: %v", on, i, err)
			}
			see(i, l)
		}
		g.set(t, false)
	}
	card := make([][]float32, nFid)
	logits(false, g.token, func(i int, l []float32) { card[i] = slices.Clone(l) })
	grade := func(name string, on bool, in func(int) []float32) (median float64, same int) {
		var rels []float64
		logits(on, in, func(i int, l []float32) {
			rels = append(rels, relL2(l, card[i]))
			if hostArgmax(l) == hostArgmax(card[i]) {
				same++
			}
		})
		slices.Sort(rels)
		median = rels[len(rels)/2]
		fmt.Fprintf(os.Stderr, "[cpumiss] %s: greedy token equal to the card's at %d of %d positions, logits relative L2 median %.3g, max %.3g\n",
			name, same, nFid, median, rels[len(rels)-1])
		return median, same
	}
	rng := rand.New(rand.NewPCG(1, 2))
	nudged := func(id int) []float32 {
		v := g.token(id)
		for i := range v {
			v[i] = math.Nextafter32(v[i], float32(math.Inf(1-2*rng.IntN(2))))
		}
		return v
	}
	nullMed, nullSame := grade("null arm (card, inputs moved one ulp)", false, nudged)
	cpuMed, cpuSame := grade("CPU arm", true, g.token)
	if cpuMed > 1.25*nullMed {
		t.Errorf("median relative L2 %.3g, over 1.25x the null arm's %.3g", cpuMed, nullMed)
	}
	if cpuSame < nullSame-8 {
		t.Errorf("greedy token equal at %d positions, more than 8 under the null arm's %d", cpuSame, nullSame)
	}
}

// TestMoECPUMissesStep takes one decode step at 8 positions from the same state in both arms, the CPU arm with an empty
// expert cache so that every routed expert runs on the CPU, and compares the residual after every layer. The layers must
// agree within 1e-5 up to the first one whose quantized MoE input differs.
func TestMoECPUMissesStep(t *testing.T) {
	g := loadCPUMissRig(t)
	r := g.r
	const nPos, stride = 8, 16
	ids := g.greedy(t, nPos*stride)

	step := func(pos int, on bool) (residual [][]float32, codes [][]uint32) {
		g.start(t)
		for i, id := range ids[:pos] {
			if _, err := r.ForwardArgmax(g.token(id), len(g.prompt)+i); err != nil {
				t.Fatalf("position %d: %v", i, err)
			}
		}
		g.set(t, on)
		if err := r.do(func() error {
			if err := r.drainCPUCopies(); err != nil {
				return err
			}
			for i := range r.layers {
				if old := r.layers[i].expCache; old != nil {
					c := moecache.NewSlotCache(r.nE, r.cacheSlots)
					c.CopyStatsFrom(old)
					r.layers[i].expCache = c
				}
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		codes = make([][]uint32, r.nLayers)
		r.SetRouteRecordForTest(func(layer int, _ []uint32) {
			w := make([]uint32, r.hidden/4)
			if err := gpu.Download(r.mq, w); err != nil {
				t.Error(err)
			}
			codes[layer] = w
		})
		r.layerCap, r.layerCapBuf = true, nil
		_, err := r.Forward(g.token(ids[pos]), len(g.prompt)+pos)
		r.layerCap = false
		r.SetRouteRecordForTest(nil)
		residual, r.layerCapBuf = r.layerCapBuf, nil
		g.set(t, false)
		if err != nil {
			t.Fatalf("cpu=%v position %d: %v", on, pos, err)
		}
		return residual, codes
	}

	checked := 0
	for p := range nPos {
		h0, q0 := step(p*stride, false)
		h1, q1 := step(p*stride, true)
		if len(h0) != r.nLayers || len(h1) != r.nLayers {
			t.Fatalf("%d and %d layer residuals, want %d", len(h0), len(h1), r.nLayers)
		}
		n := 0
		for n < r.nLayers && relL2(h1[n], h0[n]) <= 1e-5 {
			n++
		}
		checked += n
		if n == r.nLayers {
			fmt.Fprintf(os.Stderr, "[cpumiss] step at %3d: all %d layers within 1e-5\n", p*stride, n)
			continue
		}
		differ := 0
		for i, w := range q0[n] {
			for b := range 4 {
				if byte(w>>(8*b)) != byte(q1[n][i]>>(8*b)) {
					differ++
				}
			}
		}
		fmt.Fprintf(os.Stderr, "[cpumiss] step at %3d: %2d layers within 1e-5; layer %d parts by %.3g with %d of %d input codes different\n",
			p*stride, n, n, relL2(h1[n], h0[n]), differ, r.hidden)
		if differ == 0 {
			t.Errorf("position %d: layer %d parts from the card with an identical quantized MoE input", p*stride, n)
		}
	}
	fmt.Fprintf(os.Stderr, "[cpumiss] %d layer steps (%d experts computed on the CPU) within 1e-5 of the card\n", checked, checked*r.topK)
}
