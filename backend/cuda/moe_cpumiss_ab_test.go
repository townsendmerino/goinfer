//go:build cuda && goinfer_testhooks

package cuda

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"
)

// TestMoECPUMissesAB is the registered A/B for the CPU computing a MoE layer's missed experts: one loaded
// Qwen3.6-35B-A3B int4, both arms fed the same token ids, 10 pairs of 128 tokens in ABBA order after one discarded
// warm-up each, then the fidelity check over 256 positions. The speed verdict is logged against the merge bar, not
// asserted; fidelity is asserted.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' ./backend/cuda/ -run TestMoECPUMissesAB -v -timeout 30m
func TestMoECPUMissesAB(t *testing.T) {
	g := mxLoad(t)
	r := g.r
	set := func(on bool) {
		if !r.SetCPUMissesForTest(on) {
			t.Fatal("SetCPUMissesForTest refused the load")
		}
	}
	set(true) // fails here, before any decode, on a load the path cannot serve
	prompt := g.encode(t, "Write a detailed, numbered explanation of how an operating system schedules threads across processor cores, and the trade-offs a scheduler makes.")
	// start gives both arms the same sequence state: reset, then the prompt prefilled with the CPU path off.
	start := func() int {
		set(false)
		r.Reset()
		return g.prefill(t, prompt)
	}
	const nFid, nTok, pairs = 256, 128, 10
	emb := func(id int) []float32 { return slices.Clone(g.mc.EmbedResidentForTest(id)) }
	ids := make([]int, 0, nFid) // the card's greedy continuation, which both arms are then fed
	for tok := start(); len(ids) < nFid; {
		ids = append(ids, tok)
		next, err := r.ForwardArgmax(emb(tok), len(prompt)+len(ids)-1)
		if err != nil {
			t.Fatalf("record %d: %v", len(ids), err)
		}
		tok = next
	}

	run := func(on bool) (msPerTok, missesPerTok, cpuPerTok float64) {
		start()
		set(on)
		_, m0 := r.CacheStatsForTest()
		c0 := r.cpu.experts
		t0 := time.Now()
		for i, id := range ids[:nTok] {
			if _, err := r.ForwardArgmax(emb(id), len(prompt)+i); err != nil {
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

	// Fidelity: the same ids through both arms, full logits.
	logits := func(on bool, see func(i int, l []float32)) {
		start()
		set(on)
		for i, id := range ids {
			l, err := r.Forward(emb(id), len(prompt)+i)
			if err != nil {
				t.Fatalf("cpu=%v position %d: %v", on, i, err)
			}
			see(i, l)
		}
	}
	card := make([][]float32, nFid)
	logits(false, func(i int, l []float32) { card[i] = slices.Clone(l) })
	var rels []float64
	same := 0
	logits(true, func(i int, l []float32) {
		var num, den float64
		for k, v := range card[i] {
			d := float64(l[k]) - float64(v)
			num, den = num+d*d, den+float64(v)*float64(v)
		}
		rels = append(rels, math.Sqrt(num/den))
		if hostArgmax(l) == hostArgmax(card[i]) {
			same++
		}
	})
	set(false)
	slices.Sort(rels)
	medRel, maxRel := rels[len(rels)/2], rels[len(rels)-1]
	fmt.Fprintf(os.Stderr, "[cpumiss] fidelity: greedy token equal at %d of %d positions, logits relative L2 median %.3g, max %.3g\n",
		same, nFid, medRel, maxRel)
	if same*100 < 99*nFid {
		t.Errorf("greedy token equal at %d of %d positions, under 99%%", same, nFid)
	}
	if medRel > 0.01 {
		t.Errorf("median relative L2 %.3g, over 0.01", medRel)
	}
}
