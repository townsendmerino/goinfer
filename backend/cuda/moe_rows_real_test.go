//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
)

// TestMoERows_realMellumIdentityAndAB is the tier-1 reading for the grouped expert kernels on the real Mellum2.1 (int4 .giw, --moe-cache-experts, the
// shipped plan). Two parts, in one load:
//
//  1. Identity on the real checkpoint: the f32 residual of every row of a 512-row prompt after the last layer, grouped kernels against the per-pair
//     launches, must be the same bits. Real weights, real routing, 28 layers, the cache evicting.
//  2. The A/B: a cold prefill of GOINFER_ROWS_AB_M tokens (default 4096), order off, on, on, off, wall time per run and the last row's logits, which
//     must be the same bits across arms. The first run of each arm is the warm one; the pairs are read as paired differences.
//
// Exploratory by-day reading: not a published number.
//
// GOINFER_ROWS_AB_CTX sets the resident context (default 8192; it must exceed GOINFER_ROWS_AB_M). Each A/B run prints the load average, the host memory
// available and the card's free VRAM as it starts.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 30m -tags 'cuda goinfer_testhooks' -run '^TestMoERows_realMellumIdentityAndAB$' -v ./cuda/
//
// boxState is the load average, the host memory available and the card's free VRAM, for the line a cell prints.
func boxState() string {
	la, _ := os.ReadFile("/proc/loadavg")
	avail := ""
	if mi, err := os.ReadFile("/proc/meminfo"); err == nil {
		for ln := range strings.SplitSeq(string(mi), "\n") {
			if after, ok := strings.CutPrefix(ln, "MemAvailable:"); ok {
				avail = strings.TrimSpace(after)
			}
		}
	}
	vram := ""
	if out, err := exec.Command("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader").Output(); err == nil {
		vram = strings.TrimSpace(string(out))
	}
	f := strings.Fields(string(la))
	if len(f) >= 3 {
		la = []byte(strings.Join(f[:3], " "))
	}
	return fmt.Sprintf("loadavg %s, MemAvailable %s, VRAM free %s", strings.TrimSpace(string(la)), avail, vram)
}

func TestMoERows_realMellumIdentityAndAB(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads Mellum2.1)")
	}
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	path := modelPath("mellum2.1-thinking.int4.e4h.cuda.v19.giw")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	M := 4096
	if v, err := strconv.Atoi(os.Getenv("GOINFER_ROWS_AB_M")); err == nil && v > 0 {
		M = v
	}
	ctxLen := 8192
	if v, err := strconv.Atoi(os.Getenv("GOINFER_ROWS_AB_CTX")); err == nil && v > 0 {
		ctxLen = v
	}
	t0 := time.Now()
	mc, err := loadLikeServe(t, path, "-backend", "cuda", "-ctx", strconv.Itoa(ctxLen), "-moe-cache-experts")
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	fmt.Fprintf(os.Stderr, "[rows-ab] loaded in %v\n", time.Since(t0).Round(time.Millisecond))
	r, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok || !r.cacheExperts {
		t.Fatal("the C' resident did not engage")
	}
	fmt.Fprintf(os.Stderr, "[rows-ab] SLOTS %d expert-cache slots per layer (serve's own plan for these flags is the figure to compare)\n", r.cacheSlots)
	if !r.prefillMoERowsEligible() {
		t.Fatal("the grouped kernels are not eligible on this build")
	}
	_, _, _, _, _, _, vocab := mc.Dims()
	build := func(n int, seed uint32) [][]float32 {
		embs := make([][]float32, n)
		s := seed
		for i := range embs {
			s = s*1664525 + 1013904223
			embs[i] = slices.Clone(mc.EmbedResidentForTest(int(s>>8) % (vocab - 1)))
		}
		return embs
	}
	ctx := context.Background()

	// 1. identity on every residual row
	embs := build(512, 777)
	var res [2][][]float32
	for i, grouped := range []bool{false, true} {
		r.moeRowsOff = !grouped
		before := cudaMoeRowsRuns
		w := time.Now()
		rows, err := r.ResidualAll(ctx, embs, 0)
		if err != nil {
			t.Fatalf("ResidualAll (grouped=%v): %v", grouped, err)
		}
		ran := cudaMoeRowsRuns - before
		if grouped && ran == 0 || !grouped && ran != 0 {
			t.Fatalf("grouped=%v ran %d layers: the arm is not the one named", grouped, ran)
		}
		fmt.Fprintf(os.Stderr, "[rows-ab] residual 512 rows grouped=%v: %v (%d grouped layer passes)\n", grouped, time.Since(w).Round(time.Millisecond), ran)
		res[i] = rows
	}
	if d, n := residualDiff(res[0], res[1]); d != 0 {
		t.Errorf("real Mellum2.1: grouped differs from per-pair on %d of %d residual elements of 512 rows", d, n)
	} else {
		t.Logf("real Mellum2.1: grouped == per-pair on all %d residual elements of 512 rows", n)
	}

	// 2. the A/B at M
	embs = build(M, 4096)
	type run struct {
		grouped bool
		wall    time.Duration
		logits  []float32
	}
	var runs []run
	for i, grouped := range []bool{false, true, true, false} {
		r.moeRowsOff = !grouped
		fmt.Fprintf(os.Stderr, "[rows-ab] run %d/4 grouped=%v starting: %s\n", i+1, grouped, boxState())
		w := time.Now()
		stop := make(chan struct{})
		go func() { // a heartbeat: a 16k run of the per-pair path is minutes long
			tk := time.NewTicker(45 * time.Second)
			defer tk.Stop()
			for {
				select {
				case <-stop:
					return
				case <-tk.C:
					fmt.Fprintf(os.Stderr, "[rows-ab] run %d/4 grouped=%v still running, %v elapsed\n", i+1, grouped, time.Since(w).Round(time.Second))
				}
			}
		}()
		lg, err := r.PrefillLast(ctx, embs, 0)
		close(stop)
		if err != nil {
			t.Fatalf("PrefillLast (grouped=%v): %v", grouped, err)
		}
		d := time.Since(w)
		runs = append(runs, run{grouped, d, slices.Clone(lg)})
		fmt.Fprintf(os.Stderr, "[rows-ab] run %d/4 grouped=%v: %v (%.1f tok/s, %.2f ms/token)\n", i+1, grouped, d.Round(time.Millisecond), float64(M)/d.Seconds(), 1000*d.Seconds()/float64(M))
	}
	for _, x := range runs[1:] {
		for i := range x.logits {
			if math.Float32bits(x.logits[i]) != math.Float32bits(runs[0].logits[i]) {
				t.Errorf("last-row logits differ between runs at %d", i)
				break
			}
		}
	}
	off := (runs[0].wall + runs[3].wall) / 2
	on := (runs[1].wall + runs[2].wall) / 2
	t.Logf("M=%d cold prefill: per-pair %v (%.1f tok/s), grouped %v (%.1f tok/s): %.2fx", M, off.Round(time.Millisecond), float64(M)/off.Seconds(),
		on.Round(time.Millisecond), float64(M)/on.Seconds(), off.Seconds()/on.Seconds())
}

// The registered gates for the CPU computing a MoE layer's missed experts, on Qwen3.6-35B-A3B int4 with one loaded model.
//
// The CPU path rounds its float sums differently from the card, and the int8 activation quantization turns any rounding
// difference into a large one: the first code that crosses a rounding boundary moves the logits by several percent, as
// does moving each input element of the card's own path by one unit in the last place. So the outputs are graded two
// ways: against that null arm (TestMoECPUMissesAB), and one step at a time from the same state, where a layer may part
// from the card only where its quantized MoE input differs, or an expert's gated intermediate differs by a rounding step
// (TestMoECPUMissesStep).
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' ./backend/cuda/ -run 'TestMoECPUMisses(AB|Step)' -v -timeout 30m

type cpuMissRig struct {
	*mxRig
	prompt []int
}

// loadCPUMissRig loads the 35B (mxLoad), or with GOINFER_INK0_MODEL the Inkling 2 .gguf ink0Load serves, at GOINFER_INK0_SLOTS.
// GOINFER_CPUMISS_MIN overrides how many misses send a visit to the CPU.
func loadCPUMissRig(t *testing.T) cpuMissRig {
	var g *mxRig
	if os.Getenv("GOINFER_INK0_MODEL") != "" {
		ink := ink0Load(t, "cuda")
		r, ok := ink.mc.ResidentForwardForTest().(*cudaResident)
		if !ok {
			t.Fatalf("not CUDA-resident: %s", ink.mc.ResidentDecline())
		}
		g = &mxRig{mc: ink.mc, r: r, tk: ink.res.Tokenizer, tmpl: ink.tmpl, eos: ink.eos, out: ink.out}
	} else {
		g = mxLoad(t)
	}
	rig := cpuMissRig{mxRig: g, prompt: g.encode(t, "Write a detailed, numbered explanation of how an operating system schedules threads across processor cores, and the trade-offs a scheduler makes.")}
	rig.set(t, true) // fails here, before any decode, on a load the path cannot serve
	if n := ink0EnvInt(t, "GOINFER_CPUMISS_MIN", 0); n > 0 {
		g.r.cpu.minMisses = n
	}
	fmt.Fprintf(os.Stderr, "[cpumiss] %d expert slots per layer, the CPU takes visits of %d or more misses\n", g.r.cacheSlots, g.r.cpu.minMisses)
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
	if g.r.ink == nil {
		return g.prefill(t, g.prompt)
	}
	next := 0 // Inkling 2 has no batched prefill
	for i, id := range g.prompt {
		var err error
		if next, err = g.r.ForwardArgmax(g.token(id), i); err != nil {
			t.Fatalf("prompt position %d: %v", i, err)
		}
	}
	return next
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
// agree within 1e-5 up to the first one that parts. There, if the quantized MoE inputs are identical, the difference must
// be a rounding flip: some expert's quantized intermediate differs, each differing code by exactly 1, and at most 2 codes
// an expert. The intermediates come from the path under test, so any difference alone would excuse a wrong gate or up.
func TestMoECPUMissesStep(t *testing.T) {
	g := loadCPUMissRig(t)
	r := g.r
	const nPos, stride = 8, 16
	ids := g.greedy(t, nPos*stride)

	step := func(pos int, on bool) (residual [][]float32, codes [][]uint32, inter [][][]int8) {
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
		inter = make([][][]int8, r.nLayers)
		r.expertRecord = func(layer, rank int) {
			if inter[layer] == nil {
				inter[layer] = make([][]int8, r.topK)
			}
			v := make([]int8, r.moeInter)
			if on {
				for i := range v {
					v[i] = r.cpu.workers[rank].act.Q[i&^7+wpack.NibblePos(i&7)]
				}
			} else {
				w := make([]uint32, r.moeInter/4)
				if err := r.stream.Sync(); err != nil {
					t.Error(err)
				}
				if err := gpu.Download(r.moeQ, w); err != nil {
					t.Error(err)
				}
				for i := range v {
					v[i] = int8(w[i/4] >> (8 * (i % 4)))
				}
			}
			inter[layer][rank] = v
		}
		r.layerCap, r.layerCapBuf = true, nil
		_, err := r.Forward(g.token(ids[pos]), len(g.prompt)+pos)
		r.layerCap = false
		r.SetRouteRecordForTest(nil)
		r.expertRecord = nil
		residual, r.layerCapBuf = r.layerCapBuf, nil
		g.set(t, false)
		if err != nil {
			t.Fatalf("cpu=%v position %d: %v", on, pos, err)
		}
		return residual, codes, inter
	}

	checked := 0
	for p := range nPos {
		h0, q0, e0 := step(p*stride, false)
		h1, q1, e1 := step(p*stride, true)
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
		experts, largest, most := 0, 0, 0
		for j := range r.topK {
			if len(e0[n][j]) != r.moeInter || len(e1[n][j]) != r.moeInter {
				t.Fatalf("position %d: layer %d rank %d: intermediate not captured", p*stride, n, j)
			}
			codes := 0
			for i, a := range e0[n][j] {
				if d := int(a) - int(e1[n][j][i]); d != 0 {
					codes++
					largest = max(largest, d, -d)
				}
			}
			if codes > 0 {
				experts++
			}
			most = max(most, codes)
		}
		fmt.Fprintf(os.Stderr, "[cpumiss] step at %3d: %2d layers within 1e-5; layer %d parts by %.3g with %d of %d input codes and %d of %d expert intermediates different (largest step %d, most codes in one expert %d)\n",
			p*stride, n, n, relL2(h1[n], h0[n]), differ, r.hidden, experts, r.topK, largest, most)
		if differ == 0 && (experts == 0 || largest != 1 || most > 2) {
			t.Errorf("position %d: layer %d parts from the card with an identical quantized MoE input and no rounding flip to explain it: %d experts differ, largest step %d, most codes in one expert %d",
				p*stride, n, experts, largest, most)
		}
	}
	fmt.Fprintf(os.Stderr, "[cpumiss] %d layer steps (%d experts computed on the CPU) within 1e-5 of the card\n", checked, checked*r.topK)
}
