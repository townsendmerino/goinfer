package decoder

import (
	"fmt"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"os"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// moeBenchIDs is the K-token input of the expert-major tests. GOINFER_MOE_BATCH_IDS selects it: "real" (the default) is the first K
// tokens of docs/ARCHITECTURE.md and docs/flags.md, tokenized with the checkpoint's own tokenizer, so the routing sees the spread of experts a prompt
// really produces; "periodic" is the 97-token cycle the first P18 record used, which repeats the same tokens (hence the same experts) every cycle and
// is the best case for grouping rows by expert. The second return is a one-line description for the log.
func moeBenchIDs(t *testing.T, K int) ([]int, string) {
	t.Helper()
	if os.Getenv("GOINFER_MOE_BATCH_IDS") == "periodic" {
		ids := make([]int, K)
		for i := range ids {
			ids[i] = 700 + i%97
		}
		return ids, fmt.Sprintf("periodic: 700+i%%97, %d distinct tokens", 97)
	}
	tk, err := tokenizer.Load(assetPath(t, "GOINFER_MELLUM_CKPT"))
	if err != nil {
		t.Skipf("no tokenizer: %v", err)
	}
	var sb strings.Builder
	for _, f := range []string{"../docs/ARCHITECTURE.md", "../docs/flags.md"} {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("read %s: %v", f, err)
		}
		sb.Write(b)
		sb.WriteString("\n\n")
	}
	all, err := tk.Encode(sb.String(), false)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	if len(all) < K {
		t.Fatalf("the text tokenizes to %d tokens, under K=%d", len(all), K)
	}
	ids := all[:K]
	seen := map[int]bool{}
	for _, id := range ids {
		seen[id] = true
	}
	return ids, fmt.Sprintf("real text: docs/ARCHITECTURE.md + docs/flags.md, first %d of %d tokens, %d distinct", K, len(all), len(seen))
}

// TestMoEExpertBatching_M1vsMN asks whether batching the MoE expert matmul over rows is worth anything: the
// cheap check before anyone funds the restructuring. In the batched-prefill loop (forwardn.go) moeMLP is
// called once PER ROW and swiGLUExpert issues its three matmuls at M=1, so an expert's weights are re-read
// for every token that routes to it.
//
// The parked verdict on uniform vs varied routing does not
// cover this: both of its arms call moeMLP per row at M=1, so it captures the bandwidth/locality half of
// batching and not the M=1 -> M=N half, where a GEMV is latency/ILP-bound in a way a GEMM over hundreds of
// rows is not.
//
// Method: real Mellum2 expert shapes, real int4 W4A8 weights through the same `matmul(be, *WeightMat, ...)`
// entry point production uses, same total rows in both arms:
//
//	M=1 arm    N separate calls, exactly what moeMLP does today
//	M=N arm    one call over N rows
//
// The comparison is TIME PER ROW. If M=N is not materially cheaper per row, the parked verdict covers this too.
// Profile figures and the prior verdict: docs/code-notes/decoder.md#TestMoEExpertBatching_M1vsMN.
func TestMoEExpertBatching_M1vsMN(t *testing.T) {
	if os.Getenv("GOINFER_MOE_BATCH_PROBE") == "" {
		t.Skip("set GOINFER_MOE_BATCH_PROBE=1")
	}
	// Mellum2 config.json: hidden_size 2304, **moe_intermediate_size 896**, 64 experts, top-k 8. 896 is the
	// EXPERT width (swiGLUExpert is called with moe.IntermediateDim); 7168 is the dense FFN's.
	const (
		hidden = 2304
		inter  = 896
		group  = 32
	)
	be, err := NewBackend("cpu")
	if err != nil {
		t.Fatalf("backend: %v", err)
	}
	mk := func(rows, cols int, seed uint32) linalg.WeightMat {
		return linalg.QuantizeInt4(randF32(rows*cols, seed), rows, cols, group)
	}
	// The three matmuls swiGLUExpert issues, at their real shapes.
	gateW := mk(inter, hidden, 1) // [inter, hidden]
	upW := mk(inter, hidden, 2)   // [inter, hidden]
	downW := mk(hidden, inter, 3) // [hidden, inter]

	fmt.Fprintf(os.Stderr, "MoE expert batching: hidden=%d inter=%d int4/W4A8, Mellum2 shapes\n", hidden, inter)
	fmt.Fprintf(os.Stderr, "%-8s %14s %14s %10s\n", "rows", "M=1 per row", "M=N per row", "speedup")

	for _, N := range []int{8, 32, 64, 128, 256} {
		hIn := randF32(N*hidden, 10)
		gateOut := make([]float32, N*inter)
		upOut := make([]float32, N*inter)
		downOut := make([]float32, N*hidden)

		// ARM 1: N separate M=1 calls — today's shape.
		m1 := func() {
			for i := range N {
				h := hIn[i*hidden : (i+1)*hidden]
				g := gateOut[i*inter : (i+1)*inter]
				u := upOut[i*inter : (i+1)*inter]
				matmul(be, &gateW, h, g, 1)
				matmul(be, &upW, h, u, 1)
				for j := range g {
					g[j] = normact.SiLU(g[j]) * u[j]
				}
				matmul(be, &downW, g, downOut[i*hidden:(i+1)*hidden], 1)
			}
		}
		// ARM 2: one M=N call each — what expert-major batching would issue.
		mN := func() {
			matmul(be, &gateW, hIn, gateOut, N)
			matmul(be, &upW, hIn, upOut, N)
			for j := range gateOut {
				gateOut[j] = normact.SiLU(gateOut[j]) * upOut[j]
			}
			matmul(be, &downW, gateOut, downOut, N)
		}
		best := func(f func()) time.Duration {
			f() // warm
			b := time.Duration(1<<62 - 1)
			for range 3 {
				t0 := time.Now()
				f()
				if d := time.Since(t0); d < b {
					b = d
				}
			}
			return b
		}
		// Interleaved so drift cannot land on one arm.
		d1 := best(m1)
		dN := best(mN)
		d1b := best(m1)
		if d1b < d1 {
			d1 = d1b
		}
		per1 := float64(d1.Microseconds()) / float64(N)
		perN := float64(dN.Microseconds()) / float64(N)
		fmt.Fprintf(os.Stderr, "%-8d %11.1f µs %11.1f µs %9.2fx\n", N, per1, perN, per1/perN)
	}
}

// TestMoEExpertMajor_bitIdentical is the gate that decides whether P18's expert-major path is usable at all:
// it is a REORDERING of the same arithmetic, not a different computation. Two things have to survive, and a
// tolerance test would let both fail quietly:
//
//   - the matmuls must be M-invariant (a row computed alone equals the same row computed inside a batch),
//     which linalg documents as a contract; and
//   - the per-row fold must run in ROUTING RANK order, because float addition is not associative and
//     expert-major visits experts in a different order.
//
// So this asserts `!=` on every logit, through the real forward, with the flag on and off over the same tokens.
func TestMoEExpertMajor_bitIdentical(t *testing.T) {
	slowTest(t)
	m, err := loadMoEBitIdentModel(t)
	if err != nil {
		t.Skipf("no MoE model (%v)", err)
	}
	ctx := deadlineCtx(t)
	K := 600 // > moeExpertMajorChunk, so the chunk boundary is exercised
	// Overridable because the identity must be checked at the depth the speedup claim is made at, not only at
	// the cheap one (a speedup that comes partly from doing LESS work would look like a large e2e ratio).
	if v := os.Getenv("GOINFER_MOE_BATCH_K"); v != "" {
		fmt.Sscanf(v, "%d", &K)
	}
	if !m.canBatchN(K) {
		t.Skip("model has no batched prefill")
	}
	ids, idsNote := moeBenchIDs(t, K)
	t.Logf("input: %s", idsNote)
	run := func(on string) []float32 {
		t.Helper()
		setKnob(t, m, knobMoEExpertMajor, on)
		out, err := m.forwardLayersN(ctx, ids, m.NewCache(K+8), false)
		if err != nil {
			t.Fatalf("forward (expert-major=%q): %v", on, err)
		}
		return out
	}
	off := run("0")
	before := atomic.LoadInt64(&cpuengine.MoEExpertMajorRuns)
	on := run("1")
	// NON-VACUITY: moeMLPBatchWith refuses for several legitimate reasons, and a refusal makes both arms take the
	// identical per-row path, so the test would pass while proving nothing about the batched path.
	if ran := atomic.LoadInt64(&cpuengine.MoEExpertMajorRuns) - before; ran == 0 {
		t.Fatal("expert-major path never ran (moeMLPBatchWith refused) — this comparison proves nothing")
	} else {
		t.Logf("expert-major chunks executed: %d", ran)
	}
	if len(off) != len(on) {
		t.Fatalf("length %d vs %d", len(off), len(on))
	}
	diff := 0
	for i := range off {
		if off[i] != on[i] {
			if diff == 0 {
				t.Errorf("first divergence at logit %d: off=%v on=%v", i, off[i], on[i])
			}
			diff++
		}
	}
	if diff != 0 {
		t.Fatalf("expert-major is NOT bit-identical: %d/%d logits differ", diff, len(off))
	}
	// Non-vacuity: two buffers of zeros would satisfy the loop above perfectly.
	nz := 0
	for _, v := range off {
		if v != 0 {
			nz++
		}
	}
	if nz < len(off)/2 {
		t.Fatalf("output is mostly zeros (%d/%d) — the arms agree because nothing ran", nz, len(off))
	}
}

// loadMoEBitIdentModel resolves a real MoE checkpoint through the shared asset registry
// (testdata/assets.json's GOINFER_MELLUM_CKPT entry), so `gate census` sees it and GOINFER_MODELS is honoured.
// assetPath itself skips the test when the asset is absent, so a nil error here means Load ran.
func loadMoEBitIdentModel(t *testing.T) (*Model, error) {
	t.Helper()
	path := assetPath(t, "GOINFER_MELLUM_CKPT")
	return Load(path, Options{Quant: "int4"})
}

// TestMoEExpertMajor_endToEnd is P18's decision measurement. The microbenchmark says nothing about the
// GATHER/SCATTER cost of collecting an expert's scattered rows, the whole open question, and multiplying it by
// moeMLP's profile share is a projection this repo has retracted. So this times the real forward with the flag
// on and off, paired and interleaved with alternating lead, at the depth the pre-registered rule names.
//
// Pre-registered decision rule: fund if the net is >=15% end-to-end at
// K>=4096; park if <8%; 8-15% is AMBIGUOUS and parks pending a second mechanism.
func TestMoEExpertMajor_endToEnd(t *testing.T) {
	if os.Getenv("GOINFER_MOE_BATCH_E2E") == "" {
		t.Skip("set GOINFER_MOE_BATCH_E2E=1")
	}
	m, err := loadMoEBitIdentModel(t)
	if err != nil {
		t.Skipf("no MoE model (%v)", err)
	}
	ctx := deadlineCtx(t)
	K := 4096
	if v := os.Getenv("GOINFER_MOE_BATCH_K"); v != "" {
		fmt.Sscanf(v, "%d", &K)
	}
	pairs := 2
	if v := os.Getenv("GOINFER_MOE_BATCH_PAIRS"); v != "" {
		fmt.Sscanf(v, "%d", &pairs)
	}
	if !m.canBatchN(K) {
		t.Skip("no batched prefill")
	}
	ids, idsNote := moeBenchIDs(t, K)
	t.Logf("input: %s", idsNote)
	start := time.Now()
	load, _ := os.ReadFile("/proc/loadavg")
	fmt.Fprintf(os.Stderr, "P18 e2e: start %s  K=%d pairs=%d\n  input: %s\n  host: NumCPU %d GOMAXPROCS %d loadavg %s",
		start.Format("15:04:05"), K, pairs, idsNote, runtime.NumCPU(), runtime.GOMAXPROCS(0), strings.TrimSpace(string(load))+"\n")

	run := func(on string) time.Duration {
		t.Helper()
		// This times per-row vs expert-major only; the scratch-reuse attribution arm is retired.
		setKnob(t, m, knobMoEExpertMajor, on)
		before := atomic.LoadInt64(&cpuengine.MoEExpertMajorRuns)
		t0 := time.Now()
		if _, err := m.forwardLayersN(ctx, ids, m.NewCache(K+8), true); err != nil {
			t.Fatalf("forward: %v", err)
		}
		d := time.Since(t0)
		ran := atomic.LoadInt64(&cpuengine.MoEExpertMajorRuns) - before
		if on == "1" && ran == 0 {
			t.Fatal("expert-major never ran — this timing measures nothing")
		}
		if on != "1" && ran != 0 {
			t.Fatalf("expert-major ran %d chunks in the %q arm", ran, on)
		}
		return d
	}
	run("0") // warm, discarded
	var onD, offD []time.Duration
	for p := range pairs {
		var dOn, dOff time.Duration
		if p%2 == 0 {
			dOff, dOn = run("0"), run("1")
		} else {
			dOn, dOff = run("1"), run("0")
		}
		onD, offD = append(onD, dOn), append(offD, dOff)
		fmt.Fprintf(os.Stderr, "  pair %d/%d  per-row %7.1fs  expert-major %7.1fs (%.2fx)  [elapsed %s]\n",
			p+1, pairs, dOff.Seconds(), dOn.Seconds(), float64(dOff)/float64(dOn), time.Since(start).Round(time.Second))
	}
	r := medianDur(offD).Seconds() / medianDur(onD).Seconds()
	gain := 100 * (r - 1)
	verdict := "AMBIGUOUS -> parked pending a second mechanism"
	switch {
	case gain >= 15:
		verdict = "FUND"
	case gain < 8:
		verdict = "PARK"
	}
	fmt.Fprintf(os.Stderr, "\n  K=%d  per-row %.1fs  expert-major %.1fs  ratio %.3fx  (%+.1f%%)  -> %s\n",
		K, medianDur(offD).Seconds(), medianDur(onD).Seconds(), r, gain, verdict)
}
