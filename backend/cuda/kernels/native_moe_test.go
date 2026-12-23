//go:build cuda

package kernels

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/internal/runtime/nativetab"
)

// inkling2Expert is one expert tensor of the real file, with every expert's output scale.
type inkling2Expert struct {
	name       string
	kind       linalg.Kind
	raw        []byte // every expert, aliased to the mapping
	rb, out, k int    // row bytes, rows and columns per expert
	nExp       int
	scale      []float32 // per expert; all ones when the tensor has none
	down       bool      // ffn_down_exps: launched through the accumulating entry
}

func (x *inkling2Expert) expert(e int) []byte { return x.raw[e*x.out*x.rb : (e+1)*x.out*x.rb] }

// firstInkling2Expert is the lowest layer's suffix tensor (ffn_gate_up_exps or ffn_down_exps) stored as typ.
func firstInkling2Expert(t testing.TB, g *gguf.GGUFFile, suffix, typ string) *inkling2Expert {
	t.Helper()
	type cand struct {
		layer int
		name  string
	}
	var cs []cand
	for _, n := range g.Names() {
		if !strings.HasSuffix(n, "."+suffix+".weight") {
			continue
		}
		if _, ty, _, ok, err := g.LowBitRaw(n); err != nil {
			t.Fatal(err)
		} else if !ok || ty != typ {
			continue
		}
		f := strings.Split(n, ".")
		l, err := strconv.Atoi(f[1])
		if err != nil {
			t.Fatalf("%s: %v", n, err)
		}
		cs = append(cs, cand{l, n})
	}
	if len(cs) == 0 {
		t.Fatalf("no %s %s tensor", typ, suffix)
	}
	sort.Slice(cs, func(i, j int) bool { return cs[i].layer < cs[j].layer })
	dims, _, raw, _, _ := g.LowBitRaw(cs[0].name)
	kind := linalg.Kind(strings.ToLower(typ))
	rb, ok := linalg.GGMLRowBytes(kind, dims[0])
	if !ok {
		t.Fatalf("%s: row bytes", cs[0].name)
	}
	x := &inkling2Expert{name: cs[0].name, kind: kind, raw: raw, rb: rb, k: dims[0], out: dims[1], nExp: dims[2],
		down: suffix == "ffn_down_exps"}
	sn := strings.TrimSuffix(cs[0].name, ".weight") + ".scale"
	if g.Has(sn) {
		_, s, err := g.Tensor(sn)
		if err != nil {
			t.Fatal(err)
		}
		if len(s) != x.nExp {
			t.Fatalf("%s: %d scales for %d experts", sn, len(s), x.nExp)
		}
		x.scale = s
	} else {
		x.scale = slices.Repeat([]float32{1}, x.nExp)
	}
	return x
}

func openInkling2GGUF(t testing.TB) *gguf.GGUFFile {
	t.Helper()
	path := os.Getenv("GOINFER_INKLING2_GGUF")
	if path == "" {
		home, _ := os.UserHomeDir()
		path = filepath.Join(home, "models", "inkling-2-mini", "Inkling-2-Mini-UD-Q2_K_XL.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("Inkling 2 GGUF not present (%v); set GOINFER_INKLING2_GGUF", err)
	}
	g, err := gguf.OpenGGUFMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// stageKSlots are the experts the stacked buffers hold: the checked expert (64) sits at slot 1, so a kernel that ignores
// the index reads expert 56 and fails.
var stageKSlots = []int{56, 64, 57, 58, 59, 60, 61, 62, 63, 65, 66, 67, 68, 69, 70, 71}

// stageKActivation is the registered f32 activation: PCG seed 7, uniform in [-1, 1).
func stageKActivation(n int) []float32 {
	s := uint64(7)
	a := make([]float32, n)
	for i := range a {
		s = s*6364136223846793005 + 1442695040888963407
		a[i] = float32(int64(s>>40)%(1<<23))/float32(1<<23)*2 - 1
		if a[i] >= 1 {
			a[i] = 0
		}
	}
	return a
}

type nativeRig struct {
	cx     *gc.Context
	stream *gc.Stream
	fn     map[string]*gc.Function
	blob   []byte
	tabs   *gc.Buffer[uint8]
}

func newNativeRig(t testing.TB) *nativeRig {
	t.Helper()
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	cx, err := dev.Primary()
	if err != nil {
		t.Skipf("primary ctx: %v", err)
	}
	t.Cleanup(func() { cx.Close() })
	mod, err := cx.LoadModule(nativeMoEPTX)
	if err != nil {
		t.Fatalf("LoadModule(native_moe): %v", err)
	}
	r := &nativeRig{cx: cx, stream: mustStream(t, cx), fn: map[string]*gc.Function{}}
	if r.blob, err = nativetab.Blob(); err != nil {
		t.Fatal(err)
	}
	for _, k := range nativetab.Kernels {
		for _, suffix := range []string{"_moe", "_moe_wacc", "_moe_batch", "_f32", "_f32_resid", "_f32_bias"} {
			name := "gemv_" + k.Stem + suffix
			if r.fn[name], err = mod.Function(name); err != nil {
				t.Fatalf("Function(%s): %v", name, err)
			}
		}
	}
	r.tabs = mustAlloc[uint8](t, cx, nativetab.Bytes)
	if err := copyHtoD(context.Background(), r.tabs, r.blob); err != nil {
		t.Fatal(err)
	}
	return r
}

// nativeSlots is one tensor's stageKSlots experts on the device, with the routing buffers the kernels read.
type nativeSlots struct {
	x     *inkling2Expert
	w     *gc.Buffer[uint8]
	scale *gc.Buffer[float32]
	idx   *gc.Buffer[uint32] // idx[i] = i: launch slot i reads stacked slot i
	eid   *gc.Buffer[uint32] // the expert each stacked slot holds
	wgt   *gc.Buffer[float32]
}

func uploadNativeSlots(t testing.TB, r *nativeRig, x *inkling2Expert) *nativeSlots {
	t.Helper()
	bg := context.Background()
	per := x.out * x.rb
	host := make([]byte, 0, len(stageKSlots)*per)
	idx := make([]uint32, len(stageKSlots))
	eid := make([]uint32, len(stageKSlots))
	for i, e := range stageKSlots {
		host = append(host, x.expert(e)...)
		idx[i], eid[i] = uint32(i), uint32(e)
	}
	s := &nativeSlots{x: x,
		w: mustAlloc[uint8](t, r.cx, len(host)), scale: mustAlloc[float32](t, r.cx, x.nExp),
		idx: mustAlloc[uint32](t, r.cx, len(idx)), eid: mustAlloc[uint32](t, r.cx, len(eid)),
		wgt: mustAlloc[float32](t, r.cx, len(idx))}
	for _, e := range []error{copyHtoD(bg, s.w, host), copyHtoD(bg, s.scale, x.scale), copyHtoD(bg, s.idx, idx),
		copyHtoD(bg, s.eid, eid), copyHtoD(bg, s.wgt, slices.Repeat([]float32{1}, len(idx)))} {
		if e != nil {
			t.Fatal(e)
		}
	}
	return s
}

// nativeThreads and nativeRowsPerBlock are native_moe.cu's NATIVE_THREADS and NATIVE_ROWS_PER_BLOCK.
const nativeThreads, nativeRowsPerBlock = 256, 32

// launchNative launches s's kind through the entry its projection uses: the accumulating one for a down tensor.
func (r *nativeRig) launchNative(s *nativeSlots, a *gc.Buffer[float32], slot int, dst *gc.Buffer[float32]) error {
	return r.launchNativeEntry(s, a, slot, dst, s.x.down)
}

func (r *nativeRig) launchNativeEntry(s *nativeSlots, a *gc.Buffer[float32], slot int, dst *gc.Buffer[float32], wacc bool) error {
	k, ok := nativetab.Kernels[s.x.kind]
	if !ok {
		return fmt.Errorf("no native kernel for %s", s.x.kind)
	}
	name := "gemv_" + k.Stem + "_moe"
	if wacc {
		name += "_wacc"
	}
	cfg := gc.LaunchConfig{GridX: uint32((s.x.out + nativeRowsPerBlock - 1) / nativeRowsPerBlock), GridY: 1, GridZ: 1,
		BlockX: nativeThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32(k.SharedMem(s.x.k))}
	return r.fn[name].LaunchOn(context.Background(), r.stream, cfg, gc.Arg(s.w), gc.Arg(a), gc.Arg(r.tabs), gc.Arg(s.scale),
		gc.Arg(s.idx), gc.Arg(s.eid), gc.Arg(s.wgt), gc.ArgValue(int32(slot)), gc.ArgValue(int32(s.x.out)),
		gc.ArgValue(int32(s.x.out)), gc.ArgValue(int32(s.x.k/k.BlockElems)), gc.Arg(dst))
}

// stageKError is the registered metric: max over rows of |gpu − cpu| / Σ_k |w_k·a_k|, and the descriptive plain ratio
// over rows with |cpu| ≥ 1e-3·max|cpu|.
func stageKError(gpu, cpu, absDot []float32) (bound, plain float64, worst int) {
	var mx float64
	for _, c := range cpu {
		mx = math.Max(mx, math.Abs(float64(c)))
	}
	for n := range cpu {
		d := math.Abs(float64(gpu[n]) - float64(cpu[n]))
		if e := d / float64(absDot[n]); e > bound || math.IsNaN(e) {
			bound, worst = e, n
		}
		if c := math.Abs(float64(cpu[n])); c >= 1e-3*mx {
			plain = math.Max(plain, d/c)
		}
	}
	return
}

// TestNativeMoE_stageKCorrectness is IS3 P2's correctness gate, every native kind: expert 64 (at slot 1) of the real
// file's first tensor of each kind, every row, through the slot-indexed kernel its projection uses, against the CPU
// reference (linalg.WrapGGML + MatmulBT), within 1e-5 of Σ|w·a|. The accumulating entry must add exactly wgt·(the plain
// entry's result) to what dst held, and the kind's main table, shifted by a row, must fail the bar.
func TestNativeMoE_stageKCorrectness(t *testing.T) {
	g := openInkling2GGUF(t)
	defer g.Close()
	r := newNativeRig(t)
	bg := context.Background()
	const e, slot, bar = 64, 1, 1e-5
	if stageKSlots[slot] != e {
		t.Fatal("stageKSlots[1] must be the checked expert")
	}
	cases := []struct{ suffix, typ string }{
		{"ffn_gate_up_exps", "IQ2_S"}, {"ffn_gate_up_exps", "IQ2_XXS"}, {"ffn_gate_up_exps", "IQ2_XS"},
		{"ffn_gate_up_exps", "IQ1_S"}, {"ffn_down_exps", "NVFP4"}, {"ffn_down_exps", "Q2_0"}, {"ffn_down_exps", "MXFP4"},
	}
	for _, c := range cases {
		x := firstInkling2Expert(t, g, c.suffix, c.typ)
		w, err := linalg.WrapGGML(x.kind, x.expert(e), x.out, x.k, x.scale[e])
		if err != nil {
			t.Fatal(err)
		}
		a := stageKActivation(x.k)
		cpu := make([]float32, x.out)
		w.MatmulBT(a, cpu, 1)
		absDot := make([]float32, x.out)
		rowv := make([]float32, x.k)
		for n := range x.out {
			w.Row(n, rowv)
			var s float64
			for k, v := range rowv {
				s += math.Abs(float64(v) * float64(a[k]))
			}
			absDot[n] = float32(s)
		}
		s := uploadNativeSlots(t, r, x)
		dA := mustAlloc[float32](t, r.cx, x.k)
		dOut := mustAlloc[float32](t, r.cx, x.out)
		if err := copyHtoD(bg, dA, a); err != nil {
			t.Fatal(err)
		}
		run := func(wacc bool, pre, wgt float32) []float32 {
			if err := copyHtoD(bg, dOut, slices.Repeat([]float32{pre}, x.out)); err != nil {
				t.Fatal(err)
			}
			if err := copyHtoD(bg, s.wgt, slices.Repeat([]float32{wgt}, len(stageKSlots))); err != nil {
				t.Fatal(err)
			}
			if err := r.launchNativeEntry(s, dA, slot, dOut, wacc); err != nil {
				t.Fatal(err)
			}
			if err := r.stream.Synchronize(bg); err != nil {
				t.Fatal(err)
			}
			out := make([]float32, x.out)
			if err := gc.CopyDtoH(bg, out, dOut); err != nil {
				t.Fatal(err)
			}
			return out
		}
		plain := run(false, 0, 1)
		bound, rel, worst := stageKError(plain, cpu, absDot)
		t.Logf("%s (%s) expert %d at slot %d, scale %v: %d rows × K %d: max |gpu-cpu|/Σ|w·a| = %.3g (row %d), plain max rel = %.3g",
			x.name, c.typ, e, slot, x.scale[e], x.out, x.k, bound, worst, rel)
		if !(bound <= bar) {
			t.Errorf("%s: max |gpu-cpu|/Σ|w·a| = %.3g at row %d, over the registered %g", c.typ, bound, worst, bar)
		}
		// wgt 0.25 is a power of two, so wgt·s·acc is exactly 0.25 × the plain result.
		acc := run(true, 0.5, 0.25)
		for n := range acc {
			if want := 0.5 + 0.25*plain[n]; acc[n] != want {
				t.Fatalf("%s: the accumulating entry wrote %v at row %d, want 0.5 + 0.25·%v = %v", c.typ, acc[n], n, plain[n], want)
			}
		}

		// The mutation: the kind's main table shifted by one row, so every index reads its neighbour.
		tab := nativetab.Kernels[x.kind].Table
		mut := slices.Clone(r.blob)
		reg := mut[tab[0] : tab[0]+tab[1]]
		copy(reg, append(slices.Clone(reg[tab[2]:]), reg[:tab[2]]...))
		if err := copyHtoD(bg, r.tabs, mut); err != nil {
			t.Fatal(err)
		}
		mb, _, mw := stageKError(run(false, 0, 1), cpu, absDot)
		if err := copyHtoD(bg, r.tabs, r.blob); err != nil {
			t.Fatal(err)
		}
		t.Logf("%s mutation: max error %.3g (row %d)", c.typ, mb, mw)
		if mb <= bar {
			t.Errorf("%s: the mutated table still passes (%.3g ≤ %g): the gate cannot see a wrong table", c.typ, mb, bar)
		}
		for _, b := range []interface{ Close() error }{s.w, s.scale, s.idx, s.eid, s.wgt, dA, dOut} {
			_ = b.Close()
		}
	}
}

// TestNativeMoE_stageKTiming is IS3 P2's stage-K timing (registered in the notes repo's is3p2-registration.md): the
// native pair against today's int4 GEMVs on an int4 re-pack of the same 16 experts, 200 launches a cell cycling the
// slots, A B B A × 10 rounds, medians. A timed reading: set GOINFER_STAGEK_TIMING=1 and hold the exclusive timing lock.
func TestNativeMoE_stageKTiming(t *testing.T) {
	if os.Getenv("GOINFER_STAGEK_TIMING") == "" {
		t.Skip("stage K timing is a timed reading: set GOINFER_STAGEK_TIMING=1 and run under the exclusive timing lock")
	}
	g := openInkling2GGUF(t)
	defer g.Close()
	r := newNativeRig(t)
	bg := context.Background()
	moeMod, err := r.cx.LoadModule(moePTX)
	if err != nil {
		t.Fatal(err)
	}
	fMoE, err := moeMod.Function("gemv_w4a8_moe")
	if err != nil {
		t.Fatal(err)
	}
	fWacc, err := moeMod.Function("gemv_w4a8_moe_wacc")
	if err != nil {
		t.Fatal(err)
	}
	const launches, rounds = 200, 10
	nS := len(stageKSlots)
	type pair struct {
		name         string
		native, int4 func(slot int) error
	}
	var pairs []pair
	for _, c := range []struct{ suffix, typ string }{{"ffn_gate_up_exps", "IQ2_S"}, {"ffn_down_exps", "NVFP4"}} {
		x := firstInkling2Expert(t, g, c.suffix, c.typ)
		s := uploadNativeSlots(t, r, x)
		dA := mustAlloc[float32](t, r.cx, x.k)
		dOut := mustAlloc[float32](t, r.cx, x.out)
		if err := copyHtoD(bg, dA, stageKActivation(x.k)); err != nil {
			t.Fatal(err)
		}
		// The int4 arm: the same experts, dequantized by the reference and re-packed at group 32.
		mats := make([]linalg.WeightMat, nS)
		ptrs := make([]*linalg.WeightMat, nS)
		f := make([]float32, x.out*x.k)
		for i, e := range stageKSlots {
			w, err := linalg.WrapGGML(x.kind, x.expert(e), x.out, x.k, x.scale[e])
			if err != nil {
				t.Fatal(err)
			}
			for n := range x.out {
				w.Row(n, f[n*x.k:(n+1)*x.k])
			}
			mats[i] = linalg.QuantizeInt4(f, x.out, x.k, 32)
			ptrs[i] = &mats[i]
		}
		st, err := packWeightStack(ptrs...)
		if err != nil {
			t.Fatal(err)
		}
		dW := mustAlloc[uint32](t, r.cx, len(st.wpk))
		dGs := mustAlloc[uint16](t, r.cx, len(st.ws16))
		dAq := mustAlloc[int32](t, r.cx, x.k/4)
		dAs := mustAlloc[float32](t, r.cx, 1)
		act := make([]int32, x.k/4)
		for i := range act {
			act[i] = int32(0x01FF7F80 + i)
		}
		for _, e := range []error{copyHtoD(bg, dW, st.wpk), copyHtoD(bg, dGs, st.ws16), copyHtoD(bg, dAq, act), copyHtoD(bg, dAs, []float32{0.01})} {
			if e != nil {
				t.Fatal(e)
			}
		}
		cfg := gc.LaunchConfig{GridX: uint32((x.out + 7) / 8), GridY: 1, GridZ: 1, BlockX: 256, BlockY: 1, BlockZ: 1}
		kw, kg := x.k/8, x.k/32
		wacc := c.typ == "NVFP4"
		pairs = append(pairs, pair{
			name:   fmt.Sprintf("%s %dx%d", c.typ, x.out, x.k),
			native: func(slot int) error { return r.launchNative(s, dA, slot, dOut) },
			int4: func(slot int) error {
				if wacc {
					return fWacc.LaunchOn(bg, r.stream, cfg, gc.Arg(dW), gc.Arg(dAq), gc.Arg(dGs), gc.Arg(dAs),
						gc.Arg(s.idx), gc.Arg(s.wgt), gc.ArgValue(int32(slot)), gc.ArgValue(int32(x.out)),
						gc.ArgValue(int32(x.out)), gc.ArgValue(int32(kw)), gc.ArgValue(int32(kg)), gc.Arg(dOut))
				}
				return fMoE.LaunchOn(bg, r.stream, cfg, gc.Arg(dW), gc.Arg(dAq), gc.Arg(dGs), gc.Arg(dAs),
					gc.Arg(s.idx), gc.ArgValue(int32(slot)), gc.ArgValue(int32(x.out)),
					gc.ArgValue(int32(x.out)), gc.ArgValue(int32(kw)), gc.ArgValue(int32(kg)), gc.Arg(dOut))
			},
		})
	}
	cell := func(launch func(int) error) float64 {
		start, _ := r.cx.NewEvent()
		done, _ := r.cx.NewEvent()
		_ = start.Record(r.stream)
		for i := range launches {
			if err := launch(i % nS); err != nil {
				t.Fatal(err)
			}
		}
		_ = done.Record(r.stream)
		if err := r.stream.Synchronize(bg); err != nil {
			t.Fatal(err)
		}
		el, err := start.Elapsed(done)
		if err != nil {
			t.Fatal(err)
		}
		return float64(el) / float64(time.Microsecond) / launches
	}
	median := func(v []float64) float64 {
		v = slices.Clone(v)
		slices.Sort(v)
		return (v[len(v)/2-1] + v[len(v)/2]) / 2
	}
	var delta float64
	for _, p := range pairs {
		cell(p.int4) // warm-up, not recorded
		cell(p.native)
		var tI, tN []float64
		for rd := range rounds {
			a := cell(p.int4)
			b1 := cell(p.native)
			b2 := cell(p.native)
			a2 := cell(p.int4)
			tI, tN = append(tI, a, a2), append(tN, b1, b2)
			fmt.Fprintf(os.Stderr, "stageK %s round %d/%d: int4 %.2f %.2f µs, native %.2f %.2f µs\n", p.name, rd+1, rounds, a, a2, b1, b2)
		}
		mI, mN := median(tI), median(tN)
		delta += mN - mI
		t.Logf("%s: median per launch int4 %.2f µs (min %.2f max %.2f), native %.2f µs (min %.2f max %.2f), native − int4 = %+.2f µs",
			p.name, mI, slices.Min(tI), slices.Max(tI), mN, slices.Min(tN), slices.Max(tN), mN-mI)
	}
	ms := 384 * delta / 1000
	verdict := "GO"
	switch {
	case ms >= 14.4:
		verdict = "STOP"
	case ms >= 7.2:
		verdict = "PARK"
	}
	t.Logf("STAGE K: Δ = 384 × (per-lookup difference) = %.2f ms per token -> %s (GO < 7.2, PARK 7.2–14.4, STOP ≥ 14.4)", ms, verdict)
}

// TestNativeMoE_andDense_allTwelveSynthetic verifies every native_moe.cu MoE entry (_moe, _moe_wacc, _moe_batch)
// and dense entry (_f32, _f32_resid, _f32_bias) across all twelve nativetab.Kernels low-bit formats against aikit's
// linalg.WrapGGML float64 reference without requiring a real checkpoint on disk.
func TestNativeMoE_andDense_allTwelveSynthetic(t *testing.T) {
	r := newNativeRig(t)
	bg := context.Background()
	const bar = 1e-5
	rng := rand.New(rand.NewPCG(91, 211))

	kinds := []linalg.Kind{
		linalg.KindQ2_0, linalg.KindMXFP4, linalg.KindNVFP4, linalg.KindIQ1S, linalg.KindIQ1M,
		linalg.KindIQ2XXS, linalg.KindIQ2XS, linalg.KindIQ2S,
		linalg.KindIQ3XXS, linalg.KindIQ3S, linalg.KindIQ4NL, linalg.KindIQ4XS,
	}

	makeBlocks := func(kind linalg.Kind, nRows, K int) []byte {
		kinfo := nativetab.Kernels[kind]
		rb, ok := linalg.GGMLRowBytes(kind, K)
		if !ok {
			t.Fatalf("GGMLRowBytes(%s, %d) = false", kind, K)
		}
		raw := make([]byte, nRows*rb)
		for i := range raw {
			raw[i] = byte(rng.IntN(256))
		}
		nblk := K / kinfo.BlockElems
		bbytes := rb / nblk
		for row := range nRows {
			rr := raw[row*rb : (row+1)*rb]
			for b := range nblk {
				off := b * bbytes
				switch kind {
				case linalg.KindNVFP4:
					for s := range 4 {
						rr[off+s] = byte(0x28 + rng.IntN(8))
					}
				case linalg.KindMXFP4:
					rr[off] = byte(118 + rng.IntN(4))
				case linalg.KindIQ1M:
					rr[off+55] = (rr[off+55] & 0x8F) | 0x30
				default:
					rr[off+1] = (rr[off+1] & 0x1F) | 0x30
				}
			}
		}
		return raw
	}

	for _, kind := range kinds {
		t.Run(string(kind), func(t *testing.T) {
			kinfo := nativetab.Kernels[kind]
			N, K := 35, 512
			if kinfo.BlockElems == 32 {
				K = 256
			}
			outScale := float32(1.375)
			nExp := 3
			rawAll := makeBlocks(kind, nExp*N, K)
			rb, _ := linalg.GGMLRowBytes(kind, K)
			expRaw := rawAll[2*N*rb : 3*N*rb] // expert at slot 2
			wm, err := linalg.WrapGGML(kind, expRaw, N, K, outScale)
			if err != nil {
				t.Fatalf("WrapGGML: %v", err)
			}
			act := make([]float32, K)
			for i := range act {
				act[i] = float32(rng.NormFloat64()) * 0.5
			}
			ref := make([]float64, N)
			mag := make([]float64, N)
			rowBuf := make([]float32, K)
			for row := range N {
				wm.Row(row, rowBuf)
				for c := range K {
					p := float64(rowBuf[c]) * float64(act[c])
					ref[row] += p
					mag[row] += math.Abs(p)
				}
			}
			initVal := make([]float32, N)
			bias := make([]float32, N)
			for row := range N {
				initVal[row] = float32(rng.NormFloat64())
				bias[row] = float32(rng.NormFloat64()) * 0.5
			}

			dW := mustAlloc[uint8](t, r.cx, len(rawAll))
			dWExp := mustAlloc[uint8](t, r.cx, len(expRaw))
			dA := mustAlloc[float32](t, r.cx, K)
			dOut := mustAlloc[float32](t, r.cx, N)
			dWacc := mustAlloc[float32](t, r.cx, N)
			dBatch := mustAlloc[float32](t, r.cx, N)
			dDense := mustAlloc[float32](t, r.cx, N)
			dResid := mustAlloc[float32](t, r.cx, N)
			dBiasOut := mustAlloc[float32](t, r.cx, N)
			dBias := mustAlloc[float32](t, r.cx, N)
			dScales := mustAlloc[float32](t, r.cx, nExp)
			dIdx := mustAlloc[uint32](t, r.cx, 1)
			dEid := mustAlloc[uint32](t, r.cx, 1)
			dWgt := mustAlloc[float32](t, r.cx, 1)
			wgtVal := float32(0.625)
			for _, e := range []error{
				copyHtoD(bg, dW, rawAll), copyHtoD(bg, dWExp, expRaw), copyHtoD(bg, dA, act),
				copyHtoD(bg, dWacc, initVal), copyHtoD(bg, dResid, initVal), copyHtoD(bg, dBias, bias),
				copyHtoD(bg, dScales, []float32{0.5, outScale, 2.0}),
				copyHtoD(bg, dIdx, []uint32{2}), copyHtoD(bg, dEid, []uint32{1}),
				copyHtoD(bg, dWgt, []float32{wgtVal}),
			} {
				if e != nil {
					t.Fatal(e)
				}
			}

			gridX := uint32((N + nativeRowsPerBlock - 1) / nativeRowsPerBlock)
			moeCfg := gc.LaunchConfig{GridX: gridX, GridY: 1, GridZ: 1, BlockX: nativeThreads, BlockY: 1, BlockZ: 1,
				SharedMemBytes: uint32(kinfo.SharedMem(K))}
			denseCfg := gc.LaunchConfig{GridX: gridX, GridY: 1, GridZ: 1, BlockX: nativeThreads, BlockY: 1, BlockZ: 1,
				SharedMemBytes: uint32((kinfo.SharedBytes + 15) &^ 15)}
			kblocks := int32(K / kinfo.BlockElems)

			for _, err := range []error{
				r.fn["gemv_"+kinfo.Stem+"_moe"].LaunchOn(bg, r.stream, moeCfg,
					gc.Arg(dW), gc.Arg(dA), gc.Arg(r.tabs), gc.Arg(dScales), gc.Arg(dIdx), gc.Arg(dEid), gc.Arg(dWgt),
					gc.ArgValue(int32(0)), gc.ArgValue(int32(N)), gc.ArgValue(int32(N)), gc.ArgValue(kblocks), gc.Arg(dOut)),
				r.fn["gemv_"+kinfo.Stem+"_moe_wacc"].LaunchOn(bg, r.stream, moeCfg,
					gc.Arg(dW), gc.Arg(dA), gc.Arg(r.tabs), gc.Arg(dScales), gc.Arg(dIdx), gc.Arg(dEid), gc.Arg(dWgt),
					gc.ArgValue(int32(0)), gc.ArgValue(int32(N)), gc.ArgValue(int32(N)), gc.ArgValue(kblocks), gc.Arg(dWacc)),
				r.fn["gemv_"+kinfo.Stem+"_moe_batch"].LaunchOn(bg, r.stream, moeCfg,
					gc.Arg(dW), gc.Arg(dA), gc.Arg(r.tabs), gc.Arg(dScales), gc.Arg(dIdx), gc.Arg(dEid), gc.Arg(dWgt),
					gc.ArgValue(int32(N)), gc.ArgValue(int32(N)), gc.ArgValue(kblocks),
					gc.ArgValue(int32(K)), gc.ArgValue(int32(N)), gc.ArgValue(int32(1)), gc.ArgValue(uint32(0)), gc.Arg(dBatch)),
				r.fn["gemv_"+kinfo.Stem+"_f32"].LaunchOn(bg, r.stream, denseCfg,
					gc.Arg(dWExp), gc.Arg(dA), gc.Arg(r.tabs), gc.Arg(dDense), gc.ArgValue(int32(K)), gc.ArgValue(int32(N)), gc.ArgValue(outScale)),
				r.fn["gemv_"+kinfo.Stem+"_f32_resid"].LaunchOn(bg, r.stream, denseCfg,
					gc.Arg(dWExp), gc.Arg(dA), gc.Arg(r.tabs), gc.Arg(dResid), gc.ArgValue(int32(K)), gc.ArgValue(int32(N)), gc.ArgValue(outScale)),
				r.fn["gemv_"+kinfo.Stem+"_f32_bias"].LaunchOn(bg, r.stream, denseCfg,
					gc.Arg(dWExp), gc.Arg(dA), gc.Arg(r.tabs), gc.Arg(dBiasOut), gc.Arg(dBias), gc.ArgValue(int32(K)), gc.ArgValue(int32(N)), gc.ArgValue(outScale)),
			} {
				if err != nil {
					t.Fatalf("launch: %v", err)
				}
			}
			if err := r.stream.Synchronize(bg); err != nil {
				t.Fatalf("sync: %v", err)
			}

			gotMoE, gotWacc, gotBatch := make([]float32, N), make([]float32, N), make([]float32, N)
			gotDense, gotResid, gotBias := make([]float32, N), make([]float32, N), make([]float32, N)
			for _, e := range []error{
				gc.CopyDtoH(bg, gotMoE, dOut), gc.CopyDtoH(bg, gotWacc, dWacc), gc.CopyDtoH(bg, gotBatch, dBatch),
				gc.CopyDtoH(bg, gotDense, dDense), gc.CopyDtoH(bg, gotResid, dResid), gc.CopyDtoH(bg, gotBias, dBiasOut),
			} {
				if e != nil {
					t.Fatal(e)
				}
			}

			var worst float64
			for row := range N {
				m := math.Max(mag[row], 1e-30)
				worst = max(worst, math.Abs(float64(gotMoE[row])-ref[row])/m)
				worst = max(worst, math.Abs(float64(gotWacc[row])-(float64(initVal[row])+float64(wgtVal)*ref[row]))/(m+math.Abs(float64(initVal[row]))))
				worst = max(worst, math.Abs(float64(gotBatch[row])-float64(wgtVal)*ref[row])/m)
				worst = max(worst, math.Abs(float64(gotDense[row])-ref[row])/m)
				worst = max(worst, math.Abs(float64(gotResid[row])-(float64(initVal[row])+ref[row]))/(m+math.Abs(float64(initVal[row]))))
				worst = max(worst, math.Abs(float64(gotBias[row])-(ref[row]+float64(bias[row])))/(m+math.Abs(float64(bias[row]))))
			}
			t.Logf("%s: worstRel=%.2e (6 entries: _moe, _moe_wacc, _moe_batch, _f32, _f32_resid, _f32_bias)", kind, worst)
			if worst > bar {
				t.Errorf("%s: worst relative error = %.2e > %.0e", kind, worst, bar)
			}
		})
	}
}
