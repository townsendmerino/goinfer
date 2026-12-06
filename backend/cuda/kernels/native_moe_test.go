//go:build cuda

package kernels

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/embed"
	"github.com/townsendmerino/aikit/linalg"
)

// nativeTables are native_moe.cu's lookup tables, read back through aikit's public dequantization (WrapGGML + Row) so
// the kernels take the reference's own values rather than a second copy of ggml's tables.
type nativeTables struct {
	iq2sGrid []int8      // 1024 rows of 8 magnitudes
	e2m1     [16]float32 // the doubled e2m1 values
	ue4m3    [256]float32
}

func readNativeTables(t testing.TB) nativeTables {
	t.Helper()
	var tab nativeTables
	row := func(kind linalg.Kind, raw []byte, cols int) []float32 {
		w, err := linalg.WrapGGML(kind, raw, 1, cols, 1)
		if err != nil {
			t.Fatal(err)
		}
		dst := make([]float32, cols)
		w.Row(0, dst)
		return dst
	}
	// IQ2_S: d = 8 and every scale nibble 0 give db = 8·0.5·0.25 = 1, so each value is its grid magnitude. 32 blocks of
	// 32 groups cover the 1024 indices.
	raw := make([]byte, 32*82)
	for b := range 32 {
		blk := raw[b*82 : (b+1)*82]
		binary.LittleEndian.PutUint16(blk, 0x4800) // f16 8.0
		for k := range 32 {
			idx := b*32 + k
			blk[2+k] = byte(idx)
			blk[66+k/4] |= byte((idx>>8)&3) << (2 * (k % 4))
		}
	}
	vals := row(linalg.Kind("iq2_s"), raw, 32*256)
	tab.iq2sGrid = make([]int8, len(vals))
	for i, v := range vals {
		if v != float32(int8(v)) || v < 0 {
			t.Fatalf("IQ2_S grid value %d reads %v, not a non-negative int8", i, v)
		}
		tab.iq2sGrid[i] = int8(v)
	}
	// NVFP4 scales: nibble 1 is e2m1 1.0 doubled to 1, so each value is its sub-block's scale. 64 blocks of 4 scales
	// cover the 256 bytes.
	raw = make([]byte, 64*36)
	for b := range 64 {
		blk := raw[b*36 : (b+1)*36]
		for s := range 4 {
			blk[s] = byte(4*b + s)
		}
		for j := 4; j < 36; j++ {
			blk[j] = 0x11
		}
	}
	vals = row(linalg.Kind("nvfp4"), raw, 64*64)
	for x := range 256 {
		tab.ue4m3[x] = vals[(x/4)*64+(x%4)*16]
	}
	// NVFP4 values: under a power-of-two scale, element j of a sub-block is nibble j (low) and j+8 (high).
	x0 := -1
	for x, v := range tab.ue4m3 {
		if m, e := math.Frexp(float64(v)); v > 0 && m == 0.5 && e > -20 {
			x0 = x
			break
		}
	}
	if x0 < 0 {
		t.Fatal("no power-of-two ue4m3 scale")
	}
	blk := make([]byte, 36)
	for s := range 4 {
		blk[s] = byte(x0)
	}
	for j := range 8 {
		blk[4+j] = byte(j) | byte(j+8)<<4
	}
	vals = row(linalg.Kind("nvfp4"), blk, 64)
	for q := range 16 {
		tab.e2m1[q] = vals[q] / tab.ue4m3[x0]
		if tab.e2m1[q] != float32(int(tab.e2m1[q])) {
			t.Fatalf("e2m1 value %d reads %v, not an integer", q, tab.e2m1[q])
		}
	}
	return tab
}

// inkling2Expert is one expert tensor of the real file, with every expert's output scale.
type inkling2Expert struct {
	name       string
	kind       linalg.Kind
	raw        []byte // every expert, aliased to the mapping
	rb, out, k int    // row bytes, rows and columns per expert
	nExp       int
	scale      []float32 // per expert; all ones when the tensor has none
}

func (x *inkling2Expert) expert(e int) []byte { return x.raw[e*x.out*x.rb : (e+1)*x.out*x.rb] }

// firstInkling2Expert is the lowest layer's suffix tensor (ffn_gate_up_exps or ffn_down_exps) stored as typ.
func firstInkling2Expert(t testing.TB, g *embed.GGUFFile, suffix, typ string) *inkling2Expert {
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
	x := &inkling2Expert{name: cs[0].name, kind: kind, raw: raw, rb: rb, k: dims[0], out: dims[1], nExp: dims[2]}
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

func openInkling2GGUF(t testing.TB) *embed.GGUFFile {
	t.Helper()
	path := os.Getenv("GOINFER_INKLING2_GGUF")
	if path == "" {
		home, _ := os.UserHomeDir()
		path = filepath.Join(home, "models", "inkling-2-mini", "Inkling-2-Mini-UD-Q2_K_XL.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("Inkling 2 GGUF not present (%v); set GOINFER_INKLING2_GGUF", err)
	}
	g, err := embed.OpenGGUFMmap(path)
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
	fIQ2S  *gc.Function
	fNVFP4 *gc.Function
	tab    nativeTables
	grid   *gc.Buffer[int8]
	e2m1   *gc.Buffer[float32]
	ue4m3  *gc.Buffer[float32]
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
	r := &nativeRig{cx: cx, stream: mustStream(t, cx), tab: readNativeTables(t)}
	if r.fIQ2S, err = mod.Function("gemv_iq2s_moe"); err != nil {
		t.Fatal(err)
	}
	if r.fNVFP4, err = mod.Function("gemv_nvfp4_moe_wacc"); err != nil {
		t.Fatal(err)
	}
	bg := context.Background()
	r.grid = mustAlloc[int8](t, cx, len(r.tab.iq2sGrid))
	r.e2m1 = mustAlloc[float32](t, cx, 16)
	r.ue4m3 = mustAlloc[float32](t, cx, 256)
	for _, e := range []error{copyHtoD(bg, r.grid, r.tab.iq2sGrid), copyHtoD(bg, r.e2m1, r.tab.e2m1[:]), copyHtoD(bg, r.ue4m3, r.tab.ue4m3[:])} {
		if e != nil {
			t.Fatal(e)
		}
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
const nativeThreads, nativeRowsPerBlock = 512, 32

func (r *nativeRig) launchNative(s *nativeSlots, a *gc.Buffer[float32], slot int, dst *gc.Buffer[float32]) error {
	bg := context.Background()
	cfg := gc.LaunchConfig{GridX: uint32((s.x.out + nativeRowsPerBlock - 1) / nativeRowsPerBlock), GridY: 1, GridZ: 1, BlockX: nativeThreads, BlockY: 1, BlockZ: 1}
	switch s.x.kind {
	case "iq2_s":
		cfg.SharedMemBytes = uint32(s.x.k * 4)
		cfg.BlockX = nativeRowsPerBlock * 8 // IQ2S_THREADS: two rows per sixteen lanes
		return r.fIQ2S.LaunchOn(bg, r.stream, cfg, gc.Arg(s.w), gc.Arg(a), gc.Arg(r.grid), gc.Arg(s.scale),
			gc.Arg(s.idx), gc.Arg(s.eid), gc.ArgValue(int32(slot)), gc.ArgValue(int32(s.x.out)),
			gc.ArgValue(int32(s.x.out)), gc.ArgValue(int32(s.x.k/256)), gc.Arg(dst))
	case "nvfp4":
		cfg.BlockX = nativeRowsPerBlock * 8 // NVFP4_THREADS: two rows per sixteen lanes
		return r.fNVFP4.LaunchOn(bg, r.stream, cfg, gc.Arg(s.w), gc.Arg(a), gc.Arg(r.e2m1), gc.Arg(r.ue4m3),
			gc.Arg(s.scale), gc.Arg(s.idx), gc.Arg(s.eid), gc.Arg(s.wgt), gc.ArgValue(int32(slot)),
			gc.ArgValue(int32(s.x.out)), gc.ArgValue(int32(s.x.out)), gc.ArgValue(int32(s.x.k/64)), gc.Arg(dst))
	}
	return fmt.Errorf("no native kernel for %s", s.x.kind)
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

// TestNativeMoE_stageKCorrectness is IS3 P2's stage-K correctness gate: expert 64 of the real file's first IQ2_S
// gate‖up tensor and first NVFP4 down tensor, every row, through the slot-indexed kernels, against the CPU reference
// (linalg.WrapGGML + MatmulBT), each within 1e-5 of Σ|w·a|; a mutated table per kernel must fail the same bar.
func TestNativeMoE_stageKCorrectness(t *testing.T) {
	g := openInkling2GGUF(t)
	defer g.Close()
	r := newNativeRig(t)
	bg := context.Background()
	const e, slot, bar = 64, 1, 1e-5
	for _, c := range []struct{ suffix, typ string }{{"ffn_gate_up_exps", "IQ2_S"}, {"ffn_down_exps", "NVFP4"}} {
		x := firstInkling2Expert(t, g, c.suffix, c.typ)
		if stageKSlots[slot] != e {
			t.Fatal("stageKSlots[1] must be the checked expert")
		}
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
		run := func() []float32 {
			if err := copyHtoD(bg, dOut, make([]float32, x.out)); err != nil {
				t.Fatal(err)
			}
			if err := r.launchNative(s, dA, slot, dOut); err != nil {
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
		bound, plain, worst := stageKError(run(), cpu, absDot)
		t.Logf("%s (%s) expert %d at slot %d, scale %v: %d rows × K %d: max |gpu-cpu|/Σ|w·a| = %.3g (row %d), plain max rel = %.3g",
			x.name, c.typ, e, slot, x.scale[e], x.out, x.k, bound, worst, plain)
		if !(bound <= bar) {
			t.Errorf("%s: max |gpu-cpu|/Σ|w·a| = %.3g at row %d, over the registered %g", c.typ, bound, worst, bar)
		}

		// The mutation: a table entry row 0's first block reads, changed.
		blk0 := x.expert(e)[:x.rb]
		var restore func()
		switch c.typ {
		case "IQ2_S":
			idx := int(blk0[2]) | int(blk0[66]&3)<<8
			mut := slices.Clone(r.tab.iq2sGrid)
			copy(mut[idx*8:idx*8+8], r.tab.iq2sGrid[((idx+1)%1024)*8:((idx+1)%1024)*8+8])
			if err := copyHtoD(bg, r.grid, mut); err != nil {
				t.Fatal(err)
			}
			restore = func() { _ = copyHtoD(bg, r.grid, r.tab.iq2sGrid) }
		case "NVFP4":
			mut := r.tab.ue4m3
			mut[blk0[1]] = 0 // sub-block 1's scale, dropped
			if err := copyHtoD(bg, r.ue4m3, mut[:]); err != nil {
				t.Fatal(err)
			}
			restore = func() { _ = copyHtoD(bg, r.ue4m3, r.tab.ue4m3[:]) }
		}
		mb, _, mw := stageKError(run(), cpu, absDot)
		restore()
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
