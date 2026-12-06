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

// The table blob native_moe.cu's kernels read (its NTAB_* offsets), built from aikit's public dequantization: each
// table is read back through linalg.WrapGGML + Row on blocks crafted so a value is exactly one table entry.
const (
	ntabIQ2S, ntabIQ2XXS, ntabIQ2XS, ntabIQ1S = 0, 8192, 10240, 14336
	ntabKSigns, ntabE2M1, ntabUE4M3, ntabE8M0 = 30720, 30848, 30912, 31936
	ntabQ20, ntabBytes                        = 32960, 32976
)

// nativeKernels is each kind's entry stem, its shared tables' bytes (rounded to 16) and whether it stages the activation.
var nativeKernels = map[linalg.Kind]struct {
	stem      string
	smem      int
	sharedAct bool
	tab       [3]int // the mutation: offset, bytes and row size of the table the kind reads most
}{
	"iq2_s":   {"iq2s", 8192, true, [3]int{ntabIQ2S, 8192, 8}},
	"iq2_xxs": {"iq2xxs", 2176, true, [3]int{ntabIQ2XXS, 2048, 8}},
	"iq2_xs":  {"iq2xs", 4224, true, [3]int{ntabIQ2XS, 4096, 8}},
	"iq1_s":   {"iq1s", 16384, true, [3]int{ntabIQ1S, 16384, 8}},
	"nvfp4":   {"nvfp4", 1088, false, [3]int{ntabE2M1, 64, 4}},
	"mxfp4":   {"mxfp4", 1088, false, [3]int{ntabE8M0, 1024, 4}},
	"q2_0":    {"q2_0", 16, false, [3]int{ntabQ20, 16, 4}},
}

func nativeTabBlob(t testing.TB) []byte {
	t.Helper()
	blob := make([]byte, ntabBytes)
	row := func(kind linalg.Kind, raw []byte, cols int) []float32 {
		w, err := linalg.WrapGGML(kind, raw, 1, cols, 1)
		if err != nil {
			t.Fatal(err)
		}
		dst := make([]float32, cols)
		w.Row(0, dst)
		return dst
	}
	putF := func(off int, v float32) { binary.LittleEndian.PutUint32(blob[off:], math.Float32bits(v)) }
	// grid writes n grid rows read as vals (value i is entry i, plus off) into blob at at, checking they are integers.
	grid := func(name string, at int, vals []float32, off float32, n int) {
		for i := range n * 8 {
			v := vals[i] - off
			if v != float32(int8(v)) {
				t.Fatalf("%s grid value %d reads %v, not an int8", name, i, vals[i])
			}
			blob[at+i] = byte(int8(v))
		}
	}
	const f16one, f16eight = 0x3C00, 0x4800
	// IQ2_S: d = 8, scales 0 give db = 8·0.5·0.25 = 1; no sign bits.
	raw := make([]byte, 32*82)
	for b := range 32 {
		blk := raw[b*82 : (b+1)*82]
		binary.LittleEndian.PutUint16(blk, f16eight)
		for k := range 32 {
			idx := b*32 + k
			blk[2+k] = byte(idx)
			blk[66+k/4] |= byte((idx>>8)&3) << (2 * (k % 4))
		}
	}
	grid("IQ2_S", ntabIQ2S, row("iq2_s", raw, 32*256), 0, 1024)
	// IQ2_XXS: four grid bytes per sub-block, the u32 after them 0 (sign index 0, scale 0): db = 1.
	raw = make([]byte, 8*66)
	for b := range 8 {
		blk := raw[b*66 : (b+1)*66]
		binary.LittleEndian.PutUint16(blk, f16eight)
		for ib := range 8 {
			for l := range 4 {
				blk[2+8*ib+l] = byte(b*32 + ib*4 + l)
			}
		}
	}
	grid("IQ2_XXS", ntabIQ2XXS, row("iq2_xxs", raw, 8*256), 0, 256)
	// IQ2_XS: a u16 per group holding the grid index, sign index 0; scales 0.
	raw = make([]byte, 16*74)
	for b := range 16 {
		blk := raw[b*74 : (b+1)*74]
		binary.LittleEndian.PutUint16(blk, f16eight)
		for k := range 32 {
			binary.LittleEndian.PutUint16(blk[2+2*k:], uint16(b*32+k))
		}
	}
	grid("IQ2_XS", ntabIQ2XS, row("iq2_xs", raw, 16*256), 0, 512)
	// IQ1_S: d = 1, scale 0 (dl = 1), delta +0.125: each value is grid + 0.125.
	raw = make([]byte, 64*50)
	for b := range 64 {
		blk := raw[b*50 : (b+1)*50]
		binary.LittleEndian.PutUint16(blk, f16one)
		for ib := range 8 {
			var qh uint16
			for l := range 4 {
				idx := b*32 + ib*4 + l
				blk[2+4*ib+l] = byte(idx)
				qh |= uint16((idx>>8)&7) << (3 * l)
			}
			binary.LittleEndian.PutUint16(blk[34+2*ib:], qh)
		}
	}
	grid("IQ1_S", ntabIQ1S, row("iq1_s", raw, 64*256), 0.125, 2048)
	// ksigns: IQ2_XXS groups on a grid row with no zero entry, sign index s on group s.
	g0 := -1
	for r := range 256 {
		nz := true
		for e := range 8 {
			nz = nz && blob[ntabIQ2XXS+8*r+e] != 0
		}
		if nz {
			g0 = r
			break
		}
	}
	if g0 < 0 {
		t.Fatal("no IQ2_XXS grid row without a zero")
	}
	raw = make([]byte, 4*66)
	for b := range 4 {
		blk := raw[b*66 : (b+1)*66]
		binary.LittleEndian.PutUint16(blk, f16eight)
		for ib := range 8 {
			var aux uint32
			for l := range 4 {
				blk[2+8*ib+l] = byte(g0)
				aux |= uint32(b*32+ib*4+l) << (7 * l)
			}
			binary.LittleEndian.PutUint32(blk[2+8*ib+4:], aux)
		}
	}
	vals := row("iq2_xxs", raw, 4*256)
	for s := range 128 {
		var sb byte
		for e := range 8 {
			if math.Signbit(float64(vals[8*s+e])) {
				sb |= 1 << e
			}
		}
		blob[ntabKSigns+s] = sb
	}
	// NVFP4 scales: nibble 1 is e2m1 1.0 doubled to 1, so each value is its sub-block's scale.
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
	vals = row("nvfp4", raw, 64*64)
	var ue4m3 [256]float32
	for x := range 256 {
		ue4m3[x] = vals[(x/4)*64+(x%4)*16]
		putF(ntabUE4M3+4*x, ue4m3[x])
	}
	// e2m1: under a power-of-two scale, element j of a sub-block is nibble j (low) and j+8 (high).
	x0 := -1
	for x, v := range ue4m3 {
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
	vals = row("nvfp4", blk, 64)
	for q := range 16 {
		v := vals[q] / ue4m3[x0]
		if v != float32(int(v)) {
			t.Fatalf("e2m1 value %d reads %v, not an integer", q, v)
		}
		putF(ntabE2M1+4*q, v)
	}
	// MXFP4 scales: nibble 1 again, one block per scale byte.
	raw = make([]byte, 256*17)
	for x := range 256 {
		raw[x*17] = byte(x)
		for j := 1; j < 17; j++ {
			raw[x*17+j] = 0x11
		}
	}
	vals = row("mxfp4", raw, 256*32)
	for x := range 256 {
		putF(ntabE8M0+4*x, vals[x*32])
	}
	// Q2_0 levels: d = 1, codes 0..3 in the first byte.
	blk = make([]byte, 18)
	binary.LittleEndian.PutUint16(blk, f16one)
	blk[2] = 0b11100100
	vals = row("q2_0", blk, 64)
	for c := range 4 {
		putF(ntabQ20+4*c, vals[c])
	}
	return blob
}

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
	r := &nativeRig{cx: cx, stream: mustStream(t, cx), fn: map[string]*gc.Function{}, blob: nativeTabBlob(t)}
	for _, k := range nativeKernels {
		for _, name := range []string{"gemv_" + k.stem + "_moe", "gemv_" + k.stem + "_moe_wacc"} {
			if r.fn[name], err = mod.Function(name); err != nil {
				t.Fatalf("Function(%s): %v", name, err)
			}
		}
	}
	r.tabs = mustAlloc[uint8](t, cx, ntabBytes)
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
	k, ok := nativeKernels[s.x.kind]
	if !ok {
		return fmt.Errorf("no native kernel for %s", s.x.kind)
	}
	name := "gemv_" + k.stem + "_moe"
	if wacc {
		name += "_wacc"
	}
	smem := k.smem
	if k.sharedAct {
		smem += 4 * s.x.k
	}
	blockElems := map[linalg.Kind]int{"iq2_s": 256, "iq2_xxs": 256, "iq2_xs": 256, "iq1_s": 256, "nvfp4": 64, "mxfp4": 32, "q2_0": 64}[s.x.kind]
	cfg := gc.LaunchConfig{GridX: uint32((s.x.out + nativeRowsPerBlock - 1) / nativeRowsPerBlock), GridY: 1, GridZ: 1,
		BlockX: nativeThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: uint32(smem)}
	return r.fn[name].LaunchOn(context.Background(), r.stream, cfg, gc.Arg(s.w), gc.Arg(a), gc.Arg(r.tabs), gc.Arg(s.scale),
		gc.Arg(s.idx), gc.Arg(s.eid), gc.Arg(s.wgt), gc.ArgValue(int32(slot)), gc.ArgValue(int32(s.x.out)),
		gc.ArgValue(int32(s.x.out)), gc.ArgValue(int32(s.x.k/blockElems)), gc.Arg(dst))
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
		tab := nativeKernels[x.kind].tab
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
