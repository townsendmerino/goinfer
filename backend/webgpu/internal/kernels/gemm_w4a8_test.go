//go:build gpu

package kernels

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
)

// w4Case is one random int4 projection with M quantized activation rows.
type w4Case struct {
	N, K, M int
	rm      *ResidentW4A8
	act     []int8 // [M, kp], zero past K
	aScales []float32
}

func newW4Case(t *testing.T, c *Context, rng *rand.Rand, N, K, M int) *w4Case {
	t.Helper()
	kp := PadK32(K)
	ng := kp / W4a8GroupSize
	nib := make([]uint8, N*K)
	for i := range nib {
		nib[i] = uint8(rng.Intn(16))
	}
	scales := make([]float32, N*ng)
	for i := range scales {
		scales[i] = 0.01 + rng.Float32()*0.05
	}
	rm, err := c.UploadW4A8(nib, scales, N, K)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(rm.Release)
	w := &w4Case{N: N, K: K, M: M, rm: rm, act: make([]int8, M*kp), aScales: make([]float32, M)}
	for m := range M {
		for k := range K {
			w.act[m*kp+k] = int8(rng.Intn(255) - 127)
		}
		w.aScales[m] = 0.005 + rng.Float32()*0.02
	}
	return w
}

// w4Encode runs enc's dispatches on a fresh encoder and returns dst's n floats.
func w4Encode(t *testing.T, c *Context, n int, enc func(dst *wgpu.Buffer, uni func([]uint32) *wgpu.Buffer, bind func(*wgpu.BindGroupLayout, ...*wgpu.Buffer) *wgpu.BindGroup, disp func(*wgpu.ComputePipeline, *wgpu.BindGroup, uint32, uint32))) []float32 {
	t.Helper()
	var keep []func()
	defer func() {
		for _, f := range keep {
			f()
		}
	}()
	dev := c.device
	dst, err := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: uint64(n * 4), Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopySrc})
	if err != nil {
		t.Fatal(err)
	}
	keep = append(keep, dst.Release)
	stag, err := dev.TryCreateBuffer(&wgpu.BufferDescriptor{Size: uint64(n * 4), Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst})
	if err != nil {
		t.Fatal(err)
	}
	keep = append(keep, stag.Release)
	e, err := dev.TryCreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Release()
	uni := func(v []uint32) *wgpu.Buffer {
		b, err := dev.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(v), Usage: wgpu.BufferUsageUniform})
		if err != nil {
			t.Fatal(err)
		}
		keep = append(keep, b.Release)
		return b
	}
	bind := func(layout *wgpu.BindGroupLayout, bufs ...*wgpu.Buffer) *wgpu.BindGroup {
		es := make([]wgpu.BindGroupEntry, len(bufs))
		for i, b := range bufs {
			es[i] = wgpu.BindGroupEntry{Binding: uint32(i), Buffer: b, Size: b.GetSize()}
		}
		bg, err := dev.TryCreateBindGroup(&wgpu.BindGroupDescriptor{Layout: layout, Entries: es})
		if err != nil {
			t.Fatal(err)
		}
		keep = append(keep, bg.Release)
		return bg
	}
	disp := func(pl *wgpu.ComputePipeline, bg *wgpu.BindGroup, gx, gy uint32) {
		pass := e.BeginComputePass(nil)
		pass.SetPipeline(pl)
		pass.SetBindGroup(0, bg, nil)
		pass.DispatchWorkgroups(gx, gy, 1)
		if err := pass.TryEnd(); err != nil {
			t.Fatal(err)
		}
		pass.Release()
	}
	enc(dst, uni, bind, disp)
	if err := e.TryCopyBufferToBuffer(dst, 0, stag, 0, uint64(n*4)); err != nil {
		t.Fatal(err)
	}
	cmd, err := e.TryFinish(nil)
	if err != nil {
		t.Fatal(err)
	}
	c.queue.Submit(cmd)
	cmd.Release()
	st := wgpu.MapAsyncStatus(0)
	if err := stag.TryMapAsync(wgpu.MapModeRead, 0, uint64(n*4), func(s wgpu.MapAsyncStatus) { st = s }); err != nil {
		t.Fatal(err)
	}
	c.device.Poll(true, nil)
	if st != wgpu.MapAsyncStatusSuccess {
		t.Fatalf("map failed: %v", st)
	}
	out := make([]float32, n)
	copy(out, wgpu.FromBytes[float32](stag.GetMappedRange(0, uint(n*4))))
	if err := stag.TryUnmap(); err != nil {
		t.Fatal(err)
	}
	return out
}

func (w *w4Case) storage(t *testing.T, c *Context, contents []byte) *wgpu.Buffer {
	t.Helper()
	b, err := c.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: contents, Usage: wgpu.BufferUsageStorage})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Release)
	return b
}

// single is the reference: each row through gemvW4A8ShaderWGSL on its own.
func (w *w4Case) single(t *testing.T, c *Context) []float32 {
	t.Helper()
	kp := w.rm.kp
	out := make([]float32, 0, w.M*w.N)
	for m := range w.M {
		aq := w.storage(t, c, wgpu.ToBytes(packInt8(w.act[m*kp:(m+1)*kp], 1, kp)))
		as := w.storage(t, c, wgpu.ToBytes(w.aScales[m:m+1]))
		out = append(out, w4Encode(t, c, w.N, func(dst *wgpu.Buffer, uni func([]uint32) *wgpu.Buffer, bind func(*wgpu.BindGroupLayout, ...*wgpu.Buffer) *wgpu.BindGroup, disp func(*wgpu.ComputePipeline, *wgpu.BindGroup, uint32, uint32)) {
			gx, gy := GemvGrid(w.N)
			disp(c.gemvW4Pipeline, bind(c.gemvW4Layout, aq, w.rm.bq, as, w.rm.bScales, dst, uni([]uint32{1, uint32(kp), uint32(w.N), 0})), gx, gy)
		})...)
	}
	return out
}

// multi is all M rows through kind's kernel as built in p.
func (w *w4Case) multi(t *testing.T, c *Context, kind W4MultiKind, p tiledPipes) []float32 {
	t.Helper()
	aq := w.storage(t, c, wgpu.ToBytes(packInt8(w.act, w.M, w.rm.kp)))
	as := w.storage(t, c, wgpu.ToBytes(w.aScales))
	return w4Encode(t, c, w.M*w.N, func(dst *wgpu.Buffer, uni func([]uint32) *wgpu.Buffer, bind func(*wgpu.BindGroupLayout, ...*wgpu.Buffer) *wgpu.BindGroup, disp func(*wgpu.ComputePipeline, *wgpu.BindGroup, uint32, uint32)) {
		encodeW4Multi(kind, p, w.rm, w.M, aq, as, dst, uni, bind, disp)
	})
}

// w4Grade grades got against the single-row reference: every output of every row equal bit for bit. It returns "" on
// a pass.
func w4Grade(ref, got []float32, M, N int) string {
	for m := range M {
		var worst float64
		bits := 0
		for n := range N {
			r, g := ref[m*N+n], got[m*N+n]
			if math.Float32bits(r) != math.Float32bits(g) {
				bits++
				if d := math.Abs(float64(r) - float64(g)); !(d <= worst) { // a NaN difference counts as the worst
					worst = d
				}
			}
		}
		if bits != 0 {
			return fmt.Sprintf("row %d: %d of %d outputs differ in their bits (max |diff| %.3g)", m, bits, N, worst)
		}
	}
	return ""
}

// G-S12.4b-1a: both multi-row int4 kernels against the single-row
// kernel on the same quantized rows, over aligned and ragged K and N and row counts on both sides of a 16-row block and
// a 64-row tile.
func TestW4Multi_matchesSingleRow(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() }) // after the cases' own cleanups, which release their weights
	c.w4InOrder = false             // the order this test is about, whatever the adapter's default
	if err := c.ensureGEMVW4(); err != nil {
		t.Fatal(err)
	}
	if err := c.ensureW4Multi(); err != nil {
		t.Fatal(err)
	}
	forms := w4FormPipes(t, c, wgsl.W4TiledForms())
	shapes := []struct{ N, K int }{
		{256, 128},  // aligned: 4 groups
		{131, 100},  // ragged N and K: 4 groups, the last padded
		{64, 96},    // 3 groups: most lanes of the sum's tree are empty
		{200, 4160}, // 130 groups: lanes with one, two and three groups
		{70, 6144},  // 192 groups: three groups a lane, a real feed-forward width
	}
	for _, sh := range shapes {
		for _, M := range []int{1, 5, 16, 17, 300} {
			rng := rand.New(rand.NewSource(int64(sh.N*100003 + sh.K*101 + M)))
			w := newW4Case(t, c, rng, sh.N, sh.K, M)
			ref := w.single(t, c)
			for _, kind := range []W4MultiKind{W4MultiRows, W4MultiTiled} {
				got := w.multi(t, c, kind, c.w4Multi[kind])
				if why := w4Grade(ref, got, M, sh.N); why != "" {
					t.Errorf("%s N=%d K=%d M=%d: %s", kind, sh.N, sh.K, M, why)
				}
			}
			for f, p := range forms {
				if why := w4Grade(ref, w.multi(t, c, W4MultiTiled, p), M, sh.N); why != "" {
					t.Errorf("tiled form %s N=%d K=%d M=%d: %s", f, sh.N, sh.K, M, why)
				}
			}
		}
	}
}

// w4FormPipes compiles the forms of the tiled kernel that this adapter's compiler takes.
func w4FormPipes(t *testing.T, c *Context, forms []wgsl.W4TiledForm) map[wgsl.W4TiledForm]tiledPipes {
	t.Helper()
	ps := map[wgsl.W4TiledForm]tiledPipes{}
	for _, f := range forms {
		if f.Dot == wgsl.W4DotPacked && !c.hasDP4A {
			t.Logf("form %s: this adapter has no dot4I8Packed", f)
			continue
		}
		sh, pl, layout, err := c.mkPipeline("w4-form-"+f.String(), wgsl.MatmulTiledW4A8(f))
		if err != nil {
			t.Fatalf("form %s: %v", f, err)
		}
		ps[f] = tiledPipes{sh: sh, Pl: pl, Layout: layout}
	}
	return ps
}

// The widest group sum the int4 format allows, in both signs, through every form of the tiled kernel. A form that sums
// in f32 is exact only while a group's sum stays within f32's integers.
func TestW4Tiled_extremeGroups(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	if err := c.ensureGEMVW4(); err != nil {
		t.Fatal(err)
	}
	const N, K, M = 66, 224, 65
	w := newW4Case(t, c, rand.New(rand.NewSource(11)), N, K, M)
	nib := make([]uint8, N*K) // all -8
	scales := make([]float32, N*PadK32(K)/W4a8GroupSize)
	for i := range scales {
		scales[i] = 0.01 + float32(i%97)*0.0005
	}
	rm, err := c.UploadW4A8(nib, scales, N, K)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(rm.Release)
	w.rm = rm
	for m := range M {
		for k := range K {
			w.act[m*rm.kp+k] = int8(127 - 255*(m&1)) // 127 or -128
		}
	}
	c.w4InOrder = true
	if err := c.ensureW4Multi(); err != nil {
		t.Fatal(err)
	}
	for _, order := range []struct {
		ref   []float32
		forms []wgsl.W4TiledForm
	}{
		{w.single(t, c), wgsl.W4TiledForms()},
		{w.multi(t, c, W4MultiRows, c.w4Multi[W4MultiRows]), wgsl.W4InOrderForms()},
	} {
		for f, p := range w4FormPipes(t, c, order.forms) {
			if why := w4Grade(order.ref, w.multi(t, c, W4MultiTiled, p), M, N); why != "" {
				t.Errorf("form %s: %s", f, why)
			}
		}
	}
}

// The in-order kernels are the same sum in another order. The row-shaped one and every form of the tiled one give each other's bits at every
// row count, so a prefill does not depend on how it was cut, and both stay within a few units in the last place of the
// single-row kernel. A defect planted in either fails both checks.
func TestW4InOrder(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	c.w4InOrder = true
	if err := c.ensureGEMVW4(); err != nil {
		t.Fatal(err)
	}
	if err := c.ensureW4Multi(); err != nil {
		t.Fatal(err)
	}
	forms := w4FormPipes(t, c, wgsl.W4InOrderForms())
	const bar = 2e-6
	far := func(ref, got []float32) (rel float64, differ int) {
		var most, worst float64
		for i := range ref {
			most = math.Max(most, math.Abs(float64(ref[i])))
			if d := math.Abs(float64(got[i]) - float64(ref[i])); !(d <= worst) {
				worst = d
			}
			if math.Float32bits(ref[i]) != math.Float32bits(got[i]) {
				differ++
			}
		}
		return worst / most, differ
	}
	moved := 0
	for _, sh := range []struct{ N, K int }{{131, 100}, {64, 96}, {200, 4160}, {70, 6144}} {
		for _, M := range []int{1, 5, 16, 17, 70} {
			w := newW4Case(t, c, rand.New(rand.NewSource(int64(sh.N+sh.K+M))), sh.N, sh.K, M)
			rows, tiled := w.multi(t, c, W4MultiRows, c.w4Multi[W4MultiRows]), w.multi(t, c, W4MultiTiled, c.w4Multi[W4MultiTiled])
			if why := w4Grade(tiled, rows, M, sh.N); why != "" {
				t.Errorf("%+v M=%d: the row-shaped kernel against the tiled one: %s", sh, M, why)
			}
			for f, p := range forms {
				if why := w4Grade(rows, w.multi(t, c, W4MultiTiled, p), M, sh.N); why != "" {
					t.Errorf("%+v M=%d: tiled form %s against the row-shaped kernel: %s", sh, M, f, why)
				}
			}
			rel, differ := far(w.single(t, c), tiled)
			moved += differ
			if !(rel <= bar) {
				t.Errorf("%+v M=%d: max |diff| is %.3g of the largest output, want at most %.0e", sh, M, rel, bar)
			}
		}
	}
	if moved == 0 {
		t.Error("no output's bits differ from the single-row kernel's: this is not another order of summation")
	}
	rowsSrc, _ := c.w4MultiSource(W4MultiRows)
	type source struct {
		name, code string
		kind       W4MultiKind
	}
	tiled := func(f wgsl.W4TiledForm) source { return source{f.String(), wgsl.MatmulTiledW4A8(f), W4MultiTiled} }
	rows := source{"rows", rowsSrc, W4MultiRows}
	half := tiled(wgsl.W4TiledForm{Dot: wgsl.W4DotHalf, Tree: wgsl.W4InOrder})
	pair := tiled(wgsl.W4TiledForm{Dot: wgsl.W4DotUnpacked, Tree: wgsl.W4InOrder})
	even := newW4Case(t, c, rand.New(rand.NewSource(5)), 70, 6144, 64)
	odd := newW4Case(t, c, rand.New(rand.NewSource(6)), 64, 96, 64) // the last pair of groups has one group
	for _, d := range []struct {
		src            source
		w              *w4Case
		name, old, new string
	}{
		{half, even, "every other group skipped", "const STRIDE: u32 = 1u;", "const STRIDE: u32 = 2u;"},
		{half, even, "a group's scale from its neighbor", "let si = bc * ng + gs;", "let si = bc * ng + (gs ^ 1u);"},
		{half, even, "the last row block's sum from the block above", "a7 = vals(As[ab + 56u])", "a7 = vals(As[ab + 48u])"},
		{pair, even, "the second group of a pair dropped", "v < GROUPS;", "v < 1u;"},
		{pair, even, "both groups of a pair scaled by the first", "let sb = v * BN + lid.x;", "let sb = lid.x;"},
		{src: pair, w: odd, name: "a group past the row's last staged from the next row"},
		{rows, even, "the last group of every 64 dropped", "min(ng - g0, 64u)", "min(ng - g0, 63u)"},
		{rows, even, "a group's scale from its neighbor", "* gs[i];", "* gs[i ^ 1u];"},
	} {
		code := d.src.code
		if d.w == odd {
			for _, guard := range []string{" && g + v / 2u < ng", " && gs < ng"} {
				if strings.Count(code, guard) != 1 {
					t.Fatalf("%s: the guard %q appears %d times", d.src.name, guard, strings.Count(code, guard))
				}
				code = strings.Replace(code, guard, "", 1)
			}
		} else {
			if strings.Count(code, d.old) != 1 {
				t.Fatalf("%s, %s: the text to edit appears %d times", d.src.name, d.name, strings.Count(code, d.old))
			}
			code = strings.Replace(code, d.old, d.new, 1)
		}
		build := func(name, code string) tiledPipes {
			sh, pl, layout, err := c.mkPipeline(name, code)
			if err != nil {
				t.Fatal(err)
			}
			return tiledPipes{sh: sh, Pl: pl, Layout: layout}
		}
		good := d.w.multi(t, c, d.src.kind, build("w4-good", d.src.code))
		got := d.w.multi(t, c, d.src.kind, build("w4-defect", code))
		if rel, _ := far(d.w.single(t, c), got); rel <= bar {
			t.Errorf("%s, %s: the bar stayed green", d.src.name, d.name)
		}
		if w4Grade(good, got, d.w.M, d.w.N) == "" {
			t.Errorf("%s, %s: the bit comparison stayed green", d.src.name, d.name)
		}
	}
}

// Index order is on for the three adapter families whose prefill passed the fidelity gate with it, and for no other.
func TestW4InOrderFor(t *testing.T) {
	for _, tc := range []struct {
		name    string
		backend wgpu.BackendType
		vendor  uint32
		want    bool
	}{
		{"Metal", wgpu.BackendTypeMetal, 0, true},
		{"NVIDIA, Vulkan", wgpu.BackendTypeVulkan, vendorNVIDIA, true},
		{"NVIDIA, D3D12", wgpu.BackendTypeD3D12, vendorNVIDIA, false},
		{"Intel, Vulkan", wgpu.BackendTypeVulkan, vendorIntel, true},
		{"Intel, D3D12", wgpu.BackendTypeD3D12, vendorIntel, false},
		{"AMD, Vulkan", wgpu.BackendTypeVulkan, 0x1002, false},
	} {
		if got := w4InOrderFor(tc.backend, tc.vendor); got != tc.want {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}

// Each adapter family gets the form measured fastest on it, and an adapter nobody has timed the integer dot and stack.
func TestW4TiledFormFor(t *testing.T) {
	for _, tc := range []struct {
		name            string
		backend         wgpu.BackendType
		vendor          uint32
		packed, inOrder bool
		want            wgsl.W4TiledForm
	}{
		{"Metal, no vendor id", wgpu.BackendTypeMetal, 0, true, true, wgsl.W4TiledForm{Dot: wgsl.W4DotHalf, Tree: wgsl.W4InOrder}},
		{"NVIDIA, Vulkan", wgpu.BackendTypeVulkan, vendorNVIDIA, true, true, wgsl.W4TiledForm{Dot: wgsl.W4DotPacked, Tree: wgsl.W4InOrder}},
		{"NVIDIA, Vulkan, no packed dot", wgpu.BackendTypeVulkan, vendorNVIDIA, false, true, wgsl.W4TiledForm{Dot: wgsl.W4DotUnpacked, Tree: wgsl.W4InOrder}},
		{"NVIDIA, D3D12", wgpu.BackendTypeD3D12, vendorNVIDIA, true, false, wgsl.W4TiledForm{Dot: wgsl.W4DotPacked}},
		{"Intel, D3D12", wgpu.BackendTypeD3D12, vendorIntel, true, false, wgsl.W4TiledForm{Dot: wgsl.W4DotFloat, Tree: wgsl.W4TreeNamed}},
		{"Intel, Vulkan", wgpu.BackendTypeVulkan, vendorIntel, true, true, wgsl.W4TiledForm{Dot: wgsl.W4DotHalf, Tree: wgsl.W4InOrder}},
		{"AMD, Vulkan, untimed", wgpu.BackendTypeVulkan, 0x1002, true, false, wgsl.W4TiledForm{Dot: wgsl.W4DotPacked}},
		{"unknown, no packed dot", wgpu.BackendTypeVulkan, 0xffff, false, false, wgsl.W4TiledForm{Dot: wgsl.W4DotUnpacked}},
	} {
		if got := w4TiledFormFor(tc.backend, tc.vendor, tc.packed, tc.inOrder); got != tc.want {
			t.Errorf("%s: %s, want %s", tc.name, got, tc.want)
		}
	}
}

// w4Defects are the planted defects of G-S12.4b-1a, as edits of each kernel's source.
var w4Defects = []struct {
	name     string
	kinds    []W4MultiKind
	old, new [2]string // indexed by w4MultiKind
	count    [2]int
}{
	{
		name:  "a group's scale taken from the next group",
		kinds: []W4MultiKind{W4MultiRows, W4MultiTiled},
		old:   [2]string{"let s = wBase + v;", "let si = bc * ng + gs;"},
		new:   [2]string{"let s = wBase + v + 1u;", "let si = bc * ng + gs + 1u;"},
		count: [2]int{1, 1},
	},
	{
		name:  "the nibbles of a byte swapped",
		kinds: []W4MultiKind{W4MultiRows, W4MultiTiled},
		old:   [2]string{"(ww >>  0u) & 0xFu) - 8) * al.x;\n    s = s + (i32((ww >>  4u)", "let lo = nib4(ww & vec4<u32>(0xFFFFu));"},
		new:   [2]string{"(ww >>  4u) & 0xFu) - 8) * al.x;\n    s = s + (i32((ww >>  0u)", "let lo = nib4(((ww & vec4<u32>(0xF0F0u)) >> vec4<u32>(4u)) | ((ww & vec4<u32>(0x0F0Fu)) << vec4<u32>(4u)));"},
		count: [2]int{1, 1},
	},
	{
		name:  "a row's activation scale taken from another row",
		kinds: []W4MultiKind{W4MultiRows, W4MultiTiled},
		old:   [2]string{"partial[0] * aScales[row];", "let sa = aScales[row];"},
		new:   [2]string{"partial[0] * aScales[dims.row0 + (m + 1u) % dims.m];", "let sa = aScales[(row + 1u) % dims.m];"},
		count: [2]int{1, 1},
	},
	{
		name:  "the last partial column block of a tile skipped",
		kinds: []W4MultiKind{W4MultiTiled},
		old:   [2]string{"", "< dims.n) { dst["},
		new:   [2]string{"", "< (dims.n / 16u) * 16u) { dst["},
		count: [2]int{0, 4},
	},
}

// The planted defects of G-S12.4b-1a: each must fail its kernel's own bar on a ragged shape.
//
// The tiled kernel's shared text is edited in this adapter's own form; TestW4Tiled_treeDefects plants one in each tree.
func TestW4Multi_plantedDefects(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() }) // after the cases' own cleanups, which release their weights
	c.w4InOrder = false             // the order this test is about, whatever the adapter's default
	if err := c.ensureGEMVW4(); err != nil {
		t.Fatal(err)
	}
	if err := c.ensureW4Multi(); err != nil {
		t.Fatal(err)
	}
	const N, K, M = 131, 100, 17
	w := newW4Case(t, c, rand.New(rand.NewSource(7)), N, K, M)
	ref := w.single(t, c)
	for _, kind := range []W4MultiKind{W4MultiRows, W4MultiTiled} {
		if why := w4Grade(ref, w.multi(t, c, kind, c.w4Multi[kind]), M, N); why != "" {
			t.Fatalf("%s is red before any defect is planted: %s", kind, why)
		}
	}
	for _, d := range w4Defects {
		for _, kind := range d.kinds {
			code, label := c.w4MultiSource(kind)
			if got := strings.Count(code, d.old[kind]); got != d.count[kind] {
				t.Fatalf("%s, %s: the text to edit appears %d times, want %d", kind, d.name, got, d.count[kind])
			}
			sh, pl, layout, err := c.mkPipeline(label+"-defect", strings.ReplaceAll(code, d.old[kind], d.new[kind]))
			if err != nil {
				t.Fatalf("%s, %s: %v", kind, d.name, err)
			}
			why := w4Grade(ref, w.multi(t, c, kind, tiledPipes{sh: sh, Pl: pl, Layout: layout}), M, N)
			if why == "" {
				t.Errorf("%s, %s: the gate stayed green", kind, d.name)
				continue
			}
			t.Logf("%s, %s: red (%s)", kind, d.name, why)
		}
	}
}

// Each tree with one sibling pair added in the wrong place must turn its comparison red: the sum is then the same terms in
// another order, which is the error the bit comparison exists to catch.
func TestW4Tiled_treeDefects(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	if err := c.ensureGEMVW4(); err != nil {
		t.Fatal(err)
	}
	const N, K, M = 70, 6144, 64 // every row block of a tile
	w := newW4Case(t, c, rand.New(rand.NewSource(13)), N, K, M)
	ref := w.single(t, c)
	for _, d := range []struct {
		tree     wgsl.W4Tree
		old, new string
	}{
		{wgsl.W4TreeStack, "let lane = reverseBits(leaf) >> 26u;", "let lane = leaf;"},
		{wgsl.W4TreeNamed, "let lane = reverseBits(leaf) >> 26u;", "let lane = leaf;"},
		{wgsl.W4TreeNamed, "f0 = l3r0 + f0;", "f0 = l2r0 + f0;"},
		{wgsl.W4TreeStack, "f3 = st[lvl * 4u + 3u] + f3;", "f3 = st[lvl * 4u + 2u] + f3;"},
	} {
		f := wgsl.W4TiledForm{Dot: wgsl.W4DotFloat, Tree: d.tree}
		code := wgsl.MatmulTiledW4A8(f)
		if strings.Count(code, d.old) != 1 {
			t.Fatalf("%s: %q appears %d times, want 1", f, d.old, strings.Count(code, d.old))
		}
		sh, pl, layout, err := c.mkPipeline("w4-tree-defect", strings.Replace(code, d.old, d.new, 1))
		if err != nil {
			t.Fatal(err)
		}
		why := w4Grade(ref, w.multi(t, c, W4MultiTiled, tiledPipes{sh: sh, Pl: pl, Layout: layout}), M, N)
		if why == "" {
			t.Errorf("%s, %q: the comparison stayed green", f, d.new)
			continue
		}
		t.Logf("%s, %q: red (%s)", f, d.new, why)
	}
}
