//go:build gpu

package kernels

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
)

// attnRowBlockCase is M rows at positions basePos.. of a cache of cap keys. Every key and value past the last row's own is NaN:
// a tile reaches past it, and nothing it reads there may show.
type attnRowBlockCase struct {
	nH, nKV, hd int
	M, basePos  int
	cap         int
	q, k, v     []float32
}

func newAttnRowBlockCase(nH, nKV, hd, M, basePos, cap int) attnRowBlockCase {
	b := attnRowBlockCase{nH: nH, nKV: nKV, hd: hd, M: M, basePos: basePos, cap: cap}
	b.q, b.k, b.v = randMat(M*nH*hd, 1), randMat(cap*nKV*hd, 2), randMat(cap*nKV*hd, 3)
	for i := (basePos + M) * nKV * hd; i < len(b.k); i++ {
		b.k[i], b.v[i] = float32(math.NaN()), float32(math.NaN())
	}
	return b
}

func (b attnRowBlockCase) scale() float32 { return float32(1 / math.Sqrt(float64(b.hd))) }

// runLive is run with the pipeline a pass of n rows takes.
func (b attnRowBlockCase) runLive(t *testing.T, c *Context, first, n int) []float32 {
	t.Helper()
	p, rows, err := c.attnRowBlockPipe(b.hd, n)
	if err != nil {
		t.Fatalf("a head of %d, %d rows: %v", b.hd, n, err)
	}
	return b.run(t, c, p, rows, first, n)
}

// run is rows [first, first+n) of the case in one dispatch, every key and value already in the cache. p takes blocks of rows.
func (b attnRowBlockCase) run(t *testing.T, c *Context, p tiledPipes, rows, first, n int) []float32 {
	t.Helper()
	var bufs [3]*wgpu.Buffer
	for i, s := range [][]float32{b.q[first*b.nH*b.hd : (first+n)*b.nH*b.hd], b.k, b.v} {
		buf, err := c.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: wgpu.ToBytes(s), Usage: wgpu.BufferUsageStorage})
		if err != nil {
			t.Fatal(err)
		}
		defer buf.Release()
		bufs[i] = buf
	}
	return w4Encode(t, c, n*b.nH*b.hd, func(dst *wgpu.Buffer, uni func([]uint32) *wgpu.Buffer, bind func(*wgpu.BindGroupLayout, ...*wgpu.Buffer) *wgpu.BindGroup, disp func(*wgpu.ComputePipeline, *wgpu.BindGroup, uint32, uint32)) {
		u := uni([]uint32{uint32(b.nH), uint32(b.nKV), uint32(b.hd), uint32(b.basePos + first), uint32(b.nH / b.nKV), F32bits(b.scale()), uint32(n), 0})
		disp(p.Pl, bind(p.Layout, bufs[0], bufs[1], bufs[2], dst, u), uint32(b.nH), uint32((n+rows-1)/rows))
	})
}

// grade compares every row with the float64 reference over that row's own keys; "" is a pass.
func (b attnRowBlockCase) grade(got []float32) string {
	w := b.nH * b.hd
	for r := range b.M {
		ref := attnRef64(b.q[r*w:(r+1)*w], b.k, b.v, b.nH, b.nKV, b.hd, b.basePos+r+1, 0, b.scale())
		for i := range ref {
			if d := math.Abs(float64(got[r*w+i]) - float64(ref[i])); !(d <= 1e-4) { // a NaN fails too
				return fmt.Sprintf("row %d, float %d: %g, the float64 reference has %g", r, i, got[r*w+i], ref[i])
			}
		}
	}
	return ""
}

// The block kernel against the float64 reference: every head width it takes, row counts on both sides of a block, and first
// positions on both sides of a tile. Then planted defects, each of which must fail the same grading.
func TestAttnRowBlock_parity(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	widths := 0
	for hd := 1; hd <= 256; hd++ {
		if !wgsl.AttnRowBlockTakes(hd) {
			continue
		}
		widths++
		for _, k := range []struct{ M, basePos int }{{1, 0}, {15, 0}, {16, 0}, {17, 0}, {2, 60}, {40, 100}, {3, 126}, {5, 127}, {33, 128}, {20, 700}, {130, 10}} {
			b := newAttnRowBlockCase(4, 2, hd, k.M, k.basePos, k.basePos+k.M+150)
			if why := b.grade(b.runLive(t, c, 0, k.M)); why != "" {
				t.Errorf("a head of %d, %d rows from %d: %s", hd, k.M, k.basePos, why)
			}
		}
	}
	if widths != 8 {
		t.Errorf("%d head widths taken, want the 8 multiples of 16 up to 128", widths)
	}

	src := wgsl.AttnRowBlockShaderWGSL(64, wgsl.AttnRowBlockRows)
	b := newAttnRowBlockCase(4, 2, 64, 40, 100, 300)
	for _, d := range []struct{ name, old, new string }{
		{"a row blind to its own key", "s0 <= key0 + sr + 0u", "s0 < key0 + sr + 0u"},
		{"a row that sees the next key", "s3 <= key0 + sr + 14u", "s3 <= key0 + sr + 15u"},
		{"every row masked as the block's first", "s3 <= key0 + sr + 2u", "s3 <= key0"},
		{"a tile's rescaling dropped from the values", "a1_0 *= rs[vr + 4u];", ""},
		{"a tile's rescaling dropped from the denominator", "l = l * co + ls;", "l = l + ls;"},
		{"a share of the maximum dropped", "mx = max(mx, red[mr + 48u]);", ""},
		{"a share of the denominator dropped", "ls += red[mr + 16u];", ""},
		{"the last key of a tile left out of the values", "k < te; k = k + 1u", "k + 1u < te; k = k + 1u"},
		{"one query head's keys for all", "(qh / p.group) * HD4", "0u * HD4"},
	} {
		if n := strings.Count(src, d.old); n != 1 {
			t.Errorf("%s: the text to edit appears %d times", d.name, n)
			continue
		}
		sh, pl, ly, err := c.mkPipeline("attn-row-block-defect", strings.Replace(src, d.old, d.new, 1))
		if err != nil {
			t.Fatalf("%s: %v", d.name, err)
		}
		if why := b.grade(b.run(t, c, tiledPipes{sh: sh, Pl: pl, Layout: ly}, wgsl.AttnRowBlockRows, 0, b.M)); why == "" {
			t.Errorf("%s: the grading stayed green", d.name)
		} else {
			t.Logf("%s: red (%s)", d.name, why)
		}
	}
}

// A row's bits are the same however the rows are cut into dispatches and whatever block a dispatch takes, which is what lets a
// pass over part of a prompt extend a cache another cut filled.
func TestAttnRowBlock_cutInvariant(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	for hd := 16; hd <= 128; hd += 16 {
		b := newAttnRowBlockCase(4, 2, hd, 150, 45, 400)
		whole := b.runLive(t, c, 0, b.M)
		for _, rows := range []int{4, 8} {
			c.attnRowBlock.pinRows = rows
			got := b.runLive(t, c, 0, b.M)
			c.attnRowBlock.pinRows = 0
			if !slices.EqualFunc(got, whole, func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) }) {
				t.Errorf("a head of %d in blocks of %d rows: not the bits of blocks of %d", hd, rows, wgsl.AttnRowBlockRows)
			}
		}
		for _, cuts := range [][]int{{1, 149}, {16, 16, 118}, {7, 90, 3, 50}, {149, 1}, {2, 4, 8, 9, 127}} {
			var got []float32
			first := 0
			for _, n := range cuts {
				got = append(got, b.runLive(t, c, first, n)...)
				first += n
			}
			if len(got) != len(whole) {
				t.Fatalf("%d floats, want %d", len(got), len(whole))
			}
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(whole[i]) {
					t.Errorf("a head of %d cut as %v: row %d differs from the uncut run", hd, cuts, i/(b.nH*hd))
					break
				}
			}
		}
	}
}

// A short pass is cut into smaller blocks than a long one.
func TestAttnRowBlockForm(t *testing.T) {
	for m, want := range map[int]int{1: 4, 32: 4, 33: 8, 127: 8, 128: 16, 512: 16} {
		if got := wgsl.AttnRowBlockForm(m); got != want {
			t.Errorf("%d rows: blocks of %d, want %d", m, got, want)
		}
	}
}

// Which layers take the block kernel: the choice is by adapter, pass and geometry, never by how many rows there are.
func TestTakesAttnRowBlock(t *testing.T) {
	for _, tc := range []struct {
		name              string
		on, inOrder, int4 bool
		hd                int
		f16, want         bool
	}{
		{"an in-order int4 pass", true, true, true, 64, false, true},
		{"the widest head", true, true, true, 128, false, true},
		{"switched off", false, true, true, 64, false, false},
		{"int8 rows, which are decode's bits", true, true, false, 64, false, false},
		{"decode's summation order", true, false, true, 64, false, false},
		{"an f16 cache", true, true, true, 64, true, false},
		{"a wide head", true, true, true, 256, false, false},
		{"a width not a multiple of 16", true, true, true, 40, false, false},
	} {
		c := &Context{}
		c.attnRowBlock.on, c.w4InOrder = tc.on, tc.inOrder
		if got := c.takesAttnRowBlock(tc.int4, tc.hd, tc.f16); got != tc.want {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}

// The block kernel is on where it passed its fidelity gate, and a Context starts with its adapter's answer.
func TestAttnRowBlockFor(t *testing.T) {
	for _, tc := range []struct {
		name    string
		backend wgpu.BackendType
		vendor  uint32
		want    bool
	}{
		{"Metal", wgpu.BackendTypeMetal, 0, false},
		{"NVIDIA, Vulkan", wgpu.BackendTypeVulkan, vendorNVIDIA, true},
		{"NVIDIA, D3D12", wgpu.BackendTypeD3D12, vendorNVIDIA, false},
		{"Intel, Vulkan", wgpu.BackendTypeVulkan, vendorIntel, false},
		{"AMD, Vulkan", wgpu.BackendTypeVulkan, 0x1002, false},
	} {
		if got := attnRowBlockFor(tc.backend, tc.vendor); got != tc.want {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	if want := attnRowBlockFor(c.info.BackendType, c.info.VendorId); c.attnRowBlock.on != want {
		t.Errorf("this adapter's context starts with the block kernel on: %v, want %v", c.attnRowBlock.on, want)
	}
}
