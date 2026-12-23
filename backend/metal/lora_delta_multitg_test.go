//go:build darwin

package metal

import (
	"math"
	"math/rand"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/adapter"
)

// TestLoRADelta_multiThreadgroupMatchesReference pins the widened lora_delta grid (one threadgroup per 256-row block of Out,
// each recomputing t[R]) against a direct scalar reference of the LoRA formula, y[o] += scale * sum_r B[o,r] * (sum_k A[r,k] *
// dequant(aq,asc)[k]), computed without the kernel. Out=600 forces ceil(600/256)=3 threadgroups (tgs=256, total=768, the last
// one's 232-row tail masked by the kernel's own `row < Out`). The whole-model parity test (lora_resident_parity_test.go) cannot
// see this: its widest projection is 128, one threadgroup either way, so it passes whether the widened grid is wired or not
// (audit M-08, docs/audit-metal-2026-09-12.md).
func TestLoRADelta_multiThreadgroupMatchesReference(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	lib, err := d.CompileLibrary(allKernels, MSL3_1)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	p, err := d.NewComputePipeline(lib, "lora_delta")
	if err != nil {
		t.Fatalf("pipeline lora_delta: %v", err)
	}

	const K, R, Out = 64, 12, 600 // Out > 256: forces 3 threadgroups, last one ragged
	rng := rand.New(rand.NewSource(2026))

	aq := make([]int8, K)
	for i := range aq {
		aq[i] = int8(rng.Intn(255) - 127)
	}
	const asc = 0.037
	A := make([]float32, R*K)
	B := make([]float32, Out*R)
	for i := range A {
		A[i] = rng.Float32()*2 - 1
	}
	for i := range B {
		B[i] = rng.Float32()*2 - 1
	}
	const scale = 0.5

	// Kernel run: A/B as f16.
	aHalf, bHalf := make([]uint16, len(A)), make([]uint16, len(B))
	parallelF32ToF16(aHalf, A)
	parallelF32ToF16(bHalf, B)

	// Reference: plain scalar Go over the same f16-rounded A/B the kernel reads, so it isolates the grid-assignment question (a
	// wrong, missed or duplicated row at a threadgroup boundary) from f16's accepted precision trade.
	want := make([]float32, Out)
	for i := range want {
		want[i] = float32(i) * 0.001 // pre-existing base-projection content the delta adds onto
	}
	x := make([]float32, K)
	for k := range x {
		x[k] = float32(aq[k]) * asc
	}
	tRef := make([]float32, R)
	for r := range R {
		var s float32
		for k := range K {
			s += f16ToF32(aHalf[r*K+k]) * x[k]
		}
		tRef[r] = s
	}
	for o := range Out {
		var acc float32
		for r := range R {
			acc += f16ToF32(bHalf[o*R+r]) * tRef[r]
		}
		want[o] += scale * acc
	}
	out := make([]float32, Out)
	for i := range out {
		out[i] = float32(i) * 0.001
	}

	dAq := NewBufferInt8(d, aq)
	dAsc := NewBufferFloats(d, []float32{asc})
	dA := NewBufferU16s(d, aHalf)
	dB := NewBufferU16s(d, bHalf)
	dOut := NewBufferFloats(d, out)
	uK, uR, uOut := NewBufferU32(d, uint32(K)), NewBufferU32(d, uint32(R)), NewBufferU32(d, uint32(Out))
	uScale := NewBufferFloats(d, []float32{scale})

	q := d.NewCommandQueue()
	e := q.Begin()
	total := (Out + tgReduceNorm - 1) / tgReduceNorm * tgReduceNorm
	e.Dispatch(p, total, tgReduceNorm, dAq, dAsc, dA, dB, dOut, uK, uR, uOut, uScale)
	e.End()
	if err := e.Err(); err != nil {
		t.Fatalf("command buffer: %v", err)
	}

	got := dOut.Floats()
	var maxAbs float64
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("Out=%d (3 threadgroups, last ragged): maxAbs=%.6f", Out, maxAbs)
	// The reference reads the same f16-rounded A/B, so the residual is f32 accumulation-order noise (SIMD tree reduction vs a
	// linear sum). A wrong, missed or duplicated row at a threadgroup boundary would be orders larger, hence the tight bound.
	if maxAbs > 1e-4 {
		t.Fatalf("multi-threadgroup lora_delta diverges from the scalar reference: maxAbs=%.6f (want <= 1e-4) "+
			"— a wrong row assignment or missed/duplicated row would show as a large, structured error here", maxAbs)
	}
}

// TestLoRAPrefillKernels_matchReference: lora_down_f16 then lora_up_f16 over several rows equal a scalar reference of
// out[m, off+o] += scale * sum_r B[o,r] * (sum_k A[r,k] * X[m,k]), at rows, ranks and widths that are and are not a multiple of the
// 8 the kernels work in, writing only their own columns of a wider output and only the rows asked for.
func TestLoRAPrefillKernels_matchReference(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	lib, err := d.CompileLibrary(prefillKernels, MSL3_1)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	pipe := func(n string) Pipeline {
		p, err := d.NewComputePipeline(lib, n)
		if err != nil {
			t.Fatalf("pipeline %s: %v", n, err)
		}
		return p
	}
	down, up := pipe("lora_down_f16"), pipe("lora_up_f16")
	q := d.NewCommandQueue()
	const rows, K, ldo, off, scale = 32, 96, 72, 16, 0.5
	rng := rand.New(rand.NewSource(7))
	floats := func(n int) []float32 {
		f := make([]float32, n)
		for i := range f {
			f[i] = rng.Float32()*2 - 1
		}
		return f
	}
	halves := func(n int) []uint16 {
		h := make([]uint16, n)
		parallelF32ToF16(h, floats(n))
		return h
	}
	for _, c := range []struct{ M, R, Out int }{{5, 1, 40}, {8, 4, 40}, {17, 6, 42}, {24, 16, 48}, {31, 33, 47}} {
		M, R, Out := c.M, c.R, c.Out
		x, a, b, out0 := halves(rows*K), floats(R*K), floats(Out*R), halves(rows*ldo)
		aPad, bPad := loraPadded(&adapter.ResidentAdapterProj{A: a, B: b, In: K, Out: Out, R: R})
		xB, aB, bB, outB := NewBufferU16s(d, x), NewBufferU16s(d, aPad), NewBufferU16s(d, bPad), NewBufferU16s(d, out0)
		tB := NewBufferFloats(d, make([]float32, rows*((R+7)/8*8)))
		u := func(v int) Buffer { return NewBufferU32(d, uint32(v)) }
		e := q.Begin()
		tiles := func(cols int) int { return (M + 15) / 16 * ((cols + 15) / 16) }
		e.Dispatch(down, tiles(R)*256, 256, xB, aB, tB, u(M), u(R), u(K), NewBufferFloats(d, []float32{scale}))
		e.Dispatch(up, tiles(Out)*32, 32, tB, bB, outB, u(M), u(R), u(Out), u(ldo), u(off))
		e.End()
		if err := e.Err(); err != nil {
			t.Fatal(err)
		}
		got := outB.U16s()
		worst, touched := 0.0, 0
		for m := range rows {
			for n := range ldo {
				h, was := got[m*ldo+n], out0[m*ldo+n]
				if m >= M || n < off || n >= off+Out {
					if h != was {
						touched++
					}
					continue
				}
				var acc float64
				for r := range R {
					var s float64
					for k := range K {
						s += float64(f16ToF32(aPad[r*K+k])) * float64(f16ToF32(x[m*K+k]))
					}
					acc += float64(f16ToF32(bPad[(n-off)*R+r])) * s
				}
				want := float64(f16ToF32(was)) + scale*acc
				worst = max(worst, math.Abs(float64(f16ToF32(h))-want)/max(1, math.Abs(want)))
			}
		}
		t.Logf("%+v: worst relative error %.2g", c, worst)
		if worst > 6e-4 { // one f16 rounding is 4.9e-4
			t.Errorf("%+v: worst relative error %.3g against the reference", c, worst)
		}
		if touched > 0 {
			t.Errorf("%+v: %d values outside the projection's columns or the pass's rows changed", c, touched)
		}
	}
}
