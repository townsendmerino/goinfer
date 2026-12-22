//go:build darwin

package kernels

import (
	"math"
	"math/rand"
	"testing"
)

// TestInkling2AttendI8_equalsF32OnTheSameKV holds the int8 KV attention kernel to its f32 twin on one K/V: the f32 cache holds
// the values the int8 cache's codes and scales stand for, so the two differ only by where the scale is multiplied in. A
// logits comparison cannot separate a kernel error from this fixture's sensitivity to KV rounding.
func TestInkling2AttendI8_equalsF32OnTheSameKV(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	lib, err := d.CompileLibrary(Inkling2Kernels, MSL3_1)
	if err != nil {
		t.Fatal(err)
	}
	pipe := func(name string) Pipeline {
		p, err := d.NewComputePipeline(lib, name)
		if err != nil {
			t.Fatalf("pipeline %s: %v", name, err)
		}
		return p
	}
	pI8, pF32 := pipe("ink2_attend_i8"), pipe("ink2_attend_f32")
	const nH, nKV, hd, nKeys, dRel, extent, tg = 8, 2, 32, 96, 16, 64, 128 // tg: the threadgroup the resident dispatches it with
	const kvDim = nKV * hd
	rng := rand.New(rand.NewSource(7))
	random := func(n int, scale float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = (rng.Float32()*2 - 1) * scale
		}
		return out
	}
	// cache is one of K or V: its codes, one scale per (position, KV head), and the f32 values they stand for.
	cache := func() (codes, scales, f32s Buffer) {
		c, sc, f := make([]int8, nKeys*kvDim), make([]float32, nKeys*nKV), make([]float32, nKeys*kvDim)
		for i := range sc {
			sc[i] = (rng.Float32() + 0.1) / 127
		}
		for i := range c {
			code := int8(rng.Intn(255) - 127)
			c[i], f[i] = code, float32(code)*sc[i/hd]
		}
		return NewBufferInt8(d, c), NewBufferFloats(d, sc), NewBufferFloats(d, f)
	}
	kc, ks, kf := cache()
	vc, vs, vf := cache()
	q, rel, bias := NewBufferFloats(d, random(nH*hd, 1)), NewBufferFloats(d, random(nH*dRel, 1)), NewBufferFloats(d, random(extent*dRel, 1))
	sinks, gate := NewBufferFloats(d, random(nH, 1)), NewBufferFloats(d, random(nH*hd, 1))
	u := func(v uint32) Buffer { return NewBufferU32(d, v) }
	scale := NewBufferFloats(d, []float32{float32(1 / math.Sqrt(hd))})
	cq := d.NewCommandQueue()
	for _, window := range []uint32{0, 40} {
		i8Out, f32Out := d.NewBufferLen(nH*hd), d.NewBufferLen(nH*hd)
		cq.Run1D(pI8, nH*tg, tg, q, kc, vc, ks, vs, rel, bias, sinks, gate, i8Out,
			u(nH), u(nKV), u(hd), u(dRel), u(extent), u(window), u(nKeys), scale, kvIdentityTable(d))
		cq.Run1D(pF32, nH*tg, tg, q, kf, vf, rel, bias, sinks, gate, f32Out,
			u(nH), u(nKV), u(hd), u(dRel), u(extent), u(window), u(nKeys), scale, kvIdentityTable(d))
		got, want := i8Out.Floats(), f32Out.Floats()
		worst, peak := 0.0, 0.0
		for i := range want {
			worst = max(worst, math.Abs(float64(got[i]-want[i])))
			peak = max(peak, math.Abs(float64(want[i])))
		}
		t.Logf("window %d: largest difference %.2e, largest output %.2e", window, worst, peak)
		if peak < 1e-3 {
			t.Fatalf("window %d: the f32 kernel's output is all but zero (%.2e): nothing is compared", window, peak)
		}
		if !(worst <= 1e-5*max(peak, 1)) {
			t.Errorf("window %d: the int8 KV kernel is %.2e from the f32 kernel on the same K/V", window, worst)
		}
	}
}
