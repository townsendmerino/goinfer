//go:build darwin && goinfer_testhooks

package kernels

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func qmvGrid(rows, rowsPerTG, tg int) int {
	return ((rows + rowsPerTG - 1) / rowsPerTG) * tg
}

func refDotW4F16(words []uint32, scalesU16 []uint16, actU16 []uint16, row, K int) float64 {
	G := K / 32
	wBase := row * (K / 8)
	sBase := row * G
	var acc float64
	for g := range G {
		sc := float64(f16ToF32(scalesU16[sBase+g]))
		var gi float64
		for w := range 4 {
			word := words[wBase+g*4+w]
			for b := range 8 {
				nib := int((word >> (4 * uint(b))) & 0xF)
				a := float64(f16ToF32(actU16[g*32+w*8+b]))
				gi += float64(nib-8) * a
			}
		}
		acc += gi * sc
	}
	return acc
}

// TestW4F16QMV_correctnessAndEdges verifies the zero-SRAM half2 (0x64006400u) W4F16 QMV
// kernels and fused gate+up+SwiGLU kernel against an independent float64 scalar reference
// across all 16 nibbles, non-aligned N/K edge shapes, zero/negative/large scales, GELU-tanh
// overflow clamping, and half-range clamping into down-proj.
func TestW4F16QMV_correctnessAndEdges(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()

	lib, err := d.CompileLibrary(allKernels, MSL3_1)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	pipe := func(name string) Pipeline {
		p, err := d.NewComputePipeline(lib, name)
		if err != nil {
			t.Fatalf("pipeline %s: %v", name, err)
		}
		return p
	}
	pQmv := pipe("gemv_w4f16_qmv")
	pQmvBias := pipe("gemv_w4f16_qmv_bias")
	pQmvBiasExact := pipe("gemv_w4f16_qmv_bias_exact")
	pQmvResid := pipe("gemv_w4f16_qmv_resid")
	pSwiglu := pipe("gemv_w4f16_qmv_swiglu")
	cq := d.NewCommandQueue()

	t.Run("all_16_nibbles_exact", func(t *testing.T) {
		const K, N = 32, 16
		words := make([]uint32, N*(K/8))
		for n := range N {
			base := n * (K / 8)
			words[base] = 0x88888880 | uint32(n)
			for w := 1; w < K/8; w++ {
				words[base+w] = 0x88888888
			}
		}
		scales := make([]uint16, N)
		for i := range scales {
			scales[i] = f32ToF16(1.0)
		}
		act := make([]uint16, K)
		for i := range act {
			act[i] = f32ToF16(1.0)
		}
		dW, dS, dX := NewBufferUint32s(d, words), NewBufferU16s(d, scales), NewBufferU16s(d, act)
		dOut := d.NewBufferLen(N)
		uK, uN := NewBufferU32(d, K), NewBufferU32(d, N)
		e := cq.Begin()
		e.Dispatch(pQmv, qmvGrid(N, 16, 64), 64, dW, dS, dX, dOut, uK, uN)
		e.End()
		if err := e.Err(); err != nil {
			t.Fatalf("dispatch: %v", err)
		}
		got := dOut.Floats()[:N]
		for n := range N {
			if want := float32(n - 8); got[n] != want {
				t.Errorf("nibble %d: got %v, want %v", n, got[n], want)
			}
		}
	})

	shapes := []struct{ N, K int }{
		{1, 32},
		{16, 64},
		{37, 96},
		{65, 160},
		{129, 288},
		{64, 1536},
		{64, 8960},
	}
	for _, s := range shapes {
		t.Run(fmt.Sprintf("N%d_K%d", s.N, s.K), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(uint64(s.N*1000+s.K), 7))
			words := make([]uint32, 0, s.N*(s.K/8))
			scalesU16 := make([]uint16, 0, s.N*(s.K/32))
			for range s.N {
				row := make([]float32, s.K)
				for k := range row {
					row[k] = (rng.Float32()*2 - 1) * 0.3
				}
				w, sc := packW4A8Row(row)
				words = append(words, w...)
				for _, sv := range sc {
					scalesU16 = append(scalesU16, f32ToF16(sv))
				}
			}
			actU16 := make([]uint16, s.K)
			for k := range actU16 {
				actU16[k] = f32ToF16(rng.Float32()*4 - 2)
			}
			bias := make([]float32, s.N)
			initOut := make([]float32, s.N)
			for n := range s.N {
				bias[n] = rng.Float32()*2 - 1
				initOut[n] = rng.Float32()*2 - 1
			}
			refs := make([]float64, s.N)
			for n := range s.N {
				refs[n] = refDotW4F16(words, scalesU16, actU16, n, s.K)
			}

			dW, dS, dX := NewBufferUint32s(d, words), NewBufferU16s(d, scalesU16), NewBufferU16s(d, actU16)
			dB := NewBufferFloats(d, bias)
			uK, uN := NewBufferU32(d, uint32(s.K)), NewBufferU32(d, uint32(s.N))

			check := func(name string, got []float32, wantFn func(n int) float64) {
				t.Helper()
				for n := range s.N {
					want := wantFn(n)
					diff := math.Abs(float64(got[n]) - want)
					scale := math.Max(1.0, math.Abs(want))
					if diff > 1e-4*scale {
						t.Errorf("%s[%d] = %v, want %v (diff %.3e)", name, n, got[n], want, diff)
						return
					}
				}
			}

			outPlain := d.NewBufferLen(s.N)
			outBias := d.NewBufferLen(s.N)
			outResid := NewBufferFloats(d, initOut)
			var outExact Buffer
			if s.N%16 == 0 {
				outExact = d.NewBufferLen(s.N)
			}

			e := cq.Begin()
			e.Dispatch(pQmv, qmvGrid(s.N, 16, 64), 64, dW, dS, dX, outPlain, uK, uN)
			e.Dispatch(pQmvBias, qmvGrid(s.N, 16, 64), 64, dW, dS, dX, dB, outBias, uK, uN)
			if s.N%16 == 0 {
				e.Dispatch(pQmvBiasExact, s.N*4, 64, dW, dS, dX, dB, outExact, uK)
			}
			e.Dispatch(pQmvResid, qmvGrid(s.N, 16, 64), 64, dW, dS, dX, outResid, uK, uN)
			e.End()
			if err := e.Err(); err != nil {
				t.Fatalf("dispatch: %v", err)
			}

			check("qmv", outPlain.Floats()[:s.N], func(n int) float64 { return refs[n] })
			check("qmv_bias", outBias.Floats()[:s.N], func(n int) float64 { return refs[n] + float64(bias[n]) })
			if s.N%16 == 0 {
				check("qmv_bias_exact", outExact.Floats()[:s.N], func(n int) float64 { return refs[n] + float64(bias[n]) })
			}
			check("qmv_resid", outResid.Floats()[:s.N], func(n int) float64 { return refs[n] + float64(initOut[n]) })
		})
	}

	for _, s := range []struct{ I, K int }{{37, 96}, {64, 1536}} {
		for _, actKind := range []uint32{0, 1, 3} {
			t.Run(fmt.Sprintf("swiglu_I%d_K%d_act%d", s.I, s.K, actKind), func(t *testing.T) {
				rng := rand.New(rand.NewPCG(uint64(s.I*10000+s.K+int(actKind)), 11))
				words := make([]uint32, 0, 2*s.I*(s.K/8))
				scalesU16 := make([]uint16, 0, 2*s.I*(s.K/32))
				for range 2 * s.I {
					row := make([]float32, s.K)
					for k := range row {
						row[k] = (rng.Float32()*2 - 1) * 0.15
					}
					w, sc := packW4A8Row(row)
					words = append(words, w...)
					for _, sv := range sc {
						scalesU16 = append(scalesU16, f32ToF16(sv))
					}
				}
				actU16 := make([]uint16, s.K)
				for k := range actU16 {
					actU16[k] = f32ToF16(rng.Float32()*2 - 1)
				}
				dW, dS, dX := NewBufferUint32s(d, words), NewBufferU16s(d, scalesU16), NewBufferU16s(d, actU16)
				dOut := NewBufferU16s(d, make([]uint16, s.I))
				uK, uI, uAct := NewBufferU32(d, uint32(s.K)), NewBufferU32(d, uint32(s.I)), NewBufferU32(d, actKind)
				e := cq.Begin()
				e.Dispatch(pSwiglu, qmvGrid(s.I, 16, 128), 128, dW, dS, dX, dOut, uK, uI, uAct)
				e.End()
				if err := e.Err(); err != nil {
					t.Fatalf("dispatch: %v", err)
				}
				gotU16 := dOut.U16s()[:s.I]
				for i := range s.I {
					g := refDotW4F16(words, scalesU16, actU16, i, s.K)
					u := refDotW4F16(words, scalesU16, actU16, s.I+i, s.K)
					var ag float64
					switch actKind {
					case 1:
						ag = g / (1.0 + math.Exp(-g))
					case 3:
						ag = 0.5 * g * (1.0 + math.Erf(g/math.Sqrt2))
					default:
						a := math.Sqrt(2.0/math.Pi) * (g + 0.044715*g*g*g)
						ag = 0.5 * g * (1.0 + math.Tanh(a))
					}
					wantF := float64(f16ToF32(f32ToF16(float32(ag * u))))
					gotF := float64(f16ToF32(gotU16[i]))
					tol := 2e-3*math.Max(1.0, math.Abs(wantF)) + 1e-3
					if math.Abs(gotF-wantF) > tol {
						t.Errorf("out[%d] = %v, want %v (g=%v u=%v)", i, gotF, wantF, g, u)
						return
					}
				}
			})
		}
	}

	// Zero, negative, and large scales plus ACT_GELU_TANH overflow clamp (|g| >= 12).
	t.Run("edge_scales_and_gelu_tanh_clamp", func(t *testing.T) {
		const K, I = 32, 4
		// All nibbles = 9 (nibble - 8 = +1), act = 1.0 => raw group sum = +32 per row.
		// Gate scales: [0, -0.5, +0.5, +1.0] => acc_g = [0, -16, +16, +32] (|g| >= 12 tests tanh clamp).
		// Up scales:   [1.0, -2.0, +1.0, -1.0] => acc_u = [32, -64, 32, -32].
		words := make([]uint32, 2*I*(K/8))
		for i := range words {
			words[i] = 0x99999999
		}
		scales := []uint16{
			f32ToF16(0.0), f32ToF16(-0.5), f32ToF16(0.5), f32ToF16(1.0),
			f32ToF16(1.0), f32ToF16(-2.0), f32ToF16(1.0), f32ToF16(-1.0),
		}
		act := make([]uint16, K)
		for i := range act {
			act[i] = f32ToF16(1.0)
		}
		dW, dS, dX := NewBufferUint32s(d, words), NewBufferU16s(d, scales), NewBufferU16s(d, act)
		dQmvOut := d.NewBufferLen(2 * I)
		dSwOut := NewBufferU16s(d, make([]uint16, I))
		uK, u2I, uI, uAct := NewBufferU32(d, K), NewBufferU32(d, 2*I), NewBufferU32(d, I), NewBufferU32(d, 0) // ACT_GELU_TANH
		e := cq.Begin()
		e.Dispatch(pQmv, qmvGrid(2*I, 16, 64), 64, dW, dS, dX, dQmvOut, uK, u2I)
		e.Dispatch(pSwiglu, qmvGrid(I, 16, 128), 128, dW, dS, dX, dSwOut, uK, uI, uAct)
		e.End()
		if err := e.Err(); err != nil {
			t.Fatalf("dispatch: %v", err)
		}
		wantQmv := []float32{0, -16, 16, 32, 32, -64, 32, -32}
		gotQmv := dQmvOut.Floats()[:2*I]
		for i, want := range wantQmv {
			if gotQmv[i] != want {
				t.Errorf("qmv edge scale[%d] = %v, want %v", i, gotQmv[i], want)
			}
		}
		// GELU(-16) = 0, GELU(16) = 16, GELU(32) = 32; products = [0, 0, 512, -1024] (no NaN from tanh overflow).
		wantSw := []float32{0, 0, 512, -1024}
		gotSw := dSwOut.U16s()[:I]
		for i, want := range wantSw {
			got := f16ToF32(gotSw[i])
			if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) || math.Abs(float64(got-want)) > 1e-2 {
				t.Errorf("gelu_tanh clamp[%d] = %v, want %v", i, got, want)
			}
		}
	})

	// Out-of-range SwiGLU product (> 65504) must clamp to ±65504.0h before narrowing to half so
	// down_proj multiplying by a zero weight nibble (nibble == 8) never produces ±inf * 0 = NaN.
	t.Run("swiglu_overflow_clamp_no_nan_in_down_proj", func(t *testing.T) {
		const K, I, H = 32, 32, 16
		// Gate and up: nibbles = 15 (+7), act = 8.0, scale = 1.0 => raw dot = 32 * 7 * 8 = 1792.
		// SiLU(1792) * 1792 = 3,211,264 >> 65504 (and row 1 has negative up scale => -3,211,264 << -65504).
		guWords := make([]uint32, 2*I*(K/8))
		for i := range guWords {
			guWords[i] = 0xFFFFFFFF
		}
		guScales := make([]uint16, 2*I)
		for i := range 2 * I {
			guScales[i] = f32ToF16(1.0)
		}
		guScales[I+1] = f32ToF16(-1.0)
		act := make([]uint16, K)
		for i := range act {
			act[i] = f32ToF16(8.0)
		}
		// Down weights: all nibbles = 8 (value 0) — if swiglu wrote ±inf, 0 * ±inf would produce NaN.
		downWords := make([]uint32, H*(I/8))
		for i := range downWords {
			downWords[i] = 0x88888888
		}
		downScales := make([]uint16, H*(I/32))
		for i := range downScales {
			downScales[i] = f32ToF16(1.0)
		}
		initX := make([]float32, H)
		for i := range initX {
			initX[i] = 1.25
		}

		dGuW, dGuS, dX := NewBufferUint32s(d, guWords), NewBufferU16s(d, guScales), NewBufferU16s(d, act)
		dSw := NewBufferU16s(d, make([]uint16, I))
		dDW, dDS := NewBufferUint32s(d, downWords), NewBufferU16s(d, downScales)
		dResid := NewBufferFloats(d, initX)
		uK, uI, uH, uAct := NewBufferU32(d, K), NewBufferU32(d, I), NewBufferU32(d, H), NewBufferU32(d, 1) // ACT_SILU

		e := cq.Begin()
		e.Dispatch(pSwiglu, qmvGrid(I, 16, 128), 128, dGuW, dGuS, dX, dSw, uK, uI, uAct)
		e.Dispatch(pQmvResid, qmvGrid(H, 16, 64), 64, dDW, dDS, dSw, dResid, uI, uH)
		e.End()
		if err := e.Err(); err != nil {
			t.Fatalf("dispatch: %v", err)
		}

		sw := dSw.U16s()[:I]
		if got0 := f16ToF32(sw[0]); got0 != 65504.0 {
			t.Errorf("sw[0] = %v, want clamped +65504", got0)
		}
		if got1 := f16ToF32(sw[1]); got1 != -65504.0 {
			t.Errorf("sw[1] = %v, want clamped -65504", got1)
		}
		gotResid := dResid.Floats()[:H]
		for i, v := range gotResid {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v != 1.25 {
				t.Errorf("down_proj resid[%d] = %v, want finite 1.25 (zero weights x clamped half)", i, v)
			}
		}
	})
}

// TestW4F16QMV_rowsAreTheOneRowKernels: gemv_w4f16_qmv_{bias,resid,swiglu}_rows<M> give, for each of their M activation rows, the bits
// of the one-row kernel run on that row alone, at odd and partial output widths too, and write nothing past a row's last output.
func TestW4F16QMV_rowsAreTheOneRowKernels(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()
	lib, err := d.CompileLibrary(allKernels, MSL3_1)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	pipe := func(name string) Pipeline {
		p, err := d.NewComputePipeline(lib, name)
		if err != nil {
			t.Fatalf("pipeline %s: %v", name, err)
		}
		return p
	}
	cq := d.NewCommandQueue()
	const guard = 8 // values after the last row, which no kernel may write
	for _, s := range []struct{ N, K int }{{1, 32}, {37, 96}, {65, 160}, {64, 1536}, {48, 8960}} {
		for M := 2; M <= 4; M++ {
			t.Run(fmt.Sprintf("N%d_K%d_M%d", s.N, s.K, M), func(t *testing.T) {
				rng := rand.New(rand.NewPCG(uint64(s.N*1000+s.K), uint64(M)))
				var words []uint32
				var scales []uint16
				for range 2 * s.N { // gate | up for the swiglu form; the others read the first N
					row := make([]float32, s.K)
					for k := range row {
						row[k] = (rng.Float32()*2 - 1) * 0.2
					}
					w, sc := packW4A8Row(row)
					words = append(words, w...)
					for _, v := range sc {
						scales = append(scales, f32ToF16(v))
					}
				}
				acts := make([]uint16, M*s.K)
				for k := range acts {
					acts[k] = f32ToF16(rng.Float32()*4 - 2)
				}
				bias, init := make([]float32, s.N), make([]float32, M*s.N+guard)
				for i := range bias {
					bias[i] = rng.Float32()*2 - 1
				}
				for i := range init {
					init[i] = rng.Float32()*2 - 1
				}
				initH := make([]uint16, M*s.N+guard)
				for i := range initH {
					initH[i] = f32ToF16(init[i])
				}
				dW, dS, dX, dB := NewBufferUint32s(d, words), NewBufferU16s(d, scales), NewBufferU16s(d, acts), NewBufferFloats(d, bias)
				uK, uN, uAct := NewBufferU32(d, uint32(s.K)), NewBufferU32(d, uint32(s.N)), NewBufferU32(d, 1)
				out := map[string][2]Buffer{"bias": {NewBufferFloats(d, init), NewBufferFloats(d, init)}, "resid": {NewBufferFloats(d, init), NewBufferFloats(d, init)}}
				sw := [2]Buffer{NewBufferU16s(d, initH), NewBufferU16s(d, initH)}
				g, gs := qmvGrid(s.N, 16, 64), qmvGrid(s.N, 16, 128)
				e := cq.Begin()
				for m := range M {
					x := dX.At(2 * m * s.K)
					e.Dispatch(pipe("gemv_w4f16_qmv_bias"), g, 64, dW, dS, x, dB, out["bias"][0].At(4*m*s.N), uK, uN)
					e.Dispatch(pipe("gemv_w4f16_qmv_resid"), g, 64, dW, dS, x, out["resid"][0].At(4*m*s.N), uK, uN)
					e.Dispatch(pipe("gemv_w4f16_qmv_swiglu"), gs, 128, dW, dS, x, sw[0].At(2*m*s.N), uK, uN, uAct)
				}
				e.Dispatch(pipe(fmt.Sprintf("gemv_w4f16_qmv_bias_rows%d", M)), g, 64, dW, dS, dX, dB, out["bias"][1], uK, uN)
				e.Dispatch(pipe(fmt.Sprintf("gemv_w4f16_qmv_resid_rows%d", M)), g, 64, dW, dS, dX, out["resid"][1], uK, uN)
				e.Dispatch(pipe(fmt.Sprintf("gemv_w4f16_qmv_swiglu_rows%d", M)), gs, 128, dW, dS, dX, sw[1], uK, uN, uAct)
				e.End()
				if err := e.Err(); err != nil {
					t.Fatal(err)
				}
				for name, o := range out {
					one, rows := o[0].Floats(), o[1].Floats()
					for i := range init {
						if math.Float32bits(one[i]) != math.Float32bits(rows[i]) {
							t.Fatalf("%s: value %d (row %d) is %v on the rows kernel, %v on the one-row kernel", name, i, i/s.N, rows[i], one[i])
						}
					}
					if one[0] == init[0] {
						t.Fatalf("%s: the one-row kernel wrote nothing", name)
					}
				}
				one, rows := sw[0].U16s(), sw[1].U16s()
				for i := range initH {
					if one[i] != rows[i] {
						t.Fatalf("swiglu: value %d (row %d) is %#x on the rows kernel, %#x on the one-row kernel", i, i/s.N, rows[i], one[i])
					}
				}
			})
		}
	}
}
