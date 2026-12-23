//go:build darwin

package kernels

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/nativetab"
)

// TestGemvQ8_0_f32 verifies the Metal Q8_0 f32-activation GEMV kernels (R=1 and R=4, plain, residual, and bias) against
// aikit's linalg.WrapQ8_0 dequantization and MatmulBT across edge and LLM shapes, including activation outliers.
func TestGemvQ8_0_f32(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer d.ReleaseObjects()
	defer d.ReleaseAll()

	lib, err := d.CompileLibrary(AllKernels, MSL3_1)
	if err != nil {
		t.Fatalf("compile AllKernels: %v", err)
	}
	pipe := func(name string) Pipeline {
		p, err := d.NewComputePipeline(lib, name)
		if err != nil {
			t.Fatalf("pipeline %s: %v", name, err)
		}
		return p
	}
	variants := []struct {
		R                   int
		plain, resid, biasP Pipeline
	}{
		{1, pipe("gemv_q8_0_f32"), pipe("gemv_q8_0_f32_resid"), pipe("gemv_q8_0_f32_bias")},
		{4, pipe("gemv_q8_0_f32_rows4"), pipe("gemv_q8_0_f32_resid_rows4"), pipe("gemv_q8_0_f32_bias_rows4")},
	}

	rng := rand.New(rand.NewPCG(19, 83))
	q := d.NewCommandQueue()
	const bar = 1e-5

	shapes := []struct {
		name string
		N, K int
	}{
		{"single_block", 1, 32},
		{"partial_tg_odd_nb", 7, 96},
		{"non_mult_32", 35, 256},
		{"odd_rows_large_k", 131, 768},
		{"proj_3072", 3072, 3072},
		{"down_8192", 3072, 8192},
	}

	for _, sh := range shapes {
		t.Run(sh.name, func(t *testing.T) {
			nb := sh.K / 32
			raw := make([]byte, sh.N*nb*34)
			for b := range sh.N * nb {
				blk := raw[b*34 : (b+1)*34]
				putF16(blk, float32(0.001+0.02*rng.Float64()))
				for i := range 32 {
					blk[2+i] = byte(int8(rng.IntN(255) - 127))
				}
			}
			wm, err := linalg.WrapQ8_0(raw, sh.N, sh.K)
			if err != nil {
				t.Fatalf("WrapQ8_0: %v", err)
			}
			act := make([]float32, sh.K)
			for i := range act {
				act[i] = float32(rng.NormFloat64())
			}
			for i := 0; i < sh.K; i += 97 {
				act[i] = float32(250 * rng.NormFloat64())
			}

			ref := make([]float64, sh.N)
			mag := make([]float64, sh.N)
			rowBuf := make([]float32, sh.K)
			for r := range sh.N {
				wm.Row(r, rowBuf)
				for k := range sh.K {
					p := float64(rowBuf[k]) * float64(act[k])
					ref[r] += p
					mag[r] += math.Abs(p)
				}
			}
			cpuOut := make([]float32, sh.N)
			wm.MatmulBT(act, cpuOut, 1)

			initVal := make([]float32, sh.N)
			bias := make([]float32, sh.N)
			for r := range sh.N {
				initVal[r] = float32(rng.NormFloat64()) * 2
				bias[r] = float32(rng.NormFloat64())
			}

			bW := gpu.NewBufferOf(d, raw)
			bA := NewBufferFloats(d, act)
			bOut := d.NewBufferLen(sh.N)
			bRes := NewBufferFloats(d, initVal)
			bBias := NewBufferFloats(d, bias)
			bOutB := d.NewBufferLen(sh.N)
			uK := NewBufferU32(d, uint32(sh.K))
			uN := NewBufferU32(d, uint32(sh.N))

			for _, v := range variants {
				grid := (sh.N + v.R - 1) / v.R * 32
				copy(bRes.Floats()[:sh.N], initVal)
				e := q.Begin()
				e.Dispatch(v.plain, grid, 256, bW, bA, bOut, uK, uN)
				e.Dispatch(v.resid, grid, 256, bW, bA, bRes, uK, uN)
				e.Dispatch(v.biasP, grid, 256, bW, bA, bOutB, uK, uN, bBias)
				e.End()
				if err := e.Err(); err != nil {
					t.Fatalf("R=%d dispatch: %v", v.R, err)
				}
				got, gotRes, gotB := bOut.Floats()[:sh.N], bRes.Floats()[:sh.N], bOutB.Floats()[:sh.N]
				var worst, dotGR, nG, nR, dotGC, nC float64
				for r := range sh.N {
					m := math.Max(mag[r], 1e-30)
					worst = math.Max(worst, math.Abs(float64(got[r])-ref[r])/m)
					worst = math.Max(worst, math.Abs(float64(gotRes[r])-(ref[r]+float64(initVal[r])))/(m+math.Abs(float64(initVal[r]))))
					worst = math.Max(worst, math.Abs(float64(gotB[r])-(ref[r]+float64(bias[r])))/(m+math.Abs(float64(bias[r]))))
					dotGR += float64(got[r]) * ref[r]
					nG += float64(got[r]) * float64(got[r])
					nR += ref[r] * ref[r]
					dotGC += float64(got[r]) * float64(cpuOut[r])
					nC += float64(cpuOut[r]) * float64(cpuOut[r])
				}
				cosRef := dotGR / math.Sqrt(math.Max(nG*nR, 1e-30))
				cosCPU := dotGC / math.Sqrt(math.Max(nG*nC, 1e-30))
				t.Logf("R=%d: worstRel=%.2e cosRef=%.7f cosCPU=%.7f", v.R, worst, cosRef, cosCPU)
				if worst > bar {
					t.Errorf("R=%d: worst |err|/sum|w*a| = %.2e > %.0e", v.R, worst, bar)
				}
				if cosRef < 0.999999 {
					t.Errorf("R=%d: cosine vs exact f64 WrapQ8_0.Row = %.7f < 0.999999", v.R, cosRef)
				}
				// CPU MatmulBT quantizes activations per 32-element block under outliers, so allow its Q8_0 act rounding.
				if cosCPU < 0.9995 {
					t.Errorf("R=%d: cosine vs CPU MatmulBT = %.7f < 0.9995", v.R, cosCPU)
				}
			}
		})
	}
}

// TestGemvNativeDense_NVFP4_MXFP4 verifies the dense Metal NVFP4 and MXFP4 f32-activation GEMV kernels (plain, residual,
// and bias, including outScale != 1) against aikit's linalg.WrapGGML reference.
func TestGemvNativeDense_NVFP4_MXFP4(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer d.ReleaseObjects()
	defer d.ReleaseAll()

	lib, err := d.CompileLibrary(NativeMoEMSL, MSL3_1)
	if err != nil {
		t.Fatalf("compile NativeMoEMSL: %v", err)
	}
	blob, err := nativetab.Blob()
	if err != nil {
		t.Fatalf("nativetab.Blob: %v", err)
	}
	tabsBuf := gpu.NewBufferOf(d, blob)
	q := d.NewCommandQueue()

	const bar = 1e-5
	rng := rand.New(rand.NewPCG(77, 131))

	cases := []struct {
		kind     linalg.Kind
		outScale float32
		N, K     int
		name     string
	}{
		{linalg.KindNVFP4, 1.0, 1, 64, "nvfp4_1x64_s1"},
		{linalg.KindNVFP4, 0.375, 7, 128, "nvfp4_7x128_s0375"},
		{linalg.KindNVFP4, 2.25, 35, 256, "nvfp4_35x256_s225"},
		{linalg.KindNVFP4, 0.625, 129, 512, "nvfp4_129x512_s0625"},
		{linalg.KindNVFP4, 1.5, 512, 1024, "nvfp4_512x1024_s15"},
		{linalg.KindMXFP4, 1.0, 1, 32, "mxfp4_1x32_s1"},
		{linalg.KindMXFP4, 0.5, 7, 96, "mxfp4_7x96_s05"},
		{linalg.KindMXFP4, 1.75, 35, 256, "mxfp4_35x256_s175"},
		{linalg.KindMXFP4, 1.0, 129, 512, "mxfp4_129x512_s1"},
		{linalg.KindMXFP4, 0.875, 512, 1024, "mxfp4_512x1024_s0875"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kinfo := nativetab.Kernels[tc.kind]
			rb, ok := linalg.GGMLRowBytes(tc.kind, tc.K)
			if !ok {
				t.Fatalf("GGMLRowBytes(%s, %d) = false", tc.kind, tc.K)
			}
			raw := make([]byte, tc.N*rb)
			for i := range raw {
				raw[i] = byte(rng.IntN(256))
			}
			nblk := tc.K / kinfo.BlockElems
			bbytes := rb / nblk
			if tc.kind == linalg.KindMXFP4 {
				for r := range tc.N {
					for b := range nblk {
						raw[r*rb+b*bbytes] = byte(115 + rng.IntN(25)) // finite e8m0 scale
					}
				}
			} else {
				for r := range tc.N {
					for b := range nblk {
						for s := range 4 {
							// Keep ue4m3 scale finite (avoid NaN sentinel 0xFF and extreme exponents).
							raw[r*rb+b*bbytes+s] = byte(0x20 + rng.IntN(0x80))
						}
					}
				}
			}

			wm, err := linalg.WrapGGML(tc.kind, raw, tc.N, tc.K, tc.outScale)
			if err != nil {
				t.Fatalf("WrapGGML: %v", err)
			}
			act := make([]float32, tc.K)
			for i := range act {
				act[i] = float32(rng.NormFloat64()) * 0.5
			}
			ref := make([]float64, tc.N)
			mag := make([]float64, tc.N)
			rowBuf := make([]float32, tc.K)
			for r := range tc.N {
				wm.Row(r, rowBuf)
				for c := range tc.K {
					p := float64(rowBuf[c]) * float64(act[c])
					ref[r] += p
					mag[r] += math.Abs(p)
				}
			}
			cpuOut := make([]float32, tc.N)
			wm.MatmulBT(act, cpuOut, 1)

			initVal := make([]float32, tc.N)
			bias := make([]float32, tc.N)
			for r := range tc.N {
				initVal[r] = float32(rng.NormFloat64())
				bias[r] = float32(rng.NormFloat64()) * 0.5
			}

			wBuf := gpu.NewBufferOf(d, raw)
			aBuf := NewBufferFloats(d, act)
			outBuf := d.NewBufferLen(tc.N)
			resBuf := NewBufferFloats(d, initVal)
			biasBuf := NewBufferFloats(d, bias)
			outBiasBuf := d.NewBufferLen(tc.N)
			uK := NewBufferU32(d, uint32(tc.K))
			uN := NewBufferU32(d, uint32(tc.N))
			uScale := NewBufferFloats(d, []float32{tc.outScale})

			pPlain, err := d.NewComputePipeline(lib, "gemv_"+kinfo.Stem+"_f32")
			if err != nil {
				t.Fatalf("pipeline plain: %v", err)
			}
			pResid, err := d.NewComputePipeline(lib, "gemv_"+kinfo.Stem+"_f32_resid")
			if err != nil {
				t.Fatalf("pipeline resid: %v", err)
			}
			pBias, err := d.NewComputePipeline(lib, "gemv_"+kinfo.Stem+"_f32_bias")
			if err != nil {
				t.Fatalf("pipeline bias: %v", err)
			}

			tgMem := (kinfo.SharedBytes + 15) &^ 15
			grid := ((tc.N + 31) / 32) * 256

			e := q.Begin()
			e.DispatchTG(pPlain, grid, 256, tgMem, wBuf, aBuf, tabsBuf, outBuf, uK, uN, uScale)
			e.DispatchTG(pResid, grid, 256, tgMem, wBuf, aBuf, tabsBuf, resBuf, uK, uN, uScale)
			e.DispatchTG(pBias, grid, 256, tgMem, wBuf, aBuf, tabsBuf, outBiasBuf, uK, uN, uScale, biasBuf)
			e.End()
			if err := e.Err(); err != nil {
				t.Fatalf("dispatch: %v", err)
			}

			got, gotRes, gotB := outBuf.Floats()[:tc.N], resBuf.Floats()[:tc.N], outBiasBuf.Floats()[:tc.N]
			var worst, maxAbs, dotGC, nG, nC float64
			for r := range tc.N {
				m := math.Max(mag[r], 1e-30)
				diff := math.Abs(float64(got[r]) - ref[r])
				maxAbs = math.Max(maxAbs, diff)
				worst = math.Max(worst, diff/m)
				worst = math.Max(worst, math.Abs(float64(gotRes[r])-(ref[r]+float64(initVal[r])))/(m+math.Abs(float64(initVal[r]))))
				worst = math.Max(worst, math.Abs(float64(gotB[r])-(ref[r]+float64(bias[r])))/(m+math.Abs(float64(bias[r]))))
				dotGC += float64(got[r]) * float64(cpuOut[r])
				nG += float64(got[r]) * float64(got[r])
				nC += float64(cpuOut[r]) * float64(cpuOut[r])
			}
			cos := dotGC / math.Sqrt(math.Max(nG*nC, 1e-30))
			t.Logf("%s: cos=%.7f maxAbs=%.3e worstRel=%.2e", tc.name, cos, maxAbs, worst)
			if worst > bar {
				t.Errorf("%s: worst |err|/sum|w*a| = %.2e > %.0e", tc.name, worst, bar)
			}
			if cos < 0.99999 {
				t.Errorf("%s: cosine vs CPU MatmulBT = %.7f < 0.99999", tc.name, cos)
			}
		})
	}
}

// TestGemvNativeDense_GSQRCO verifies the dense Metal f32-activation GEMV kernels (plain, residual, and bias,
// including outScale != 1) for all ten non-FP4 native low-bit formats (Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
// IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) against aikit's linalg.WrapGGML reference.
func TestGemvNativeDense_GSQRCO(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer d.ReleaseObjects()
	defer d.ReleaseAll()

	lib, err := d.CompileLibrary(NativeMoEMSL, MSL3_1)
	if err != nil {
		t.Fatalf("compile NativeMoEMSL: %v", err)
	}
	blob, err := nativetab.MetalBlob()
	if err != nil {
		t.Fatalf("nativetab.MetalBlob: %v", err)
	}
	tabsBuf := gpu.NewBufferOf(d, blob)
	q := d.NewCommandQueue()

	const bar = 1e-5
	rng := rand.New(rand.NewPCG(91, 211))

	cases := []struct {
		kind     linalg.Kind
		outScale float32
		N, K     int
		name     string
	}{
		{linalg.KindQ2_0, 1.0, 1, 64, "q2_0_1x64_s1"},
		{linalg.KindQ2_0, 0.75, 35, 256, "q2_0_35x256_s075"},
		{linalg.KindIQ1S, 1.0, 1, 256, "iq1s_1x256_s1"},
		{linalg.KindIQ1S, 1.25, 35, 512, "iq1s_35x512_s125"},
		{linalg.KindIQ2XXS, 1.0, 1, 256, "iq2xxs_1x256_s1"},
		{linalg.KindIQ2XXS, 0.5, 35, 512, "iq2xxs_35x512_s05"},
		{linalg.KindIQ2XS, 1.0, 1, 256, "iq2xs_1x256_s1"},
		{linalg.KindIQ2XS, 1.5, 35, 512, "iq2xs_35x512_s15"},
		{linalg.KindIQ2S, 1.0, 1, 256, "iq2s_1x256_s1"},
		{linalg.KindIQ2S, 0.875, 35, 512, "iq2s_35x512_s0875"},
		{linalg.KindIQ1M, 1.0, 1, 256, "iq1m_1x256_s1"},
		{linalg.KindIQ1M, 0.625, 35, 512, "iq1m_35x512_s0625"},
		{linalg.KindIQ1M, 1.75, 129, 1024, "iq1m_129x1024_s175"},
		{linalg.KindIQ3XXS, 1.0, 1, 256, "iq3xxs_1x256_s1"},
		{linalg.KindIQ3XXS, 0.375, 35, 512, "iq3xxs_35x512_s0375"},
		{linalg.KindIQ3XXS, 1.5, 129, 1024, "iq3xxs_129x1024_s15"},
		{linalg.KindIQ3S, 1.0, 1, 256, "iq3s_1x256_s1"},
		{linalg.KindIQ3S, 0.875, 35, 512, "iq3s_35x512_s0875"},
		{linalg.KindIQ3S, 2.25, 129, 1024, "iq3s_129x1024_s225"},
		{linalg.KindIQ4NL, 1.0, 1, 32, "iq4nl_1x32_s1"},
		{linalg.KindIQ4NL, 0.5, 7, 96, "iq4nl_7x96_s05"},
		{linalg.KindIQ4NL, 1.25, 35, 256, "iq4nl_35x256_s125"},
		{linalg.KindIQ4NL, 0.75, 129, 512, "iq4nl_129x512_s075"},
		{linalg.KindIQ4XS, 1.0, 1, 256, "iq4xs_1x256_s1"},
		{linalg.KindIQ4XS, 0.625, 35, 512, "iq4xs_35x512_s0625"},
		{linalg.KindIQ4XS, 1.5, 129, 1024, "iq4xs_129x1024_s15"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kinfo := nativetab.MetalKernels[tc.kind]
			rb, ok := linalg.GGMLRowBytes(tc.kind, tc.K)
			if !ok {
				t.Fatalf("GGMLRowBytes(%s, %d) = false", tc.kind, tc.K)
			}
			raw := make([]byte, tc.N*rb)
			for i := range raw {
				raw[i] = byte(rng.IntN(256))
			}
			nblk := tc.K / kinfo.BlockElems
			bbytes := rb / nblk
			for r := range tc.N {
				rowRaw := raw[r*rb : (r+1)*rb]
				for b := range nblk {
					if tc.kind == linalg.KindIQ1M {
						rowRaw[b*bbytes+55] = (rowRaw[b*bbytes+55] & 0x8F) | 0x30
					} else {
						rowRaw[b*bbytes+1] = (rowRaw[b*bbytes+1] & 0x1F) | 0x30
					}
				}
			}

			wm, err := linalg.WrapGGML(tc.kind, raw, tc.N, tc.K, tc.outScale)
			if err != nil {
				t.Fatalf("WrapGGML: %v", err)
			}
			act := make([]float32, tc.K)
			for i := range act {
				act[i] = float32(rng.NormFloat64()) * 0.5
			}
			ref := make([]float64, tc.N)
			mag := make([]float64, tc.N)
			rowBuf := make([]float32, tc.K)
			for r := range tc.N {
				wm.Row(r, rowBuf)
				for c := range tc.K {
					p := float64(rowBuf[c]) * float64(act[c])
					ref[r] += p
					mag[r] += math.Abs(p)
				}
			}
			cpuOut := make([]float32, tc.N)
			wm.MatmulBT(act, cpuOut, 1)

			initVal := make([]float32, tc.N)
			bias := make([]float32, tc.N)
			for r := range tc.N {
				initVal[r] = float32(rng.NormFloat64())
				bias[r] = float32(rng.NormFloat64()) * 0.5
			}

			wBuf := gpu.NewBufferOf(d, raw)
			aBuf := NewBufferFloats(d, act)
			outBuf := d.NewBufferLen(tc.N)
			resBuf := NewBufferFloats(d, initVal)
			biasBuf := NewBufferFloats(d, bias)
			outBiasBuf := d.NewBufferLen(tc.N)
			uK := NewBufferU32(d, uint32(tc.K))
			uN := NewBufferU32(d, uint32(tc.N))
			uScale := NewBufferFloats(d, []float32{tc.outScale})

			pPlain, err := d.NewComputePipeline(lib, "gemv_"+kinfo.Stem+"_f32")
			if err != nil {
				t.Fatalf("pipeline plain: %v", err)
			}
			pResid, err := d.NewComputePipeline(lib, "gemv_"+kinfo.Stem+"_f32_resid")
			if err != nil {
				t.Fatalf("pipeline resid: %v", err)
			}
			pBias, err := d.NewComputePipeline(lib, "gemv_"+kinfo.Stem+"_f32_bias")
			if err != nil {
				t.Fatalf("pipeline bias: %v", err)
			}

			tgMem := (kinfo.SharedBytes + 15) &^ 15
			grid := ((tc.N + 31) / 32) * 256

			e := q.Begin()
			e.DispatchTG(pPlain, grid, 256, tgMem, wBuf, aBuf, tabsBuf, outBuf, uK, uN, uScale)
			e.DispatchTG(pResid, grid, 256, tgMem, wBuf, aBuf, tabsBuf, resBuf, uK, uN, uScale)
			e.DispatchTG(pBias, grid, 256, tgMem, wBuf, aBuf, tabsBuf, outBiasBuf, uK, uN, uScale, biasBuf)
			e.End()
			if err := e.Err(); err != nil {
				t.Fatalf("dispatch: %v", err)
			}

			got, gotRes, gotB := outBuf.Floats()[:tc.N], resBuf.Floats()[:tc.N], outBiasBuf.Floats()[:tc.N]
			var worst, maxAbs, dotGC, nG, nC float64
			for r := range tc.N {
				m := math.Max(mag[r], 1e-30)
				diff := math.Abs(float64(got[r]) - ref[r])
				maxAbs = math.Max(maxAbs, diff)
				worst = math.Max(worst, diff/m)
				worst = math.Max(worst, math.Abs(float64(gotRes[r])-(ref[r]+float64(initVal[r])))/(m+math.Abs(float64(initVal[r]))))
				worst = math.Max(worst, math.Abs(float64(gotB[r])-(ref[r]+float64(bias[r])))/(m+math.Abs(float64(bias[r]))))
				dotGC += float64(got[r]) * float64(cpuOut[r])
				nG += float64(got[r]) * float64(got[r])
				nC += float64(cpuOut[r]) * float64(cpuOut[r])
			}
			cos := dotGC / math.Sqrt(math.Max(nG*nC, 1e-30))
			t.Logf("%s: cos=%.7f maxAbs=%.3e worstRel=%.2e", tc.name, cos, maxAbs, worst)
			if worst > bar {
				t.Errorf("%s: worst |err|/sum|w*a| = %.2e > %.0e", tc.name, worst, bar)
			}
			if cos < 0.99999 {
				t.Errorf("%s: cosine vs CPU MatmulBT = %.7f < 0.99999", tc.name, cos)
			}
		})
	}
}
