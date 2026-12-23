//go:build darwin

package kernels

import (
	"hash/fnv"
	"maps"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/nativetab"
)

// TestMetalNativeMoEKernels_allFormats checks both entries of every native kind against the CPU reference within
// nativeMoEBar of the row's Σ|w·a|. Each kind draws its weights from a generator seeded by its name, so its data does not
// depend on map order or on which other kinds exist.
func TestMetalNativeMoEKernels_allFormats(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer d.ReleaseObjects()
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
	// nativeMoEBar bounds |gpu − cpu| / Σ|w·a|: an error relative to |cpu| is unbounded where a row's terms cancel, and the
	// f32 accumulation error is proportional to Σ|w·a|, not to the result. It is the CUDA stage-K gate's bar, well above
	// the error f32 accumulation over these 256 columns reaches and far below what one wrong block or table entry adds.
	const nativeMoEBar = 1e-5
	rng := rand.New(rand.NewSource(42))
	const nE, rows, cols = 3, 35, 256 // non-multiple-of-32 rows + full 256 cols (covers every block size)
	act := make([]float32, cols)
	for i := range act {
		act[i] = (rng.Float32()*2 - 1) * 0.5
	}
	actBuf := NewBufferFloats(d, act)
	outScales := []float32{0.75, 1.25, 0.5}
	scaleBuf := NewBufferFloats(d, outScales)
	idxBuf := gpu.NewBufferOf(d, []uint32{2, 0})
	eidBuf := gpu.NewBufferOf(d, []uint32{1, 2})
	wgt := []float32{0.6, 0.4}
	wgtBuf := NewBufferFloats(d, wgt)
	uSlot := NewBufferU32(d, 0)
	uRows := NewBufferU32(d, rows)
	uN := NewBufferU32(d, rows)

	for _, kind := range slices.Sorted(maps.Keys(nativetab.MetalKernels)) {
		k := nativetab.MetalKernels[kind]
		t.Run(string(kind), func(t *testing.T) {
			h := fnv.New64a()
			h.Write([]byte(kind))
			rng := rand.New(rand.NewSource(int64(h.Sum64())))
			rb, ok := linalg.GGMLRowBytes(kind, cols)
			if !ok {
				t.Fatalf("GGMLRowBytes(%s, %d) = false", kind, cols)
			}
			raw := make([]byte, nE*rows*rb)
			for i := range raw {
				raw[i] = byte(rng.Intn(256))
			}
			// Keep block scales finite (mask exponent bits to avoid NaN/Inf on random bytes).
			for e := range nE * rows {
				rowRaw := raw[e*rb : (e+1)*rb]
				nblk := cols / k.BlockElems
				bbytes := rb / nblk
				switch kind {
				case linalg.KindMXFP4:
					for b := range nblk {
						rowRaw[b*bbytes] = byte(115 + rng.Intn(25)) // finite e8m0 scale
					}
				case linalg.KindNVFP4:
					// ue4m3 scales are always finite.
				case linalg.KindIQ1M:
					for b := range nblk {
						// IQ1_M stores d's top nibble in the high nibble of scales[3] (byte 55).
						rowRaw[b*bbytes+55] = (rowRaw[b*bbytes+55] & 0x8F) | 0x30
					}
				default:
					for b := range nblk {
						rowRaw[b*bbytes+1] = (rowRaw[b*bbytes+1] & 0x1F) | 0x30 // finite f16
					}
				}
			}

			// Reference on expert idx[0]=2 with outScale[eid[0]=1].
			expRaw := raw[2*rows*rb : 3*rows*rb]
			wm, err := linalg.WrapGGML(kind, expRaw, rows, cols, outScales[1])
			if err != nil {
				t.Fatalf("WrapGGML: %v", err)
			}
			want := make([]float32, rows)
			absDot := make([]float64, rows) // Σ|w·a| per row
			rowBuf := make([]float32, cols)
			for r := range rows {
				wm.Row(r, rowBuf)
				var s float64
				for c := range cols {
					p := float64(rowBuf[c]) * float64(act[c])
					s += p
					absDot[r] += math.Abs(p)
				}
				want[r] = float32(s)
			}

			wBuf := gpu.NewBufferOf(d, raw)
			uKBlocks := NewBufferU32(d, uint32(cols/k.BlockElems))
			dstBuf := NewBufferFloats(d, make([]float32, rows))
			tgMem := (k.SharedBytes + 15) &^ 15
			grid := ((rows + 31) / 32) * 256

			// Plain GEMV.
			pPlain, err := d.NewComputePipeline(lib, "gemv_"+k.Stem+"_moe")
			if err != nil {
				t.Fatalf("pipeline plain: %v", err)
			}
			enc := q.Begin()
			enc.DispatchTG(pPlain, grid, 256, tgMem, wBuf, actBuf, tabsBuf, scaleBuf, idxBuf, eidBuf, wgtBuf,
				uSlot, uRows, uN, uKBlocks, dstBuf)
			enc.End()
			if err := enc.Err(); err != nil {
				t.Fatalf("plain err: %v", err)
			}
			got := dstBuf.Floats()
			var dotGW, nG, nW float64
			for r := range rows {
				diff := math.Abs(float64(got[r]) - float64(want[r]))
				tol := nativeMoEBar * absDot[r]
				if !(diff <= tol) {
					t.Fatalf("plain row %d: got %g, want %g (diff %g > tol %g)", r, got[r], want[r], diff, tol)
				}
				dotGW += float64(got[r]) * float64(want[r])
				nG += float64(got[r]) * float64(got[r])
				nW += float64(want[r]) * float64(want[r])
			}
			cosPlain := dotGW / math.Sqrt(math.Max(nG*nW, 1e-30))
			if cosPlain < 0.99999 {
				t.Fatalf("plain cosine = %.7f < 0.99999", cosPlain)
			}

			// Wacc GEMV onto non-zero initial dst.
			initDst := make([]float32, rows)
			for r := range rows {
				initDst[r] = float32(r)*0.1 - 1.5
			}
			copy(dstBuf.Floats(), initDst)
			pWacc, err := d.NewComputePipeline(lib, "gemv_"+k.Stem+"_moe_wacc")
			if err != nil {
				t.Fatalf("pipeline wacc: %v", err)
			}
			enc = q.Begin()
			enc.DispatchTG(pWacc, grid, 256, tgMem, wBuf, actBuf, tabsBuf, scaleBuf, idxBuf, eidBuf, wgtBuf,
				uSlot, uRows, uN, uKBlocks, dstBuf)
			enc.End()
			if err := enc.Err(); err != nil {
				t.Fatalf("wacc err: %v", err)
			}
			got = dstBuf.Floats()
			var dotW, nWG, nWE float64
			for r := range rows {
				exp := initDst[r] + wgt[0]*want[r]
				diff := math.Abs(float64(got[r]) - float64(exp))
				tol := nativeMoEBar * (float64(wgt[0])*absDot[r] + math.Abs(float64(initDst[r])))
				if !(diff <= tol) {
					t.Fatalf("wacc row %d: got %g, want %g (diff %g > tol %g)", r, got[r], exp, diff, tol)
				}
				dotW += float64(got[r]) * float64(exp)
				nWG += float64(got[r]) * float64(got[r])
				nWE += float64(exp) * float64(exp)
			}
			cosWacc := dotW / math.Sqrt(math.Max(nWG*nWE, 1e-30))
			if cosWacc < 0.99999 {
				t.Fatalf("wacc cosine = %.7f < 0.99999", cosWacc)
			}
			t.Logf("%s: cosPlain=%.7f cosWacc=%.7f", kind, cosPlain, cosWacc)
		})
	}
}
