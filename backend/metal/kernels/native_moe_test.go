//go:build darwin

package kernels

import (
	"math"
	"math/rand"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/nativetab"
)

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
	blob, err := nativetab.Blob()
	if err != nil {
		t.Fatalf("nativetab.Blob: %v", err)
	}
	tabsBuf := gpu.NewBufferOf(d, blob)

	q := d.NewCommandQueue()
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

	for kind, k := range nativetab.Kernels {
		t.Run(string(kind), func(t *testing.T) {
			rb, ok := linalg.GGMLRowBytes(kind, cols)
			if !ok {
				t.Fatalf("GGMLRowBytes(%s, %d) = false", kind, cols)
			}
			raw := make([]byte, nE*rows*rb)
			for i := range raw {
				raw[i] = byte(rng.Intn(256))
			}
			// Keep f16 block scales finite (mask exponent bits to avoid NaN/Inf on random bytes).
			for e := range nE * rows {
				rowRaw := raw[e*rb : (e+1)*rb]
				nblk := cols / k.BlockElems
				bbytes := rb / nblk
				if kind == linalg.KindMXFP4 {
					for b := range nblk {
						rowRaw[b*bbytes] = byte(115 + rng.Intn(25)) // finite e8m0 scale
					}
				} else if kind != linalg.KindNVFP4 {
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
			rowBuf := make([]float32, cols)
			for r := range rows {
				wm.Row(r, rowBuf)
				var s float64
				for c := range cols {
					s += float64(rowBuf[c]) * float64(act[c])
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
			for r := range rows {
				diff := math.Abs(float64(got[r] - want[r]))
				tol := 1e-4*math.Abs(float64(want[r])) + 1e-4
				if diff > tol || math.IsNaN(diff) {
					t.Fatalf("plain row %d: got %g, want %g (diff %g > tol %g)", r, got[r], want[r], diff, tol)
				}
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
			for r := range rows {
				exp := initDst[r] + wgt[0]*want[r]
				diff := math.Abs(float64(got[r] - exp))
				tol := 1e-4*math.Abs(float64(exp)) + 1e-4
				if diff > tol || math.IsNaN(diff) {
					t.Fatalf("wacc row %d: got %g, want %g (diff %g > tol %g)", r, got[r], exp, diff, tol)
				}
			}
		})
	}
}
