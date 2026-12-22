//go:build darwin

package metal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// makeTestQ80Raw populates N*K Q8_0 blocks (34 bytes per 32 elements) with finite f16 scales and int8 quants.
func makeTestQ80Raw(rng *rand.Rand, dst []byte, N, K int) {
	nb := K / 32
	for b := range N * nb {
		blk := dst[b*34 : (b+1)*34]
		h := f32ToF16(float32(0.002 + 0.015*rng.Float64()))
		blk[0], blk[1] = byte(h), byte(h>>8)
		for i := range 32 {
			blk[2+i] = byte(int8(rng.IntN(255) - 127))
		}
	}
}

// makeTestQ4KRaw populates N*K Q4_K super-blocks (144 bytes per 256 elements) with finite f16 scales.
func makeTestQ4KRaw(rng *rand.Rand, dst []byte, N, K int) {
	nb := K / 256
	for b := range N * nb {
		blk := dst[b*144 : (b+1)*144]
		hd := f32ToF16(float32(0.002 + 0.01*rng.Float64()))
		hm := f32ToF16(float32(0.001 + 0.005*rng.Float64()))
		blk[0], blk[1] = byte(hd), byte(hd>>8)
		blk[2], blk[3] = byte(hm), byte(hm>>8)
		for i := 4; i < 144; i++ {
			blk[i] = byte(rng.IntN(256))
		}
	}
}

// makeTestFP4Raw populates N*K NVFP4 or MXFP4 raw blocks with finite scales.
func makeTestFP4Raw(rng *rand.Rand, kind linalg.Kind, dst []byte, N, K int) {
	rb, _ := linalg.GGMLRowBytes(kind, K)
	for i := range dst {
		dst[i] = byte(rng.IntN(256))
	}
	if kind == linalg.KindMXFP4 {
		nb := K / 32
		for r := range N {
			for b := range nb {
				dst[r*rb+b*17] = byte(115 + rng.IntN(25))
			}
		}
		return
	}
	nb := K / 64
	for r := range N {
		for b := range nb {
			for s := range 4 {
				dst[r*rb+b*36+s] = byte(0x20 + rng.IntN(0x80))
			}
		}
	}
}

// setupQ4KLaneResident compiles the decode + batched-step library and binds the q4k lane pipelines on d.
func setupQ4KLaneResident(t *testing.T, d *Device, bindFP4 bool) *resident {
	t.Helper()
	lib, err := d.CompileLibrary(allKernels+mc3RowsKernels, MSL3_1)
	if err != nil {
		t.Fatalf("compile allKernels+mc3RowsKernels: %v", err)
	}
	pipe := func(name string) Pipeline {
		p, err := d.NewComputePipeline(lib, name)
		if err != nil {
			t.Fatalf("pipeline %s: %v", name, err)
		}
		return p
	}
	r := &resident{d: d}
	b := &residentBuild{d: d, r: r, pipe: pipe}
	b.bindQ4KLanePipelines()
	if bindFP4 {
		if err := r.bindNativeDense(d); err != nil {
			t.Fatalf("bindNativeDense: %v", err)
		}
	}
	return r
}

// initSegUniforms populates uN (and uScale for nvfp4/mxfp4) on each segment in segs.
func initSegUniforms(d *Device, segs []q4kSeg) {
	for i := range segs {
		segs[i].uN = NewBufferU32On(gpu.UnlinedLine, d, uint32(segs[i].rows))
		if segs[i].kind == "nvfp4" || segs[i].kind == "mxfp4" {
			segs[i].uScale = NewBufferFloatsOn(gpu.UnlinedLine, d, []float32{segs[i].outScale})
		}
	}
}

// TestQ4KLane_Q8_0_aliasAndDispatch verifies zero-copy MAP_SHARED aliasing for Q8_0 blocks (contiguous merge,
// non-adjacent individual aliasing, heap fallback, and summary reporting), mixed-segment q4kGemv dispatch (plain,
// residual, bias) against CPU reference, and bit-identical batched-step mc3_gemv_q8_0_f32_rows<B>.
func TestQ4KLane_Q8_0_aliasAndDispatch(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer d.ReleaseObjects()
	defer d.ReleaseAll()

	rng := rand.New(rand.NewPCG(2026, 80))
	page := os.Getpagesize()
	const rows, cols = 8, 256
	q8Size := rows * linalg.Q8_0RowBytes(cols) // 8 * 8 * 34 = 2176 bytes (16-byte aligned)

	filePath := filepath.Join(t.TempDir(), "q80-alias.bin")
	buf := make([]byte, 4*page)
	makeTestQ80Raw(rng, buf[0:q8Size], rows, cols)
	makeTestQ80Raw(rng, buf[q8Size:2*q8Size], rows, cols)
	const offC = 8192 // 16-byte aligned, non-adjacent to A/B
	makeTestQ80Raw(rng, buf[offC:offC+q8Size], rows, cols)
	if err := os.WriteFile(filePath, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filePath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	mapped, err := syscall.Mmap(int(f.Fd()), 0, len(buf), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		t.Fatal(err)
	}
	defer syscall.Munmap(mapped)

	q8A, err := linalg.WrapQ8_0(mapped[0:q8Size], rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	q8B, err := linalg.WrapQ8_0(mapped[q8Size:2*q8Size], rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	q8C, err := linalg.WrapQ8_0(mapped[offC:offC+q8Size], rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	heapQ8Raw := append([]byte(nil), buf[:q8Size]...)
	heapQ8, err := linalg.WrapQ8_0(heapQ8Raw, rows, cols)
	if err != nil {
		t.Fatal(err)
	}

	m := &aliasTestModel{path: filePath, mmap: mapped}
	a := &weightAlias{m: m, page: page}

	// Contiguous Q8_0 pair -> one merged no-copy segment, zero anonymous copy.
	segs := q4kLaneProjOn(mem.LineDense, d, a, nil, &q8A, &q8B)
	if len(segs) != 1 || segs[0].kind != "q8_0" || segs[0].rows != 2*rows || segs[0].off != 0 {
		t.Fatalf("contiguous Q8_0 group: got %+v, want 1 merged q8_0 seg of %d rows", segs, 2*rows)
	}
	if a.q80Bytes != int64(2*q8Size) || a.q80Tensors != 2 || a.copyB != 0 {
		t.Fatalf("contiguous Q8_0 stats: q80Bytes=%d q80Tensors=%d copyB=%d, want %d, 2, 0", a.q80Bytes, a.q80Tensors, a.copyB, 2*q8Size)
	}

	// Non-adjacent Q8_0 pair -> two individually aliased segments, zero anonymous copy.
	segs2 := q4kLaneProjOn(mem.LineDense, d, a, nil, &q8A, &q8C)
	if len(segs2) != 2 || segs2[0].off != 0 || segs2[1].off != rows || segs2[1].kind != "q8_0" {
		t.Fatalf("non-adjacent Q8_0 group: got %+v, want 2 q8_0 segs", segs2)
	}
	if a.q80Bytes != int64(4*q8Size) || a.copyB != 0 {
		t.Fatalf("non-adjacent Q8_0 stats: q80Bytes=%d copyB=%d, want %d and 0", a.q80Bytes, a.copyB, 4*q8Size)
	}

	// Heap-backed Q8_0 -> falls back to copy and accounts copyB accurately.
	segsHeap := q4kLaneProjOn(mem.LineDense, d, a, nil, &heapQ8)
	if len(segsHeap) != 1 || segsHeap[0].kind != "q8_0" || a.copyB != int64(q8Size) {
		t.Fatalf("heap Q8_0: segs=%+v copyB=%d, want 1 seg and copyB=%d", segsHeap, a.copyB, q8Size)
	}
	if sum := a.summary(); !strings.Contains(sum, "q8_0 (") {
		t.Errorf("alias summary missing q8_0 section: %q", sum)
	}

	// Mixed fused projection: Q8_0 (aliased) + Q4_K (heap) + int8 (heap) dispatched through r.q4kGemv.
	q4Raw := make([]byte, 5*linalg.Q4KRowBytes(cols))
	makeTestQ4KRaw(rng, q4Raw, 5, cols)
	q4WM, err := linalg.WrapQ4K(q4Raw, 5, cols)
	if err != nil {
		t.Fatal(err)
	}
	i8Codes := make([]int8, 7*cols)
	for i := range i8Codes {
		i8Codes[i] = int8(rng.IntN(255) - 127)
	}
	i8Scales := make([]float32, 7)
	for i := range i8Scales {
		i8Scales[i] = float32(0.005 + 0.01*rng.Float64())
	}
	i8WM := linalg.WrapInt8(i8Codes, i8Scales, 7, cols, false)

	parts := []*linalg.WeightMat{&q8A, &q8B, &q4WM, &i8WM}
	mixed := q4kLaneProjOn(mem.LineDense, d, a, nil, parts...)
	initSegUniforms(d, mixed)
	totalRows := 2*rows + 5 + 7

	r := setupQ4KLaneResident(t, d, false)
	q := d.NewCommandQueue()

	act := make([]float32, cols)
	for i := range act {
		act[i] = float32(rng.NormFloat64())
	}
	bias := make([]float32, totalRows)
	initVal := make([]float32, totalRows)
	for i := range totalRows {
		bias[i] = float32(rng.NormFloat64())
		initVal[i] = float32(rng.NormFloat64()) * 2
	}

	// Exact f64 reference over all parts.
	ref := make([]float64, totalRows)
	mag := make([]float64, totalRows)
	rowBuf := make([]float32, cols)
	off := 0
	for _, wm := range parts {
		for rr := range wm.Rows() {
			wm.Row(rr, rowBuf)
			for c := range cols {
				p := float64(rowBuf[c]) * float64(act[c])
				ref[off+rr] += p
				mag[off+rr] += math.Abs(p)
			}
		}
		off += wm.Rows()
	}

	bAx := NewBufferFloats(d, act)
	bOut := d.NewBufferLen(totalRows)
	bRes := NewBufferFloats(d, initVal)
	bBias := NewBufferFloats(d, bias)
	bOutB := d.NewBufferLen(totalRows)
	uK := NewBufferU32(d, uint32(cols))

	e := q.Begin()
	r.q4kGemv(e, mixed, false, Buffer{}, bAx, bOut, uK)
	r.q4kGemv(e, mixed, true, Buffer{}, bAx, bRes, uK)
	r.q4kGemv(e, mixed, false, bBias, bAx, bOutB, uK)
	e.End()
	if err := e.Err(); err != nil {
		t.Fatalf("q4kGemv dispatch: %v", err)
	}

	got, gotRes, gotB := bOut.Floats()[:totalRows], bRes.Floats()[:totalRows], bOutB.Floats()[:totalRows]
	const bar = 1e-5
	for i := range totalRows {
		m := math.Max(mag[i], 1e-30)
		if err := math.Abs(float64(got[i])-ref[i]) / m; err > bar {
			t.Fatalf("mixed plain row %d: rel err %.2e > %.0e", i, err, bar)
		}
		if err := math.Abs(float64(gotRes[i])-(ref[i]+float64(initVal[i]))) / (m + math.Abs(float64(initVal[i]))); err > bar {
			t.Fatalf("mixed resid row %d: rel err %.2e > %.0e", i, err, bar)
		}
		if err := math.Abs(float64(gotB[i])-(ref[i]+float64(bias[i]))) / (m + math.Abs(float64(bias[i]))); err > bar {
			t.Fatalf("mixed bias row %d: rel err %.2e > %.0e", i, err, bar)
		}
	}

	// Verify mc3_gemv_q8_0_f32_rows<B> is bit-identical to decode gemv_q8_0_f32_rows4 for B in {1, 2, 4, 8}.
	initSegUniforms(d, segs)
	q8N := segs[0].rows
	for _, B := range []int{1, 2, 4, 8} {
		axB := make([]float32, B*cols)
		for i := range axB {
			axB[i] = float32(rng.NormFloat64())
		}
		bAxB := NewBufferFloats(d, axB)
		uLda := NewBufferU32(d, uint32(cols))
		uLdo := NewBufferU32(d, uint32(q8N))
		bBiasQ8 := NewBufferFloats(d, bias[:q8N])

		for mode := range uint32(3) {
			initB := make([]float32, B*q8N)
			for i := range initB {
				initB[i] = float32(rng.NormFloat64())
			}
			bStepOut := NewBufferFloats(d, initB)
			uMode := NewBufferU32(d, mode)

			e := q.Begin()
			e.Dispatch(r.pQ8_0Rows[B], q8N*32, 256, segs[0].w, bAxB, bStepOut, uK, segs[0].uN, uLda, uLdo, bBiasQ8, uMode)
			e.End()
			if err := e.Err(); err != nil {
				t.Fatalf("mc3_gemv_q8_0_f32_rows%d mode %d: %v", B, mode, err)
			}
			stepGot := slices.Clone(bStepOut.Floats()[:B*q8N])

			for mIdx := range B {
				bRowAx := NewBufferFloats(d, axB[mIdx*cols:(mIdx+1)*cols])
				bDecOut := NewBufferFloats(d, initB[mIdx*q8N:(mIdx+1)*q8N])
				e := q.Begin()
				switch mode {
				case 0:
					r.q4kGemv(e, segs, false, Buffer{}, bRowAx, bDecOut, uK)
				case 1:
					r.q4kGemv(e, segs, false, bBiasQ8, bRowAx, bDecOut, uK)
				case 2:
					r.q4kGemv(e, segs, true, Buffer{}, bRowAx, bDecOut, uK)
				}
				e.End()
				decGot := bDecOut.Floats()[:q8N]
				for rr := range q8N {
					aVal, cVal := stepGot[mIdx*q8N+rr], decGot[rr]
					if math.Float32bits(aVal) != math.Float32bits(cVal) {
						t.Fatalf("B=%d mode=%d row %d/%d: step=%g (%#08x) != decode=%g (%#08x)",
							B, mode, mIdx, rr, aVal, math.Float32bits(aVal), cVal, math.Float32bits(cVal))
					}
				}
			}
		}
	}
}

// TestQ4KLane_NVFP4_MXFP4_aliasAndDispatch verifies zero-copy MAP_SHARED aliasing, distinct-outScale segment splitting,
// q4kGemv (plain, residual, bias), and q4kStepGemv for native dense NVFP4 and MXFP4 segments on Metal.
func TestQ4KLane_NVFP4_MXFP4_aliasAndDispatch(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer d.ReleaseObjects()
	defer d.ReleaseAll()

	rng := rand.New(rand.NewPCG(2026, 404))
	page := os.Getpagesize()
	const rows, cols = 16, 256
	nvRB, _ := linalg.GGMLRowBytes(linalg.KindNVFP4, cols) // 4 * 36 = 144 B/row
	mxRB, _ := linalg.GGMLRowBytes(linalg.KindMXFP4, cols) // 8 * 17 = 136 B/row
	nvSize := rows * nvRB                                  // 2304 B (16-byte aligned)
	mxSize := rows * mxRB                                  // 2176 B (16-byte aligned)

	filePath := filepath.Join(t.TempDir(), "fp4-alias.bin")
	buf := make([]byte, 4*page)
	makeTestFP4Raw(rng, linalg.KindNVFP4, buf[0:nvSize], rows, cols)
	makeTestFP4Raw(rng, linalg.KindNVFP4, buf[nvSize:2*nvSize], rows, cols)
	const offMX = 8192
	makeTestFP4Raw(rng, linalg.KindMXFP4, buf[offMX:offMX+mxSize], rows, cols)
	if err := os.WriteFile(filePath, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filePath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	mapped, err := syscall.Mmap(int(f.Fd()), 0, len(buf), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		t.Fatal(err)
	}
	defer syscall.Munmap(mapped)

	nvSameA, err := linalg.WrapGGML(linalg.KindNVFP4, mapped[0:nvSize], rows, cols, 0.75)
	if err != nil {
		t.Fatal(err)
	}
	nvSameB, err := linalg.WrapGGML(linalg.KindNVFP4, mapped[nvSize:2*nvSize], rows, cols, 0.75)
	if err != nil {
		t.Fatal(err)
	}
	nvDiffScale, err := linalg.WrapGGML(linalg.KindNVFP4, mapped[nvSize:2*nvSize], rows, cols, 1.875)
	if err != nil {
		t.Fatal(err)
	}
	mxMapped, err := linalg.WrapGGML(linalg.KindMXFP4, mapped[offMX:offMX+mxSize], rows, cols, 1.25)
	if err != nil {
		t.Fatal(err)
	}
	heapMXRaw := make([]byte, 9*mxRB)
	makeTestFP4Raw(rng, linalg.KindMXFP4, heapMXRaw, 9, cols)
	mxHeap, err := linalg.WrapGGML(linalg.KindMXFP4, heapMXRaw, 9, cols, 0.625)
	if err != nil {
		t.Fatal(err)
	}

	m := &aliasTestModel{path: filePath, mmap: mapped}
	a := &weightAlias{m: m, page: page}

	// Contiguous NVFP4 pair with identical outScale -> merged into 1 no-copy segment.
	segsMerged := q4kLaneProjOn(mem.LineDense, d, a, nil, &nvSameA, &nvSameB)
	if len(segsMerged) != 1 || segsMerged[0].kind != "nvfp4" || segsMerged[0].rows != 2*rows || segsMerged[0].outScale != 0.75 {
		t.Fatalf("merged NVFP4 segs: got %+v", segsMerged)
	}
	if a.nativeDenseBytes != int64(2*nvSize) || a.copyB != 0 {
		t.Fatalf("merged NVFP4 stats: nativeDenseBytes=%d copyB=%d, want %d and 0", a.nativeDenseBytes, a.copyB, 2*nvSize)
	}

	// Contiguous NVFP4 pair with DIFFERENT outScales -> split into 2 segments preserving each outScale!
	segsSplit := q4kLaneProjOn(mem.LineDense, d, a, nil, &nvSameA, &nvDiffScale, &mxMapped, &mxHeap)
	if len(segsSplit) != 4 {
		t.Fatalf("split NVFP4+MXFP4 segs: got %d segs (%+v), want 4", len(segsSplit), segsSplit)
	}
	wantScales := []float32{0.75, 1.875, 1.25, 0.625}
	wantKinds := []string{"nvfp4", "nvfp4", "mxfp4", "mxfp4"}
	for i, sg := range segsSplit {
		if sg.kind != wantKinds[i] || sg.outScale != wantScales[i] {
			t.Fatalf("seg %d: kind=%q outScale=%v, want %q %v", i, sg.kind, sg.outScale, wantKinds[i], wantScales[i])
		}
	}
	if a.copyB != int64(len(heapMXRaw)) {
		t.Fatalf("heap MXFP4 copyB=%d, want %d", a.copyB, len(heapMXRaw))
	}
	if sum := a.summary(); !strings.Contains(sum, "native-fp4 (") {
		t.Errorf("alias summary missing native-fp4 section: %q", sum)
	}

	// Dispatch all 4 segments through r.q4kGemv (plain, residual, bias) and check against CPU linalg.WrapGGML.
	initSegUniforms(d, segsSplit)
	r := setupQ4KLaneResident(t, d, true)
	q := d.NewCommandQueue()

	parts := []*linalg.WeightMat{&nvSameA, &nvDiffScale, &mxMapped, &mxHeap}
	totalRows := 3*rows + 9
	act := make([]float32, cols)
	for i := range act {
		act[i] = float32(rng.NormFloat64()) * 0.5
	}
	bias := make([]float32, totalRows)
	initVal := make([]float32, totalRows)
	for i := range totalRows {
		bias[i] = float32(rng.NormFloat64()) * 0.5
		initVal[i] = float32(rng.NormFloat64())
	}

	ref := make([]float64, totalRows)
	mag := make([]float64, totalRows)
	cpuOut := make([]float32, totalRows)
	rowBuf := make([]float32, cols)
	off := 0
	for _, wm := range parts {
		wm.MatmulBT(act, cpuOut[off:off+wm.Rows()], 1)
		for rr := range wm.Rows() {
			wm.Row(rr, rowBuf)
			for c := range cols {
				p := float64(rowBuf[c]) * float64(act[c])
				ref[off+rr] += p
				mag[off+rr] += math.Abs(p)
			}
		}
		off += wm.Rows()
	}

	bAx := NewBufferFloats(d, act)
	bOut := d.NewBufferLen(totalRows)
	bRes := NewBufferFloats(d, initVal)
	bBias := NewBufferFloats(d, bias)
	bOutB := d.NewBufferLen(totalRows)
	uK := NewBufferU32(d, uint32(cols))

	e := q.Begin()
	r.q4kGemv(e, segsSplit, false, Buffer{}, bAx, bOut, uK)
	r.q4kGemv(e, segsSplit, true, Buffer{}, bAx, bRes, uK)
	r.q4kGemv(e, segsSplit, false, bBias, bAx, bOutB, uK)
	e.End()
	if err := e.Err(); err != nil {
		t.Fatalf("q4kGemv NVFP4/MXFP4 dispatch: %v", err)
	}

	got, gotRes, gotB := bOut.Floats()[:totalRows], bRes.Floats()[:totalRows], bOutB.Floats()[:totalRows]
	const bar = 1e-5
	var worst, maxAbs, dotGC, nG, nC float64
	for i := range totalRows {
		m := math.Max(mag[i], 1e-30)
		diff := math.Abs(float64(got[i]) - ref[i])
		maxAbs = math.Max(maxAbs, diff)
		worst = math.Max(worst, diff/m)
		worst = math.Max(worst, math.Abs(float64(gotRes[i])-(ref[i]+float64(initVal[i])))/(m+math.Abs(float64(initVal[i]))))
		worst = math.Max(worst, math.Abs(float64(gotB[i])-(ref[i]+float64(bias[i])))/(m+math.Abs(float64(bias[i]))))
		dotGC += float64(got[i]) * float64(cpuOut[i])
		nG += float64(got[i]) * float64(got[i])
		nC += float64(cpuOut[i]) * float64(cpuOut[i])
	}
	cos := dotGC / math.Sqrt(math.Max(nG*nC, 1e-30))
	t.Logf("NVFP4+MXFP4 mixed q4kSeg: cos=%.7f maxAbs=%.3e worstRel=%.2e", cos, maxAbs, worst)
	if worst > bar {
		t.Fatalf("mixed NVFP4+MXFP4 worstRel %.2e > %.0e", worst, bar)
	}
	if cos < 0.99999 {
		t.Fatalf("mixed NVFP4+MXFP4 cos %.7f < 0.99999", cos)
	}

	// Verify q4kStepGemv for B=3 over NVFP4+MXFP4 segments matches single-row q4kGemv bit-for-bit.
	const B = 3
	r.batch = &batchState{
		uMode:  [3]Buffer{NewBufferU32(d, 0), NewBufferU32(d, 1), NewBufferU32(d, 2)},
		noBias: NewBufferFloats(d, []float32{0}),
		uLd:    map[int]Buffer{cols: NewBufferU32(d, uint32(cols)), totalRows: NewBufferU32(d, uint32(totalRows))},
	}
	axB := make([]float32, B*cols)
	for i := range axB {
		axB[i] = float32(rng.NormFloat64()) * 0.5
	}
	bAxB := NewBufferFloats(d, axB)
	bStepOut := d.NewBufferLen(B * totalRows)
	e = q.Begin()
	r.q4kStepGemv(e, B, segsSplit, bBias, bAxB, cols, bStepOut, totalRows, uK)
	e.End()
	if err := e.Err(); err != nil {
		t.Fatalf("q4kStepGemv NVFP4/MXFP4: %v", err)
	}
	stepGot := slices.Clone(bStepOut.Floats()[:B*totalRows])
	for mIdx := range B {
		bRowAx := NewBufferFloats(d, axB[mIdx*cols:(mIdx+1)*cols])
		bDecOut := d.NewBufferLen(totalRows)
		e := q.Begin()
		r.q4kGemv(e, segsSplit, false, bBias, bRowAx, bDecOut, uK)
		e.End()
		decGot := bDecOut.Floats()[:totalRows]
		for rr := range totalRows {
			aVal, cVal := stepGot[mIdx*totalRows+rr], decGot[rr]
			if math.Float32bits(aVal) != math.Float32bits(cVal) {
				t.Fatalf("q4kStepGemv NVFP4/MXFP4 row %d/%d: %g != %g (%s)", mIdx, rr, aVal, cVal, fmt.Sprintf("%#08x vs %#08x", math.Float32bits(aVal), math.Float32bits(cVal)))
			}
		}
	}
}
