//go:build darwin

package metal

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	randv2 "math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// S6's first registered gate: logits byte-identical aliased vs copied — same bytes reach the same
// kernels, so a difference is a defect, not a tolerance. Both arms build a resident from the SAME .giw
// (GOINFER_METAL_ALIAS=0 then =1), run the same prefill + decode with the same embeddings, and compare
// every logit's bits. The alias arm must ALSO have really aliased something (r.alias.tensors > 0), or a
// passing comparison would be two runs of the copy path.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_TEST_GIW=~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.int4.metal.giw \
//	  go test -tags goinfer_testhooks ./metal/ -run TestWeightAlias_logitsByteIdentical -v
func TestWeightAlias_logitsByteIdentical(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads a real .giw twice)")
	}
	path := os.Getenv("GOINFER_TEST_GIW")
	if path == "" {
		t.Skip("set GOINFER_TEST_GIW to a metal-target .giw (prequant -quant int4 -target metal)")
	}
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}

	const prefillLen, nSteps = 24, 6
	type run struct {
		logits  [][]float32
		aliased int
		bytes   int64
		copied  int
	}
	runOne := func(alias bool) run {
		t.Helper()
		if alias {
			t.Setenv("GOINFER_METAL_ALIAS", "1")
		} else {
			t.Setenv("GOINFER_METAL_ALIAS", "0")
		}
		m, err := decoder.Load(path, decoder.Options{Quant: "int4"})
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		b := &metalBackend{}
		rf, ok, err := b.BuildResident(m)
		if err != nil || !ok {
			t.Fatalf("BuildResident: ok=%v err=%v", ok, err)
		}
		r := rf.(*metalResident).r
		var out run
		if r.alias != nil {
			out.aliased, out.bytes, out.copied = r.alias.tensors, r.alias.aliased, r.alias.copied
		}
		rng := rand.New(rand.NewSource(11))
		emb := func() []float32 {
			e := make([]float32, r.H)
			for j := range e {
				e[j] = float32(rng.NormFloat64()) * 0.05
			}
			return e
		}
		embs := make([][]float32, prefillLen)
		for i := range embs {
			embs[i] = emb()
		}
		if _, err := r.ForwardBatch(embs, 0); err != nil {
			t.Fatalf("ForwardBatch: %v", err)
		}
		for s := range nSteps {
			l := r.ForwardEmb(emb(), prefillLen+s)
			out.logits = append(out.logits, slices.Clone(l))
		}
		b.Close() // resident first (releases every MTLBuffer, no-copy ones included) ...
		m.Close() // ... then the model unmaps the .giw the no-copy buffers pointed into
		return out
	}

	copyRun := runOne(false)
	aliasRun := runOne(true)

	if copyRun.aliased != 0 {
		t.Fatalf("the copy arm aliased %d tensors — the toggle is not off", copyRun.aliased)
	}
	if aliasRun.aliased == 0 {
		t.Fatalf("the alias arm aliased NOTHING (copied %d) — the comparison below would be copy-vs-copy", aliasRun.copied)
	}
	t.Logf("alias arm: %d tensors, %.1f MB of nibbles not copied", aliasRun.aliased, float64(aliasRun.bytes)/(1<<20))

	for s := range copyRun.logits {
		a, c := aliasRun.logits[s], copyRun.logits[s]
		if len(a) != len(c) {
			t.Fatalf("step %d: %d vs %d logits", s, len(a), len(c))
		}
		var ba, bc bytes.Buffer
		_ = binary.Write(&ba, binary.LittleEndian, a)
		_ = binary.Write(&bc, binary.LittleEndian, c)
		if !bytes.Equal(ba.Bytes(), bc.Bytes()) {
			diff, maxAbs := 0, 0.0
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(c[i]) {
					diff++
					maxAbs = math.Max(maxAbs, math.Abs(float64(a[i]-c[i])))
				}
			}
			t.Errorf("step %d: aliased logits differ from copied in %d/%d positions (max |diff| %g)", s, diff, len(a), maxAbs)
		}
	}
}

// aliasTestModel provides just the three mapping methods weightAlias calls on residentModel,
// backed by a real read-only MAP_SHARED file so NewBufferNoCopyOn exercises real Metal no-copy binding.
type aliasTestModel struct {
	residentModel
	path string
	mmap []byte
}

func (m *aliasTestModel) GiwPath() string { return m.path }

func (m *aliasTestModel) MmapByteOffset(b []byte) (int64, bool) {
	if len(b) == 0 || len(m.mmap) == 0 {
		return 0, false
	}
	base := uintptr(unsafe.Pointer(&m.mmap[0]))
	p := uintptr(unsafe.Pointer(&b[0]))
	if p < base || p+uintptr(len(b)) > base+uintptr(len(m.mmap)) {
		return 0, false
	}
	return int64(p - base), true
}

func (m *aliasTestModel) MmapAliasWindow(b []byte, pageSize int) (base unsafe.Pointer, n, off int, ok bool) {
	o, in := m.MmapByteOffset(b)
	if !in {
		return nil, 0, 0, false
	}
	ps := int64(pageSize)
	lo := o &^ (ps - 1)
	hi := (o + int64(len(b)) + ps - 1) &^ (ps - 1)
	if limit := (int64(len(m.mmap)) + ps - 1) &^ (ps - 1); hi > limit {
		return nil, 0, 0, false
	}
	return unsafe.Add(unsafe.Pointer(&m.mmap[0]), lo), int(hi - lo), int(o - lo), true
}

// TestWeightAlias_q4kAndWritableScales verifies that q4kLaneProjOn binds Q4_K super-blocks and mapped int8 codes in
// place via NewBufferNoCopyOn (accounting copyB accurately on heap fallback), and that int4BufWritableScalesOn aliases
// int4 nibbles while returning a writable scales buffer separate from the read-only MAP_SHARED mapping.
func TestWeightAlias_q4kAndWritableScales(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer d.ReleaseAll()

	page := os.Getpagesize()
	filePath := filepath.Join(t.TempDir(), "q4k-alias.metal.v19.giw")
	const (
		rows    = 4
		cols    = 256
		q4kSize = rows * 144 // 16-byte aligned super-blocks
		i8Size  = rows * cols
		i4Size  = rows * cols / 2
		sc16Len = rows * (cols / 32)
	)
	buf := make([]byte, 2*page)
	for i := range buf {
		buf[i] = byte((i*31 + 7) & 0xff)
	}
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

	q4kA, err := linalg.WrapQ4K(mapped[0:q4kSize], rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	q4kB, err := linalg.WrapQ4K(mapped[q4kSize:2*q4kSize], rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	q4kC, err := linalg.WrapQ4K(mapped[1200:1200+q4kSize], rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	heapQ4K, err := linalg.WrapQ4K(append([]byte(nil), buf[:q4kSize]...), rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	i8Codes := unsafe.Slice((*int8)(unsafe.Pointer(&mapped[2048])), i8Size)
	i8WM := linalg.WrapInt8(i8Codes, []float32{1, 2, 3, 4}, rows, cols, false)
	i4Sc16 := unsafe.Slice((*uint16)(unsafe.Pointer(&mapped[4608])), sc16Len)
	i4WM, ok := linalg.WrapInt4(mapped[4096:4096+i4Size], i4Sc16, rows, cols, 32, linalg.LayoutCanonical)
	if !ok {
		t.Fatal("WrapInt4 failed")
	}

	m := &aliasTestModel{path: filePath, mmap: mapped}
	a := &weightAlias{m: m, page: page}

	// Contiguous Q4_K group -> one aliased segment, zero anonymous copy.
	segs := q4kLaneProjOn(mem.LineDense, d, a, nil, &q4kA, &q4kB)
	if len(segs) != 1 || segs[0].rows != 2*rows || segs[0].off != 0 {
		t.Fatalf("contiguous Q4_K group produced %d segs (%+v), want 1 merged aliased seg", len(segs), segs)
	}
	if a.q4kBytes != 2*q4kSize || a.copyB != 0 {
		t.Fatalf("contiguous Q4_K stats: q4kBytes=%d copyB=%d, want %d and 0", a.q4kBytes, a.copyB, 2*q4kSize)
	}

	// Non-adjacent Q4_K group -> two individually aliased segments, zero anonymous copy.
	segs2 := q4kLaneProjOn(mem.LineDense, d, a, nil, &q4kA, &q4kC)
	if len(segs2) != 2 || segs2[0].off != 0 || segs2[1].off != rows {
		t.Fatalf("non-adjacent Q4_K group produced %d segs (%+v), want 2 aliased segs", len(segs2), segs2)
	}
	if a.q4kBytes != 4*q4kSize || a.copyB != 0 {
		t.Fatalf("non-adjacent Q4_K stats: q4kBytes=%d copyB=%d, want %d and 0", a.q4kBytes, a.copyB, 4*q4kSize)
	}

	// Heap-backed Q4_K -> falls back to copy and accurately accounts copyB.
	segsHeap := q4kLaneProjOn(mem.LineDense, d, a, nil, &heapQ4K)
	if len(segsHeap) != 1 || a.copyB != q4kSize {
		t.Fatalf("heap Q4_K: segs=%d copyB=%d, want 1 and %d", len(segsHeap), a.copyB, q4kSize)
	}

	// Mapped int8 in q4k lane -> codes aliased in place, only f32 scales copied.
	prevCopy := a.copyB
	segsI8 := q4kLaneProjOn(mem.LineDense, d, a, nil, &i8WM)
	if len(segsI8) != 1 || a.int8Bytes != i8Size || a.copyB-prevCopy != 4*rows {
		t.Fatalf("mapped int8 in q4k lane: segs=%d int8Bytes=%d addedCopy=%d", len(segsI8), a.int8Bytes, a.copyB-prevCopy)
	}

	// int4BufWritableScalesOn -> nibbles aliased in place, scales writable without touching PROT_READ mmap.
	prevAliased := a.aliased
	_, scBuf, err := int4BufWritableScalesOn(mem.LineDense, d, a, &i4WM)
	if err != nil {
		t.Fatal(err)
	}
	if a.aliased-prevAliased != i4Size {
		t.Fatalf("int4BufWritableScalesOn aliased %d bytes, want %d", a.aliased-prevAliased, i4Size)
	}
	sc := scBuf.U16s()
	orig0 := i4Sc16[0]
	sc[0] = orig0 ^ 0x1234
	if i4Sc16[0] != orig0 {
		t.Fatal("mutating writable scales altered the read-only mapping")
	}

	if sum := a.summary(); !strings.Contains(sum, "q4k (") {
		t.Errorf("summary missing q4k section: %q", sum)
	}
}

// TestWeightAlias_q4kRealByteIdentical compares GOINFER_METAL_ALIAS=0 vs =1 on a real Q4_K .giw checkpoint,
// verifying bit-identical logits and that Q4_K weights are bound in place instead of copied.
func TestWeightAlias_q4kRealByteIdentical(t *testing.T) {
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_TEST_Q4K_GIW")
	if path == "" {
		t.Skip("set GOINFER_TEST_Q4K_GIW to a Q4_K .giw file")
	}
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}

	const prefillLen, nSteps = 32, 6
	type run struct {
		logits   [][]float32
		q4kBytes int64
		summary  string
	}
	runOne := func(alias string) run {
		t.Helper()
		t.Setenv("GOINFER_METAL_ALIAS", alias)
		m, err := decoder.Load(path, decoder.Options{Quant: "q4k", ResidentContext: 256, ResidentKVSlots: 1})
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		b := &metalBackend{}
		rf, ok, err := b.BuildResident(m)
		if err != nil || !ok {
			t.Fatalf("BuildResident: ok=%v err=%v", ok, err)
		}
		r := rf.(*metalResident).r
		var out run
		if r.alias != nil {
			out.q4kBytes, out.summary = r.alias.q4kBytes, r.alias.summary()
		}
		rng := rand.New(rand.NewSource(17))
		emb := func() []float32 {
			e := make([]float32, r.H)
			for j := range e {
				e[j] = float32(rng.NormFloat64()) * 0.05
			}
			return e
		}
		embs := make([][]float32, prefillLen)
		for i := range embs {
			embs[i] = emb()
		}
		if _, err := r.ForwardBatch(embs, 0); err != nil {
			t.Fatalf("ForwardBatch: %v", err)
		}
		for s := range nSteps {
			l := r.ForwardEmb(emb(), prefillLen+s)
			out.logits = append(out.logits, slices.Clone(l))
		}
		b.Close()
		m.Close()
		return out
	}

	copied := runOne("0")
	aliased := runOne("1")
	if copied.q4kBytes != 0 {
		t.Fatalf("alias=0 arm aliased %d Q4_K bytes", copied.q4kBytes)
	}
	if aliased.q4kBytes < 1<<30 {
		t.Fatalf("alias=1 arm aliased only %d Q4_K bytes", aliased.q4kBytes)
	}
	t.Logf("Q4_K alias summary: %s", strings.TrimSpace(aliased.summary))

	for s := range copied.logits {
		a, c := aliased.logits[s], copied.logits[s]
		var ba, bc bytes.Buffer
		_ = binary.Write(&ba, binary.LittleEndian, a)
		_ = binary.Write(&bc, binary.LittleEndian, c)
		if !bytes.Equal(ba.Bytes(), bc.Bytes()) {
			diff, maxAbs := 0, 0.0
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(c[i]) {
					diff++
					maxAbs = math.Max(maxAbs, math.Abs(float64(a[i]-c[i])))
				}
			}
			t.Errorf("step %d: aliased Q4_K logits differ from copied in %d/%d positions (max |diff| %g)", s, diff, len(a), maxAbs)
		}
	}
}

// makeTestQ80Raw populates N*K Q8_0 blocks (34 bytes per 32 elements) with finite f16 scales and int8 quants.
func makeTestQ80Raw(rng *randv2.Rand, dst []byte, N, K int) {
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
func makeTestQ4KRaw(rng *randv2.Rand, dst []byte, N, K int) {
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
func makeTestFP4Raw(rng *randv2.Rand, kind linalg.Kind, dst []byte, N, K int) {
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

// initSegUniforms populates uN (and uScale for native low-bit kinds) on each segment in segs.
func initSegUniforms(d *Device, segs []q4kSeg) {
	for i := range segs {
		segs[i].uN = NewBufferU32On(gpu.UnlinedLine, d, uint32(segs[i].rows))
		if isNativeDenseSegKind(segs[i].kind) {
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

	rng := randv2.New(randv2.NewPCG(2026, 80))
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

	rng := randv2.New(randv2.NewPCG(2026, 404))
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

	// Contiguous NVFP4 pair with DIFFERENT outScales -> split into 2 segments preserving each outScale.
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
	if sum := a.summary(); !strings.Contains(sum, "native-dense (") {
		t.Errorf("alias summary missing native-dense section: %q", sum)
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

// writeNativeDenseTestGGUF writes a synthetic dense GGUF v3 file of arch ("llama" or "qwen3") with one layer per
// layerKinds entry ("nvfp4", "mxfp4", "iq2_s", or "f32"). When withScales is true, NVFP4 projections carry non-unit
// scalar F32 .scale companions.
func writeNativeDenseTestGGUF(t *testing.T, arch string, layerKinds []string, withScales bool) string {
	t.Helper()
	const hidden, heads, kvHeads, hd, inter, vocab = 256, 4, 2, 64, 512, 128
	var hdr, data bytes.Buffer
	wU32 := func(b *bytes.Buffer, v uint32) { _ = binary.Write(b, binary.LittleEndian, v) }
	wU64 := func(b *bytes.Buffer, v uint64) { _ = binary.Write(b, binary.LittleEndian, v) }
	wStr := func(b *bytes.Buffer, s string) { wU64(b, uint64(len(s))); b.WriteString(s) }
	wF32 := func(b *bytes.Buffer, v float32) { wU32(b, math.Float32bits(v)) }

	type kv struct {
		key string
		typ uint32
		val []byte
	}
	mkStr := func(k, v string) kv {
		var b bytes.Buffer
		wStr(&b, v)
		return kv{k, 8, b.Bytes()}
	}
	mkU32 := func(k string, v uint32) kv {
		var b bytes.Buffer
		wU32(&b, v)
		return kv{k, 4, b.Bytes()}
	}
	mkF32 := func(k string, v float32) kv {
		var b bytes.Buffer
		wF32(&b, v)
		return kv{k, 6, b.Bytes()}
	}
	mkStrArr := func(k string, vs []string) kv {
		var b bytes.Buffer
		wU32(&b, 8)
		wU64(&b, uint64(len(vs)))
		for _, s := range vs {
			wStr(&b, s)
		}
		return kv{k, 9, b.Bytes()}
	}
	toks := make([]string, vocab)
	for i := range toks {
		toks[i] = fmt.Sprintf("t%d", i)
	}
	kvs := []kv{
		mkStr("general.architecture", arch),
		mkU32(arch+".context_length", 128),
		mkU32(arch+".embedding_length", hidden),
		mkU32(arch+".block_count", uint32(len(layerKinds))),
		mkU32(arch+".feed_forward_length", inter),
		mkU32(arch+".attention.head_count", heads),
		mkU32(arch+".attention.head_count_kv", kvHeads),
		mkU32(arch+".attention.key_length", hd),
		mkF32(arch+".attention.layer_norm_rms_epsilon", 1e-6),
		mkF32(arch+".rope.freq_base", 10000),
		mkStr("tokenizer.ggml.model", "gpt2"),
		mkStrArr("tokenizer.ggml.tokens", toks),
	}

	type rawT struct {
		name string
		dims []uint64
		typ  uint32
		raw  []byte
	}
	rng := randv2.New(randv2.NewPCG(77, 13))
	f32T := func(name string, fn func() float32, dims ...uint64) rawT {
		n := uint64(1)
		for _, d := range dims {
			n *= d
		}
		b := make([]byte, 4*n)
		for i := range n {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(fn()))
		}
		return rawT{name, dims, 0, b}
	}
	one := func() float32 { return 1 }
	small := func() float32 { return float32(rng.NormFloat64()) * 0.05 }

	ts := []rawT{
		f32T("token_embd.weight", small, hidden, vocab),
		f32T("output_norm.weight", one, hidden),
		f32T("output.weight", small, hidden, vocab),
	}
	projScales := map[string]float32{
		"attn_q": 0.375, "attn_k": 1.75, "attn_v": 0.625, "attn_output": 2.25,
		"ffn_gate": 0.5, "ffn_up": 1.5, "ffn_down": 0.25,
	}
	addProj := func(layer int, pName string, in, out int, kind string) {
		base := fmt.Sprintf("blk.%d.%s", layer, pName)
		switch kind {
		case "nvfp4":
			rb, _ := linalg.GGMLRowBytes(linalg.KindNVFP4, in)
			raw := make([]byte, out*rb)
			for i := range raw {
				raw[i] = byte(rng.Uint32())
			}
			for b := 0; b < len(raw); b += 36 {
				for s := range 4 {
					raw[b+s] = byte(0x28 + rng.IntN(8))
				}
			}
			ts = append(ts, rawT{base + ".weight", []uint64{uint64(in), uint64(out)}, 40, raw})
			if withScales {
				var sb bytes.Buffer
				wF32(&sb, projScales[pName])
				ts = append(ts, rawT{base + ".scale", []uint64{1}, 0, sb.Bytes()})
			}
		case "mxfp4":
			rb, _ := linalg.GGMLRowBytes(linalg.KindMXFP4, in)
			raw := make([]byte, out*rb)
			for i := range raw {
				raw[i] = byte(rng.Uint32())
			}
			for b := 0; b < len(raw); b += 17 {
				raw[b] = byte(118 + rng.IntN(4))
			}
			ts = append(ts, rawT{base + ".weight", []uint64{uint64(in), uint64(out)}, 39, raw})
		case "iq2_s", "iq1_m", "iq3_xxs", "iq3_s", "iq4_nl", "iq4_xs", "q2_0", "iq1_s", "iq2_xxs", "iq2_xs":
			ggufType := map[string]struct {
				kind   linalg.Kind
				typ    uint32
				bbytes int
			}{
				"q2_0":    {linalg.KindQ2_0, 42, 18},
				"iq1_s":   {linalg.KindIQ1S, 19, 50},
				"iq1_m":   {linalg.KindIQ1M, 29, 56},
				"iq2_xxs": {linalg.KindIQ2XXS, 16, 66},
				"iq2_xs":  {linalg.KindIQ2XS, 17, 74},
				"iq2_s":   {linalg.KindIQ2S, 22, 82},
				"iq3_xxs": {linalg.KindIQ3XXS, 18, 98},
				"iq3_s":   {linalg.KindIQ3S, 21, 110},
				"iq4_nl":  {linalg.KindIQ4NL, 20, 18},
				"iq4_xs":  {linalg.KindIQ4XS, 23, 136},
			}[kind]
			rb, _ := linalg.GGMLRowBytes(ggufType.kind, in)
			raw := make([]byte, out*rb)
			for i := range raw {
				raw[i] = byte(rng.Uint32())
			}
			for b := 0; b < len(raw); b += ggufType.bbytes {
				switch kind {
				case "iq1_m":
					d := []uint16{0x1800, 0x1C00, 0x2000}[rng.IntN(3)]
					raw[b+49] = (raw[b+49] & 0x0F) | byte((d&0x000F)<<4)
					raw[b+51] = (raw[b+51] & 0x0F) | byte(d&0x00F0)
					raw[b+53] = (raw[b+53] & 0x0F) | byte((d>>4)&0x00F0)
					raw[b+55] = (raw[b+55] & 0x0F) | byte((d>>8)&0x00F0)
				case "iq4_nl":
					binary.LittleEndian.PutUint16(raw[b:], []uint16{0x1000, 0x1400, 0x1800}[rng.IntN(3)])
				case "iq3_xxs":
					binary.LittleEndian.PutUint16(raw[b:], []uint16{0x0C00, 0x1000, 0x1400}[rng.IntN(3)])
				default:
					binary.LittleEndian.PutUint16(raw[b:], []uint16{0x1800, 0x1C00, 0x2000}[rng.IntN(3)])
				}
			}
			ts = append(ts, rawT{base + ".weight", []uint64{uint64(in), uint64(out)}, ggufType.typ, raw})
		case "f32":
			ts = append(ts, f32T(base+".weight", small, uint64(in), uint64(out)))
		default:
			t.Fatalf("unknown test kind %q", kind)
		}
	}

	for l, k := range layerKinds {
		b := fmt.Sprintf("blk.%d.", l)
		ts = append(ts, f32T(b+"attn_norm.weight", one, hidden), f32T(b+"ffn_norm.weight", one, hidden))
		addProj(l, "attn_q", hidden, heads*hd, k)
		addProj(l, "attn_k", hidden, kvHeads*hd, k)
		addProj(l, "attn_v", hidden, kvHeads*hd, k)
		addProj(l, "attn_output", heads*hd, hidden, k)
		addProj(l, "ffn_gate", hidden, inter, k)
		addProj(l, "ffn_up", hidden, inter, k)
		addProj(l, "ffn_down", inter, hidden, k)
		if arch == "qwen3" {
			ts = append(ts, f32T(b+"attn_q_norm.weight", one, hd), f32T(b+"attn_k_norm.weight", one, hd))
		}
	}

	wU32(&hdr, 0x46554747)
	wU32(&hdr, 3)
	wU64(&hdr, uint64(len(ts)))
	wU64(&hdr, uint64(len(kvs)))
	for _, k := range kvs {
		wStr(&hdr, k.key)
		wU32(&hdr, k.typ)
		hdr.Write(k.val)
	}
	for _, tn := range ts {
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
		wStr(&hdr, tn.name)
		wU32(&hdr, uint32(len(tn.dims)))
		for _, d := range tn.dims {
			wU64(&hdr, d)
		}
		wU32(&hdr, tn.typ)
		wU64(&hdr, uint64(data.Len()))
		data.Write(tn.raw)
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	p := filepath.Join(t.TempDir(), fmt.Sprintf("native-dense-%s-%s.gguf", arch, strings.Join(layerKinds, "_")))
	if err := os.WriteFile(p, append(hdr.Bytes(), data.Bytes()...), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// TestNativeDense_metalEndToEnd verifies Options.NativeDense end-to-end on Apple Silicon Metal:
// all native low-bit dense GGUFs (NVFP4 with scalar .scale, MXFP4, IQ2_S, and GSQ-RCO IQ1_M/IQ3_*/IQ4_* including
// mixed-precision layers) admit as metal-resident, alias blocks zero-copy, match CPU NativeDense logits
// (cos >= 0.99999, exact argmax) and multi-token greedy generation; mixed native+f32 under -quant int4 declines
// cleanly to CPU with matching output and no panic.
func TestNativeDense_metalEndToEnd(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	ctx := context.Background()
	prompt := []int{3, 17, 42, 7, 91, 12}

	collectGen := func(t *testing.T, m *decoder.Model, maxTok int) []int {
		t.Helper()
		ch, g := m.Generate(ctx, prompt, maxTok, decoder.SamplingParams{})
		var out []int
		for id := range ch {
			out = append(out, id)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("Generate: %v", err)
		}
		return out
	}
	argmax := func(v []float32) int {
		best := 0
		for i := 1; i < len(v); i++ {
			if v[i] > v[best] {
				best = i
			}
		}
		return best
	}
	cosine := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / math.Sqrt(math.Max(na*nb, 1e-30))
	}

	for _, tc := range []struct {
		name       string
		arch       string
		kinds      []string
		withScales bool
		quant      string
		backend    string
	}{
		{"llama_nvfp4_scaled_int8int8", "llama", []string{"nvfp4"}, true, "int8int8", "metal"},
		{"qwen3_nvfp4_scaled_int8int8", "qwen3", []string{"nvfp4"}, true, "int8int8", "metal"},
		{"llama_mxfp4_int8int8", "llama", []string{"mxfp4"}, false, "int8int8", "metal"},
		{"qwen3_mxfp4_auto_int8int8", "qwen3", []string{"mxfp4"}, false, "int8int8", "auto"},
		{"llama_nvfp4_scaled_int4", "llama", []string{"nvfp4"}, true, "int4", "metal"},
		{"qwen3_iq2_s_int8int8", "qwen3", []string{"iq2_s"}, false, "int8int8", "metal"},
		{"llama_iq4_xs_int8int8", "llama", []string{"iq4_xs"}, false, "int8int8", "metal"},
		{"llama_iq4_nl_int8int8", "llama", []string{"iq4_nl"}, false, "int8int8", "metal"},
		{"qwen3_iq3_s_int8int8", "qwen3", []string{"iq3_s"}, false, "int8int8", "metal"},
		{"llama_iq3_xxs_int8int8", "llama", []string{"iq3_xxs"}, false, "int8int8", "metal"},
		{"llama_iq1_m_int8int8", "llama", []string{"iq1_m"}, false, "int8int8", "metal"},
		{"llama_mixed_gsq_rco_nvfp4", "llama", []string{"nvfp4", "iq4_xs", "iq3_s", "q2_0"}, true, "int8int8", "metal"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := writeNativeDenseTestGGUF(t, tc.arch, tc.kinds, tc.withScales)
			// Compare against CPU NativeDense at weight-only int8 (f32 activations on the int8 head, matching Metal's
			// gemv_w8f32_head) and against full CPU f32 dequant.
			cpuM, err := decoder.Load(path, decoder.Options{
				Backend: "cpu", Quant: "int8", NativeDense: true, DirectLoad: true,
			})
			if err != nil {
				t.Fatalf("cpu native load: %v", err)
			}
			defer cpuM.Close()
			f32M, err := decoder.Load(path, decoder.Options{
				Backend: "cpu", Quant: "f32", DirectLoad: true,
			})
			if err != nil {
				t.Fatalf("cpu f32 load: %v", err)
			}
			defer f32M.Close()

			metM, err := decoder.Load(path, decoder.Options{
				Backend: tc.backend, Quant: tc.quant, NativeDense: true, DirectLoad: true, ResidentContext: 64,
			})
			if err != nil {
				t.Fatalf("metal load: %v", err)
			}
			defer metM.Close()

			dp := metM.DecodePath()
			if !metM.ResidentActive() || !strings.HasPrefix(dp, "metal-resident (") || strings.Contains(dp, "→int4") {
				t.Fatalf("DecodePath() = %q (resident=%v, decline=%q), want native metal-resident", dp, metM.ResidentActive(), metM.ResidentDecline())
			}

			// Multi-token greedy generation via Model.Generate (exercises full decoder.Load Metal resident prefill + decode).
			wantToks := collectGen(t, cpuM, 8)
			gotToks := collectGen(t, metM, 8)
			if !slices.Equal(gotToks, wantToks) {
				t.Fatalf("greedy Generate metal=%v != cpu=%v", gotToks, wantToks)
			}

			// Inspect resident internals (q4kLane, zero-copy aliasing, decode scratch pricing) and compare per-position logits.
			b := &metalBackend{}
			rf, ok, err := b.BuildResident(metM)
			if err != nil || !ok {
				t.Fatalf("BuildResident: ok=%v err=%v", ok, err)
			}
			defer b.Close() // release Metal buffers before metM.Close unmaps the GGUF
			mr := rf.(*metalResident)
			r := mr.r
			if !r.q4kLane {
				t.Fatal("resident.q4kLane = false, want true")
			}
			if r.alias == nil || r.alias.nativeDenseBytes == 0 {
				t.Fatalf("expected zero-copy nativeDense aliasing, got alias=%+v", r.alias)
			}

			// Verify MetalDecodeScratchBytes matches the built resident's decode buffer list.
			chain := int64(0)
			for _, sb := range r.chainBuffers(true, true) {
				chain += int64(sb.bytes())
			}
			if got, want := metM.MetalDecodeScratchBytes(0), r.decode.listBytes(r)+chain; got != want {
				t.Errorf("MetalDecodeScratchBytes = %d, built decode list + chain = %d (%+d)", got, want, got-want)
			}

			// Compare per-position logits across the prompt against CPU NativeDense and CPU f32.
			prefixes := make([][]int, len(prompt))
			for i := range prompt {
				prefixes[i] = prompt[:i+1]
			}
			cpuLogits, err := cpuM.PromptLogitsMany(ctx, prefixes)
			if err != nil {
				t.Fatalf("cpu PromptLogitsMany: %v", err)
			}
			f32Logits, err := f32M.PromptLogitsMany(ctx, prefixes)
			if err != nil {
				t.Fatalf("f32 PromptLogitsMany: %v", err)
			}
			mr.Reset()
			emb := make([]float32, metM.Shape().Hidden)
			minCosCPU, minCosF32 := 1.0, 1.0
			for i, tok := range prompt {
				metM.Weights().Embed.Row(tok, emb)
				got, err := mr.Forward(emb, i)
				if err != nil {
					t.Fatalf("metal Forward pos %d: %v", i, err)
				}
				cCPU := cosine(got, cpuLogits[i])
				cF32 := cosine(got, f32Logits[i])
				minCosCPU = min(minCosCPU, cCPU)
				minCosF32 = min(minCosF32, cF32)
				if cCPU < 0.99999 {
					t.Fatalf("pos %d: cosine vs cpu-native %.7f < 0.99999 (vs f32 %.7f)", i, cCPU, cF32)
				}
				if cF32 < 0.999 {
					t.Fatalf("pos %d: cosine vs cpu-f32 %.7f < 0.999", i, cF32)
				}
				if argmax(got) != argmax(cpuLogits[i]) {
					t.Fatalf("pos %d: argmax metal=%d != cpu=%d (cos=%.7f)", i, argmax(got), argmax(cpuLogits[i]), cCPU)
				}
			}
			t.Logf("%s: path=%q aliased=%d B minCosCPU=%.7f minCosF32=%.7f tokens=%v", tc.name, dp, r.alias.nativeDenseBytes, minCosCPU, minCosF32, gotToks)
		})
	}

	// Mixed native+f32 under -quant int4 (where non-native projections quantize to int4 rather than int8) must
	// cleanly decline Metal resident to CPU without panicking and produce matching CPU output.
	for _, tc := range []struct {
		name  string
		arch  string
		kinds []string
		quant string
		want  string
	}{
		{"mixed_nvfp4_f32_under_int4", "llama", []string{"nvfp4", "f32"}, "int4", "int8int8"},
	} {
		t.Run("decline_"+tc.name, func(t *testing.T) {
			path := writeNativeDenseTestGGUF(t, tc.arch, tc.kinds, false)
			// Compare against CPU NativeDense at weight-only int8 (f32 activations on the int8 head, matching Metal's
			// gemv_w8f32_head) and against full CPU f32 dequant.
			cpuM, err := decoder.Load(path, decoder.Options{
				Backend: "cpu", Quant: "int8", NativeDense: true, DirectLoad: true,
			})
			if err != nil {
				t.Fatalf("cpu native load: %v", err)
			}
			defer cpuM.Close()
			f32M, err := decoder.Load(path, decoder.Options{
				Backend: "cpu", Quant: "f32", DirectLoad: true,
			})
			if err != nil {
				t.Fatalf("cpu f32 load: %v", err)
			}
			defer f32M.Close()

			metM, err := decoder.Load(path, decoder.Options{
				Backend: "metal", Quant: tc.quant, NativeDense: true, DirectLoad: true, ResidentContext: 64,
			})
			if err != nil {
				t.Fatalf("metal load (expected CPU fallback): %v", err)
			}
			defer metM.Close()

			if metM.ResidentActive() {
				t.Fatalf("expected Metal resident decline, got active %q", metM.DecodePath())
			}
			decline := metM.ResidentDecline()
			if strings.Contains(decline, "panicked") || !strings.Contains(decline, tc.want) {
				t.Fatalf("ResidentDecline() = %q, want clean decline mentioning %q without panic", decline, tc.want)
			}
			wantToks := collectGen(t, cpuM, 6)
			gotToks := collectGen(t, metM, 6)
			if !slices.Equal(gotToks, wantToks) {
				t.Fatalf("CPU fallback Generate=%v != cpu=%v", gotToks, wantToks)
			}
			t.Logf("decline_%s: decline=%q tokens=%v", tc.name, decline, gotToks)
		})
	}
}
