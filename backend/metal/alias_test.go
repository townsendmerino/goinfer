//go:build darwin

package metal

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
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
