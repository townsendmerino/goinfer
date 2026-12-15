package decoder

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

// Gate F1: an f16 CPU cache gives the logits, bit for
// bit, of the f32 path with every stored K and V row rounded to f16 by hand (Seams.KVRoundF16), on every path that stores
// or reads the cache. Zero differing bits in every cell; no tolerance.

// f1Arms returns m's two arms: the f16 cache, and the f32 reference with the hand rounding (Seams.KVRoundF16, on the
// reference arm's own copy of m).
func f1Arms(m *Model) (f16, ref *Model) {
	a, b := *m, *m
	a.kvH, b.kvH = true, false
	a.seams.cpu.KVRoundF16, b.seams.cpu.KVRoundF16 = false, true
	return &a, &b
}

// f1Diff counts differing bits between two logit sets.
func f1Diff(a, b [][]float32) int {
	n := 0
	for i := range a {
		for j := range a[i] {
			if math.Float32bits(a[i][j]) != math.Float32bits(b[i][j]) {
				n++
			}
		}
	}
	return n
}

func f1Load(t *testing.T, dir string) *Model {
	t.Helper()
	m, err := Load(dir, Options{})
	if err != nil {
		t.Fatalf("load %s: %v", dir, err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

func f1IDs(n, vocab int) []int {
	ids := make([]int, n)
	for i := range ids {
		ids[i] = (7 + 37*i) % vocab
	}
	return ids
}

// f1Decode is the decode cell: n tokens one at a time from a fresh cache, every step's logits.
func f1Decode(t *testing.T, m *Model, ids []int) [][]float32 {
	t.Helper()
	c := m.NewCache(len(ids))
	var out [][]float32
	for _, id := range ids {
		lg, err := m.forward(id, c)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, slices.Clone(lg))
	}
	return out
}

// f1Prefill is the batched cell: every row's logits of one forwardN over ids, after setup(cache) (an image block, m-RoPE).
func f1Prefill(t *testing.T, m *Model, ids []int, setup func(*KVCache)) ([][]float32, *KVCache) {
	t.Helper()
	c := m.NewCache(len(ids) + 8)
	if setup != nil {
		setup(c)
	}
	lg, err := m.forwardN(context.Background(), ids, c)
	if err != nil {
		t.Fatal(err)
	}
	return lg, c
}

// f1Cells runs every F1 cell on one fixture and returns the differing bits per cell.
func f1Cells(t *testing.T, m *Model, n int, setup func(*KVCache)) map[string]int {
	t.Helper()
	f16, ref := f1Arms(m)
	_, _, _, _, _, _, vocab := m.Dims()
	ids := f1IDs(n, vocab)
	got := map[string]int{}
	got["decode"] = f1Diff(f1Decode(t, f16, ids), f1Decode(t, ref, ids))
	type pf struct {
		lg [][]float32
		c  *KVCache
	}
	var pa, pb pf
	pa.lg, pa.c = f1Prefill(t, f16, ids, setup)
	pb.lg, pb.c = f1Prefill(t, ref, ids, setup)
	if pa.c.c.Quant != kvqF16 || pb.c.c.Quant != kvqF32 {
		t.Fatalf("arms' caches are %d and %d, want f16 and f32", pa.c.c.Quant, pb.c.c.Quant)
	}
	got["prefill"] = f1Diff(pa.lg, pb.lg)
	// The GPU-upload bridge: every layer's K and V as the bridge reads them.
	bridge := 0
	for l := range pa.c.c.NumLayers {
		ka, va, _ := pa.c.LayerKV(l)
		kb, vb, _ := pb.c.LayerKV(l)
		bridge += f1Diff([][]float32{ka, va}, [][]float32{kb, vb})
	}
	got["bridge"] = bridge
	// Rewind: back 5 positions, then 5 decode steps.
	rewind := func(mm *Model, c *KVCache) [][]float32 {
		c.TruncateTo(len(ids) - 5)
		var out [][]float32
		for _, id := range ids[len(ids)-5:] {
			lg, err := mm.forward(id, c)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
		}
		return out
	}
	got["rewind"] = f1Diff(rewind(f16, pa.c), rewind(ref, pb.c))
	return got
}

// TestKVF16_F1Exactness is gate F1's tiny-fixture cells: decode, batched prefill under 512 rows, the GPU-upload bridge and
// rewind, on llama-tiny (dense), gemma2-tiny (a sliding window, so the ring), qwen25vl-tiny (m-RoPE positions and an image
// block), the MoE families of the generic loop (mixtral-tiny, qwen3moe-tiny, glm-tiny; Laguna, one with a sliding window), and
// Inkling 2's looped visits (inkling2-loop-tiny), whose attention reads the cache through inkling2Host. Every cell must show zero
// differing bits.
func TestKVF16_F1Exactness(t *testing.T) {
	vlSetup := func(c *KVCache) {
		c.SetImageBlocks([][2]int{{4, 12}})
		pos := make([][3]int, 64)
		for i := range pos {
			pos[i] = [3]int{i, i, i}
			if i >= 4 && i < 12 { // an image's (t, h, w) grid
				pos[i] = [3]int{4, 4 + (i-4)/4, 4 + (i-4)%4}
			}
		}
		c.c.MRopePos = pos
	}
	for _, fx := range []struct {
		dir   string
		n     int
		setup func(*KVCache)
	}{
		{"llama-tiny", 40, nil},
		{"gemma2-tiny", 30, nil},
		{"qwen25vl-tiny", 24, vlSetup},
		{"mixtral-tiny", 32, nil},
		{"qwen3moe-tiny", 32, nil},
		{"glm-tiny", 32, nil},
		{"decoder/testdata/laguna-m1-tiny", 32, nil},
		{"decoder/testdata/laguna-xs2-tiny", 32, nil}, // MoE with a sliding window, so the ring
		{"flint-tiny", 32, nil},                       // attention sinks, MoE and a sliding window
		// Inkling 2: its own visit attention over a looped core.
		{"decoder/" + inkling2TinyGGUF, 24, nil},
	} {
		path := filepath.Join("..", "testdata", fx.dir)
		if rel, ok := strings.CutPrefix(fx.dir, "decoder/"); ok {
			path = rel // a fixture under decoder/testdata
		}
		m := f1Load(t, path)
		if !m.w.Arch.KVF16OK() {
			t.Fatalf("%s: kvF16OK is false", fx.dir)
		}
		for cell, d := range f1Cells(t, m, fx.n, fx.setup) {
			t.Logf("%s %s: %d differing bits", fx.dir, cell, d)
			if d != 0 {
				t.Errorf("%s %s: the f16 cache differs from the hand-rounded f32 path in %d values", fx.dir, cell, d)
			}
		}
	}
}

// TestKVF16_F1PrefillEqualsDecode: on the f16 path, a batched forward over N tokens gives the logits of N-1 batched and one
// decode step, on a global layer (llama-tiny) and a ring layer (gemma2-tiny).
func TestKVF16_F1PrefillEqualsDecode(t *testing.T) {
	for _, dir := range []string{"llama-tiny", "gemma2-tiny"} {
		m := f1Load(t, filepath.Join("..", "testdata", dir))
		f16, _ := f1Arms(m)
		_, _, _, _, _, _, vocab := m.Dims()
		ids := f1IDs(20, vocab)
		whole, _ := f1Prefill(t, f16, ids, nil)
		_, c := f1Prefill(t, f16, ids[:len(ids)-1], nil)
		last, err := f16.forward(ids[len(ids)-1], c)
		if err != nil {
			t.Fatal(err)
		}
		if d := f1Diff([][]float32{whole[len(ids)-1]}, [][]float32{last}); d != 0 {
			t.Errorf("%s: the batched forward's last row differs from N-1 batched plus one decode step in %d values", dir, d)
		}
	}
}

// TestKVF16_F1SnapshotAndCopy: an f16 session survives a snapshot round trip and KV2's session copy bit for bit (the next
// decode step is identical), and the planted defect of a snapshot whose storage byte reads f32 is refused.
func TestKVF16_F1SnapshotAndCopy(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "llama-tiny"))
	f16, _ := f1Arms(m)
	_, _, _, _, _, _, vocab := m.Dims()
	ids := f1IDs(24, vocab)
	s := f16.NewSession(64)
	if _, err := f16.forwardN(context.Background(), ids, s.cache); err != nil {
		t.Fatal(err)
	}
	s.tokens = slices.Clone(ids)
	next := (ids[len(ids)-1] + 1) % vocab
	step := func(c *KVCache) []float32 {
		lg, err := f16.forward(next, c)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(lg)
	}
	blob := s.Snapshot("id")
	back, err := f16.LoadSession(blob, "id")
	if err != nil {
		t.Fatalf("LoadSession: %v", err)
	}
	cp := f16.NewCache(64)
	if err := cp.copyPrefixFrom(s.cache, len(ids)); err != nil {
		t.Fatalf("copyPrefixFrom: %v", err)
	}
	want := step(s.cache)
	if d := f1Diff([][]float32{step(back.cache)}, [][]float32{want}); d != 0 {
		t.Errorf("the restored snapshot's next step differs in %d values", d)
	}
	if d := f1Diff([][]float32{step(cp)}, [][]float32{want}); d != 0 {
		t.Errorf("the copied session's next step differs in %d values", d)
	}
	planted := s.snapshot("id", true)
	if _, err := f16.LoadSession(planted, "id"); err == nil {
		t.Error("a snapshot whose storage byte reads f32 restored into an f16 cache: the plant is not refused")
	}
}

// TestKVF16_F1Fast512: the batched prefill at 512 rows or more (the fast path's per-head gather), on Qwen2.5-Coder-0.5B, the
// smallest model whose window holds that many rows. Zero differing bits.
func TestKVF16_F1Fast512(t *testing.T) {
	path := filepath.Join(os.Getenv("HOME"), "models", "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	m, err := Load(path, Options{Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if !m.canBatchN(600) {
		t.Skip("no batched prefill at 600 rows")
	}
	f16, ref := f1Arms(m)
	ids := f1IDs(600, 20000)
	a, _ := f1Prefill(t, f16, ids, nil)
	b, _ := f1Prefill(t, ref, ids, nil)
	d := f1Diff(a, b)
	t.Logf("600-row prefill: %d differing values", d)
	if d != 0 {
		t.Errorf("the 600-row prefill on the f16 cache differs from the hand-rounded f32 path in %d values", d)
	}
}

// TestKVF16_F1Plants: each planted defect turns its cell red on gemma2-tiny's ring: a prefill's new rows attended at f32, and
// the ring window read one slot late.
func TestKVF16_F1Plants(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "gemma2-tiny"))
	for _, p := range []struct {
		name  string
		plant func(*cpuengine.Seams)
	}{
		{"new prefill rows at f32", func(s *cpuengine.Seams) { s.KVF16NewRowsF32 = true }},
		{"ring read one slot late", func(s *cpuengine.Seams) { s.KVF16RingOffset = true }},
	} {
		pm := *m
		p.plant(&pm.seams.cpu)
		cells := f1Cells(t, &pm, 30, nil)
		red := cells["prefill"] + cells["decode"] + cells["rewind"]
		t.Logf("plant %q: %d differing values (prefill %d, decode %d, rewind %d)", p.name, red, cells["prefill"], cells["decode"], cells["rewind"])
		if red == 0 {
			t.Errorf("plant %q: F1 does not see it", p.name)
		}
	}
}

// TestKVF16_excludedFamilyKeepsF32: an f16 request on a family outside kvF16OK (llama4-tiny, whose own forward loop keeps f32) refuses
// the load and says why, where it once built an f32 cache (an
// explicit precision is delivered or refused). The test keeps its name, which the gate run log of docs/measurements/cpu-kv-f16-2026-10-16
// records.
func TestKVF16_excludedFamilyKeepsF32(t *testing.T) {
	// gpt-oss runs its own loop over the batched attention kernel, so the kernel alone does not admit it.
	for _, path := range []string{filepath.Join("..", "testdata", "llama4-tiny"), filepath.Join("testdata", "gptoss_tiny.gguf")} {
		for _, kv := range []string{"f16", "i8"} {
			m, err := Load(path, Options{KVQuant: kv})
			if r, ok := errors.AsType[*KVRefusal](err); !ok || r.Path != "cpu" || !strings.Contains(r.Reason, "own forward loop") {
				t.Errorf("%s -kv %s: load error %v, want a CPU KV refusal naming its own forward loop", filepath.Base(path), kv, err)
			}
			if m != nil {
				m.Close()
			}
		}
	}
}

// TestKVF16_F5LibraryDefaultIsF32: decoder.Load with zero options builds an f32 CPU cache, the guard against the library
// default following the command lines (gate F5).
func TestKVF16_F5LibraryDefaultIsF32(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "llama-tiny"))
	if c := m.NewCache(8); c.c.Quant != kvqF32 || m.CPUKVPrecision() != "f32" {
		t.Errorf("zero options built a %d cache (CPUKVPrecision %q), want f32", c.c.Quant, m.CPUKVPrecision())
	}
	mAuto, err := Load(filepath.Join("..", "testdata", "llama-tiny"), Options{Backend: "cpu", KVQuant: "auto"})
	if err != nil {
		t.Fatalf("Load KVQuant=auto: %v", err)
	}
	t.Cleanup(func() { _ = mAuto.Close() })
	if c := mAuto.NewCache(8); c.c.Quant != kvqF16 || mAuto.CPUKVPrecision() != "f16" {
		t.Errorf("KVQuant=auto built a %d cache (CPUKVPrecision %q), want f16", c.c.Quant, mAuto.CPUKVPrecision())
	}
}

// TestKVF16_decodeReadsInPlace holds single-token decode over an f16 cache, whose global layers' rows the f16 acc64 kernels read in
// place, bit-identical to the f32 path with each stored row rounded to f16 (the F1 reference), through the real caller (Model.forward),
// and checks that the in-place read ran on every layer of every token. llama-tiny is dense (every layer global); 40 tokens put the
// history past the kernels' 16-key groups.
func TestKVF16_decodeReadsInPlace(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "llama-tiny"))
	f16, ref := f1Arms(m)
	_, _, _, _, _, _, vocab := m.Dims()
	ids := f1IDs(40, vocab)
	c := f16.NewCache(len(ids))
	var inPlace [][]float32
	for _, id := range ids {
		lg, err := f16.forward(id, c)
		if err != nil {
			t.Fatal(err)
		}
		inPlace = append(inPlace, append([]float32(nil), lg...))
	}
	if want := int64(len(ids) * m.w.Arch.NumLayers); c.c.F16InPlaceReads != want {
		t.Fatalf("decode over the f16 cache read its rows in place %d times, want %d (every layer of every token)", c.c.F16InPlaceReads, want)
	}
	if d := f1Diff(inPlace, f1Decode(t, ref, ids)); d != 0 {
		t.Errorf("the in-place f16 read differs from the f16-rounded f32 path in %d logits", d)
	}
}
