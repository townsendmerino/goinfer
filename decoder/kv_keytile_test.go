package decoder

import (
	"context"
	"errors"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

// keyTileFixtures are the tiny fixtures the key-tile cells run on, and whether the tiled K applies: dense f32 caches take it; a
// family with a sliding window (rings) is declined it. n crosses two key tiles and one 32-key kernel group.
var keyTileFixtures = []struct {
	dir   string
	tiled bool
}{
	{"llama-tiny", true},
	{"qwen25vl-tiny", true},
	{"mixtral-tiny", true},
	{"qwen3moe-tiny", true},
	{"glm-tiny", true},
	{"phi3-tiny", true},
	{"gemma2-tiny", false},
}

// keyTileDecode decodes ids one at a time from a cache of capHint rows (small, so appends regrow it across tile boundaries), then
// rewinds six positions and decodes four again; it returns every step's logits and whether the cache stored K in tiles.
func keyTileDecode(t *testing.T, m *Model, ids []int, capHint int) ([][]float32, bool) {
	t.Helper()
	c := m.NewCache(capHint)
	var out [][]float32
	step := func(id int) {
		lg, err := m.forward(id, c)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, slices.Clone(lg))
	}
	for _, id := range ids {
		step(id)
	}
	n := len(ids)
	c.TruncateTo(n - 6)
	for _, id := range ids[n-6 : n-2] {
		step(id)
	}
	return out, c.c.KeyTile
}

// keyTileArm runs fn with m's key tiling on or off and restores the default (off) after.
func keyTileArm[T any](m *Model, on bool, fn func() T) T {
	m.w.Arch.KVKeyTile = on
	defer func() { m.w.Arch.KVKeyTile = false }()
	return fn()
}

// TestKVKeyTile_decodeBitIdentical holds single-token decode bit-identical with K stored in key tiles and in rows, through regrowth
// across tile boundaries and a rewind, on the dense fixtures (and checks a ring family declines the tiles).
func TestKVKeyTile_decodeBitIdentical(t *testing.T) {
	for _, fx := range keyTileFixtures {
		m := f1Load(t, filepath.Join("..", "testdata", fx.dir))
		_, _, _, _, _, _, vocab := m.Dims()
		ids := f1IDs(40, vocab)
		for _, capHint := range []int{3, 48} {
			var refTiled, tiled bool
			ref := keyTileArm(m, false, func() [][]float32 { o, k := keyTileDecode(t, m, ids, capHint); refTiled = k; return o })
			got := keyTileArm(m, true, func() [][]float32 { o, k := keyTileDecode(t, m, ids, capHint); tiled = k; return o })
			if refTiled || tiled != fx.tiled {
				t.Fatalf("%s cap %d: tiled %v with the seam off and %v with it on, want false and %v", fx.dir, capHint, refTiled, tiled, fx.tiled)
			}
			if d := f1Diff(got, ref); d != 0 || len(got) != len(ref) {
				t.Errorf("%s cap %d: %d logits differ between tiled and row K over %d steps", fx.dir, capHint, d, len(ref))
			}
		}
	}
}

// TestKVKeyTile_everyReaderBitIdentical runs every reader of the CPU KV layout (rowPadCells: decode, batched prefill, prefill then
// decode, the GPU-upload bridge, rewind then decode, a snapshot round trip, a prefix copy, the multi-sequence walker) with key tiling
// on and off and holds every cell bit-identical, at f32 (tiled where the family allows it) and f16 (never tiled).
func TestKVKeyTile_everyReaderBitIdentical(t *testing.T) {
	want := map[string]bool{"llama4-tiny": false} // chunked attention layers read K in the scalar order: rows
	for _, fx := range rowPadFixtures {
		m := f1Load(t, filepath.Join("..", "testdata", fx.dir))
		f16, f32 := f1Arms(m)
		for _, arm := range []struct {
			name string
			m    *Model
		}{{"f32", f32}, {"f16", f16}} {
			ref := keyTileArm(arm.m, false, func() map[string][][]float32 { o, _ := rowPadCells(t, arm.m, fx.n); return o })
			var pc *KVCache
			got := keyTileArm(arm.m, true, func() map[string][][]float32 { o, c := rowPadCells(t, arm.m, fx.n); pc = c; return o })
			wantTiled := arm.name == "f32" && fx.padded
			if w, ok := want[fx.dir]; ok {
				wantTiled = wantTiled && w
			}
			if pc.c.KeyTile != wantTiled {
				t.Fatalf("%s %s: the seam-on prefill cache is tiled=%v, want %v", fx.dir, arm.name, pc.c.KeyTile, wantTiled)
			}
			for cell, w := range ref {
				if d := f1Diff(got[cell], w); d != 0 || len(got[cell]) != len(w) {
					t.Errorf("%s %s (tiled %v) cell %q: %d logits differ", fx.dir, arm.name, pc.c.KeyTile, cell, d)
				}
			}
			for cell := range got {
				if _, ok := ref[cell]; !ok {
					t.Errorf("%s %s: cell %q ran only with tiling on", fx.dir, arm.name, cell)
				}
			}
		}
	}
}

// TestKVKeyTile_layoutMismatchRefused checks that a prefix copy between a key-tiled and a row cache is refused, and that Keys, which
// hands out K as rows, refuses a tiled cache (only families that never tile call it).
func TestKVKeyTile_layoutMismatchRefused(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "llama-tiny"))
	_, _, _, _, _, _, vocab := m.Dims()
	ids := f1IDs(20, vocab)
	tiled := keyTileArm(m, true, func() *KVCache {
		c := m.NewCache(32)
		for _, id := range ids {
			if _, err := m.forward(id, c); err != nil {
				t.Fatal(err)
			}
		}
		return c
	})
	if !tiled.c.KeyTile {
		t.Fatal("llama-tiny's cache is not key-tiled with the seam on")
	}
	if err := m.NewCache(32).copyPrefixFrom(tiled, 10); !errors.Is(err, errCopyLayout) {
		t.Errorf("copyPrefixFrom, tiled into rows: %v, want errCopyLayout", err)
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("Keys read a key-tiled cache without refusing")
			}
		}()
		tiled.Keys(0)
	}()
}

// TestKVKeyTile_regrowsWithRows checks that a key-tiled cache regrows at the same positions as a row cache: K is reserved in whole
// tiles, so it never runs out before V. The reservation (21 rows) is not a multiple of the tile width, so an unrounded K would run
// out at the tile opening at position 16, five positions before V.
func TestKVKeyTile_regrowsWithRows(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "llama-tiny"))
	_, _, _, _, _, _, vocab := m.Dims()
	ids := f1IDs(40, vocab)
	regrowAt := func(on bool) (at []int, tiled bool) {
		at = keyTileArm(m, on, func() []int {
			c := m.NewCache(21)
			var at []int
			for i, id := range ids {
				before := cpuengine.KVRegrows.Load()
				if _, err := m.forward(id, c); err != nil {
					t.Fatal(err)
				}
				if cpuengine.KVRegrows.Load() != before {
					at = append(at, i)
				}
				tiled = c.c.KeyTile
			}
			return at
		})
		return at, tiled
	}
	rows, _ := regrowAt(false)
	tiles, tiled := regrowAt(true)
	if !tiled {
		t.Fatal("llama-tiny's cache is not key-tiled with the seam on")
	}
	if len(rows) == 0 || !slices.Equal(tiles, rows) {
		t.Fatalf("regrow positions: %v with K tiled, %v in rows; want equal and nonempty", tiles, rows)
	}
}

// TestKVKeyTile_fastPrefillBitIdentical holds the f32 fast-attention prefill bit-identical with K tiled and in rows: a prompt past
// FastAttnMinPrompt, with the fused schedule on and off, so both of kvAttend.gatherKV's K gathers read the tiles.
func TestKVKeyTile_fastPrefillBitIdentical(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "llama-tiny"))
	_, _, _, _, _, _, vocab := m.Dims()
	ids := f1IDs(cpuengine.FastAttnMinPrompt+40, vocab)
	setKnob(t, m, knobCPUFastAttention, "1")
	for _, fused := range []string{"1", "0"} {
		setKnob(t, m, knobFusedAttention, fused)
		prefill := func(on bool) ([]float32, bool) {
			return keyTileArm(m, on, func() []float32 {
				c := m.NewCache(len(ids) + 8)
				h, err := m.forwardLayersN(context.Background(), ids, c, true) // fastAttn: the f32 batched attention
				if err != nil {
					t.Fatal(err)
				}
				if c.c.KeyTile != on {
					t.Fatalf("fused=%s: tiled=%v with the seam %v", fused, c.c.KeyTile, on)
				}
				return slices.Clone(h)
			}), on
		}
		ref, _ := prefill(false)
		got, _ := prefill(true)
		if d := f1Diff([][]float32{got}, [][]float32{ref}); d != 0 || len(got) != len(ref) {
			t.Errorf("fused=%s: %d hidden values differ between tiled and row K", fused, d)
		}
	}
}
