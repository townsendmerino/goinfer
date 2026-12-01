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

// TestKVKeyTile_otherReadersRefuse checks that a key-tiled cache is refused by the K readers the prototype does not cover: the
// GPU-upload bridge (LayerKV), a batched prefill into it, and a prefix copy from it.
func TestKVKeyTile_otherReadersRefuse(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "llama-tiny"))
	_, _, _, _, _, _, vocab := m.Dims()
	ids := f1IDs(20, vocab)
	keyTileArm(m, true, func() struct{} {
		c := m.NewCache(32)
		for _, id := range ids {
			if _, err := m.forward(id, c); err != nil {
				t.Fatal(err)
			}
		}
		if !c.c.KeyTile {
			t.Fatal("llama-tiny's cache is not key-tiled with the seam on")
		}
		mustPanic := func(what string, f func()) {
			t.Helper()
			defer func() {
				if recover() == nil {
					t.Errorf("%s read a key-tiled cache without refusing", what)
				}
			}()
			f()
		}
		mustPanic("LayerKV", func() { c.LayerKV(0) })
		mustPanic("batched prefill", func() { _, _ = m.forwardN(context.Background(), ids[:4], c) })
		if err := m.NewCache(32).copyPrefixFrom(c, 10); !errors.Is(err, errCopyLayout) {
			t.Errorf("copyPrefixFrom from a key-tiled cache: %v, want errCopyLayout", err)
		}
		return struct{}{}
	})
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
