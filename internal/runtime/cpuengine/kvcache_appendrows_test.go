package cpuengine

import (
	"math/rand/v2"
	"slices"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// TestCache_appendRowsMatchesAppend holds AppendRows to Append run row by row: the same stored rows, lengths, capacities,
// position count and growth count, on an f32 and an f16 cache, padded and not, with a reservation smaller than the rows so
// the growth policy acts (mid-batch, and more than once), a single row, and a batch the fan-out takes.
func TestCache_appendRowsMatchesAppend(t *testing.T) {
	padded := &darch.Architecture{
		NumLayers: 3, NumHeads: 16, NumKVHeads: 16, HeadDim: 128, HiddenDim: 2048, IntermediateDim: 64, VocabSize: 32,
		NormEps: 1e-6, KVRowPadAlign: archparts.KVRowPadAlignDefault,
	}
	const kvDim = 16 * 128
	type cfg struct {
		name   string
		build  func(capHint int) *Cache
		f16    bool
		padded bool
	}
	cfgs := []cfg{
		{"f32 unpadded", func(h int) *Cache { return NewCache(3, 16, 128, 0, h, nil) }, false, false},
		{"f32 padded", func(h int) *Cache { return NewCacheForArch(padded, h, false, false, nil) }, false, true},
		{"f16 padded", func(h int) *Cache { return NewCacheForArch(padded, h, false, true, nil) }, true, true},
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for _, cf := range cfgs {
		for _, capHint := range []int{0, 7, 300, 4096} {
			for _, batches := range [][]int{{1}, {5, 1, 40}, {300, 300}, {700, 3, 129}} {
				ref, got := cf.build(capHint), cf.build(capHint)
				if cf.padded && (ref.RowPad == 0 || got.RowPad == 0) {
					t.Fatalf("%s: fixture is not padded", cf.name)
				}
				r0 := KVRegrows.Load()
				for _, n := range batches {
					k, v := make([]float32, n*kvDim), make([]float32, n*kvDim)
					for i := range k {
						k[i], v[i] = rng.Float32(), rng.Float32()
					}
					for l := range 3 {
						for i := range n {
							ref.Append(l, k[i*kvDim:(i+1)*kvDim], v[i*kvDim:(i+1)*kvDim])
						}
					}
					rRef := KVRegrows.Load() - r0
					r0 = KVRegrows.Load()
					for l := range 3 {
						got.AppendRows(l, n, k, v)
					}
					if rGot := KVRegrows.Load() - r0; rGot != rRef {
						t.Errorf("%s cap %d batches %v: %d growths, Append took %d", cf.name, capHint, batches, rGot, rRef)
					}
					r0 = KVRegrows.Load()
				}
				if got.PosN != ref.PosN {
					t.Errorf("%s cap %d batches %v: PosN %d, Append reached %d", cf.name, capHint, batches, got.PosN, ref.PosN)
				}
				for l := range 3 {
					if cf.f16 {
						if !slices.Equal(got.KeysH[l], ref.KeysH[l]) || !slices.Equal(got.ValsH[l], ref.ValsH[l]) ||
							cap(got.KeysH[l]) != cap(ref.KeysH[l]) {
							t.Errorf("%s cap %d batches %v layer %d: stored f16 rows differ", cf.name, capHint, batches, l)
						}
					} else if !slices.Equal(got.KeysBuf[l], ref.KeysBuf[l]) || !slices.Equal(got.ValsBuf[l], ref.ValsBuf[l]) ||
						cap(got.KeysBuf[l]) != cap(ref.KeysBuf[l]) {
						t.Errorf("%s cap %d batches %v layer %d: stored f32 rows differ", cf.name, capHint, batches, l)
					}
				}
			}
		}
	}
}
