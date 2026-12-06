package giwkv

import (
	"errors"
	"fmt"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

const ringTestW, ringTestHD = 4, 4

// ringTestCache is a three-layer cache: layer 0 a sliding-window ring, layer 1 a ring that is never written (a KV-shared
// layer), layer 2 global. It holds pos positions, then is rewound to rewind when 0 < rewind < pos.
func ringTestCache(quant cpuengine.KVQuant, pos, rewind int) *cpuengine.Cache {
	c := cpuengine.NewCache(3, 1, ringTestHD, ringTestW, pos, nil)
	c.SetQuant(quant, pos)
	c.EnableRings(ringTestW, func(l int) bool { return l == 2 })
	k, v := make([]float32, ringTestHD), make([]float32, ringTestHD)
	for p := range pos {
		for i := range k {
			k[i], v[i] = float32(p+1)/8, -float32(p+1)/8
		}
		c.Append(0, k, v)
		c.Append(2, k, v) // the last layer's Append advances PosN; layer 1 shares its KV and appends nothing
	}
	if rewind > 0 && rewind < pos {
		c.TruncateTo(rewind)
	}
	return c
}

func decodeRingTest(blob []byte, quant cpuengine.KVQuant) (*cpuengine.Cache, error) {
	r, h, err := ReadHeader(blob)
	if err != nil {
		return nil, err
	}
	var got *cpuengine.Cache
	_, err = Decode(r, h, func(capHint int) *cpuengine.Cache {
		c := cpuengine.NewCache(3, 1, ringTestHD, ringTestW, capHint, nil)
		c.SetQuant(quant, capHint)
		c.EnableRings(ringTestW, func(l int) bool { return l == 2 })
		got = c
		return c
	})
	return got, err
}

// TestDecode_ringSnapshotsTheWriterProducesLoad: every snapshot Encode writes passes the ring-count check, including a
// ring that has wrapped, one rewound after wrapping, an empty cache and a never-written ring beside written ones, in each
// KV storage mode.
func TestDecode_ringSnapshotsTheWriterProducesLoad(t *testing.T) {
	for _, quant := range []cpuengine.KVQuant{cpuengine.KVQF32, cpuengine.KVQF16, cpuengine.KVI8} {
		for _, tc := range []struct{ pos, rewind int }{{0, 0}, {1, 0}, {3, 0}, {4, 0}, {9, 0}, {9, 7}, {9, 2}} {
			t.Run(fmt.Sprintf("q%d/pos%d/rewind%d", quant, tc.pos, tc.rewind), func(t *testing.T) {
				c := ringTestCache(quant, tc.pos, tc.rewind)
				blob := Encode(c, "m", "", make([]int, c.PosN), false)
				if blob == nil {
					t.Fatal("Encode returned nil")
				}
				got, err := decodeRingTest(blob, quant)
				if err != nil {
					t.Fatalf("a snapshot the writer produced (PosN %d, ring count %d) was refused: %v", c.PosN, c.Rings[0].Count, err)
				}
				if got.PosN != c.PosN || got.Rings[0].Count != c.Rings[0].Count || got.Rings[1].Count != 0 {
					t.Errorf("restored PosN %d, ring counts %d/%d; want %d, %d/0", got.PosN, got.Rings[0].Count, got.Rings[1].Count,
						c.PosN, c.Rings[0].Count)
				}
			})
		}
	}
}

// TestDecode_refusesRingCountOtherThanPos: a written ring's count must equal the snapshot's position count. Attention
// takes the ring count as its key count and sizes its scores by position, so a count past pos indexed out of bounds at
// the first decode of the restored session, and a count a little off attended over keys the token list does not have.
func TestDecode_refusesRingCountOtherThanPos(t *testing.T) {
	for _, count := range []int{1 << 20, 10, 8, 5} {
		c := ringTestCache(cpuengine.KVQF32, 9, 0)
		c.Rings[0].Count = count // Encode writes the count as it finds it, under a valid CRC
		blob := Encode(c, "m", "", make([]int, c.PosN), false)
		_, err := decodeRingTest(blob, cpuengine.KVQF32)
		if !errors.As(err, new(*SnapshotError)) {
			t.Errorf("ring count %d for a snapshot of %d positions: Decode returned %v, want a *SnapshotError", count, c.PosN, err)
		}
	}
}
