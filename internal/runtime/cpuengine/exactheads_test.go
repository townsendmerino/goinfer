package cpuengine

import (
	"math"
	"testing"
)

// exactRows sweeps rows [r0, r0+n) of c on the exact (acc64) kernels, in one call, through a pool of `workers` slots.
func (c *f32HeadsCase) exactRows(r0, n, workers, window int, blocks [][2]int, f16 bool) []float32 {
	a, ctx := c.attend()
	a.cache.ImgBlocks = blocks
	ap := attentionParams{Scale: a.scale, Order: attnBatchedAcc64, Window: window}
	q, ctx := c.q[r0*a.qDim:(r0+n)*a.qDim], ctx[:n*a.qDim]
	pool := newHeadWorkerPoolK(nil, workers, c.nKV, n, c.nKeys(), c.hd, false)
	if f16 {
		kh, vh := make([]uint16, len(c.keys)), make([]uint16, len(c.vals))
		narrowF16Into(kh, c.keys)
		narrowF16Into(vh, c.vals)
		AttendBatchedHeadsKV(q, ctx, nil, nil, kh, vh, 0, 0, a.cache, 0, c.startPos+r0, n, ap, a.arch, true, pool)
	} else {
		AttendBatchedHeadsKV(q, ctx, c.keys, c.vals, nil, nil, 0, 0, a.cache, 0, c.startPos+r0, n, ap, a.arch, true, pool)
	}
	return ctx
}

// TestExactHeads_batchMatchesOneRowAtATime holds a multi-row exact sweep to the bits of the same rows attended one call each,
// which computes every key and masks: for grouped and plain heads, more workers than heads and fewer, a sweep that starts
// mid-prompt, a sliding window, a bidirectional image block that reaches past its row tile, and f32 and f16 rows.
func TestExactHeads_batchMatchesOneRowAtATime(t *testing.T) {
	for _, s := range []struct {
		nH, nKV, K, startPos, window int
		blocks                       [][2]int
	}{
		{nH: 12, nKV: 2, K: 250},
		{nH: 14, nKV: 2, K: 130, startPos: 57},
		{nH: 4, nKV: 4, K: 97, window: 40},
		{nH: 2, nKV: 1, K: 5, startPos: 200},
		{nH: 4, nKV: 2, K: 160, blocks: [][2]int{{20, 121}}},
	} {
		c := newF32HeadsCase(s.nH, s.nKV, 64, s.K, s.startPos, false)
		for _, f16 := range []bool{false, true} {
			var want []float32
			for r := range s.K {
				want = append(want, c.exactRows(r, 1, 1, s.window, s.blocks, f16)...)
			}
			for _, workers := range []int{1, 5, 16} {
				got := c.exactRows(0, s.K, workers, s.window, s.blocks, f16)
				if i := firstBitDiff(got, want); i >= 0 {
					t.Fatalf("%v window=%d blocks=%v f16=%t, %d workers: row %d head %d differs from the row attended alone",
						c, s.window, s.blocks, f16, workers, i/(s.nH*64), i%(s.nH*64)/64)
				}
			}
		}
	}
}

// TestExactHeads_earlyRowsSkipLaterKeys: a sweep's first rows do no work on the keys only its later rows attend. The last
// row's values are NaN, which a masked weight of 0 would still carry into every row computed over that key.
func TestExactHeads_earlyRowsSkipLaterKeys(t *testing.T) {
	c := newF32HeadsCase(12, 2, 64, 256, 0, false)
	for i := len(c.vals) - 2*64; i < len(c.vals); i++ {
		c.vals[i] = float32(math.NaN())
	}
	for _, workers := range []int{1, 6} {
		ctx := c.exactRows(0, c.K, workers, 0, nil, false)
		for i, v := range ctx[:(c.K-attnStealMinTile)*12*64] {
			if math.IsNaN(float64(v)) {
				t.Fatalf("%d workers: row %d was computed over the last key", workers, i/(12*64))
			}
		}
	}
}
