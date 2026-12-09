package cpuengine

import (
	"github.com/townsendmerino/aikit/v2/linalg/attn"
)

// Fused (FlashAttention-style) prefill attention. The materialized schedule writes a kt x nKeys score block, reads and
// rewrites it in the softmax, and reads it again for scores*V. This blocks over keys instead, keeping the score block
// small enough to stay in cache and folding it into the output accumulator with a running max and a running sum, so the
// kt x nKeys matrix never exists.
//
// It is not bit-identical to the materialized schedule, and that is structural: the running-max rescale re-associates
// the softmax denominator and the AV fold. It is the same category as --cpu-fast-attention and is taken only on that
// non-f64-accumulating path (AttendBatchedHeads: !useAcc64 and no tree mask), so it adds no second user-facing flag.
// GOINFER_FUSED_ATTENTION is a developer A/B handle, not a user setting: it keeps fusion's win attributable separately
// from the attention head fan-out's and lets it roll back without losing the fan-out's. It is on by default (an operator decision, because the
// end-to-end gain is far smaller than the kernel gain); GOINFER_FUSED_ATTENTION=0 restores the materialized schedule.
// The measurements, and the model-level divergence figures behind "same order, small increment", are in
// docs/code-notes/decoder.md#fusedattn.

// FusedKeyBlock is the key-block width. The kernel folds a tile's rows a few at a time, so the score block it holds is
// that many rows of 512 scores, small enough to stay in the core's own cache, which is the entire mechanism; 256
// measured within noise of 512 and 1024 is worse.
const FusedKeyBlock = attn.FusedAttnKeyBlock

// gatherKVFused writes this kv head's V in block-major layout: block b occupies [b*FusedKeyBlock*hd, ...) holding
// [hd, n] contiguously, which is what MatmulBT's b operand needs for the per-block AV fold. The materialized path's
// [hd, nKeys] layout cannot be key-range sliced contiguously, so the layout is chosen at gather time rather than
// re-transposed per block.
func gatherKVFused(kh, vBlk, keys, vals []float32, kvh, hd, kvDim, nKeys int) {
	attn.GatherVBlockMajor(kh, vBlk, keys, vals, kvh, hd, kvDim, nKeys)
}

// fusedScratch holds one pool slot's buffers for the fused schedule, allocated only when fusion is enabled. sc is the
// kernel's own scratch (newFusedScratch). vBlk is a gathered kv head's V, hd*nKeys floats, the same order as the
// materialized path's vt; a slot no wave gathers into has none (newHeadWorkerPoolK).
type fusedScratch struct {
	sc     *attn.FusedAttnScratch
	vBlk   []float32
	lo, hi []int // per-row key bounds for the current tile
}

// fusedBareLen is a slot's kernel scratch without the trim buffer, in floats: the kernel's five buffers at the row tile.
func fusedBareLen(kt, hd int) int { return kt*FusedKeyBlock + 2*kt*hd + 2*kt }

// fusedSlotTrims reports whether a slot's kernel scratch carries the trim buffer (attn.FusedAttnScratch.VPart, hd*512
// floats), with which the kernel skips the keys past a tile's last row. It does where both of these hold:
//
// The sweep can be trimmed. The kernel cuts a key block only when that drops at least attn.FusedAttnTrimMin keys past the
// rows it is folding, and a row sees at least up to itself, so in a sweep of no more rows than that nothing is ever cut:
// decode's one row, an image prefill's short passes.
//
// The scratch with the buffer is no larger than the one without. attn.NewFusedAttnScratch sizes its buffers by the rows
// the kernel folds at a time, not by the row tile, so from a tile of a few dozen rows up it is the smaller of the two
// even with the buffer. Below that (a context long enough to shrink the row tile that far, or the row-tile knob) the
// slot keeps the tile-sized buffers and the kernel computes its key blocks whole, to the same bits.
//
// So no slot holds more kernel scratch than its row tile of 512-key score rows
// (TestFusedScratch_neverAboveTheTileSizedShape).
func fusedSlotTrims(rows, kt, hd int) bool {
	return rows > attn.FusedAttnTrimMin && attn.FusedAttnScratchLen(kt, hd) <= fusedBareLen(kt, hd)
}

// fits reports whether this scratch is already large enough for the requested shape, so a pool slot can be reused
// across calls instead of reallocated per token. Every buffer is used as a prefix slice, so larger is fine. A scratch
// built without the trim buffer does not fit a shape that takes it: it would compute the same bits at full width.
func (f *fusedScratch) fits(rows, kt, hd, nKeys int) bool {
	return f != nil &&
		f.sc.Fits(kt, hd) && (!fusedSlotTrims(rows, kt, hd) || f.sc.CanTrim(hd)) &&
		len(f.vBlk) >= hd*nKeys &&
		len(f.lo) >= kt && len(f.hi) >= kt
}

// newFusedScratch builds one slot's scratch for a sweep of rows query rows walked in row tiles of kt. nKeys is the
// slot's gather width: 0 for a slot that only computes, reading the block-major V another slot gathered.
//
// A slot that trims (fusedSlotTrims) takes attn.NewFusedAttnScratch: a fixed few hundred KiB whatever the prompt, with
// the buffer that lets a causal tile skip the keys past its last row. Any other takes the five buffers the kernel needs
// without it, at the row tile.
func newFusedScratch(rows, kt, hd, nKeys int) *fusedScratch {
	f := &fusedScratch{lo: make([]int, kt), hi: make([]int, kt)}
	if fusedSlotTrims(rows, kt, hd) {
		f.sc = attn.NewFusedAttnScratch(kt, hd)
	} else {
		f.sc = &attn.FusedAttnScratch{
			SBlk: make([]float32, kt*FusedKeyBlock),
			Tmp:  make([]float32, kt*hd),
			Acc:  make([]float32, kt*hd),
			MRun: make([]float32, kt),
			LRun: make([]float32, kt),
		}
	}
	if nKeys > 0 {
		f.vBlk = make([]float32, hd*nKeys)
	}
	return f
}

// fusedScratchBytes is what newFusedScratch(rows, kt, hd, nKeys) allocates, for the pool's budget
// (TestFusedScratch_trimBufferFollowsTheSweep).
func fusedScratchBytes(rows, kt, hd, nKeys int) int {
	kernel := fusedBareLen(kt, hd)
	if fusedSlotTrims(rows, kt, hd) {
		kernel = attn.FusedAttnScratchLen(kt, hd)
	}
	return 4*(kernel+hd*nKeys) + 2*8*kt
}

// fusedIfEnabled returns a fresh fusedScratch when the schedule is on (the model's knobs; knobs.go), else nil.
func fusedIfEnabled(k KnobSource, rows, kt, hd, nKeys int) *fusedScratch {
	if !knobFusedAttention(k) {
		return nil
	}
	return newFusedScratch(rows, kt, hd, nKeys)
}
