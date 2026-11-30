//go:build darwin

package metal

import (
	"fmt"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/residency"
)

// CopyKV (decoder.ResidentKVSubsystem) makes rows [start, end) of slot dst those of slot src, by reference: each of dst's
// table entries in the range names src's block for it, counted in kvRefs, and the block dst held there is released. No row moves; a
// slot that later writes into a block another slot also names first takes its own (kvWrite). It declines a range src holds no block for (a slot
// maps none past its sequence), a src whose blocks went to make room, and a start past dst's sequence. Tables are read when a command buffer runs, so nothing may be in flight: the executor and any open chain are stopped before either slot is read, as useKVSlot does.
func (a *metalResident) CopyKV(src, dst, start, end int) error {
	r := a.r
	n := r.kvSlotCount()
	switch {
	case src < 0 || src >= n || dst < 0 || dst >= n || src == dst:
		return fmt.Errorf("metal: CopyKV slots %d -> %d of %d", src, dst, n)
	case start < 0 || start > end || start%64 != 0 || end%64 != 0:
		return fmt.Errorf("metal: CopyKV rows [%d, %d) are not whole 64-row blocks", start, end)
	case end > r.ctxCap:
		return &residency.KVCopyDecline{Reason: fmt.Sprintf("rows up to %d are past the %d-position cache", end, r.ctxCap)}
	case len(r.kvSlotBufs) < 2:
		return &residency.KVCopyDecline{Reason: "one KV slot"}
	case r.recurrentModel():
		return &residency.KVCopyDecline{Reason: "recurrent state is not part of a KV slot"}
	case r.mla != nil && !mlaKVCopyDeclineOffForTest:
		return &residency.KVCopyDecline{Reason: "an MLA layer's latent rows are not copied (this copy moves K and V rows)"}
	}
	if start == end {
		return nil
	}
	r.stopExec() // first: stopping an open chain ends src's or dst's sequence where its caller's does (stopChain)
	if st := &r.kvSlotSt[src]; st.released || st.stopped {
		return &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d's blocks were released or reclaimed to make room", src)}
	}
	if st := &r.kvSlotSt[dst]; start > 0 && (st.released || st.stopped || st.valid < start) {
		return &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d holds no rows up to %d, where the copy starts", dst, start)}
	}
	r.kvReap(true) // nothing is in flight: every block a window group retired is free now, and no record of one outlives the copy
	for _, g := range r.kvGs {
		low := start / kvmgr.BlockRows
		if g.win > 0 && !kvRetainOffForTest { // a window group holds from its base: what it released is not offered
			low = max(low, g.kvBase[src]/kvmgr.BlockRows)
		}
		for b := low; b < end/kvmgr.BlockRows; b++ {
			if *g.kvRow(src, b) == 0 {
				return &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d holds no block for rows from %d", src, b*kvmgr.BlockRows)}
			}
		}
	}
	for _, g := range r.kvGs {
		for b := start / kvmgr.BlockRows; b < end/kvmgr.BlockRows; b++ {
			s, d := *g.kvRow(src, b), g.kvRow(dst, b)
			if s == *d {
				continue
			}
			if s != 0 {
				g.kvRefs[s]++
			}
			g.kvUnref(*d)
			*d = s
		}
		if g.win > 0 && !kvRetainOffForTest {
			// dst holds [start, end) as src does, from src's base when that is past start; the rows below its new base are gone.
			if base := g.kvBase[src]; start == 0 || base > start {
				for b := 0; b < base/kvmgr.BlockRows && b < g.kvTabBlocks; b++ {
					e := g.kvRow(dst, b)
					g.kvUnref(*e)
					*e = 0
				}
				g.kvBase[dst] = base
			}
		}
	}
	// dst now holds [start, end) as src does and below start what it held: its sequence ends where src's does, within the range, and the
	// blocks of a longer one go back.
	st := &r.kvSlotSt[dst]
	if start == 0 {
		st.released, st.stopped = false, false
	}
	st.valid = min(end, max(r.kvSlotSt[src].valid, start))
	r.kvTrim(dst, st.valid)
	r.kvUseTick++
	st.use = r.kvUseTick
	return nil
}

// kvOwnOffForTest leaves a shared entry shared when its slot writes, so the write lands in a block another slot reads: the plant
// TestKVPages_shareByReference must catch.
var kvOwnOffForTest bool

// kvKeepShortForTest makes a copy on write keep one row too few: the plant TestKVPages_shareByReferenceLayerMajor must catch.
var kvKeepShortForTest bool

// kvBlockCopies is the copies of block from's first rows rows into block to, in every layer that owns K/V, its int8 scales with it.
// Buffer.At sets an absolute offset, so each block is addressed from its pool's start, where the null block is.
func (r *resident) kvBlockCopies(g *kvGroup, from, to uint32, rows int) []gpu.DeviceCopy {
	var copies []gpu.DeviceCopy
	for l := range r.layers {
		L := &r.layers[l]
		if L.kvShared || r.kvSlotBytes[l] == 0 || r.kvGroupOf(l) != g {
			continue // a shared layer reads its source's pool; a layer with no attention has none; a block id names a block of its own group's layers
		}
		block, row := r.kvNullBytes[l], r.kvNullBytes[l]/kvmgr.BlockRows
		pools, rowBytes, blockBytes := []Buffer{r.kc[l], r.vc[l]}, []int{row, row}, []int{block, block}
		if r.kvI8 && L.geom != nil { // one float32 scale per KV head per position, block for block (an MLA latent has none)
			sb := L.geom.nKV * 4
			pools, rowBytes, blockBytes = append(pools, r.ks[l], r.vs[l]), append(rowBytes, sb, sb), append(blockBytes, kvmgr.BlockRows*sb, kvmgr.BlockRows*sb)
		}
		for i, b := range pools {
			copies = append(copies, gpu.DeviceCopy{Dst: b.At(int(to) * blockBytes[i]), Src: b.At(int(from) * blockBytes[i]), Bytes: rows * rowBytes[i]})
		}
	}
	return copies
}
