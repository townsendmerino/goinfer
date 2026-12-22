//go:build cuda

package cuda

import (
	"errors"
	"fmt"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
	"github.com/townsendmerino/goinfer/internal/runtime/residency"
)

// Paged KV storage. Every layer that keeps K/V holds them in a pool of
// kvBlock-row blocks, [blocks][kvBlock][kvDim], one allocation per layer for K and one for V. A layer belongs to one group: the full
// group keeps every position (full attention, MLA latent rows), the window group keeps what a sliding window and the rollback need
// (kvwindow.go). A block id names the same block in every layer of its group. Block 0 of every pool is zero-filled and never handed
// out: an entry a sequence has not mapped, or has released, points at it.
//
// A resident KV slot is a sequence's tables, one per group: the block id of each kvBlock positions of the sequence. They live on
// the host and are mirrored to one device buffer, which every KV kernel reads through kvpage.cuh's KV_ROW. A block counts the tables
// that name it: a full-group block another slot's prefix shares (CopyKV, kvShare) has more than one, and a slot that is about to write
// into such a block first takes a block of its own and copies the rows it keeps (kvMap), so a slot only ever writes blocks no other
// slot reads. Each slot can always map its whole context, because each pool is sized for every slot's largest need (kvPoolBlocks) and
// sharing only ever frees blocks. All of it runs on the executor thread.

// kvBlock is the rows of one block: decoder.KVBlockRows, which the kernels' KV_ROW hard-codes as 64.
const kvBlock = kvmgr.BlockRows

// The groups a layer's K/V can belong to.
const (
	kvGroupFull = iota // every position is kept
	kvGroupWin         // windowed layers: [base, end), kvwindow.go
	kvGroups
)

// kvPoolOrderForTest, when set, gives the order a pool of n blocks hands its blocks out in (ids 1..n-1, each once).
// TestKV4_scrambledTables uses it; nil hands out ascending ids.
var kvPoolOrderForTest func(n int) []int32

func newKVPool(blocks int) kvmgr.BlockPool {
	var order []int32
	if kvPoolOrderForTest != nil && blocks > 1 {
		order = kvPoolOrderForTest(blocks)
	}
	return kvmgr.NewBlockPool(blocks, order)
}

// kvSlotTabs is one slot's tables: ids[g][i] is the block holding positions [i*kvBlock, (i+1)*kvBlock) in group g, 0 for none.
type kvSlotTabs struct {
	ids   [kvGroups][]int32
	dirty [kvGroups]bool // changed since the device copy was written
}

// kvMaxBlocks is the table length: the blocks of a ctxCap-position sequence.
func (r *cudaResident) kvMaxBlocks() int { return kvBlocksFor(r.ctxCap) }

func kvBlocksFor(positions int) int { return kvmgr.BlocksFor(positions) }

// kvGroupOf is layer l's group (meaningless for a layer with no K/V). A KV-shared layer takes its source's, which its kvWin copies.
func (r *cudaResident) kvGroupOf(l int) int {
	if r.layers[l].kvWin {
		return kvGroupWin
	}
	return kvGroupFull
}

// kvSlotBlocks is what group g's pool holds for each slot: in the full group the slot's guaranteed share, the blocks of the context the
// plan chose for one slot (one conversation may borrow past it, kvTake); in the window group kvWindowBlocks, the most a slot ever maps.
func (r *cudaResident) kvSlotBlocks(g int) int {
	if g == kvGroupWin {
		if !r.kvWin {
			return 0
		}
		return kvWindowBlocks(r.ctxCap, r.kvWindow+r.kvSlack)
	}
	return r.kvShareBlocks
}

// kvCapFor is one conversation's position cap with slots slots: the planned per-slot context, or, where kvRaise allows it, everything
// the full pool holds, up to the model's own window.
func (r *cudaResident) kvCapFor(slots int) int {
	if !r.kvRaise || slots < 2 {
		return r.kvShareCtx
	}
	c := slots * r.kvShareBlocks * kvBlock
	if r.modelCtx > 0 {
		c = min(c, r.modelCtx)
	}
	return max(c, r.kvShareCtx)
}

// kvHeld is how many full-group blocks slot s's table names, shared ones included.
func (r *cudaResident) kvHeld(s int) int {
	n := 0
	for _, id := range r.kvTabs[s].ids[kvGroupFull] {
		if id != 0 {
			n++
		}
	}
	return n
}

// kvWithinShare reports whether slot s is within its guaranteed share of the full group for one more block: below it, or at it for a copy
// on write (which holds no more blocks after it).
func (r *cudaResident) kvWithinShare(s int, cow bool) bool {
	return kvmgr.WithinShare(r.kvHeld(s), r.kvShareBlocks, cow)
}

// kvTake hands slot s a block of group g. When none is free it releases idle slots' blocks, least recently used first; a
// slot within its share then takes back what a running borrower holds past its share, which stops that borrower (kvReclaim). A slot past
// its share that still finds no block gets decoder.ErrKVPoolFull: only a borrower is ever stopped, and it ends as at the context
// cap. The window group's pool holds every slot's most, so it never runs short.
func (r *cudaResident) kvTake(s, g int, cow bool) (int32, error) {
	if kvTakeFailForTest != nil && kvTakeFailForTest(s) {
		return 0, fmt.Errorf("cuda: KV pool: test seam: %w", residency.ErrKVPoolFull)
	}
	noEvict := s >= 0 && s < len(r.kvSlotNoEvict) && r.kvSlotNoEvict[s]
	for {
		if id, ok := r.kvPools[g].Take(); ok {
			return id, nil
		}
		if r.kvEvictIdleFor(s, noEvict) {
			continue
		}
		if !noEvict && g == kvGroupFull && r.kvWithinShare(s, cow) && r.kvReclaim(s) {
			continue
		}
		return 0, fmt.Errorf("cuda: KV pool: slot %d holds %d blocks, its share is %d, and no block is free for it (%d slots, %d blocks): %w",
			s, r.kvHeld(s), r.kvShareBlocks, len(r.kvTabs), r.kvPools[g].Blocks()-1, residency.ErrKVPoolFull)
	}
}

// kvReclaim stops the running slot other than s that holds the most blocks past its share: its blocks past the share go back to the pool,
// it is marked stopped, so its next write returns decoder.ErrKVPoolFull, and a batched step in progress is told to abort before it
// launches anything (kvStepAbort), since a row of it may be that borrower. False when no other slot holds more than its share.
func (r *cudaResident) kvReclaim(s int) bool {
	best, most := kvmgr.PickBorrowerVictim(len(r.kvTabs), s,
		func(t int) bool { return !r.kvStopped[t] && t != r.kvCopySrc },
		func(t int) int { return r.kvHeld(t) - r.kvShareBlocks })
	if best < 0 {
		return false
	}
	ids := r.kvTabs[best].ids[kvGroupFull]
	for b := r.kvShareBlocks; b < len(ids); b++ {
		if ids[b] != 0 {
			r.kvPools[kvGroupFull].Unref(ids[b])
			ids[b] = 0
		}
	}
	r.kvTabs[best].dirty[kvGroupFull] = true
	r.kvStopped[best], r.kvStepAbort = true, true
	r.kvValid[best] = min(r.kvValid[best], r.kvShareBlocks*kvBlock)
	logs.Warnf("cuda: KV pool: stopped slot %d, %d blocks past its share of %d, for slot %d within its share", best, most, r.kvShareBlocks, s)
	return true
}

// kvEvictIdle releases every block of the least recently written slot that is not s (the slot being written: a batched step writes through
// each row's slot and leaves the binding where it was, so the bound slot is no shield), not held by a running generation
// (kvSlotBusy) and holds any, and marks it released, so it answers 0 to every reuse question until it starts a new sequence. False
// when there is none.
func (r *cudaResident) kvEvictIdle(s int) bool { return r.kvEvictIdleFor(s, false) }

func (r *cudaResident) kvEvictIdleFor(s int, noEvict bool) bool {
	best := kvmgr.PickIdleVictim(len(r.kvTabs), s,
		func(t int) bool {
			if r.kvSlotBusy[t] || !(r.kvHeld(t) > 0 || r.kvHoldsWindow(t)) {
				return false
			}
			if noEvict && (t >= len(r.kvSlotEphem) || !r.kvSlotEphem[t]) {
				return false
			}
			return true
		},
		func(t int) uint64 { return r.kvSlotUse[t] }, false)
	if best < 0 {
		return false
	}
	n := r.kvHeld(best)
	if !noEvict && (best >= len(r.kvSlotEphem) || !r.kvSlotEphem[best]) {
		r.kvDemote(best, s)
	}
	r.kvReleaseAll(best, kvGroupFull)
	r.kvReleaseAll(best, kvGroupWin)
	r.kvEvicted[best] = true
	if r.kvDemoted[best] == nil {
		r.kvValid[best] = 0
	}
	logs.Debugf("cuda: KV pool: released slot %d's %d blocks (idle, the least recently used) for slot %d, which is past its share of %d",
		best, n, s, r.kvShareBlocks)
	return true
}

// kvHoldsWindow reports whether slot s maps any window-group block.
func (r *cudaResident) kvHoldsWindow(s int) bool {
	for _, id := range r.kvTabs[s].ids[kvGroupWin] {
		if id != 0 {
			return true
		}
	}
	return false
}

// SetKVSlotBusy implements decoder.ResidentKVSubsystem.
func (r *cudaResident) SetKVSlotBusy(slot int, busy bool) {
	_ = r.do(func() error {
		if slot >= 0 && slot < len(r.kvSlotBusy) {
			r.kvSlotBusy[slot] = busy
		}
		return nil
	})
}

// SetKVSlotNoEvict implements resident.KVSubsystem.
func (r *cudaResident) SetKVSlotNoEvict(slot int, on bool) {
	_ = r.do(func() error {
		if slot >= 0 && slot < len(r.kvSlotNoEvict) {
			r.kvSlotNoEvict[slot] = on
		}
		return nil
	})
}

// SetKVSlotEphemeral implements resident.KVSubsystem.
func (r *cudaResident) SetKVSlotEphemeral(slot int, ephemeral bool) {
	_ = r.do(func() error {
		if slot >= 0 && slot < len(r.kvSlotEphem) {
			r.kvSlotEphem[slot] = ephemeral
		}
		return nil
	})
}

// KVNoEvictHeadroom implements resident.KVSubsystem.
func (r *cudaResident) KVNoEvictHeadroom(slot, needRows, donorSlot, sharedRows int, ephemeral []bool) bool {
	ok := true
	_ = r.do(func() error {
		if len(r.kvTabs) == 0 || slot < 0 || slot >= len(r.kvTabs) {
			return nil
		}
		p := &r.kvPools[kvGroupFull]
		if p.Blocks() <= 1 {
			return nil
		}
		needBlocks := kvBlocksFor(needRows)
		var sharedIDs []int32
		if donorSlot >= 0 && donorSlot < len(r.kvTabs) && donorSlot != slot && !r.kvReleased(donorSlot) && r.kvDemoted[donorSlot] == nil {
			ids := r.kvTabs[donorSlot].ids[kvGroupFull]
			nBlocks := min(sharedRows/kvBlock, len(ids))
			sharedIDs = make([]int32, 0, nBlocks)
			for b := range nBlocks {
				if ids[b] != 0 {
					sharedIDs = append(sharedIDs, ids[b])
				}
			}
			needBlocks = max(0, needBlocks-len(sharedIDs))
		}
		avail := kvmgr.NoEvictAvailableBlocks(p.Free(), len(r.kvTabs),
			func(t int) bool {
				return t == slot || (!r.kvSlotBusy[t] && t < len(ephemeral) && ephemeral[t])
			},
			func(t int) []int32 { return r.kvTabs[t].ids[kvGroupFull] },
			p.Refs, sharedIDs)
		ok = avail >= needBlocks
		return nil
	})
	return ok
}

// kvReleased reports whether slot s's blocks were released to make room (kvEvictIdle) since it last started a sequence.
func (r *cudaResident) kvReleased(s int) bool {
	return s >= 0 && s < len(r.kvEvicted) && r.kvEvicted[s]
}

// kvWindowBlocks is the most blocks a slot's window group maps at context ctxCap when a windowed layer holds held positions: the held
// positions plus one block, since a held range need not start on a block edge, unless they are the whole context.
// decoder.cudaKVBytes prices the same.
func kvWindowBlocks(ctxCap, held int) int {
	if ctxCap <= held {
		return kvBlocksFor(ctxCap)
	}
	return kvBlocksFor(held) + 1
}

// kvPoolBlocks is group g's pool: every slot's largest need, plus the null block.
func (r *cudaResident) kvPoolBlocks(g, slots int) int { return slots*r.kvSlotBlocks(g) + 1 }

// kvT is layer l's table in the slot whose K/V the kernels are addressing (kvTabSlot: the bound slot, or a batched step row's).
func (r *cudaResident) kvT(l int) Buffer { return r.kvTabBuf(r.kvTabSlot, r.kvGroupOf(l)) }

// kvTabBuf is slot s's group-g table on the device.
func (r *cudaResident) kvTabBuf(s, g int) Buffer {
	return r.kvTabDev.At((s*kvGroups + g) * r.kvMaxBlocks() * 4)
}

// kvAllocPools allocates every owning layer's pools and every slot's tables for slots slots, and zeroes the null blocks. The
// caller has run checkKVFits and kvWindowSetup.
func (r *cudaResident) kvAllocPools(slots int) error {
	defer r.onLine(mem.LineKV)()
	r.kvPools = [kvGroups]kvmgr.BlockPool{newKVPool(r.kvPoolBlocks(kvGroupFull, slots)), newKVPool(r.kvPoolBlocks(kvGroupWin, slots))}
	for l := range r.layers {
		Ly := &r.layers[l]
		if Ly.noKV() || Ly.kvShared {
			continue
		}
		rows := r.kvPools[r.kvGroupOf(l)].Blocks() * kvBlock
		if Ly.isMLA() {
			r.kc[l] = r.akv(l, rows*Ly.kvDim) // one latent row per position, no V
			continue
		}
		r.kc[l], r.vc[l] = r.akv(l, rows*Ly.kvDim), r.akv(l, rows*Ly.kvDim)
		if Ly.kvI8 {
			r.ksc[l], r.vsc[l] = r.akvScales(rows*Ly.nKV), r.akvScales(rows*Ly.nKV)
		}
	}
	for l := range r.layers {
		if r.layers[l].kvShared {
			r.kc[l], r.vc[l] = r.kc[r.layers[l].kvSrc], r.vc[r.layers[l].kvSrc]
		}
	}
	r.kvTabs = make([]kvSlotTabs, slots)
	for s := range r.kvTabs {
		for g := range kvGroups {
			r.kvTabs[s].ids[g] = make([]int32, r.kvMaxBlocks())
		}
	}
	r.kvTabDev = r.ai(slots * kvGroups * r.kvMaxBlocks())
	if r.kvTabStage == nil {
		stage, e := gpu.NewHostBufferOn[uint8](r.dev, mem.LineStaging, kvTabRing*r.kvMaxBlocks()*4)
		if e != nil {
			return e
		}
		r.kvTabStage = stage
		r.kvTabEv = make([]gpu.Event, kvTabRing)
		for k := range r.kvTabEv {
			if r.kvTabEv[k], e = r.dev.NewEvent(); e != nil {
				return e
			}
		}
	}
	if e := r.stream.ZeroAsync(r.kvTabDev, slots*kvGroups*r.kvMaxBlocks()*4); e != nil {
		return e
	}
	if e := r.kvZeroNullBlocks(); e != nil {
		return e
	}
	return r.stream.Sync()
}

// kvZeroNullBlocks writes zeros over block 0 of every owning layer's buffers.
func (r *cudaResident) kvZeroNullBlocks() error {
	for l := range r.layers {
		Ly := &r.layers[l]
		if Ly.noKV() || Ly.kvShared {
			continue
		}
		n := kvBlock * Ly.kvDim * r.kvElem(l)
		for _, b := range []Buffer{r.kc[l], r.vc[l]} {
			if b.Len() == 0 {
				continue
			}
			if e := r.stream.ZeroAsync(b, n); e != nil {
				return e
			}
		}
		if Ly.kvI8 { // a null row reads 0 x its scale: zero the scales too, so it reads 0 as the f32 null block does
			for _, b := range []Buffer{r.ksc[l], r.vsc[l]} {
				if e := r.stream.ZeroAsync(b, kvBlock*Ly.nKV*4); e != nil {
					return e
				}
			}
		}
	}
	return nil
}

// kvElem is the bytes of one cached element of layer l: 4, 2 for an f16 layer, or 1 for an int8 one (whose scales are in ksc/vsc). An MLA
// latent row is f32.
func (r *cudaResident) kvElem(l int) int {
	switch {
	case r.layers[l].kvI8:
		return 1
	case r.layers[l].kvHalf:
		return 2
	}
	return 4
}

// kvCheckDeclared holds layer l's declared per-position rows (decoder.Model.LayerBuffers) to what its kernels address, before its pools
// are sized from its geometry: K and V of kvDim elements in nKV heads at the KV precision, with the layer's window; on an MLA layer one
// latent of kvDim elements declared f32, which CUDA holds at the cache's precision but never int8; none on a layer that reads another's
// KV or keeps none. A row missing, extra, declared twice, or of another width, head count, precision or window is refused: the plan
// prices the declaration, so pools sized otherwise would not be what fit priced.
func kvCheckDeclared(l int, bufs []program.Buf, Ly *cudaLayer) error {
	rows := map[string]program.Buf{}
	for _, b := range bufs {
		if b.Unit != program.PerPosition {
			continue
		}
		if _, again := rows[b.Name]; again {
			return fmt.Errorf("cuda: layer %d: the program declares %s rows twice", l, b.Name)
		}
		rows[b.Name] = b
	}
	need := map[string]program.Buf{}
	switch {
	case Ly.kvShared || Ly.noKV() || Ly.kvDim == 0:
	case Ly.isMLA():
		if Ly.kvI8 {
			return fmt.Errorf("cuda: layer %d: the program declares an f32 latent, which CUDA holds at f16 or f32, on an int8 cache", l)
		}
		need["latent"] = program.Buf{Prec: program.PrecF32, Elems: Ly.kvDim}
	default:
		kv := program.Buf{Prec: program.PrecKV, Elems: Ly.kvDim, Heads: Ly.nKV, Window: int(Ly.window)}
		need["k"], need["v"] = kv, kv
		if Ly.q4 != nil && Ly.q4.idxCompKeys.Len() > 0 {
			need["qsa-comp-keys"] = program.Buf{Prec: program.PrecF32, Elems: Ly.q4.idxPerPos}
		}
	}
	for name, b := range rows {
		w, ok := need[name]
		switch {
		case !ok:
			return fmt.Errorf("cuda: layer %d: the program declares %s rows, which its kernels have no pool for", l, name)
		case b.Elems != w.Elems || b.Prec != w.Prec || b.Window != w.Window || (w.Heads > 0 && b.Heads != w.Heads):
			return fmt.Errorf("cuda: layer %d: the program declares %s rows of %d elements in %d heads at precision %d, window %d; the kernels address %d in %d at %d, window %d",
				l, name, b.Elems, b.Heads, b.Prec, b.Window, w.Elems, w.Heads, w.Prec, w.Window)
		}
	}
	for name := range need {
		if _, ok := rows[name]; !ok {
			return fmt.Errorf("cuda: layer %d: the program declares no %s rows", l, name)
		}
	}
	return nil
}

// kvRowBytes is the device bytes of one position's K (or V, or MLA latent) row of a layer: kvDim elements, and on an int8 layer one f32
// scale per KV head in its scale pool. decoder.cudaKVRowBytes prices the same from the declared row, which kvCheckDeclared holds to
// this layer.
func kvRowBytes(Ly *cudaLayer) int64 {
	switch {
	case Ly.kvI8:
		return int64(Ly.kvDim) + 4*int64(Ly.nKV)
	case Ly.kvHalf:
		return 2 * int64(Ly.kvDim)
	}
	return 4 * int64(Ly.kvDim)
}

// kvMap gives slot s's group-g table a block of its own for every kvBlock positions overlapping [lo, hi), which the caller is about to
// write. In the window group it first releases every block wholly outside [lo, hi), which holds the slot to kvSlotBlocks. A block in the
// range that another table also names is replaced by a new one holding a copy of its rows below lo (copy on write); rows at or past lo are
// the write's. An error means the pool is exhausted, which the sizing rules out; nothing is left half mapped that a kernel would read.
func (r *cudaResident) kvMap(s, g, lo, hi int) error {
	if hi <= lo {
		return nil
	}
	t := &r.kvTabs[s]
	ids := t.ids[g]
	b0, b1 := lo/kvBlock, kvBlocksFor(hi)
	if b1 > len(ids) {
		return fmt.Errorf("cuda: KV positions [%d, %d) are past the %d-position table", lo, hi, len(ids)*kvBlock)
	}
	if g == kvGroupWin {
		for b, id := range ids {
			if id != 0 && (b < b0 || b >= b1) {
				r.kvPools[g].Unref(id)
				ids[b] = 0
				t.dirty[g] = true
			}
		}
	}
	for b := b0; b < b1; b++ {
		old := ids[b]
		if old != 0 && r.kvPools[g].Refs(old) <= 1 {
			continue
		}
		id, e := r.kvTake(s, g, old != 0)
		if e != nil {
			return e
		}
		if old != 0 {
			if keep := lo - b*kvBlock; keep > 0 {
				if e := r.kvCopyBlockRows(g, old, id, keep); e != nil {
					r.kvPools[g].Unref(id)
					return e
				}
			}
			r.kvPools[g].Unref(old)
		}
		ids[b] = id
		t.dirty[g] = true
	}
	return nil
}

// kvCopyBlockRows copies the first rows rows of block from into block to, in every layer of group g that owns its K/V. Stream-ordered
// kv_store launches: exact, no arithmetic.
func (r *cudaResident) kvCopyBlockRows(g int, from, to int32, rows int) error {
	for l := range r.layers {
		Ly := &r.layers[l]
		if Ly.noKV() || Ly.kvShared || r.kvGroupOf(l) != g {
			continue
		}
		row := Ly.kvDim * r.kvElem(l) // bytes
		for _, b := range []Buffer{r.kc[l], r.vc[l]} {
			if b.Len() == 0 {
				continue // an MLA latent layer has no V
			}
			if e := r.copyF32(b.At(int(from)*kvBlock*row), b.At(int(to)*kvBlock*row), rows*row/4); e != nil {
				return e
			}
		}
		if Ly.kvI8 { // the rows' scales go with them
			srow := Ly.nKV * 4
			for _, b := range []Buffer{r.ksc[l], r.vsc[l]} {
				if e := r.copyF32(b.At(int(from)*kvBlock*srow), b.At(int(to)*kvBlock*srow), rows*Ly.nKV); e != nil {
					return e
				}
			}
		}
	}
	return nil
}

// kvShare makes slot dst's full-group table name slot src's blocks for positions [start, end), whole blocks, each taking a reference,
// in place of whatever dst named there. Nothing is copied: the rows are stored once. A block src never mapped gives dst a block of its
// own holding the null block's zeros, never a reference to the null block, which dst would then write.
func (r *cudaResident) kvShare(src, dst, start, end int) error {
	sIDs, dIDs := r.kvTabs[src].ids[kvGroupFull], r.kvTabs[dst].ids[kvGroupFull]
	p := &r.kvPools[kvGroupFull]
	for b := start / kvBlock; b < end/kvBlock; b++ {
		id := sIDs[b]
		if id == 0 {
			if e := r.kvMap(dst, kvGroupFull, b*kvBlock, (b+1)*kvBlock); e != nil {
				return e
			}
			if e := r.kvCopyBlockRows(kvGroupFull, 0, dIDs[b], kvBlock); e != nil {
				return e
			}
			continue
		}
		if dIDs[b] == id {
			continue
		}
		if dIDs[b] != 0 {
			p.Unref(dIDs[b])
		}
		p.Ref(id)
		dIDs[b] = id
		r.kvTabs[dst].dirty[kvGroupFull] = true
	}
	return nil
}

// kvReleaseAll returns every block of slot s's group g to its pool.
func (r *cudaResident) kvReleaseAll(s, g int) {
	t := &r.kvTabs[s]
	for b, id := range t.ids[g] {
		if id != 0 {
			r.kvPools[g].Unref(id)
			t.ids[g][b] = 0
			t.dirty[g] = true
		}
	}
}

// kvTabRing is how many staged table copies can be in flight on the stream before kvFlushTabs waits for the oldest.
const kvTabRing = 8

// kvFlushTabs writes slot s's changed tables to the device: each through the next pinned staging entry, as a copy on the KV kernels' own
// stream, so every launch queued before it reads the old table and every launch after it the new one, and the host never waits for the
// device. The staging entry is reused only once its previous copy has executed (its event).
func (r *cudaResident) kvFlushTabs(s int) error {
	t := &r.kvTabs[s]
	n := r.kvMaxBlocks() * 4 // bytes of one table
	for g := range kvGroups {
		if !t.dirty[g] {
			continue
		}
		k := r.kvTabNext
		r.kvTabNext = (k + 1) % kvTabRing
		if e := r.kvTabEv[k].Sync(); e != nil {
			return e
		}
		stage := r.kvTabStage.Slice()[k*n : (k+1)*n]
		for i, id := range t.ids[g] {
			stage[4*i], stage[4*i+1], stage[4*i+2], stage[4*i+3] = byte(id), byte(id>>8), byte(id>>16), byte(id>>24)
		}
		if e := r.stream.UploadAsyncAt(r.kvTabBuf(s, g), r.kvTabStage, k*n, n); e != nil {
			return e
		}
		if e := r.stream.Record(r.kvTabEv[k]); e != nil {
			return e
		}
		t.dirty[g] = false
	}
	return nil
}

// kvRowRuns calls fn for each run of consecutive positions [p, p+n) of [lo, hi) whose rows are consecutive in the pool, with the
// physical row of p: blocks of slot s's group g that follow each other in the pool too are one run, so a slot whose blocks were handed out
// in order is copied in one piece. Every block in the range must be mapped.
func (r *cudaResident) kvRowRuns(s, g, lo, hi int, fn func(p, n, row int) error) error {
	unmapped, err := kvmgr.RowRuns(r.kvTabs[s].ids[g], lo, hi, fn)
	if unmapped >= 0 {
		return fmt.Errorf("cuda: slot %d holds no block for KV position %d", s, unmapped)
	}
	return err
}

// kvMapWrite maps what a write of n rows at p0 into slot s needs in every group, given the window group's base after the write (kvwindow.go),
// and writes the changed tables to the device.
func (r *cudaResident) kvMapWrite(s, p0, n, winBase int) error {
	if e := r.kvMap(s, kvGroupFull, p0, p0+n); e != nil {
		return e
	}
	if r.kvWin {
		if e := r.kvMap(s, kvGroupWin, winBase, p0+n); e != nil {
			return e
		}
	}
	return r.kvFlushTabs(s)
}

// kvPoolNullBytes is the bytes of the pools' null blocks: one block of every owning layer.
func kvPoolNullBytes(layers []cudaLayer) int64 {
	var n int64
	for i := range layers {
		Ly := &layers[i]
		if Ly.kvShared || Ly.kvDim == 0 || Ly.noKV() {
			continue
		}
		if Ly.isMLA() {
			n += kvBlock * kvRowBytes(Ly)
			continue
		}
		n += 2 * kvBlock * kvRowBytes(Ly)
	}
	return n
}

// kvAllocPoolsFit is kvAllocPools for r.kvSlotsN slots, and on a device allocation failure for one fewer, down to one, which is
// returned as the failure. A panic other than an allocation failure is re-raised.
func (r *cudaResident) kvAllocPoolsFit() error {
	r.kvShareCtx, r.kvShareBlocks = r.ctxCap, kvBlocksFor(r.ctxCap)
	want := max(1, r.kvSlotsN)
	for n := want; n >= 1; n-- {
		ok, err := r.kvTryAllocPools(n)
		if err != nil {
			return err
		}
		if ok {
			if n < want {
				logs.Warnf("cuda: %d of %d resident KV slots granted: the device ran out of memory allocating the KV pools beside the build's own scratch", n, want)
			}
			r.kvSlotsN = n
			return r.kvAfterRaise()
		}
	}
	return fmt.Errorf("cuda: the device ran out of memory allocating one KV slot's pools")
}

// allocFailureForTest is what a test seam that stands in an out-of-memory device panics with: the allocator's own failure value.
func allocFailureForTest() *gpu.AllocFailure {
	return gpu.AllocFailedPanic("test seam", 0, errors.New("cuMemAlloc_v2: CUDA_ERROR_OUT_OF_MEMORY"))
}

// kvTryAllocPools is one kvAllocPools attempt; ok=false, with everything it allocated released, on a device allocation failure.
func (r *cudaResident) kvTryAllocPools(slots int) (ok bool, err error) {
	defer func() {
		if v := recover(); v != nil {
			if !mem.DeviceAllocFailed(v) {
				panic(v)
			}
			r.kvReleasePools()
			ok, err = false, nil
		}
	}()
	if kvSlotAllocFailAtForTest > 0 && slots > kvSlotAllocFailAtForTest {
		panic(allocFailureForTest())
	}
	if r.kvWin {
		r.kvBases = make([]int, slots)
	}
	r.kvSlotBusy, r.kvEvicted, r.kvStopped, r.kvSlotUse = make([]bool, slots), make([]bool, slots), make([]bool, slots), make([]uint64, slots)
	r.kvSlotNoEvict, r.kvSlotEphem = make([]bool, slots), make([]bool, slots)
	r.kvValid, r.kvFloor, r.kvCopySrc = make([]int, slots), make([]int, slots), -1
	for s := range r.kvDemoted {
		r.kvDropDemoted(s)
	}
	r.kvDemoted = make([]*cudaKVSnapshot, slots)
	r.ctxCap = r.kvCapFor(slots)
	if err := r.kvAllocPools(slots); err != nil {
		return true, err
	}
	r.allocRecurrentSlots(slots)
	return true, nil
}

// kvReleasePools releases every pool and table buffer kvAllocPools made, leaving none bound.
func (r *cudaResident) kvReleasePools() {
	r.releaseRecurrentSlots()
	for s := range r.kvDemoted {
		r.kvDropDemoted(s)
	}
	for l := range r.layers {
		if r.layers[l].kvShared {
			r.kc[l], r.vc[l] = Buffer{}, Buffer{}
		}
	}
	for _, set := range [][]Buffer{r.kc, r.vc, r.ksc, r.vsc} {
		for l := range set {
			if set[l].Len() > 0 {
				r.dev.ReleaseBuf(set[l])
				set[l] = Buffer{}
			}
		}
	}
	if r.kvTabDev.Len() > 0 {
		r.dev.ReleaseBuf(r.kvTabDev)
		r.kvTabDev = Buffer{}
	}
	r.kvTabs = nil
}

// kvAfterRaise follows a per-conversation cap past the planned per-slot context: the split-KV score scratch, sized by the cap, grows with
// it, and the load says what the pool holds (the task doc's §5.16 banner).
func (r *cudaResident) kvAfterRaise() error {
	defer r.onLine(mem.LineKV)()
	if r.ctxCap == r.kvShareCtx {
		return nil
	}
	if r.skScoreBuf.Len() > 0 {
		r.dev.ReleaseBuf(r.skScoreBuf)
		r.skScoreBuf = r.af(r.nH * r.ctxCap)
	}
	logs.InfoText(r.kvPoolLine())
	return nil
}

// kvPoolLine is the line the build logs when one conversation's cap is raised past its guaranteed share.
func (r *cudaResident) kvPoolLine() string {
	return fmt.Sprintf("cuda: KV pool: %d positions (%d blocks of %d) for %d conversations; one conversation can use up to %d positions, and each is guaranteed %d\n",
		r.kvSlotsN*r.kvShareBlocks*kvBlock, r.kvSlotsN*r.kvShareBlocks, kvBlock, r.kvSlotsN, r.ctxCap, r.kvShareCtx)
}

// KVPool implements decoder.ResidentKVSubsystem: the context positions across every slot (the figure kvPoolLine and the plan name, a
// windowed layer serving them from fewer rows), each slot's guaranteed share, the groups the owning layers use, the rows a window
// group keeps per conversation, the pools' precision and their device bytes (each owning layer's K and V pools and the block tables,
// at the driver's charge).
func (r *cudaResident) KVPool() resident.KVPoolDetail {
	d := resident.KVPoolDetail{Positions: r.KVSlots() * r.kvShareBlocks * kvBlock, Guaranteed: r.kvShareCtx, BlockRows: kvBlock}
	half, single, i8 := false, false, false
	var inGroup [kvGroups]bool
	for l := range r.layers {
		Ly := &r.layers[l]
		if Ly.noKV() || Ly.kvShared || Ly.kvDim == 0 {
			continue
		}
		inGroup[r.kvGroupOf(l)] = true
		elem := int64(4)
		switch {
		case Ly.kvI8:
			elem, i8 = 1, true
			d.Bytes += chargedBytes(int64(r.ksc[l].Len())*4) + chargedBytes(int64(r.vsc[l].Len())*4)
		case Ly.kvHalf:
			elem, half = 2, true
		default:
			single = true
		}
		d.Bytes += chargedBytes(int64(r.kc[l].Len()) * elem)
		if r.vc[l].Len() > 0 {
			d.Bytes += chargedBytes(int64(r.vc[l].Len()) * elem)
		}
	}
	d.Bytes += chargedBytes(int64(r.kvTabDev.Len()) * 4)
	if inGroup[kvGroupFull] {
		d.Groups = append(d.Groups, "full")
	}
	if inGroup[kvGroupWin] {
		d.Groups = append(d.Groups, "sliding window")
		d.WindowRows = r.kvSlotBlocks(kvGroupWin) * kvBlock
	}
	switch {
	case i8:
		d.Precision = "i8"
	case half && single:
		d.Precision = "f16 and f32"
	case half:
		d.Precision = "f16"
	default:
		d.Precision = "f32"
	}
	return d
}

// kvState is cudaResident's KV cache: each layer's K/V pools and scale pools, their precision, the resident slots over the paged
// pools with their block tables and capacity rule, and each slot's demotion, validity and use.
type kvState struct {
	kv8Store Pipeline // kv8_store: the int8 cache's quantizing store (kv8.go); bound only on an int8 cache
	kc, vc   []Buffer // each layer's K/V pool (kvpool.go); a KV-shared layer holds its source's
	ksc, vsc []Buffer // an int8 layer's K and V scale pools, one f32 per (pool row, KV head), laid out like kc/vc; empty otherwise
	// The resident KV slots over the paged pools (kvpool.go). kvSlotsReq is the model's
	// request (decoder.Model.ResidentKVSlotsRequest; 1 for a recurrent family and under expert streaming), kvTabs each slot's block
	// tables (kvTabDev their device copy), kvSlot the bound index, and kvTabSlot the slot whose tables the KV kernels read: the bound
	// one, or a batched decode step row's while its attention runs.
	kvSlotsReq int
	kvF16      bool // the K/V caches hold f16 (decoder.Model.KVCacheF16: a cleared family under -kv auto, or -kv f16); the attention and store pipelines are the _kv16 twins
	kvI8       bool // the K/V caches hold int8 with per-(position, head) scales (decoder.Model.KVDeliveredFor("cuda") == "i8"): the _kv8 twins, and kv8_store after every rope/store launch
	kvSlotsN   int  // what checkKVFits granted (>= 1)
	kvSlot     int
	kvTabSlot  int
	kvPools    [kvGroups]kvmgr.BlockPool
	kvTabs     []kvSlotTabs
	kvTabDev   Buffer
	kvTabStage *gpu.HostBuffer[uint8] // pinned staging for kvFlushTabs' copies, kvTabRing tables
	kvTabEv    []gpu.Event            // each staging entry's last copy
	kvTabNext  int
	// The pool's capacity rule (kvpool.go, KV4a-3): every slot is guaranteed kvShareBlocks blocks of the full group, the context the
	// plan chose for one slot (kvShareCtx); kvRaise lets one conversation's cap (ctxCap) grow to the pool, up to modelCtx. kvSlotBusy marks
	// the slots a running generation holds (decoder.ResidentKVSubsystem), kvSlotUse each slot's last write, kvEvicted the slots whose
	// blocks were released to make room.
	kvShareCtx, kvShareBlocks  int
	kvRaise                    bool
	modelCtx                   int
	kvSlotBusy, kvEvicted      []bool
	kvSlotNoEvict, kvSlotEphem []bool
	// kvDemoted holds, per slot, the rows kvEvictIdle kept in host memory for a released slot (kvdemote.go), charged to kvHost, nil when
	// demotion is off. kvValid is, per slot, the end of its sequence's written rows: its table can name blocks past that, from a longer
	// sequence before.
	kvDemoted   []*cudaKVSnapshot
	kvHost      resident.KVHostBudget
	kvValid     []int
	kvFloor     []int         // per slot, the shortest prefix it answers for: a wrapped upload holds no sliding-layer rows below its base, so a shorter prefix's window has none (0: any)
	kvCopySrc   int           // the slot a copy is reading, out of a reclaim's reach and its host copy not droppable; -1 when none
	kvUpload    *kvUploadPass // the upload in progress, nil when none
	kvStopped   []bool        // a borrower whose blocks past its share were taken back (kvReclaim): its next write fails
	kvStepAbort bool          // a reclaim happened while a batched step mapped its rows: the step must not launch
	kvSlotUse   []uint64
	kvUseTick   uint64
}
