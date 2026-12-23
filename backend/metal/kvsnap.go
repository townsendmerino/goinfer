//go:build darwin

package metal

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"sync/atomic"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	dres "github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/residency"
)

var _ dres.KVSnapshotSpiller = (*metalResident)(nil)

const metalSnapWireVersion uint32 = 1

type metalSnapWireHeader struct {
	Version   uint32
	Rows      int32
	WinLo     int32
	WinSpan   int32
	CtxCap    int32
	NumLayers uint32
	ElemBytes uint32
	Flags     uint32 // bit 0: kvI8, bit 1: hasMLA, bit 2: hasRec
	DataBytes int64
}

type metalKVSnapshot struct {
	r         *resident
	rows      int
	winLo     int // first row held by windowed layers (0 when none)
	winSpan   int // sliding-window span (0 when no windowed group)
	ctxCap    int
	numLayers int
	elemBytes int
	kvI8      bool
	hasMLA    bool
	hasRec    bool
	data      atomic.Pointer[[]byte]
}

func (s *metalKVSnapshot) Rows() int { return s.rows }

func (s *metalKVSnapshot) Bytes() int64 {
	p := s.data.Load()
	if p == nil {
		return 0
	}
	return int64(len(*p))
}

func (s *metalKVSnapshot) Serves(end int) bool {
	if s.data.Load() == nil || end <= 0 || end > s.rows || end%kvmgr.BlockRows != 0 {
		return false
	}
	if s.hasRec && end != s.rows {
		return false
	}
	if !s.matches(s.r) {
		return false
	}
	return s.winSpan == 0 || end-(s.winSpan-1) >= s.winLo
}

func (s *metalKVSnapshot) Release() {
	s.data.Store(nil)
}

func (s *metalKVSnapshot) matches(r *resident) bool {
	return r != nil &&
		s.ctxCap == r.ctxCap &&
		s.numLayers == len(r.layers) &&
		s.elemBytes == r.kvElemBytes() &&
		s.kvI8 == r.kvI8 &&
		s.hasMLA == (r.mla != nil) &&
		s.hasRec == r.kvSnapRecurrentOK() &&
		s.winSpan == r.kvSnapWinSpan()
}

func (r *resident) kvSnapRecurrentOK() bool {
	return (r.dnet != nil || r.mamba != nil || r.sconv != nil || r.ink != nil) && r.q4 == nil
}

func (r *resident) recurrentSlotBufs(slot int) []Buffer {
	var bufs []Buffer
	for i := range r.layers {
		L := &r.layers[i]
		switch {
		case L.delta != nil:
			if slot >= 0 && slot < len(L.delta.slotWin) {
				bufs = append(bufs, L.delta.slotWin[slot], L.delta.slotState[slot])
			} else {
				bufs = append(bufs, L.delta.win, L.delta.state)
			}
		case L.sconv != nil:
			if slot >= 0 && slot < len(L.sconv.slotWin) {
				bufs = append(bufs, L.sconv.slotWin[slot])
			} else {
				bufs = append(bufs, L.sconv.win)
			}
		case L.mamba != nil:
			if slot >= 0 && slot < len(L.mamba.slotWin) {
				bufs = append(bufs, L.mamba.slotWin[slot], L.mamba.slotSSM[slot])
			} else {
				bufs = append(bufs, L.mamba.win, L.mamba.ssm)
			}
		case L.ink != nil:
			if slot >= 0 && slot < len(L.ink.slotWin) {
				bufs = append(bufs, L.ink.slotWin[slot])
			} else {
				bufs = append(bufs, L.ink.win)
			}
		}
	}
	return bufs
}

func (r *resident) kvSnapWinGroup() *kvGroup {
	for _, g := range r.kvGs {
		if g.win > 0 {
			return g
		}
	}
	return nil
}

func (r *resident) kvSnapWinSpan() int {
	if wg := r.kvSnapWinGroup(); wg != nil {
		return wg.win
	}
	return 0
}

func kvSnapWindowLo(end, win int) int {
	if win <= 0 {
		return 0
	}
	lo := end - (win - 1) - kvWindowKeep
	if lo <= 0 {
		return 0
	}
	return (lo / kvmgr.BlockRows) * kvmgr.BlockRows
}

func (r *resident) kvSnapDeclineReason() string {
	switch {
	case len(r.kvRefs) == 0 || len(r.kvSlotSt) == 0:
		if !r.kvSnapRecurrentOK() {
			return "no paged KV pool"
		}
		return ""
	case r.recurrentModel() && !r.kvSnapRecurrentOK():
		return "recurrent state is not part of a Metal KV snapshot"
	default:
		return ""
	}
}

func (r *resident) kvSnapExactBytes(end, winLo int) int64 {
	endBlk := end / kvmgr.BlockRows
	winLoBlk := winLo / kvmgr.BlockRows
	var total int64
	for l := range r.layers {
		L := &r.layers[l]
		if L.kvShared || r.kvSlotBytes[l] == 0 {
			continue
		}
		loBlk := 0
		if r.kvGroupOf(l).win > 0 {
			loBlk = winLoBlk
		}
		nBlk := int64(endBlk - loBlk)
		if nBlk <= 0 {
			continue
		}
		planes := int64(2) // K + V
		if L.mla != nil {
			planes = 1 // MLA stores latent rows in kc (vc aliases kc)
		}
		total += nBlk * int64(r.kvNullBytes[l]) * planes
		if r.kvI8 && L.geom != nil {
			total += nBlk * int64(kvmgr.BlockRows*L.geom.nKV*4) * 2 // KS + VS
		}
	}
	if r.kvSnapRecurrentOK() {
		for _, b := range r.recurrentSlotBufs(0) {
			total += int64(b.Len()) * 4
		}
	}
	return total
}

// KVSnapshotBytes implements resident.KVSubsystem.
func (a *metalResident) KVSnapshotBytes(end int) int64 {
	r := a.r
	if end <= 0 || end%kvmgr.BlockRows != 0 || end > r.ctxCap || r.kvSnapDeclineReason() != "" {
		return 0
	}
	return r.kvSnapExactBytes(end, kvSnapWindowLo(end, r.kvSnapWinSpan()))
}

// KVSnapshotRollback implements resident.KVSubsystem.
func (a *metalResident) KVSnapshotRollback() int {
	if a.r.kvSnapWinSpan() > 0 {
		return kvWindowKeep
	}
	return 0
}

// KVSnapshotRecurrent implements resident.KVSubsystem.
func (a *metalResident) KVSnapshotRecurrent() bool { return a.r.kvSnapRecurrentOK() }

// SnapshotKV implements resident.KVSubsystem: copies rows [0, end) (and [winLo, end) for windowed
// layers) of slot from Metal's shared KV pool into a self-contained host byte buffer.
func (a *metalResident) SnapshotKV(slot, end int) (dres.KVSnapshot, error) {
	r := a.r
	n := r.kvSlotCount()
	switch {
	case slot < 0 || slot >= n:
		return nil, fmt.Errorf("metal: SnapshotKV slot %d of %d", slot, n)
	case end <= 0 || end%kvmgr.BlockRows != 0:
		return nil, fmt.Errorf("metal: SnapshotKV end %d is not a positive multiple of %d", end, kvmgr.BlockRows)
	case end > r.ctxCap:
		return nil, &residency.KVCopyDecline{Reason: fmt.Sprintf("rows up to %d are past the %d-position cache", end, r.ctxCap)}
	}
	if reason := r.kvSnapDeclineReason(); reason != "" {
		return nil, &residency.KVCopyDecline{Reason: reason}
	}
	if slot == r.kvSlot {
		if err := r.flushFold(); err != nil {
			return nil, err
		}
	}
	r.stopExec()
	r.kvReap(true)
	hasKV := len(r.kvRefs) > 0 && len(r.kvSlotSt) > 0
	if hasKV {
		if st := &r.kvSlotSt[slot]; st.released || st.stopped || st.valid < end {
			return nil, &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d holds %d valid rows, need %d", slot, st.valid, end)}
		}
	}

	winSpan := r.kvSnapWinSpan()
	winLo := 0
	if hasKV {
		if wg := r.kvSnapWinGroup(); wg != nil {
			winLo = max(wg.kvBase[slot], kvSnapWindowLo(end, wg.win))
			if winLo > end {
				winLo = end
			}
		}
	}

	endBlk := end / kvmgr.BlockRows
	if hasKV {
		for _, g := range r.kvGs {
			loBlk := 0
			if g.win > 0 {
				loBlk = winLo / kvmgr.BlockRows
			}
			for b := loBlk; b < endBlk; b++ {
				if *g.kvRow(slot, b) == 0 {
					return nil, &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d holds no block for rows from %d", slot, b*kvmgr.BlockRows)}
				}
			}
		}
	}

	total := r.kvSnapExactBytes(end, winLo)
	data := make([]byte, total)
	off := 0
	for l := range r.layers {
		L := &r.layers[l]
		if L.kvShared || r.kvSlotBytes[l] == 0 {
			continue
		}
		g := r.kvGroupOf(l)
		loBlk := 0
		if g.win > 0 {
			loBlk = winLo / kvmgr.BlockRows
		}
		blockBytes := r.kvNullBytes[l]
		for b := loBlk; b < endBlk; b++ {
			id := int(*g.kvRow(slot, b))
			if err := gpu.Download(r.kc[l].At(id*blockBytes), data[off:off+blockBytes]); err != nil {
				return nil, err
			}
			off += blockBytes
			if L.mla == nil {
				if err := gpu.Download(r.vc[l].At(id*blockBytes), data[off:off+blockBytes]); err != nil {
					return nil, err
				}
				off += blockBytes
			}
		}
		if r.kvI8 && L.geom != nil {
			sb := kvmgr.BlockRows * L.geom.nKV * 4
			for b := loBlk; b < endBlk; b++ {
				id := int(*g.kvRow(slot, b))
				if err := gpu.Download(r.ks[l].At(id*sb), data[off:off+sb]); err != nil {
					return nil, err
				}
				off += sb
				if err := gpu.Download(r.vs[l].At(id*sb), data[off:off+sb]); err != nil {
					return nil, err
				}
				off += sb
			}
		}
	}
	if r.kvSnapRecurrentOK() {
		for _, b := range r.recurrentSlotBufs(slot) {
			nb := b.Len() * 4
			if err := gpu.Download(b, data[off:off+nb]); err != nil {
				return nil, err
			}
			off += nb
		}
	}
	s := &metalKVSnapshot{
		r:         r,
		rows:      end,
		winLo:     winLo,
		winSpan:   winSpan,
		ctxCap:    r.ctxCap,
		numLayers: len(r.layers),
		elemBytes: r.kvElemBytes(),
		kvI8:      r.kvI8,
		hasMLA:    r.mla != nil,
		hasRec:    r.kvSnapRecurrentOK(),
	}
	s.data.Store(&data)
	return s, nil
}

// RestoreKV implements resident.KVSubsystem: restores the first end rows of snap into slot.
func (a *metalResident) RestoreKV(snap dres.KVSnapshot, slot, end int) error {
	r := a.r
	s, ok := snap.(*metalKVSnapshot)
	if !ok {
		return errors.New("metal: unexpected KVSnapshot implementation")
	}
	n := r.kvSlotCount()
	switch {
	case slot < 0 || slot >= n:
		return fmt.Errorf("metal: RestoreKV slot %d of %d", slot, n)
	case end <= 0 || end%kvmgr.BlockRows != 0:
		return fmt.Errorf("metal: RestoreKV end %d is not a positive multiple of %d", end, kvmgr.BlockRows)
	case end > r.ctxCap:
		return &residency.KVCopyDecline{Reason: fmt.Sprintf("rows up to %d are past the %d-position cache", end, r.ctxCap)}
	case !s.Serves(end):
		return &residency.KVCopyDecline{Reason: "snapshot does not serve requested range or resident geometry"}
	}
	if reason := r.kvSnapDeclineReason(); reason != "" {
		return &residency.KVCopyDecline{Reason: reason}
	}
	dataPtr := s.data.Load()
	if dataPtr == nil {
		return &residency.KVCopyDecline{Reason: "snapshot was released"}
	}
	data := *dataPtr

	if slot == r.kvSlot {
		r.dropFold()
	}
	r.stopExec()
	r.kvReap(true)

	hasKV := len(r.kvRefs) > 0 && len(r.kvSlotSt) > 0
	off := 0
	if hasKV {
		endBlk := end / kvmgr.BlockRows
		snapEndBlk := s.rows / kvmgr.BlockRows

		type groupPlan struct {
			g      *kvGroup
			loBlk  int
			newIDs []uint32
			reused []bool
		}
		plans := make([]groupPlan, len(r.kvGs))
		rollback := func(upTo int) {
			for i := 0; i <= upTo; i++ {
				p := plans[i]
				for j, id := range p.newIDs {
					if id != 0 && !p.reused[j] {
						p.g.kvUnref(id)
					}
				}
			}
		}

		// Acquire private blocks for every group before mutating any table.
		for gi, g := range r.kvGs {
			loBlk := 0
			if g.win > 0 {
				loBlk = max(s.winLo, kvSnapWindowLo(end, g.win)) / kvmgr.BlockRows
			}
			nBlk := endBlk - loBlk
			p := groupPlan{
				g:      g,
				loBlk:  loBlk,
				newIDs: make([]uint32, nBlk),
				reused: make([]bool, nBlk),
			}
			plans[gi] = p
			for j := range nBlk {
				b := loBlk + j
				if cur := *g.kvRow(slot, b); cur != 0 && g.kvRefs[cur] == 1 {
					p.newIDs[j] = cur
					p.reused[j] = true
					continue
				}
				id, err := r.kvTake(g, slot, b, false)
				if err != nil {
					rollback(gi)
					return err
				}
				p.newIDs[j] = id
			}
		}

		planOf := make(map[*kvGroup]*groupPlan, len(plans))
		for i := range plans {
			p := &plans[i]
			planOf[p.g] = p
			for b := 0; b < p.loBlk && b < p.g.kvTabBlocks; b++ {
				e := p.g.kvRow(slot, b)
				p.g.kvUnref(*e)
				*e = 0
			}
			for j, id := range p.newIDs {
				b := p.loBlk + j
				e := p.g.kvRow(slot, b)
				if !p.reused[j] {
					p.g.kvUnref(*e)
					*e = id
				}
			}
			if p.g.win > 0 {
				p.g.kvBase[slot] = p.loBlk * kvmgr.BlockRows
			}
		}
		r.kvTrim(slot, end)

		for l := range r.layers {
			L := &r.layers[l]
			if L.kvShared || r.kvSlotBytes[l] == 0 {
				continue
			}
			g := r.kvGroupOf(l)
			p := planOf[g]
			snapLoBlk := 0
			if g.win > 0 {
				snapLoBlk = s.winLo / kvmgr.BlockRows
			}
			skipHead := p.loBlk - snapLoBlk
			skipTail := snapEndBlk - endBlk

			planes := 2
			if L.mla != nil {
				planes = 1
			}
			blockBytes := r.kvNullBytes[l]
			off += skipHead * blockBytes * planes
			for _, id := range p.newIDs {
				if err := gpu.Upload(r.kc[l].At(int(id)*blockBytes), data[off:off+blockBytes]); err != nil {
					return err
				}
				off += blockBytes
				if L.mla == nil {
					if err := gpu.Upload(r.vc[l].At(int(id)*blockBytes), data[off:off+blockBytes]); err != nil {
						return err
					}
					off += blockBytes
				}
			}
			off += skipTail * blockBytes * planes
			if r.kvI8 && L.geom != nil {
				sb := kvmgr.BlockRows * L.geom.nKV * 4
				off += skipHead * sb * 2
				for _, id := range p.newIDs {
					if err := gpu.Upload(r.ks[l].At(int(id)*sb), data[off:off+sb]); err != nil {
						return err
					}
					off += sb
					if err := gpu.Upload(r.vs[l].At(int(id)*sb), data[off:off+sb]); err != nil {
						return err
					}
					off += sb
				}
				off += skipTail * sb * 2
			}
		}

		st := &r.kvSlotSt[slot]
		st.released, st.stopped = false, false
		st.valid = end
		r.kvUseTick++
		st.use = r.kvUseTick
	}
	if r.kvSnapRecurrentOK() {
		for _, b := range r.recurrentSlotBufs(slot) {
			nb := b.Len() * 4
			if err := gpu.Upload(b, data[off:off+nb]); err != nil {
				return err
			}
			off += nb
		}
	}
	return nil
}

// MarshalKVSnapshot implements resident.KVSnapshotSpiller for local SSD spillover.
func (a *metalResident) MarshalKVSnapshot(h dres.KVSnapshot, w io.Writer) error {
	s, ok := h.(*metalKVSnapshot)
	if !ok {
		return errors.New("metal: unexpected KVSnapshot implementation")
	}
	dataPtr := s.data.Load()
	if dataPtr == nil {
		return errors.New("metal: cannot marshal released KVSnapshot")
	}
	data := *dataPtr
	var flags uint32
	if s.kvI8 {
		flags |= 1
	}
	if s.hasMLA {
		flags |= 2
	}
	if s.hasRec {
		flags |= 4
	}
	hdr := metalSnapWireHeader{
		Version:   metalSnapWireVersion,
		Rows:      int32(s.rows),
		WinLo:     int32(s.winLo),
		WinSpan:   int32(s.winSpan),
		CtxCap:    int32(s.ctxCap),
		NumLayers: uint32(s.numLayers),
		ElemBytes: uint32(s.elemBytes),
		Flags:     flags,
		DataBytes: int64(len(data)),
	}
	if err := binary.Write(w, binary.LittleEndian, hdr); err != nil {
		return err
	}
	_, err := w.Write(data)
	return err
}

// UnmarshalKVSnapshot implements resident.KVSnapshotSpiller, reconstructing a metalKVSnapshot from
// a spilled disk stream and verifying that its geometry matches a.r.
func (a *metalResident) UnmarshalKVSnapshot(rd io.Reader) (dres.KVSnapshot, error) {
	var hdr metalSnapWireHeader
	if err := binary.Read(rd, binary.LittleEndian, &hdr); err != nil {
		return nil, err
	}
	if hdr.Version != metalSnapWireVersion {
		return nil, fmt.Errorf("metal: unsupported KVSnapshot wire version %d", hdr.Version)
	}
	r := a.r
	kvI8 := hdr.Flags&1 != 0
	hasMLA := hdr.Flags&2 != 0
	hasRec := hdr.Flags&4 != 0
	if int(hdr.CtxCap) != r.ctxCap ||
		int(hdr.NumLayers) != len(r.layers) ||
		int(hdr.ElemBytes) != r.kvElemBytes() ||
		kvI8 != r.kvI8 ||
		hasMLA != (r.mla != nil) ||
		hasRec != r.kvSnapRecurrentOK() ||
		int(hdr.WinSpan) != r.kvSnapWinSpan() {
		return nil, errors.New("metal: spilled KVSnapshot geometry does not match resident")
	}
	if hdr.Rows <= 0 || hdr.Rows%kvmgr.BlockRows != 0 || hdr.WinLo < 0 || hdr.WinLo > hdr.Rows || hdr.WinLo%kvmgr.BlockRows != 0 {
		return nil, errors.New("metal: spilled KVSnapshot row range is invalid")
	}
	wantBytes := r.kvSnapExactBytes(int(hdr.Rows), int(hdr.WinLo))
	if wantBytes <= 0 || hdr.DataBytes != wantBytes {
		return nil, fmt.Errorf("metal: spilled KVSnapshot size %d does not match expected %d", hdr.DataBytes, wantBytes)
	}
	data := make([]byte, hdr.DataBytes)
	if _, err := io.ReadFull(rd, data); err != nil {
		return nil, err
	}
	s := &metalKVSnapshot{
		r:         r,
		rows:      int(hdr.Rows),
		winLo:     int(hdr.WinLo),
		winSpan:   int(hdr.WinSpan),
		ctxCap:    int(hdr.CtxCap),
		numLayers: int(hdr.NumLayers),
		elemBytes: int(hdr.ElemBytes),
		kvI8:      kvI8,
		hasMLA:    hasMLA,
		hasRec:    hasRec,
	}
	s.data.Store(&data)
	return s, nil
}
