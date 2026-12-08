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
	CtxCap    int32
	NumLayers uint32
	ElemBytes uint32
	Flags     uint32 // bit 0: kvI8
	DataBytes int64
}

type metalKVSnapshot struct {
	r         *resident
	rows      int
	ctxCap    int
	numLayers int
	elemBytes int
	kvI8      bool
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
	return s.matches(s.r)
}

func (s *metalKVSnapshot) Release() {
	s.data.Store(nil)
}

func (s *metalKVSnapshot) matches(r *resident) bool {
	return r != nil &&
		s.ctxCap == r.ctxCap &&
		s.numLayers == len(r.layers) &&
		s.elemBytes == r.kvElemBytes() &&
		s.kvI8 == r.kvI8
}

func (r *resident) kvSnapDeclineReason() string {
	switch {
	case len(r.kvRefs) == 0 || len(r.kvSlotSt) == 0:
		return "no paged KV pool"
	case r.recurrentModel():
		return "recurrent state is not part of a Metal KV snapshot"
	case r.mla != nil:
		return "MLA latent rows are not snapshotted on Metal"
	case r.kvWin != nil || r.kvGroup.win > 0:
		return "sliding-window KV layers are not snapshotted on Metal"
	default:
		return ""
	}
}

func (r *resident) kvSnapBlockBytes() int64 {
	var perBlock int64
	for l := range r.layers {
		L := &r.layers[l]
		if L.kvShared || r.kvSlotBytes[l] == 0 {
			continue
		}
		perBlock += int64(r.kvNullBytes[l]) * 2 // K + V
		if r.kvI8 && L.geom != nil {
			perBlock += int64(kvmgr.BlockRows*L.geom.nKV*4) * 2 // KS + VS
		}
	}
	return perBlock
}

// KVSnapshotBytes implements resident.KVSubsystem.
func (a *metalResident) KVSnapshotBytes(end int) int64 {
	r := a.r
	if end <= 0 || end%kvmgr.BlockRows != 0 || end > r.ctxCap || r.kvSnapDeclineReason() != "" {
		return 0
	}
	return int64(end/kvmgr.BlockRows) * r.kvSnapBlockBytes()
}

// KVSnapshotRollback implements resident.KVSubsystem.
func (a *metalResident) KVSnapshotRollback() int { return 0 }

// KVSnapshotRecurrent implements resident.KVSubsystem.
func (a *metalResident) KVSnapshotRecurrent() bool { return false }

// SnapshotKV implements resident.KVSubsystem: copies rows [0, end) of slot from Metal's shared KV
// pool into a self-contained host byte buffer.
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
	r.stopExec()
	r.kvReap(true)
	if st := &r.kvSlotSt[slot]; st.released || st.stopped || st.valid < end {
		return nil, &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d holds %d valid rows, need %d", slot, st.valid, end)}
	}
	g := &r.kvGroup
	blocks := end / kvmgr.BlockRows
	for b := range blocks {
		if *g.kvRow(slot, b) == 0 {
			return nil, &residency.KVCopyDecline{Reason: fmt.Sprintf("slot %d holds no block for rows from %d", slot, b*kvmgr.BlockRows)}
		}
	}
	total := int64(blocks) * r.kvSnapBlockBytes()
	data := make([]byte, total)
	off := 0
	for l := range r.layers {
		L := &r.layers[l]
		if L.kvShared || r.kvSlotBytes[l] == 0 {
			continue
		}
		blockBytes := r.kvNullBytes[l]
		for b := range blocks {
			id := int(*g.kvRow(slot, b))
			if err := gpu.Download(r.kc[l].At(id*blockBytes), data[off:off+blockBytes]); err != nil {
				return nil, err
			}
			off += blockBytes
			if err := gpu.Download(r.vc[l].At(id*blockBytes), data[off:off+blockBytes]); err != nil {
				return nil, err
			}
			off += blockBytes
		}
		if r.kvI8 && L.geom != nil {
			sb := kvmgr.BlockRows * L.geom.nKV * 4
			for b := range blocks {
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
	s := &metalKVSnapshot{
		r:         r,
		rows:      end,
		ctxCap:    r.ctxCap,
		numLayers: len(r.layers),
		elemBytes: r.kvElemBytes(),
		kvI8:      r.kvI8,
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

	r.stopExec()
	r.kvReap(true)

	g := &r.kvGroup
	blocks := end / kvmgr.BlockRows
	snapBlocks := s.rows / kvmgr.BlockRows

	// Acquire private blocks for [0, blocks) before mutating slot's table so a pool-full error leaves slot intact.
	newIDs := make([]uint32, blocks)
	reused := make([]bool, blocks)
	for b := range blocks {
		if cur := *g.kvRow(slot, b); cur != 0 && g.kvRefs[cur] == 1 {
			newIDs[b] = cur
			reused[b] = true
			continue
		}
		id, err := r.kvTake(g, slot, b, false)
		if err != nil {
			for j := range b {
				if !reused[j] {
					g.kvUnref(newIDs[j])
				}
			}
			return err
		}
		newIDs[b] = id
	}
	for b := range blocks {
		e := g.kvRow(slot, b)
		if !reused[b] {
			g.kvUnref(*e)
			*e = newIDs[b]
		}
	}
	r.kvTrim(slot, end)

	off := 0
	for l := range r.layers {
		L := &r.layers[l]
		if L.kvShared || r.kvSlotBytes[l] == 0 {
			continue
		}
		blockBytes := r.kvNullBytes[l]
		for b := range blocks {
			id := int(newIDs[b])
			if err := gpu.Upload(r.kc[l].At(id*blockBytes), data[off:off+blockBytes]); err != nil {
				return err
			}
			off += blockBytes
			if err := gpu.Upload(r.vc[l].At(id*blockBytes), data[off:off+blockBytes]); err != nil {
				return err
			}
			off += blockBytes
		}
		off += (snapBlocks - blocks) * blockBytes * 2
		if r.kvI8 && L.geom != nil {
			sb := kvmgr.BlockRows * L.geom.nKV * 4
			for b := range blocks {
				id := int(newIDs[b])
				if err := gpu.Upload(r.ks[l].At(id*sb), data[off:off+sb]); err != nil {
					return err
				}
				off += sb
				if err := gpu.Upload(r.vs[l].At(id*sb), data[off:off+sb]); err != nil {
					return err
				}
				off += sb
			}
			off += (snapBlocks - blocks) * sb * 2
		}
	}

	st := &r.kvSlotSt[slot]
	st.released, st.stopped = false, false
	st.valid = end
	r.kvUseTick++
	st.use = r.kvUseTick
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
	hdr := metalSnapWireHeader{
		Version:   metalSnapWireVersion,
		Rows:      int32(s.rows),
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
	if int(hdr.CtxCap) != r.ctxCap || int(hdr.NumLayers) != len(r.layers) || int(hdr.ElemBytes) != r.kvElemBytes() || kvI8 != r.kvI8 {
		return nil, errors.New("metal: spilled KVSnapshot geometry does not match resident")
	}
	wantBytes := a.KVSnapshotBytes(int(hdr.Rows))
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
		ctxCap:    int(hdr.CtxCap),
		numLayers: int(hdr.NumLayers),
		elemBytes: int(hdr.ElemBytes),
		kvI8:      kvI8,
	}
	s.data.Store(&data)
	return s, nil
}
