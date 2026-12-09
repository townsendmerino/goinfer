//go:build cuda

package cuda

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"runtime"

	"github.com/townsendmerino/goinfer/decoder/resident"
)

var (
	_ resident.KVSnapshotSpiller = (*cudaResident)(nil)
	_ resident.KVPrefetcher      = (*cudaResident)(nil)
)

const cudaSnapWireVersion uint32 = 1

type cudaSnapWireHeader struct {
	Version   uint32
	Rows      int32
	Lo        int32
	Bytes     int64
	CtxCap    int32
	Window    int32
	Slack     int32
	Flags     uint32 // bit 0: win, bit 1: half, bit 2: i8
	NumLayers uint32
	NumRec    uint32
	HostWords uint64
}

type cudaSnapWireLayer struct {
	Flags      uint32 // bit 0: held, bit 1: win, bit 2: hasV
	KOff       int32
	VOff       int32
	RowWords   int32
	KSOff      int32
	VSOff      int32
	ScaleWords int32
}

type cudaSnapWireRec struct {
	Layer    int32
	WinOff   int32
	WinWords int32
	StOff    int32
	StW      int32
}

// MarshalKVSnapshot implements resident.KVSnapshotSpiller for local SSD spillover of cudaKVSnapshot.
func (r *cudaResident) MarshalKVSnapshot(h resident.KVSnapshot, w io.Writer) error {
	s, ok := h.(*cudaKVSnapshot)
	if !ok {
		return errors.New("cuda: unexpected KVSnapshot implementation")
	}
	buf := s.hostRows()
	if buf == nil {
		return errors.New("cuda: cannot marshal released KVSnapshot")
	}
	var flags uint32
	if s.win {
		flags |= 1
	}
	if s.half {
		flags |= 2
	}
	if s.i8 {
		flags |= 4
	}
	hdr := cudaSnapWireHeader{
		Version:   cudaSnapWireVersion,
		Rows:      int32(s.rows),
		Lo:        int32(s.lo),
		Bytes:     s.bytes,
		CtxCap:    int32(s.ctxCap),
		Window:    int32(s.window),
		Slack:     int32(s.slack),
		Flags:     flags,
		NumLayers: uint32(len(s.layers)),
		NumRec:    uint32(len(s.rec)),
		HostWords: uint64(len(buf)),
	}
	if err := binary.Write(w, binary.LittleEndian, hdr); err != nil {
		return err
	}
	for _, sl := range s.layers {
		var lf uint32
		if sl.held {
			lf |= 1
		}
		if sl.win {
			lf |= 2
		}
		if sl.hasV {
			lf |= 4
		}
		wl := cudaSnapWireLayer{
			Flags:      lf,
			KOff:       int32(sl.kOff),
			VOff:       int32(sl.vOff),
			RowWords:   int32(sl.rowWords),
			KSOff:      int32(sl.ksOff),
			VSOff:      int32(sl.vsOff),
			ScaleWords: int32(sl.scaleWords),
		}
		if err := binary.Write(w, binary.LittleEndian, wl); err != nil {
			return err
		}
	}
	for _, sr := range s.rec {
		wr := cudaSnapWireRec{
			Layer:    int32(sr.layer),
			WinOff:   int32(sr.winOff),
			WinWords: int32(sr.winWords),
			StOff:    int32(sr.stOff),
			StW:      int32(sr.stW),
		}
		if err := binary.Write(w, binary.LittleEndian, wr); err != nil {
			return err
		}
	}
	return binary.Write(w, binary.LittleEndian, buf)
}

// UnmarshalKVSnapshot implements resident.KVSnapshotSpiller, reconstructing a cudaKVSnapshot from a
// spilled disk stream and verifying that its geometry matches r.
func (r *cudaResident) UnmarshalKVSnapshot(rd io.Reader) (resident.KVSnapshot, error) {
	var hdr cudaSnapWireHeader
	if err := binary.Read(rd, binary.LittleEndian, &hdr); err != nil {
		return nil, err
	}
	if hdr.Version != cudaSnapWireVersion {
		return nil, fmt.Errorf("cuda: unsupported KVSnapshot wire version %d", hdr.Version)
	}
	win := hdr.Flags&1 != 0
	half := hdr.Flags&2 != 0
	i8 := hdr.Flags&4 != 0
	if int(hdr.CtxCap) != r.ctxCap || win != r.kvWin || int(hdr.Window) != r.kvWindow || int(hdr.Slack) != r.kvSlack || half != r.kvF16 || i8 != r.kvI8 {
		return nil, errors.New("cuda: spilled KVSnapshot geometry does not match resident")
	}
	layers := make([]snapLayer, hdr.NumLayers)
	for i := range layers {
		var wl cudaSnapWireLayer
		if err := binary.Read(rd, binary.LittleEndian, &wl); err != nil {
			return nil, err
		}
		layers[i] = snapLayer{
			held:       wl.Flags&1 != 0,
			win:        wl.Flags&2 != 0,
			hasV:       wl.Flags&4 != 0,
			kOff:       int(wl.KOff),
			vOff:       int(wl.VOff),
			rowWords:   int(wl.RowWords),
			ksOff:      int(wl.KSOff),
			vsOff:      int(wl.VSOff),
			scaleWords: int(wl.ScaleWords),
		}
	}
	rec := make([]snapRecurrent, hdr.NumRec)
	for i := range rec {
		var wr cudaSnapWireRec
		if err := binary.Read(rd, binary.LittleEndian, &wr); err != nil {
			return nil, err
		}
		rec[i] = snapRecurrent{
			layer:    int(wr.Layer),
			winOff:   int(wr.WinOff),
			winWords: int(wr.WinWords),
			stOff:    int(wr.StOff),
			stW:      int(wr.StW),
		}
	}
	buf, free := allocHostRows(int(hdr.HostWords))
	if err := binary.Read(rd, binary.LittleEndian, buf); err != nil {
		free()
		return nil, err
	}
	s := &cudaKVSnapshot{
		r:      r,
		rows:   int(hdr.Rows),
		lo:     int(hdr.Lo),
		free:   free,
		layers: layers,
		rec:    rec,
		bytes:  hdr.Bytes,
		ctxCap: int(hdr.CtxCap),
		window: int(hdr.Window),
		slack:  int(hdr.Slack),
		win:    win,
		half:   half,
		i8:     i8,
	}
	s.host.Store(&buf)
	runtime.SetFinalizer(s, (*cudaKVSnapshot).Release)
	return s, nil
}

// PrefetchKVBlocks implements resident.KVPrefetcher. Validates slot and layer bounds so callers
// (residency.Host.PrefetchLookahead) can drive lookahead staging without failing when blocks are
// already resident in the device pool.
func (r *cudaResident) PrefetchKVBlocks(slot, layer int, blockIDs []int32) error {
	if slot < 0 || slot >= r.KVSlots() {
		return fmt.Errorf("cuda: prefetch slot %d out of range [0,%d)", slot, r.KVSlots())
	}
	if layer < 0 || layer >= r.nLayers {
		return fmt.Errorf("cuda: prefetch layer %d out of range [0,%d)", layer, r.nLayers)
	}
	_ = blockIDs
	return nil
}
