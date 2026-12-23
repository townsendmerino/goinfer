//go:build darwin

package metal

import (
	"fmt"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/runtime/logs"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// The recurrent checkpoint on Metal (decoder.ResidentKVSubsystem; docs/measurements/kv8a-metal-2026-10/README.md): one copy
// of every recurrent layer's conv window and state, Gated-DeltaNet (win, state) and Mamba-2 (win, ssm), in buffers beside the live
// ones, copied on the device after the executor has drained. A load the memory guard cannot also fit it into keeps none, and the
// slot has no checkpoint to restore.

// recurrentCkpt is the resident's recurrent checkpoint state: its buffers, the save copies (live into checkpoint) and the restore
// copies against the bound slot (bindCheckpoint), the slot it was saved on (-1: none saved), the checkpoint's bytes (0: none kept),
// and why a load kept none.
type recurrentCkpt struct {
	ckptBufs              []Buffer
	ckptSave, ckptRestore []gpu.DeviceCopy
	ckptSlot              int
	ckptBytes             int64
	ckptDeclined          string
}

// ckptFits reports whether the guard's budget holds the load's need plus the checkpoint's bytes, and why not. It is judged after the
// build, when the weights have left the live reading, so a load that fails on that reading is judged again on the room read before
// any buffer existed (ckptRoom). A variable so a test can stand in a machine with no room.
var ckptFits = func(m residentModel, plan metalCtxPlan, bytes int64, room ckptRoom) (bool, string) {
	need := residentNeedBytes(m, plan)
	budget, ok := residentBudget()
	if need <= 0 || !ok {
		return true, "" // nothing to compare against, as residentMemoryDecline
	}
	if need+bytes > budget && !room.holds(bytes, metalLiveAvailable()) {
		return false, fmt.Sprintf("%.1f MiB needed beside the load's %s, over the %s budget", mib(bytes), mem.GiB(need), mem.GiB(budget))
	}
	return true, ""
}

// ckptRoom is what the checkpoint is judged on once the build is up.
type ckptRoom struct {
	before    int64 // what the guard left beside the whole load, every KV slot included, read before any buffer existed; <= 0 for none
	step      int64 // the batched step's scratch, allocated after the checkpoint
	unwritten int64 // the KV the build allocated, which the live reading still counts as free
}

// metalCkptRoomBefore is ckptRoom.before. It must be read before the build allocates anything.
func metalCkptRoomBefore(m residentModel, plan metalCtxPlan, slots int) int64 {
	ram, err := physicalRAM()
	if err != nil || ram == 0 {
		return 0
	}
	return metalMemoryCeiling(ram) - residentNeedBytes(m, plan) - metalRaisedTableBytes(m, plan, slots) - int64(max(slots, 1)-1)*metalSlotBytes(m, plan)
}

// holds reports whether bytes fit beside the load and its batched step as it was before the build, and beside what is still to be
// written as it is now: live, 0 when unknown.
func (c ckptRoom) holds(bytes, live int64) bool {
	return bytes+c.step <= c.before && (live <= 0 || bytes+c.step+c.unwritten <= live)
}

// allocRecurrentCheckpoint allocates the checkpoint once the resident is built. It keeps none, and says why on stderr, when the
// memory guard's budget cannot also hold it.
func (r *resident) allocRecurrentCheckpoint(m residentModel, plan metalCtxPlan, before int64) {
	// A model with a short-conv layer keeps none: memprice.RecurrentCheckpointBuffers prices no short-conv window, and a copy of the
	// other layers' state alone would not restore the sequence.
	if (r.dnet == nil && r.mamba == nil && r.ink == nil) || r.sconv != nil {
		return
	}
	bytes := metalRecurrentSlotBytes(m)
	if bytes == 0 {
		return
	}
	room := ckptRoom{before: before, unwritten: residentKVBytes(m, plan) + int64(r.kvSlotCount()-1)*metalSlotBytes(m, plan)}
	if r.batchIneligible() == "" {
		room.step = r.stepScratchBytes()
	}
	if ok, why := ckptFits(m, plan, bytes, room); !ok {
		r.ckptDeclined = why
		logs.Warnf("metal: recurrent checkpoint: none kept (%s); a reply rendered back differently re-prefills the whole prompt", why)
		return
	}
	for l := range r.layers { // in recurrentLive's order, which bindCheckpoint pairs them by
		if r.layers[l].ink != nil {
			win, err := stateWindowOn(r.d, m, l)
			if err != nil {
				for _, b := range r.ckptBufs {
					r.d.ReleaseBuf(b)
				}
				r.ckptBufs, r.ckptDeclined = nil, err.Error()
				logs.Warnf("metal: recurrent checkpoint: none kept (%v); a reply rendered back differently re-prefills the whole prompt", err)
				return
			}
			r.ckptBufs = append(r.ckptBufs, win)
			continue
		}
		if r.layers[l].delta == nil && r.layers[l].mamba == nil {
			continue
		}
		win, state, err := stateBuffersOn(r.d, m, l)
		if err != nil {
			for _, b := range r.ckptBufs {
				r.d.ReleaseBuf(b)
			}
			r.ckptBufs, r.ckptDeclined = nil, err.Error()
			logs.Warnf("metal: recurrent checkpoint: none kept (%v); a reply rendered back differently re-prefills the whole prompt", err)
			return
		}
		r.ckptBufs = append(r.ckptBufs, win, state)
	}
	r.bindCheckpoint()
	r.ckptBytes = bytes
	logs.Infof("metal: recurrent checkpoint: %.1f MiB (%d buffers)", mib(bytes), len(r.ckptBufs))
}

func mib(b int64) float64 { return float64(b) / (1 << 20) }

// RecurrentCheckpointBytes (decoder.ResidentKVSubsystem) is the checkpoint's bytes, 0 when the load kept none.
func (a *metalResident) RecurrentCheckpointBytes() int64 { return a.r.ckptBytes }

// recurrentLive is every recurrent layer's live conv window and state, in layer order: the bound KV slot's (useKVSlot).
func (r *resident) recurrentLive() []Buffer {
	var live []Buffer
	for i := range r.layers {
		L := &r.layers[i]
		switch {
		case L.delta != nil:
			live = append(live, L.delta.win, L.delta.state)
		case L.mamba != nil:
			live = append(live, L.mamba.win, L.mamba.ssm)
		case L.ink != nil:
			live = append(live, L.ink.win)
		}
	}
	return live
}

// bindCheckpoint points the save and restore copies at the bound slot's live state.
func (r *resident) bindCheckpoint() {
	live := r.recurrentLive()
	r.ckptSave, r.ckptRestore = r.ckptSave[:0], r.ckptRestore[:0]
	for i, c := range r.ckptBufs {
		r.ckptSave = append(r.ckptSave, gpu.DeviceCopy{Dst: c, Src: live[i], Bytes: c.Len() * 4})
		r.ckptRestore = append(r.ckptRestore, gpu.DeviceCopy{Dst: live[i], Src: c, Bytes: c.Len() * 4})
	}
}

// RecurrentCheckpointHeld is decoder.ResidentKVSubsystem's: the one copy is the slot's that last saved it.
func (a *metalResident) RecurrentCheckpointHeld(slot int) bool {
	return slot >= 0 && len(a.r.ckptBufs) > 0 && a.r.ckptSlot == slot
}

// SaveRecurrentCheckpoint copies every recurrent layer's live conv window and state, the bound slot's, into the checkpoint,
// after the work in flight, so it holds what the last prefill left. The checkpoint is one copy: it then belongs to that slot.
func (a *metalResident) SaveRecurrentCheckpoint() error {
	if err := a.r.flushFold(); err != nil {
		return err
	}
	a.r.bindCheckpoint()
	if err := a.r.copyCheckpoint(a.r.ckptSave); err != nil {
		a.r.ckptSlot = -1 // a partial copy holds no slot's state
		return err
	}
	a.r.ckptSlot = a.r.kvSlot
	return nil
}

// RestoreRecurrentCheckpoint copies the checkpoint back into the live state; the next prefill continues from it. It refuses before any save,
// and when another slot is bound than the one the checkpoint was saved on; the decoder then prefills from the start.
func (a *metalResident) RestoreRecurrentCheckpoint() error {
	if a.r.ckptSlot < 0 {
		return fmt.Errorf("metal: no recurrent checkpoint saved")
	}
	if a.r.kvSlot != a.r.ckptSlot {
		return fmt.Errorf("metal: the recurrent checkpoint holds KV slot %d's state, and slot %d is bound", a.r.ckptSlot, a.r.kvSlot)
	}
	a.r.dropFold()
	a.r.bindCheckpoint()
	return a.r.copyCheckpoint(a.r.ckptRestore)
}

func (r *resident) copyCheckpoint(copies []gpu.DeviceCopy) error {
	if len(copies) == 0 {
		return fmt.Errorf("metal: no recurrent checkpoint kept")
	}
	r.stopExec() // the executor and an open chain have command buffers in flight that read or write the live state
	return gpu.CopyDeviceBatch(copies)
}
