package residency

import (
	"fmt"
	"slices"
	"time"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// One recurrent checkpoint for the one resident slot a hybrid model has.
// The generation saves the recurrent state once its prefill has processed the whole prompt, before the first decode step, at
// c = len(prompt). A next request that matches the slot's sequence through c but does not extend all of it restores the state
// and prefills from c (kvmgr's scoreRecurrentTokens), where today it prefills from 0. The attention KV is positional and stays.

// CheckpointHeld reports whether slot holds a checkpoint a request on a load of several slots may score.
func (h *Host) CheckpointHeld(slot int) bool {
	rc := h.RecurrentCheckpointer()
	return rc != nil && rc.RecurrentCheckpointHeld(slot)
}

// RecurrentCheckpointer is the resident's checkpoint, or nil when the model has no recurrent state or the resident keeps none.
func (h *Host) RecurrentCheckpointer() resident.KVSubsystem {
	if h.Resident == nil || !h.hasRecurrentState() {
		return nil
	}
	kv := h.resKV()
	if kv.RecurrentCheckpointBytes() <= 0 {
		return nil
	}
	return kv
}

// SavedCheckpoint is the recurrent checkpoint the running generation saved: the prompt whose end (or a cut inside it) the
// resident's copy holds, and the logits of that prompt's last row when the save was taken at its end (CheckpointSave). The
// commit records both on the generation's sequence (kvmgr.Slots.SetCheckpoint).
type SavedCheckpoint struct {
	Prompt []int
	Seed   []float32
}

// CheckpointRestore makes the live recurrent state the checkpoint's when the acquire scored a restart from it: a recurrent
// reuse shorter than the slot's sequence. It falls back to a cold prefill (reuse 0) when the suffix is shorter than the resident's
// final-pass minimum, where the suffix would run other kernels than a cold prefill runs over those rows, and when the restore fails.
// An exact repeat of the checkpoint's prompt (reuse == len(prompt)) has no suffix: it restores when the checkpoint keeps the logits
// of the prompt's last row, and acq.CkptSeed carries them to decode.
func (h *Host) CheckpointRestore(prompt []int, acq *KVAcquired) {
	rc := h.RecurrentCheckpointer()
	var seed []float32
	if a := h.KVSlots(); acq.Reuse == len(prompt) {
		if sq := a.Seq(a.Bound()); sq != nil {
			if c, _ := sq.Checkpoint(); c == len(prompt) {
				seed = sq.CheckpointSeed()
			}
		}
	}
	nextReuse, restore, declined := kvmgr.DecideRecurrentCheckpoint(
		acq.Reuse, acq.SlotLen, len(prompt), h.PrefillTailMin, h.hasRecurrentState(), rc != nil, seed != nil,
	)
	if declined != "" {
		acq.Reuse, acq.CkptDeclined = nextReuse, declined
		return
	}
	if !restore {
		return
	}
	t0 := time.Now()
	if err := rc.RestoreRecurrentCheckpoint(); err != nil {
		acq.Reuse, acq.CkptDeclined = 0, "restore failed: "+err.Error()
		return
	}
	acq.CkptRestored, acq.CkptDur = acq.Reuse, time.Since(t0)
	if acq.Reuse == len(prompt) {
		acq.CkptSeed = seed
	}
}

// CheckpointSave saves the live recurrent state as the checkpoint for prompt, which the generation has just prefilled, and
// returns how long the copy took. seed is the logits of prompt's last row, kept beside the copy so an exact repeat of prompt
// restores with nothing to prefill; nil keeps none (a save at a cut, whose last row's logits were not computed). A model or
// resident without a checkpoint, or a failed copy, records nothing: the next request cannot restore from it. A read-only request
// under sc saves nothing either. The slot's checkpoint survives its commit only through AcquireIn, which records it for the
// commit (KeepCheckpoint): a path that skips that acquire keeps none.
func (h *Host) CheckpointSave(prompt []int, sc KVScope, seed []float32) (time.Duration, bool) {
	*h.Ckpt = SavedCheckpoint{}
	rc := h.RecurrentCheckpointer()
	if rc == nil || sc.ReadOnly || sc.NoEvict {
		return 0, false
	}
	t0 := time.Now()
	if err := rc.SaveRecurrentCheckpoint(); err != nil {
		fmt.Fprintf(h.stderr(), "recurrent checkpoint: save at row %d failed: %v\n", len(prompt), err)
		return 0, false
	}
	*h.Ckpt = SavedCheckpoint{Prompt: slices.Clone(prompt), Seed: slices.Clone(seed)}
	return time.Since(t0), true
}
