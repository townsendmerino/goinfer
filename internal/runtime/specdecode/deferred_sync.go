package specdecode

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/goinfer/decoder/resident"
)

const (
	// DefaultMaxDeferredMTPTokens bounds queued (token, hidden) rows for an idle MTP drafter.
	DefaultMaxDeferredMTPTokens = 1024
	// DefaultMaxDeferredDFlashTokens bounds queued tap-hidden rows for an idle block drafter.
	DefaultMaxDeferredDFlashTokens = 512
)

// DeferredSync holds bounded token+hidden queues so an idle drafter pays zero per-step GPU work
// while another decoding mode runs, then catches up in one batched forward when re-activated.
// If queued rows exceed capacity or the active path did not capture hidden states, overflow is
// recorded so the caller resets and re-seeds the drafter on switch-back.
type DeferredSync struct {
	maxMTP         int
	mtpTokens      []int
	mtpHiddens     [][]float32
	mtpOverflow    bool
	maxDFlash      int
	dflashRows     [][]float32
	dflashOverflow bool
}

// NewDeferredSync allocates a DeferredSync with the given per-drafter queue caps.
// Non-positive caps fall back to DefaultMaxDeferredMTPTokens and DefaultMaxDeferredDFlashTokens.
func NewDeferredSync(maxMTP, maxDFlash int) *DeferredSync {
	if maxMTP <= 0 {
		maxMTP = DefaultMaxDeferredMTPTokens
	}
	if maxDFlash <= 0 {
		maxDFlash = DefaultMaxDeferredDFlashTokens
	}
	return &DeferredSync{maxMTP: maxMTP, maxDFlash: maxDFlash}
}

// EnqueueMTP appends one (tokenID, hidden) pair for deferred MTP catch-up.
// Returns false and marks overflow when the queue exceeds its cap.
func (d *DeferredSync) EnqueueMTP(tokenID int, hidden []float32) bool {
	if d.mtpOverflow {
		return false
	}
	if len(d.mtpTokens) >= d.maxMTP {
		d.MarkMTPOverflow()
		return false
	}
	d.mtpTokens = append(d.mtpTokens, tokenID)
	d.mtpHiddens = append(d.mtpHiddens, slices.Clone(hidden))
	return true
}

// EnqueueMTPBatch appends a matched slice of committed tokens and target hidden rows.
// Returns false and marks overflow if adding the batch would exceed the queue cap.
func (d *DeferredSync) EnqueueMTPBatch(tokenIDs []int, hiddens [][]float32) (bool, error) {
	if len(tokenIDs) != len(hiddens) {
		return false, fmt.Errorf("specdecode.DeferredSync: token count %d != hidden count %d", len(tokenIDs), len(hiddens))
	}
	if len(tokenIDs) == 0 {
		return !d.mtpOverflow, nil
	}
	if d.mtpOverflow || len(d.mtpTokens)+len(tokenIDs) > d.maxMTP {
		d.MarkMTPOverflow()
		return false, nil
	}
	for i, tok := range tokenIDs {
		d.mtpTokens = append(d.mtpTokens, tok)
		d.mtpHiddens = append(d.mtpHiddens, slices.Clone(hiddens[i]))
	}
	return true, nil
}

// MarkMTPOverflow flags the MTP drafter as out of sync (for example after fast plain decode steps
// that skipped hidden-state capture) and releases any queued rows.
func (d *DeferredSync) MarkMTPOverflow() {
	d.mtpOverflow = true
	d.clearMTPRows()
}

// MTPLen reports how many deferred rows are queued for MTP catch-up.
func (d *DeferredSync) MTPLen() int { return len(d.mtpTokens) }

// MTPOverflowed reports whether MTP requires a full Reset rather than an incremental flush.
func (d *DeferredSync) MTPOverflowed() bool { return d.mtpOverflow }

// FlushMTP catches rd up over all queued (token, hidden) rows in one batched StepArgmax call
// starting at rd.Pos(), returning the predicted next draft token and the number of flushed rows.
// When overflow was recorded, FlushMTP clears the overflow flag and returns needReset=true without
// calling rd so the caller can Reset and re-seed from the current transition row.
// On error, FlushMTP marks overflow so subsequent callers know rd's position is out of sync.
func (d *DeferredSync) FlushMTP(rd resident.MTPDrafter, embed func(int) []float32) (draft, flushed int, needReset bool, err error) {
	if d.mtpOverflow {
		d.mtpOverflow = false
		d.clearMTPRows()
		return 0, 0, true, nil
	}
	n := len(d.mtpTokens)
	if n == 0 {
		return 0, 0, false, nil
	}
	embs := make([][]float32, n)
	for i, tok := range d.mtpTokens {
		embs[i] = embed(tok)
	}
	draft, err = rd.StepArgmax(embs, d.mtpHiddens, rd.Pos())
	if err != nil {
		d.MarkMTPOverflow()
		return 0, 0, false, err
	}
	d.clearMTPRows()
	return draft, n, false, nil
}

// ResetMTP drops all queued MTP rows and clears the overflow flag.
func (d *DeferredSync) ResetMTP() {
	d.mtpOverflow = false
	d.clearMTPRows()
}

func (d *DeferredSync) clearMTPRows() {
	clear(d.mtpHiddens)
	d.mtpTokens = d.mtpTokens[:0]
	d.mtpHiddens = d.mtpHiddens[:0]
}

// EnqueueDFlash appends concatenated tap-hidden rows for deferred block-drafter catch-up.
// Returns false and marks overflow when the queue exceeds its cap.
func (d *DeferredSync) EnqueueDFlash(tapRows [][]float32) bool {
	if len(tapRows) == 0 {
		return !d.dflashOverflow
	}
	if d.dflashOverflow || len(d.dflashRows)+len(tapRows) > d.maxDFlash {
		d.MarkDFlashOverflow()
		return false
	}
	for _, row := range tapRows {
		d.dflashRows = append(d.dflashRows, slices.Clone(row))
	}
	return true
}

// MarkDFlashOverflow flags the block drafter as out of sync and releases any queued tap rows.
func (d *DeferredSync) MarkDFlashOverflow() {
	d.dflashOverflow = true
	d.clearDFlashRows()
}

// DFlashLen reports how many deferred tap rows are queued for block-drafter catch-up.
func (d *DeferredSync) DFlashLen() int { return len(d.dflashRows) }

// DFlashOverflowed reports whether the block drafter requires a context reset rather than a flush.
func (d *DeferredSync) DFlashOverflowed() bool { return d.dflashOverflow }

// FlushDFlash fuses and extends rd's context KV over all queued tap rows in BlockSpecFuseRows
// chunks. When overflow was recorded, FlushDFlash clears the flag and returns needReset=true.
// On a mid-flush error, FlushDFlash marks overflow and returns the count of already-extended rows.
func (d *DeferredSync) FlushDFlash(rd resident.BlockDrafter) (flushed int, needReset bool, err error) {
	if d.dflashOverflow {
		d.dflashOverflow = false
		d.clearDFlashRows()
		return 0, true, nil
	}
	n := len(d.dflashRows)
	if n == 0 {
		return 0, false, nil
	}
	rows := d.dflashRows
	for lo := 0; lo < n; lo += BlockSpecFuseRows {
		hi := min(lo+BlockSpecFuseRows, n)
		fused, e := rd.FuseContext(rows[lo:hi])
		if e != nil {
			d.MarkDFlashOverflow()
			return lo, false, e
		}
		if e := rd.ExtendContext(fused); e != nil {
			d.MarkDFlashOverflow()
			return lo, false, e
		}
	}
	d.clearDFlashRows()
	return n, false, nil
}

// ResetDFlash drops all queued block-drafter tap rows and clears the overflow flag.
func (d *DeferredSync) ResetDFlash() {
	d.dflashOverflow = false
	d.clearDFlashRows()
}

func (d *DeferredSync) clearDFlashRows() {
	clear(d.dflashRows)
	d.dflashRows = d.dflashRows[:0]
}

// Reset clears both MTP and DFlash deferred queues and overflow flags.
func (d *DeferredSync) Reset() {
	d.ResetMTP()
	d.ResetDFlash()
}
