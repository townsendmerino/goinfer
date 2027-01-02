// Package expertloan lends a mixture-of-experts model's device expert cache to a long prompt's prefill: for the length of the
// prompt the cache keeps fewer slots, and the memory of the rest holds the scratch of passes wider than the card has room for
// beside the full cache. It holds the plan (Terms) and the lend/return state (Ledger); the device work is the Cache's.
package expertloan

import (
	"sync/atomic"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/fitdecide"
)

// MaxRows is the widest pass a loan is planned for when the operator names no width.
const MaxRows = 4096

// alignRows is the grid a narrowed width stays on: the block size every default pass width is a multiple of.
const alignRows = 64

// Plan is one loan: passes of up to Rows rows while the cache keeps Slots slots per layer. The zero Plan lends nothing.
type Plan struct{ Rows, Slots int }

// Terms are what a loan is planned from.
type Terms struct {
	Room     int64   // bytes a pass may take beside the full cache
	Slots    int     // slots per layer of the full cache
	MinSlots int     // the fewest a loan may leave
	Layers   int64   // routed layers, as fitdecide.SlotRequirement counts them
	Strides  []int64 // one slot's bytes in each of a layer's buffers
	Base     int     // rows of a pass beside the full cache
	Pass     func(rows int) int64
}

// allowance is what a pass takes beside the full cache: an ordinary pass's bytes, or the room when that is less. A wide pass
// takes no more beside the smaller cache, so a loan never raises the peak an ordinary pass reaches.
func (t Terms) allowance() int64 { return min(t.Room, t.Pass(t.Base)) }

// SlotsFor is the most slots per layer the cache keeps beside a pass of rows rows. ok is false when that is under MinSlots.
func (t Terms) SlotsFor(rows int) (slots int, ok bool) {
	budget := fitdecide.SlotRequirement(t.Slots, t.Layers, t.Strides) + t.allowance() - t.Pass(rows)
	lo, hi := 0, t.Slots+1 // lo fits or is 0; hi does not fit or is past the cache
	for hi-lo > 1 {
		mid := (lo + hi) / 2
		if fitdecide.SlotRequirement(mid, t.Layers, t.Strides) <= budget {
			lo = mid
		} else {
			hi = mid
		}
	}
	return lo, lo > 0 && lo >= t.MinSlots
}

// For is the loan of a prefill of rows rows whose passes may take up to limit: the widest pass the loan can hold, limit halved
// until it does, and never wider than the prefill. It is the zero Plan when no pass wider than Base fits, or none is needed.
func (t Terms) For(rows, limit int) Plan {
	for w := limit; w > t.Base; w = Narrower(w) {
		p := min(w, rows)
		if p <= t.Base {
			break
		}
		if s, ok := t.SlotsFor(p); ok && s < t.Slots {
			return Plan{Rows: p, Slots: s}
		}
	}
	return Plan{}
}

// Narrower is the width tried after rows does not fit: half of it, on the alignment grid where that leaves a whole block.
func Narrower(rows int) int {
	if h := rows / 2; h >= alignRows {
		return h - h%alignRows
	} else {
		return h
	}
}

// Cache is the expert cache a Ledger resizes.
type Cache interface {
	Slots() int
	// Resize sets the slots per layer and returns the count the cache has afterwards, which is less than asked when the
	// device no longer has the memory.
	Resize(slots int) (got int, err error)
}

// Ledger is the state of one cache's loan. Its methods run on the goroutine that owns the device, except Rows.
type Ledger struct {
	borrowers int
	owed      int // the full slot count, while the cache has fewer
	rows      atomic.Int64
}

// Rows is the widest pass the loan in force allows, 0 when none is.
func (l *Ledger) Rows() int { return int(l.rows.Load()) }

// Full is the slot count the cache has when nothing is lent.
func (l *Ledger) Full(c Cache) int { return max(l.owed, c.Slots()) }

// Lend starts a prefill's loan under p and returns the widest pass it allows, 0 for none. A prefill that starts while a loan is
// in force shares it. Every Lend is paired with one Return, whatever it returned.
func (l *Ledger) Lend(c Cache, p Plan) int {
	l.borrowers++
	if l.borrowers > 1 || p == (Plan{}) {
		return l.Rows()
	}
	l.owed = l.Full(c)
	if got, err := c.Resize(p.Slots); err != nil || got > p.Slots {
		_ = l.restore(c)
		return 0
	}
	l.rows.Store(int64(p.Rows))
	return p.Rows
}

// Return ends one prefill's loan; the last one gives the memory back. An error leaves the cache at the slots it has, and the
// next Return tries again.
func (l *Ledger) Return(c Cache) error {
	l.borrowers--
	if l.borrowers > 0 {
		return nil
	}
	l.rows.Store(0)
	return l.restore(c)
}

// Recall ends the loan in force for a caller that is about to size the cache itself: the prefills that hold it go on with
// ordinary passes, and nothing is owed any more.
func (l *Ledger) Recall(c Cache) {
	l.rows.Store(0)
	_ = l.restore(c)
	l.owed = 0
}

func (l *Ledger) restore(c Cache) error {
	if l.owed <= c.Slots() {
		l.owed = 0
		return nil
	}
	got, err := c.Resize(l.owed)
	if got >= l.owed {
		l.owed = 0
	}
	return err
}
