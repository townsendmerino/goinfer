package scheduler

import "context"

// A model's queue bound is a channel of slots: one per request it holds, running or waiting. A nil queue is unbounded.

// NewQueue is the bound for turns running requests plus maxQueue waiting ones, or nil (unbounded) when maxQueue <= 0.
// turns counts as at least 1, as Admission and MaxQueued count it.
func NewQueue(turns, maxQueue int) chan struct{} {
	if maxQueue <= 0 {
		return nil
	}
	return make(chan struct{}, max(1, turns)+maxQueue)
}

// QueueFull reports whether every slot of q is held; never for an unbounded q.
func QueueFull(q chan struct{}) bool { return q != nil && len(q) == cap(q) }

// MaxQueued is the -max-queue q was made with, behind turns running requests.
func MaxQueued(q chan struct{}, turns int) int { return cap(q) - max(1, turns) }

// Admit claims a slot of q, then waits for a turn of a. A full q refuses at once, as (false, ""), and so does a ctx that
// ends while waiting, with the slot given back. Once granted it asks halted, when non-nil: a halt gives the turn and the
// slot back and is returned as (false, reason). The halt is checked after the grant because one can land while the
// request waits. Whoever gets true calls Exit once.
func Admit(ctx context.Context, a *Admission, q chan struct{}, rec Record, halted func() (reason string, ok bool)) (bool, string) {
	if !TryClaim(q) {
		return false, ""
	}
	return AdmitClaimed(ctx, a, q, rec, halted)
}

// TryClaim claims a slot of q without waiting, reporting whether it got one; always true for an unbounded q. The
// claimer passes the slot to AdmitClaimed, which owns it from then on.
func TryClaim(q chan struct{}) bool {
	if q == nil {
		return true
	}
	select {
	case q <- struct{}{}:
		return true
	default:
		return false
	}
}

// AdmitClaimed is Admit for a caller that already holds a slot of q from TryClaim: it waits for a turn of a, and on
// every refusal gives the slot back. Whoever gets true calls Exit once.
func AdmitClaimed(ctx context.Context, a *Admission, q chan struct{}, rec Record, halted func() (reason string, ok bool)) (bool, string) {
	if !a.Enter(ctx, rec) {
		if q != nil {
			<-q
		}
		return false, ""
	}
	if halted != nil {
		if reason, ok := halted(); ok {
			Exit(a, q)
			return false, reason
		}
	}
	return true, ""
}

// Exit gives back the turn, then the slot (the reverse of Admit's order).
func Exit(a *Admission, q chan struct{}) {
	a.Release()
	if q != nil {
		<-q
	}
}
