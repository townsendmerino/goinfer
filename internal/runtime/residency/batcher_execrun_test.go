package residency

import (
	"runtime"
	"slices"
	"testing"
	"time"
)

// A batched step that panics fails its waiters either way; a programming bug (a runtime.Error) also crashes loudly, but only
// after the batcher is consistent again: busy clear and b.mu released, so a caller up the stack that recovers it inherits no
// held lock and no resident marked busy forever.
func TestExecRun_bugRepanicsAfterReleasingTheBatcher(t *testing.T) {
	newCoalescer := func(step func([]*BatchReq)) *TokenCoalescer {
		b := &TokenCoalescer{Lo: 1, Hi: 8, Wait: time.Millisecond, Step: step, decoders: 1}
		b.Init()
		return b
	}
	forward := func(b *TokenCoalescer, q *BatchReq) (p any, err error) {
		defer func() { p = recover() }()
		return nil, b.Forward(q)
	}

	var idx []int
	b := newCoalescer(func([]*BatchReq) { _ = idx[3] })
	q := &BatchReq{}
	p, _ := forward(b, q)
	if _, ok := p.(runtime.Error); !ok {
		t.Fatalf("a runtime.Error in a batched Step: recovered %v, want it re-panicked", p)
	}
	if !b.mu.TryLock() {
		t.Fatal("b.mu is still held after the bug's panic")
	}
	busy := b.busy
	b.mu.Unlock()
	if busy || q.Err == nil || !q.done {
		t.Fatalf("after the bug's panic: busy %v, waiter err %v done %v; want busy clear and the waiter failed", busy, q.Err, q.done)
	}

	b = newCoalescer(func([]*BatchReq) { panic("device lost") })
	q = &BatchReq{}
	p, err := forward(b, q)
	if p != nil || err == nil {
		t.Fatalf("a non-bug panic in a batched Step: err %v, panic %v; want an error and no panic", err, p)
	}
}

// TestExecRun_bugWithdrawsTheExecutingWaitersOwnToken: with more pending than one run takes (Hi), the waiter that executes
// a run need not be in it. When that run's Step re-panics a bug, the waiter unwinds; its own token must leave the queue
// with it, not be served by a later run for a generation that has gone (on a KV slot its cleanup has since released).
func TestExecRun_bugWithdrawsTheExecutingWaitersOwnToken(t *testing.T) {
	var idx []int
	var served [][]*BatchReq
	panicking := true
	b := &TokenCoalescer{Lo: 1, Hi: 1, Wait: time.Hour, decoders: 2, Step: func(run []*BatchReq) {
		if panicking {
			_ = idx[3]
		}
		served = append(served, slices.Clone(run))
	}}
	b.Init()

	other := &BatchReq{} // another generation's token, submitted first
	b.mu.Lock()
	other.at = time.Now()
	b.pending = append(b.pending, other)
	b.mu.Unlock()

	mine := &BatchReq{}
	func() {
		defer func() {
			if _, ok := recover().(runtime.Error); !ok {
				t.Fatal("want the bug re-panicked in the executing waiter")
			}
		}()
		_ = b.Forward(mine) // executes the run [other] (Hi 1), whose Step panics
	}()
	b.mu.Lock()
	stranded := slices.Contains(b.pending, mine)
	b.mu.Unlock()
	if stranded || !mine.done {
		t.Fatalf("after the bug: own token still pending %v, done %v; want it withdrawn", stranded, mine.done)
	}

	panicking = false
	b.decoders = 1
	if err := b.Forward(&BatchReq{}); err != nil {
		t.Fatalf("the batcher after the bug: %v", err)
	}
	for _, run := range served {
		if slices.Contains(run, mine) {
			t.Fatal("a later run served the unwound waiter's token")
		}
	}
}
