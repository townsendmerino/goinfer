package serveapp

import (
	"container/list"
	"sync"
)

// batchLineQueue orders the batch lines waiting for a place in one model's queue (loadedModel.queue): only the line at
// the front tries to claim a place, so a freed place goes to the line that has waited longest. Interactive requests do
// not join it: one that finds a free place takes it at once, ahead of every waiting line. The zero value is ready to use.
type batchLineQueue struct {
	mu      sync.Mutex
	waiting list.List // of *batchLineWaiter, oldest first
}

// batchLineWaiter is one waiting line. wake (buffered, one) is signalled when the line reaches the front or a place may
// have freed; the line still polls on a capped backoff, so a missed signal delays it, never strands it.
type batchLineWaiter struct {
	elem *list.Element
	wake chan struct{}
}

// join appends a waiter at the back. Its caller calls leave once, however its wait ends.
func (q *batchLineQueue) join() *batchLineWaiter {
	w := &batchLineWaiter{wake: make(chan struct{}, 1)}
	q.mu.Lock()
	w.elem = q.waiting.PushBack(w)
	q.mu.Unlock()
	return w
}

// atFront reports whether w is the longest-waiting line.
func (q *batchLineQueue) atFront(w *batchLineWaiter) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.waiting.Front() == w.elem
}

// leave removes w and wakes the new front when w was the front. A second call is a no-op.
func (q *batchLineQueue) leave(w *batchLineWaiter) {
	q.mu.Lock()
	defer q.mu.Unlock()
	wasFront := q.waiting.Front() == w.elem
	q.waiting.Remove(w.elem)
	if wasFront {
		q.wakeFrontLocked()
	}
}

// wake signals the front waiter, if any: called whenever a place in the model's queue may have freed.
func (q *batchLineQueue) wake() {
	q.mu.Lock()
	q.wakeFrontLocked()
	q.mu.Unlock()
}

func (q *batchLineQueue) wakeFrontLocked() {
	if f := q.waiting.Front(); f != nil {
		select {
		case f.Value.(*batchLineWaiter).wake <- struct{}{}:
		default:
		}
	}
}
