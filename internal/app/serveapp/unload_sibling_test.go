package serveapp

import (
	"io"
	"testing"
	"time"
)

// TestUnload_siblingRequestDuringDrainDoesNotDeadlock: a base model and an adapter entry share one liveness (one
// *decoder.Model). Unloading the base while a request on the adapter is in flight drains under the shared write lock;
// a second request on the adapter that arrives meanwhile holds regMu.RLock while it waits for the liveness lock. The
// drain must not take regMu while it still holds the liveness lock, or the two wait on each other forever.
func TestUnload_siblingRequestDuringDrainDoesNotDeadlock(t *testing.T) {
	shared := &fakeCloser{}
	base := &loadedModel{modelIdentity: modelIdentity{name: "base", closer: shared}}
	adapter := &loadedModel{modelIdentity: modelIdentity{name: "A", closer: shared}}
	s := &server{modelRegistry: modelRegistry{
		models:   map[string]*loadedModel{"base": base, "A": adapter},
		liveness: map[io.Closer]*modelLiveness{},
	}}
	s.retainLocked(shared) // base
	s.retainLocked(shared) // adapter on the same model

	// Request 1: a generation on the adapter, in flight.
	lm1, release1 := s.resolveAndLock("A")
	if lm1 == nil {
		t.Fatal("adapter did not resolve")
	}

	// Unload the base: not the last owner, but the drain still takes the shared write lock.
	unloaded := make(chan int, 1)
	go func() {
		status, _, _ := s.unloadByName("base", 10*time.Second)
		unloaded <- status
	}()
	time.Sleep(50 * time.Millisecond) // the drain is now pending on ml.rw.Lock

	// Request 2 on the adapter arrives during the drain.
	resolved := make(chan func(), 1)
	go func() {
		_, release2 := s.resolveAndLock("A")
		resolved <- release2
	}()
	time.Sleep(50 * time.Millisecond) // request 2 holds regMu.RLock and waits on ml.rw.RLock

	release1() // request 1 finishes

	select {
	case status := <-unloaded:
		t.Logf("unload finished with %d", status)
	case <-time.After(3 * time.Second):
		t.Fatal("unload of the base never finished: the drain and a request on the adapter deadlock")
	}
	select {
	case r := <-resolved:
		r()
	case <-time.After(3 * time.Second):
		t.Fatal("the request on the adapter never resolved")
	}
}
