package serveapp

import (
	"net/http"
	"testing"
	"time"
)

// TestUnload_drainingCountsOverlappingDrainsOfOneName: unload m (its drain waits on an in-flight request), load m again,
// unload it again (a second drain, also waiting), then let the first request finish. /health must still list m as
// draining until the second drain has freed its memory too.
func TestUnload_drainingCountsOverlappingDrainsOfOneName(t *testing.T) {
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{}}}
	publish := func() {
		lm := &loadedModel{modelIdentity: modelIdentity{name: "m", closer: &fakeCloser{}}}
		s.regMu.Lock()
		s.models["m"] = lm
		s.retainLocked(lm.livenessKey())
		s.regMu.Unlock()
	}
	publish()
	_, release1 := s.resolveAndLock("m") // in flight on the first load
	if st, _, _ := s.unloadByName("m", 10*time.Millisecond); st != http.StatusAccepted {
		t.Fatalf("first unload status %d, want 202", st)
	}
	publish()                            // the operator loads m again
	_, release2 := s.resolveAndLock("m") // in flight on the second load
	if st, _, _ := s.unloadByName("m", 10*time.Millisecond); st != http.StatusAccepted {
		t.Fatalf("second unload status %d, want 202", st)
	}
	release1() // the first drain finishes
	time.Sleep(100 * time.Millisecond)
	if !drainingListed(s, "m") {
		t.Fatal(`/health no longer lists "m" as draining, but its second load is still draining (an in-flight request holds it)`)
	}
	release2()
	deadline := time.Now().Add(2 * time.Second)
	for drainingListed(s, "m") {
		if time.Now().After(deadline) {
			t.Fatal(`"m" is still listed as draining after both drains finished`)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func drainingListed(s *server, name string) bool {
	s.regMu.RLock()
	defer s.regMu.RUnlock()
	_, ok := s.draining[name]
	return ok
}
