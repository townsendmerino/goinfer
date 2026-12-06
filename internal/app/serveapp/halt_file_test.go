package serveapp

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/stores"
)

// TestHaltFilePoller_fileIsTheStandingAuthority: while -halt-file exists the server is halted, and an admin resume (or a
// signal's) is re-halted on a following tick; removing the file resumes it.
func TestHaltFilePoller_fileIsTheStandingAuthority(t *testing.T) {
	path := filepath.Join(t.TempDir(), "halt")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	s := &server{}
	s.gens = stores.NewGenerationRegistry()
	stop := make(chan struct{})
	defer close(stop)
	go haltFilePoller(s, path, stop)

	waitHalted := func(want bool, what string) {
		t.Helper()
		deadline := time.Now().Add(2 * time.Second)
		for (s.haltState() != nil) != want {
			if time.Now().After(deadline) {
				t.Fatalf("%s: halted = %v after 2s, want %v", what, s.haltState() != nil, want)
			}
			time.Sleep(20 * time.Millisecond)
		}
	}
	waitHalted(true, "the halt file appeared")
	s.resume("admin") // POST /admin/resume, SIGUSR2 or `serve resume`, with the file still on disk
	waitHalted(true, "an admin resume while the halt file exists")
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	waitHalted(false, "the halt file was removed")
}
