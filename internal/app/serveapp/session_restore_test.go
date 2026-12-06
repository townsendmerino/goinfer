package serveapp

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/sessions"
)

// TestPublishLoaded_enablesIdleDemote: -kv-idle-demote applies to a model loaded after startup (POST /admin/models/load,
// the web UI's load) as it does to a startup model. EnableTiering's observable here is that it clears stale cold-* blobs
// from the model's session subdirectory.
func TestPublishLoaded_enablesIdleDemote(t *testing.T) {
	dir := t.TempDir()
	cfg := config{sessionDir: dir, kvSessions: 2, kvIdleDemote: time.Minute, kvDemotedMax: 4}
	mk := func(name string) (*loadedModel, string) {
		lm := &loadedModel{modelIdentity: modelIdentity{name: name, fp: "fp-" + name}}
		lm.sessions = newSessionLRU(nil, cfg.kvSessions, 0, lm.fp)
		sub := sessionSubdir(dir, lm.fp)
		if err := os.MkdirAll(sub, 0o700); err != nil {
			t.Fatal(err)
		}
		stale := filepath.Join(sub, "cold-000001"+sessions.SnapExt)
		if err := os.WriteFile(stale, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		return lm, stale
	}

	// Startup: tiering is enabled (the stale blob goes).
	startup, staleA := mk("startup")
	s := &server{cfg: cfg, modelRegistry: modelRegistry{models: map[string]*loadedModel{"startup": startup}}}
	s.restoreSessions(cfg)
	if _, err := os.Stat(staleA); err == nil {
		t.Fatal("control: restoreSessions did not enable tiering for a startup model")
	}

	// Admin/web load after startup.
	later, staleB := mk("later")
	if !s.publishLoaded(later) {
		t.Fatal("publishLoaded refused")
	}
	if _, err := os.Stat(staleB); err == nil {
		t.Fatal("a model loaded after startup did not get idle demotion: -kv-idle-demote does nothing for it")
	}
}
