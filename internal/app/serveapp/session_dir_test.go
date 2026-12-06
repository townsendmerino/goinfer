package serveapp

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// twoEntriesOfOneFile is a -session-dir server config with idle demotion on, and two registry entries of one file and
// quant (one fingerprint) under different served names.
func twoEntriesOfOneFile(t *testing.T) (cfg config, a, b *loadedModel) {
	t.Helper()
	cfg = config{sessionDir: t.TempDir(), kvSessions: 2, kvIdleDemote: time.Minute, kvDemotedMax: 4}
	mk := func(name string) *loadedModel {
		lm := &loadedModel{modelIdentity: modelIdentity{name: name, fp: "model.gguf|1234|5678|q4"}}
		lm.sessions = newSessionLRU(nil, cfg.kvSessions, 0, lm.fp)
		return lm
	}
	return cfg, mk("a"), mk("b")
}

// TestRestoreModelSessions_laterEntryKeepsALiveEntrysColdBlobs: loading the same file and quant under another name
// (an admin or web load) leaves the live entry's demoted sessions on disk, so its fault-back still finds them.
func TestRestoreModelSessions_laterEntryKeepsALiveEntrysColdBlobs(t *testing.T) {
	cfg, a, b := twoEntriesOfOneFile(t)
	restoreModelSessions(a, cfg)
	if a.sessions.Dir() == "" {
		t.Fatal("control: tiering is not on for the first entry")
	}
	if err := os.MkdirAll(a.sessions.Dir(), 0o700); err != nil {
		t.Fatal(err)
	}
	blob := filepath.Join(a.sessions.Dir(), "cold-000001.giw-kv") // the first blob the entry demotes
	if err := os.WriteFile(blob, []byte("a's KV"), 0o600); err != nil {
		t.Fatal(err)
	}

	restoreModelSessions(b, cfg)
	if _, err := os.Stat(blob); err != nil {
		t.Fatalf("loading the same file as %q removed %q's demoted session: %v", b.name, a.name, err)
	}
}

// TestSessionDirs_entriesOfOneFileDoNotShareFileNames: two entries of one file number their files from the same start
// (cold-000001, session-00), so they must write them in different folders: one entry's demotion cannot overwrite the
// other's blob, and one entry's checkpoint, which first clears the session-* files in its folder, cannot remove the
// other's.
func TestSessionDirs_entriesOfOneFileDoNotShareFileNames(t *testing.T) {
	cfg, a, b := twoEntriesOfOneFile(t)
	restoreModelSessions(a, cfg)
	restoreModelSessions(b, cfg)
	if a.sessions.Dir() == b.sessions.Dir() {
		t.Fatalf("both entries demote into %s, where each writes cold-000001 first", a.sessions.Dir())
	}

	aDir := sessionSubdir(cfg.sessionDir, a.fp, a.name)
	if err := os.MkdirAll(aDir, 0o700); err != nil {
		t.Fatal(err)
	}
	snap := filepath.Join(aDir, "session-00.giw-kv") // a's checkpoint, written when a was unloaded
	if err := os.WriteFile(snap, []byte("a's KV"), 0o600); err != nil {
		t.Fatal(err)
	}
	srv := &server{cfg: cfg, modelRegistry: modelRegistry{models: map[string]*loadedModel{"b": b}}}
	srv.checkpointSessions(cfg) // b's shutdown checkpoint
	if _, err := os.Stat(snap); err != nil {
		t.Fatalf("%q's checkpoint removed %q's: %v", b.name, a.name, err)
	}
}
