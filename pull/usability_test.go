package pull

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestResolve_curatedShortNameAndLocalPathPriority(t *testing.T) {
	withCacheRoot(t)

	// 1. Existing local file or directory with the same name as a curated short name wins untouched.
	work := t.TempDir()
	prev, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(work); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(prev) })

	shortGGUF := "qwen2.5-coder-0.5b"
	cGGUF, ok := Recommended(shortGGUF)
	if !ok || cGGUF.IsDirectory() {
		t.Fatalf("%s missing or not GGUF in registry", shortGGUF)
	}
	if err := os.WriteFile(filepath.Join(work, shortGGUF), []byte("local-file"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := Resolve(context.Background(), shortGGUF, nil); err != nil || got != shortGGUF {
		t.Fatalf("existing local path %q: Resolve = (%q, %v), want (%q, nil)", shortGGUF, got, err, shortGGUF)
	}
	if got, err := ResolveCheckpointFor(context.Background(), shortGGUF, AnyLoads); err != nil || got != shortGGUF {
		t.Fatalf("existing local path %q: ResolveCheckpointFor = (%q, %v), want (%q, nil)", shortGGUF, got, err, shortGGUF)
	}
	if err := os.Remove(filepath.Join(work, shortGGUF)); err != nil {
		t.Fatal(err)
	}

	// 2. Missing on disk, curated directory short name resolves from cache offline.
	shortDir := "qwen3-vl-2b"
	cDir, ok := Recommended(shortDir)
	if !ok || !cDir.IsDirectory() {
		t.Fatalf("%s missing or not directory in registry", shortDir)
	}
	ckDir, err := CacheDir(cDir.Repo)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(ckDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfgBytes := []byte(`{"model_type":"qwen3_vl"}`)
	if err := os.WriteFile(filepath.Join(ckDir, "config.json"), cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	mb, _ := json.Marshal(markerDoc{Repo: cDir.Repo, Files: []File{{Path: "config.json", Size: int64(len(cfgBytes))}}})
	if err := os.WriteFile(filepath.Join(ckDir, checkpointMarker), mb, 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := Resolve(context.Background(), shortDir, nil); err != nil || got != ckDir {
		t.Errorf("cached directory short name %q: Resolve = (%q, %v), want (%q, nil)", shortDir, got, err, ckDir)
	}
	if got, err := ResolveCheckpointFor(context.Background(), shortDir, AnyLoads); err != nil || got != ckDir {
		t.Errorf("cached directory short name %q: ResolveCheckpointFor = (%q, %v), want (%q, nil)", shortDir, got, err, ckDir)
	}

	// 3. Explicit hf:/demo: references parse before os.Stat (on Windows, os.Stat("hf:../..") canonicalizes to "..").
	if err := os.WriteFile(filepath.Join(work, "hf:notarepo"), []byte("x"), 0o644); err == nil {
		if _, err := Resolve(context.Background(), "hf:notarepo", nil); err == nil {
			t.Errorf("Resolve(\"hf:notarepo\") returned local file instead of rejecting malformed hf: reference")
		}
		if _, err := Local(context.Background(), "hf:notarepo"); err == nil {
			t.Errorf("Local(\"hf:notarepo\") returned local file instead of rejecting malformed hf: reference")
		}
	}
}

func TestResolveVerbose_nonTTYStderrEmitsNoCarriageReturns(t *testing.T) {
	withCacheRoot(t)
	body := bytes.Repeat([]byte("a"), 2048)
	sum := sha256.Sum256(body)
	oid := hex.EncodeToString(sum[:])

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/o/r":
			_ = json.NewEncoder(w).Encode(map[string]any{"gated": false, "private": false})
		case "/api/models/o/r/tree/main":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{"type": "file", "path": "m-q4_k_m.gguf", "size": len(body), "lfs": map[string]string{"oid": oid}},
			})
		case "/o/r/resolve/main/m-q4_k_m.gguf":
			_, _ = w.Write(body[:1024])
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			time.Sleep(1100 * time.Millisecond) // triggers progressWriter's 1s report
			_, _ = w.Write(body[1024:])
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	origAPI, origCDN := hfAPI, hfCDN
	hfAPI, hfCDN = srv.URL+"/api/models", srv.URL
	defer func() { hfAPI, hfCDN = origAPI, origCDN }()

	origErr := os.Stderr
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	var errBuf bytes.Buffer
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = errBuf.ReadFrom(r)
	}()
	os.Stderr = w
	_, resErr := ResolveVerbose(context.Background(), "hf:o/r:q4_k_m")
	w.Close()
	os.Stderr = origErr
	<-done
	r.Close()
	if resErr != nil {
		t.Fatalf("ResolveVerbose: %v", resErr)
	}
	if strings.Contains(errBuf.String(), "\r") {
		t.Errorf("non-TTY stderr received carriage returns: %q", errBuf.String())
	}
}

func TestCacheEntries_countsSafetensorsSiblingSidecars(t *testing.T) {
	withCacheRoot(t)
	root, err := CacheRoot()
	if err != nil {
		t.Fatal(err)
	}
	ck := filepath.Join(root, "Qwen", "Qwen3.5-0.8B")
	if err := os.MkdirAll(ck, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ck, "model.safetensors"), make([]byte, 100), 0o644); err != nil {
		t.Fatal(err)
	}
	mb, _ := json.Marshal(markerDoc{Repo: "Qwen/Qwen3.5-0.8B", Files: []File{{Path: "model.safetensors", Size: 100}}})
	if err := os.WriteFile(filepath.Join(ck, checkpointMarker), mb, 0o644); err != nil {
		t.Fatal(err)
	}
	side := ck + ".int4.e4h.metal.v17.giw"
	if err := os.WriteFile(side, make([]byte, 77), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(side+".verified", []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	entries, err := CacheEntries()
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("entries = %+v, want 1", entries)
	}
	if entries[0].Sidecars != 77 {
		t.Errorf("checkpoint Sidecars = %d, want 77", entries[0].Sidecars)
	}
}
