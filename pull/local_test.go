package pull

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// localCache gives the user cache dir a temp home and points the hub at a server that answers a tree listing of o/r with
// files, counting requests; it returns the counter.
func localCache(t *testing.T, files map[string][]byte) *int {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CACHE_HOME", "")
	t.Setenv("LocalAppData", home)
	hits := new(int)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		*hits++
		if !strings.HasSuffix(r.URL.Path, "/o/r/tree/main") {
			t.Errorf("Local asked %s: it fetches no file, only the listing", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		var entries []map[string]any
		for path, body := range files {
			entries = append(entries, map[string]any{"type": "file", "path": path, "size": len(body), "lfs": map[string]string{"oid": digestOf(body)}})
		}
		_ = json.NewEncoder(w).Encode(entries)
	}))
	t.Cleanup(srv.Close)
	oa, oc := hfAPI, hfCDN
	hfAPI, hfCDN = srv.URL+"/api/models", srv.URL
	t.Cleanup(func() { hfAPI, hfCDN = oa, oc })
	return hits
}

func digestOf(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func TestLocal_aPathThatExistsIsUntouched(t *testing.T) {
	hits := localCache(t, nil)
	p := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, spec := range []string{p, "/no/such/file.gguf"} {
		if got, err := Local(context.Background(), spec); err != nil || got != spec {
			t.Errorf("Local(%q) = %q, %v; want it unchanged", spec, got, err)
		}
	}
	if *hits != 0 {
		t.Errorf("%d requests for plain paths", *hits)
	}
}

// A registry short name with no copy on disk is refused without the network, naming its size and the pull command.
func TestLocal_aShortNameNotDownloadedIsRefusedOffline(t *testing.T) {
	hits := localCache(t, nil)
	name := RecommendedNames()[0]
	_, err := Local(context.Background(), name)
	nd, ok := errors.AsType[*NotDownloadedError](err)
	if !ok || nd.Bytes <= 0 || !strings.Contains(err.Error(), "pull "+name) {
		t.Fatalf("Local(%q) = %v; want a NotDownloadedError with the size and the pull command", name, err)
	}
	if *hits != 0 {
		t.Errorf("%d requests: a pinned short name is checked offline", *hits)
	}
}

// An hf: quant resolves to the verified copy pull left in the cache, and is refused when that copy is missing or corrupt.
func TestLocal_anHFQuantResolvesToItsVerifiedCopy(t *testing.T) {
	body := []byte("q4 weights")
	localCache(t, map[string][]byte{"m-Q4_K_M.gguf": body})
	dir, err := CacheDir("o/r")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Local(context.Background(), "hf:o/r:q4_k_m"); !isNotDownloaded(err) {
		t.Fatalf("nothing cached: got %v, want NotDownloadedError", err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	want := filepath.Join(dir, "m-Q4_K_M.gguf")
	if err := os.WriteFile(want, []byte("q4 weightz"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Local(context.Background(), "hf:o/r:q4_k_m"); !isNotDownloaded(err) {
		t.Fatalf("a corrupt copy: got %v, want NotDownloadedError", err)
	}
	if err := os.WriteFile(want, body, 0o644); err != nil {
		t.Fatal(err)
	}
	// Advance mtime past Windows's 15.6 ms filesystem tick so a same-size overwrite
	// does not hit a cached verification entry from the corrupt write above.
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(want, future, future); err != nil {
		t.Fatal(err)
	}
	if got, err := Local(context.Background(), "hf:o/r:q4_k_m"); err != nil || got != want {
		t.Errorf("Local = %q, %v; want %s", got, err, want)
	}
}

func isNotDownloaded(err error) bool {
	_, ok := errors.AsType[*NotDownloadedError](err)
	return ok
}
